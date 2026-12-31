"""Tests for src/analysis/decision_engine.py: the rules, the user checks, the log and the signals."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from src.analysis import decision_engine
from src.analysis.decision_engine import (
    BUY_NOW,
    DEFAULT_SETTINGS,
    DEFAULT_SETTINGS_FILE,
    NO_ALERT,
    PRICE_DROP,
    SIGNAL_COLUMNS,
    WAIT,
    append_log,
    build_signals,
    decide,
    load_settings,
    make_settings,
    read_log,
    replay,
    replay_summary,
    route_decisions,
)
from src.analysis.targets import NEW_PRICE_COLUMN, TARGET_COLUMNS, add_targets
from tests.test_supervised import with_repeats

NOW = pd.Timestamp("2026-12-30 13:00", tz="UTC")


def flight(price: float = 200, **changes) -> dict:
    """One row of signals: a new price, far above the route's low of $100, and no model says anything."""
    row = {
        "origin": "YTO", "destination": "CUN", "trip_type": "one_way", "departure_date": "2027-02-01", "return_date": "",
        "round_at": NOW, "price": float(price),
        "found_at": pd.Timestamp("2026-12-30", tz="UTC"), "prev_found_at": pd.Timestamp("2026-12-28", tz="UTC"),
        "prev_price": float(price), "route_min_30d": 100.0, "price_vs_route_min_30d": price / 100.0,
        "fresh_drop": False, "wait_score": 0.1, "wait_rank": 0.5, "predicted_price": float(price), "is_outlier": False,
    }
    return row | changes


REPEAT = {"prev_found_at": pd.Timestamp("2026-12-30", tz="UTC")}
FIRST_SEEN = {"prev_found_at": pd.NaT, "prev_price": np.nan}


def answer(row: dict, settings: dict | None = None, past: pd.DataFrame | None = None) -> pd.Series:
    return decide(pd.DataFrame([row]), make_settings(settings), past).iloc[0]


class Rules(unittest.TestCase):
    def test_each_answer(self) -> None:
        cases = {
            "nothing special": (flight(200), NO_ALERT),
            "at the low": (flight(100), BUY_NOW),
            "5% above the low": (flight(105), BUY_NOW),
            "6% above the low": (flight(106), NO_ALERT),
            "below the low": (flight(90), BUY_NOW),
            "first time seen, at the low": (flight(100, **FIRST_SEEN), BUY_NOW),
            "unusual drop": (flight(200, fresh_drop=True), PRICE_DROP),
            "unusual drop to the low": (flight(100, fresh_drop=True), BUY_NOW),
            "high wait score": (flight(200, wait_rank=0.95), WAIT),
            "much lower price expected": (flight(200, predicted_price=180.0), WAIT),
            "slightly lower price expected": (flight(200, predicted_price=195.0), NO_ALERT),
        }
        for name, (row, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(answer(row)["answer"], expected)

    def test_a_repeated_price_never_alerts(self) -> None:
        out = answer(flight(90, fresh_drop=True, wait_rank=0.99, **REPEAT))
        self.assertEqual(out["answer"], NO_ALERT)
        self.assertIn("Old price", out["reason"])

    def test_wait_comes_before_buy_now_and_price_drop(self) -> None:
        self.assertEqual(answer(flight(100, wait_rank=0.95))["answer"], WAIT)
        self.assertEqual(answer(flight(200, fresh_drop=True, predicted_price=150.0))["answer"], WAIT)

    def test_an_outlier_only_adds_a_warning(self) -> None:
        out = answer(flight(100, is_outlier=True))
        self.assertEqual(out["answer"], BUY_NOW)
        self.assertTrue(out["send"])
        self.assertTrue(out["warning"])
        self.assertEqual(answer(flight(100))["warning"], "")

    def test_works_without_any_model(self) -> None:
        silent = {"wait_score": np.nan, "wait_rank": np.nan, "predicted_price": np.nan}
        self.assertEqual(answer(flight(100, **silent))["answer"], BUY_NOW)
        self.assertEqual(answer(flight(200, **silent))["answer"], NO_ALERT)

    def test_a_route_without_history_is_not_at_its_low(self) -> None:
        out = answer(flight(200, route_min_30d=np.nan, price_vs_route_min_30d=np.nan, **FIRST_SEEN))
        self.assertEqual(out["answer"], NO_ALERT)

    def test_the_reason_gives_the_facts(self) -> None:
        reason = answer(flight(95, prev_price=190.0, fresh_drop=True, predicted_price=96.0))["reason"]
        self.assertIn("5% below the route's 30-day low of $100", reason)
        self.assertIn("down 50% from $190", reason)
        self.assertIn("expected within 7 days: $96", reason)

    def test_rows_keep_their_order_and_index(self) -> None:
        rows = pd.DataFrame([flight(200), flight(100), flight(300)], index=[9, 4, 7])
        out = decide(rows)
        self.assertEqual(list(out.index), [9, 4, 7])
        self.assertEqual(list(out["answer"]), [NO_ALERT, BUY_NOW, NO_ALERT])

    def test_bad_input_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing columns"):
            decide(pd.DataFrame([flight()]).drop(columns="found_at"))
        with self.assertRaisesRegex(ValueError, "one round at a time"):
            decide(pd.DataFrame([flight(), flight(round_at=NOW + pd.Timedelta(hours=6))]))


class UserChecks(unittest.TestCase):
    def test_only_the_chosen_answers_are_sent(self) -> None:
        self.assertTrue(answer(flight(100))["send"])
        self.assertFalse(answer(flight(200))["send"])
        self.assertFalse(answer(flight(200, wait_rank=0.95))["send"])
        self.assertTrue(answer(flight(200, wait_rank=0.95), {"send": [WAIT]})["send"])

    def test_routes_and_max_price(self) -> None:
        cun = {"origin": "YTO", "destination": "CUN"}
        cases = {
            "their route": ([cun], ""),
            "another route": ([cun | {"destination": "LON"}], "not one of your routes"),
            "another trip type": ([cun | {"trip_type": "round_trip"}], "not one of your routes"),
            "within the limit": ([cun | {"max_price": 100}], ""),
            "over the limit": ([cun | {"max_price": 99}], "over your max price"),
        }
        for name, (routes, why) in cases.items():
            with self.subTest(name):
                out = answer(flight(100), {"routes": routes})
                self.assertEqual(out["answer"], BUY_NOW)  # the price is just as good; it's only not sent
                self.assertEqual(out["not_sent_because"], why)
                self.assertEqual(out["send"], why == "")

    def test_cooldown(self) -> None:
        def past(days: float, price: float, send: bool = True, **changes) -> pd.DataFrame:
            earlier = flight(price, round_at=NOW - pd.Timedelta(days=days), **changes)
            return pd.DataFrame([earlier | {"answer": BUY_NOW, "send": send}])

        cases = {
            "sent yesterday at this price": (past(1, 100), False),
            "sent yesterday, cheaper now": (past(1, 104), True),
            "sent yesterday, dearer now": (past(1, 95), False),
            "sent 4 days ago": (past(4, 100), True),
            "seen yesterday but not sent": (past(1, 100, send=False), True),
            "another flight sent yesterday": (past(1, 100, departure_date="2027-02-02"), True),
            "the same round, run again": (past(0, 100), True),
        }
        for name, (log, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(answer(flight(100), past=log)["send"], expected)


class OneRoute(unittest.TestCase):
    def ask(self, *rows: dict, settings: dict | None = None, destination: str = "CUN") -> pd.DataFrame:
        """route_decisions without the data and the models: `rows` are the signals of the newest round."""
        with mock.patch.multiple(decision_engine, build_features=mock.DEFAULT, add_targets=mock.DEFAULT,
                                 build_signals=mock.Mock(return_value=pd.DataFrame(rows))):
            return route_decisions("YTO", destination, settings=make_settings(settings))

    def test_only_this_route_and_prices_seen_before_count_too(self) -> None:
        out = self.ask(flight(90, **REPEAT), flight(80, destination="LON"))
        self.assertEqual(list(out["price"]), [90])
        self.assertEqual(out.iloc[0]["answer"], BUY_NOW)
        self.assertTrue(out.iloc[0]["send"])
        self.assertNotIn("Old price", out.iloc[0]["reason"])

    def test_prices_of_more_than_3_days_are_left_out(self) -> None:
        def found(days_ago: int) -> dict:
            return {"found_at": NOW.normalize() - pd.Timedelta(days=days_ago), "departure_date": f"2027-02-0{days_ago}"}

        self.assertEqual(list(self.ask(flight(90, **found(4)), flight(200, **found(3)))["price"]), [200])
        with self.assertRaisesRegex(ValueError, "no recent prices from YTO to CUN"):
            self.ask(flight(90, **found(4)))

    def test_a_route_we_have_no_prices_for_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no recent prices from YTO to LON"):
            self.ask(flight(90), destination="LON")

    def test_without_a_buy_now_the_3_cheapest_are_sent(self) -> None:
        days = [f"2027-02-0{day}" for day in range(1, 6)]
        one_way = [flight(100 + 50 * i, departure_date=day) for i, day in enumerate(days)]  # the first is at the low
        round_trip = [flight(700 - 50 * i, trip_type="round_trip", departure_date=day, return_date="2027-02-20")
                      for i, day in enumerate(days)]
        out = self.ask(*one_way, *round_trip, flight(900, fresh_drop=True, departure_date="2027-02-09"))
        self.assertEqual(sorted(out.loc[out["send"], "price"]), [100, 500, 550, 600, 900])

    def test_the_routes_in_the_settings_dont_count(self) -> None:
        rows = [flight(100 + i, departure_date=f"2027-02-0{i + 1}") for i in range(5)]
        out = self.ask(*rows, settings={"routes": [{"origin": "YTO", "destination": "LON"}]})
        self.assertEqual(out["send"].sum(), 5)

    def test_there_is_always_something_to_send(self) -> None:
        elsewhere = [{"origin": "YTO", "destination": "LON"}]
        for settings in ({"routes": elsewhere}, {"send": [PRICE_DROP]}, {"send": []}):
            for row in (flight(100), flight(500), flight(200, wait_rank=0.95)):
                with self.subTest(settings=settings, price=row["price"]):
                    self.assertTrue(self.ask(row, settings=settings)["send"].all())


class Settings(unittest.TestCase):
    def test_the_file_in_the_repo_is_valid(self) -> None:
        self.assertEqual(set(load_settings(DEFAULT_SETTINGS_FILE)), set(DEFAULT_SETTINGS))

    def test_missing_file_and_missing_names_use_the_defaults(self) -> None:
        self.assertEqual(load_settings(Path("no/such/file.json")), DEFAULT_SETTINGS)
        settings = make_settings({"near_low": 1.1, "use": {"dbscan": False}})
        self.assertEqual(settings["near_low"], 1.1)
        self.assertEqual(settings["cooldown_days"], DEFAULT_SETTINGS["cooldown_days"])
        self.assertTrue(settings["use"]["xgboost"])
        self.assertTrue(DEFAULT_SETTINGS["use"]["dbscan"])  # the defaults themselves never change

    def test_typos_are_refused(self) -> None:
        for bad in ({"nearlow": 1.1}, {"use": {"xgbost": False}}, {"send": ["Buy"]}, {"routes": [{"destination": "CUN"}]}):
            with self.subTest(bad), self.assertRaises(ValueError):
                make_settings(bad)


class Log(unittest.TestCase):
    def test_round_trip_and_cooldown(self) -> None:
        rows = pd.DataFrame([
            flight(100), flight(100, departure_date="2027-02-02", **FIRST_SEEN), flight(90, departure_date="2027-02-03", **REPEAT),
        ])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "logs/decisions.jsonl"
            self.assertTrue(read_log(path).empty)
            self.assertEqual(append_log(decide(rows), path), 2)  # the repeated price is left out
            self.assertEqual(append_log(decide(rows), path), 0)  # the same round is not saved twice
            for line in path.read_text().splitlines():
                json.loads(line)

            log = read_log(path)
            self.assertEqual(list(log["round_at"]), [NOW, NOW])
            self.assertEqual(list(log["return_date"]), ["", ""])
            self.assertTrue(pd.isna(log["prev_found_at"].iloc[1]))

            later = pd.DataFrame([flight(100, round_at=NOW + pd.Timedelta(hours=9))])
            self.assertEqual(decide(later, past=log).iloc[0]["not_sent_because"], "sent recently")


class Signals(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = with_repeats()  # 40 days; a new price every 3rd day. CUN falls, LON never moves
        cls.settings = make_settings({"use": {"xgboost": False}})  # XGBoost needs libomp on a Mac
        cls.signals = build_signals(cls.table, cls.settings)

    def test_newest_round_only_and_no_answers(self) -> None:
        newest = self.table[self.table["round_at"] == self.table["round_at"].max()]
        self.assertEqual(sorted(self.signals.index), sorted(newest.index))
        self.assertEqual(list(self.signals.columns), SIGNAL_COLUMNS)
        self.assertFalse(set(TARGET_COLUMNS + [NEW_PRICE_COLUMN]) & set(self.signals.columns))

    def test_previous_price_is_from_the_check_before(self) -> None:
        one = self.table[(self.table["destination"] == "CUN") & (self.table["departure_date"] == "2027-02-01")]
        one = one.sort_values("round_at")
        row = self.signals.loc[one.index[-1]]
        self.assertEqual(row["prev_price"], one["price"].iloc[-2])
        self.assertEqual(row["prev_found_at"], one["found_at"].iloc[-2])

    def test_wait_rank_is_between_0_and_1(self) -> None:
        self.assertTrue(self.signals["wait_rank"].between(0, 1, inclusive="left").all())

    def test_nothing_after_the_round_is_used(self) -> None:
        rounds = sorted(self.table["round_at"].unique())
        start = rounds[-9]
        past_only = add_targets(self.table[self.table["round_at"] <= start].drop(columns=TARGET_COLUMNS))
        then = build_signals(past_only, self.settings)
        with_future = build_signals(self.table, self.settings, start=start)
        with_future = with_future[with_future["round_at"] == start]
        pd.testing.assert_frame_equal(then.reset_index(drop=True), with_future.reset_index(drop=True))

    def test_models_switched_off_say_nothing(self) -> None:
        off = make_settings({"use": dict.fromkeys(DEFAULT_SETTINGS["use"], False)})
        signals = build_signals(self.table, off)
        self.assertTrue(signals[["wait_score", "wait_rank", "predicted_price"]].isna().all().all())
        self.assertFalse(signals[["fresh_drop", "is_outlier"]].any().any())
        self.assertEqual(len(decide(signals, off)), len(signals))

    def test_too_little_history_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "nothing to train on"):
            build_signals(self.table, self.settings, start=self.table["round_at"].min())

    def test_replay_covers_every_test_round_and_keeps_the_cooldown(self) -> None:
        off = make_settings({"use": dict.fromkeys(DEFAULT_SETTINGS["use"], False)})
        decisions = replay(self.table, off)
        self.assertTrue(decisions.index.is_unique)
        falling = decisions[(decisions["destination"] == "CUN") & (decisions["departure_date"] == "2027-02-01")]
        self.assertTrue((falling.loc[falling["send"], "price"].diff().dropna() < 0).all())  # sent again only when cheaper
        self.assertTrue((falling["later_change"].dropna() < 0).all())
        self.assertEqual(replay_summary(decisions).loc[BUY_NOW, "sent"], decisions["send"].sum())


if __name__ == "__main__":
    unittest.main()
