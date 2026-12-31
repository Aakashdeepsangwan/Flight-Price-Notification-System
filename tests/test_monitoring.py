"""Tests for src/monitoring: saving predictions, the report, and the check of a collection."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.analysis.decision_engine import BUY_NOW, NO_ALERT, WAIT, append_log, decide, make_settings, read_log
from src.analysis.targets import add_targets
from src.monitoring import predictions as monitoring
from src.monitoring.check_run import find_problems
from src.monitoring.predictions import OK, TOO_FEW, WORRY, checks, grade, report, save_predictions
from tests.test_decision_engine import NOW, REPEAT, flight

DAY = pd.Timedelta(days=1)


def price_table(prices: list[tuple[int, float, int]], last_day: int = 40) -> pd.DataFrame:
    """add_targets for one trip: (day of the check, price, day it was found). A second trip sets the newest round."""
    start = pd.Timestamp("2026-11-01 12:00", tz="UTC")
    rows = [flight(price, round_at=start + day * DAY, found_at=start.normalize() + found * DAY) for day, price, found in prices]
    rows.append(flight(500, destination="LON", round_at=start + last_day * DAY, found_at=start.normalize() + last_day * DAY))
    return add_targets(pd.DataFrame(rows))


def prediction(table: pd.DataFrame, row: int, **changes) -> dict:
    """A saved prediction about one row of the price table."""
    known = table.loc[row, ["destination", "departure_date", "round_at", "price", "found_at"]].to_dict()
    return flight(**{**known, "prev_found_at": pd.NaT, "answer": BUY_NOW, "send": True, **changes})


def graded(results: list[tuple[str, float, int]], predicted: float = 100.0) -> pd.DataFrame:
    """Graded predictions at $100: (answer, later_change, how many)."""
    rows = [{"answer": a, "later_change": c, "price": 100.0, "later_price": 100 * (1 + c), "predicted_price": predicted}
            for a, c, count in results for _ in range(count)]
    return pd.DataFrame(rows)


class Saving(unittest.TestCase):
    def test_saves_new_prices_once_and_never_touches_the_email_log(self) -> None:
        signals = pd.DataFrame([flight(100), flight(300, destination="LON"), flight(90, destination="PAR", **REPEAT)])
        decisions = decide(signals, make_settings())
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "predictions.jsonl"
            with mock.patch.object(monitoring, "latest_decisions", return_value=decisions) as engine:
                self.assertIn("Saved 2 predictions", save_predictions(log_file=log))
                self.assertIn("Nothing to save", save_predictions(log_file=log))
            self.assertEqual(engine.call_args.args[2], log)  # the cooldown reads this log, not decisions.jsonl
            self.assertEqual(list(read_log(log)["destination"]), ["CUN", "LON"])
            self.assertEqual([path.name for path in Path(folder).iterdir()], ["predictions.jsonl"])


class Grading(unittest.TestCase):
    def test_compares_with_the_cheapest_new_price_of_7_days(self) -> None:
        # The $50 was found before the check's own price, and the $40 comes after 7 days: neither counts
        table = price_table([(20, 200, 20), (21, 50, 19), (23, 150, 23), (25, 180, 25), (28, 40, 28)])
        out = grade(pd.DataFrame([prediction(table, 0)]), table)
        self.assertEqual(out["later_price"].tolist(), [150.0])
        self.assertAlmostEqual(out["later_change"].iloc[0], -0.25)

    def test_only_repeats_means_we_dont_know(self) -> None:
        table = price_table([(20, 200, 20), (21, 200, 20)])
        out = grade(pd.DataFrame([prediction(table, 0)]), table)
        self.assertEqual(len(out), 1)
        self.assertTrue(out["later_change"].isna().all())

    def test_only_finished_predictions_of_the_last_weeks(self) -> None:
        table = price_table([(1, 200, 1), (20, 210, 20), (36, 220, 36)])  # newest round: day 40
        out = grade(pd.DataFrame([prediction(table, row) for row in range(3)]), table)
        self.assertEqual(out["price"].tolist(), [210.0])  # day 1 is over 4 weeks ago, day 36 isn't finished

    def test_works_on_what_was_saved_to_the_file(self) -> None:
        table = price_table([(20, 200, 20), (23, 150, 23)])
        saved = pd.DataFrame([prediction(table, 0, reason="", warning="", not_sent_because="")])
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "predictions.jsonl"
            append_log(saved, log)
            self.assertAlmostEqual(grade(read_log(log), table)["later_change"].iloc[0], -0.25)


class Checks(unittest.TestCase):
    def status(self, results: list[tuple[str, float, int]], **changes) -> list[str]:
        return checks(graded(results, **changes))["status"].tolist()

    def test_good_answers(self) -> None:
        results = [(BUY_NOW, 0.0, 39), (BUY_NOW, -0.2, 1), (WAIT, -0.2, 20), (WAIT, 0.0, 20), (NO_ALERT, 0.0, 40)]
        self.assertEqual(self.status(results), [OK, OK, "", OK])

    def test_bad_answers(self) -> None:
        results = [(BUY_NOW, -0.2, 20), (BUY_NOW, 0.0, 20), (WAIT, -0.2, 5), (WAIT, 0.0, 35), (NO_ALERT, 0.0, 40)]
        self.assertEqual(self.status(results, predicted=300.0), [WORRY, WORRY, "", WORRY])

    def test_a_few_results_are_not_judged(self) -> None:
        self.assertEqual(self.status([(BUY_NOW, -0.2, 5)]), [TOO_FEW, TOO_FEW, "", TOO_FEW])


class Report(unittest.TestCase):
    def test_before_there_is_anything_to_grade(self) -> None:
        self.assertIn("No predictions are saved yet", report(pd.DataFrame(), pd.DataFrame()))
        table = price_table([(20, 200, 20), (36, 210, 36)])
        self.assertIn("again after Dec 14", report(pd.DataFrame([prediction(table, 1)]), table))

    def test_says_how_many_it_could_check(self) -> None:
        table = price_table([(20, 200, 20), (23, 150, 23)])
        text = report(pd.DataFrame([prediction(table, 0)]), table)
        self.assertIn("Predictions from Nov 21 to Nov 21: 1.", text)
        self.assertIn(TOO_FEW, text)

    def test_when_github_stopped_saving(self) -> None:
        table = price_table([(1, 200, 1), (3, 150, 3)])
        self.assertIn("Is GitHub still saving them?", report(pd.DataFrame([prediction(table, 0)]), table))


class CollectionCheck(unittest.TestCase):
    def run_log(self, **newest) -> list[dict]:
        fine = {"finished_at": NOW.isoformat(), "routes": 20, "failed_routes": 0, "fetched": 700, "errors": []}
        return [json.loads(json.dumps(run)) for run in [fine] * 10 + [fine | newest]]

    def test_a_normal_collection(self) -> None:
        self.assertEqual(find_problems(self.run_log(), NOW + DAY / 24), [])
        self.assertEqual(find_problems(self.run_log(fetched=490), NOW), [])  # exactly 70%

    def test_each_problem(self) -> None:
        failed = {"failed_routes": 1, "errors": [{"origin": "YTO", "destination": "CUN", "error": "timeout"}]}
        self.assertEqual(find_problems(self.run_log(**failed), NOW), ["1 of 20 routes failed: YTO-CUN"])
        self.assertEqual(find_problems(self.run_log(fetched=350), NOW), ["Only 350 prices, 50% of the usual 700"])
        self.assertIn("24 hours old", find_problems(self.run_log(), NOW + DAY)[0])
        self.assertEqual(len(find_problems([], NOW)), 1)

    def test_the_first_runs_have_no_usual_number(self) -> None:
        self.assertEqual(find_problems(self.run_log(fetched=10)[-3:], NOW), [])


if __name__ == "__main__":
    unittest.main()
