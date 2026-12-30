"""Tests for src/analysis/features.py: Input, Task 1, Task 2 and Task 3."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.features import (
    MODEL_CALENDAR,
    MODEL_CATEGORIES,
    MODEL_NUMBERS,
    TRIP_KEY,
    add_rolling_features,
    add_stateless_features,
    clean_and_encode,
    encoding_categories,
    load_snapshots,
    model_matrix,
)

START = datetime(2026, 11, 1, 4, 0, tzinfo=timezone.utc)


def fare(
    destination: str, departure_date: str, price: float, return_date: str | None = None,
    airline: str = "AC", **extra,
) -> dict:
    """One fare as the collector stores it; `extra` overrides any field."""
    row = {
        "origin": "YTO",
        "destination": destination,
        "departure_at": f"{departure_date}T09:00:00-05:00",
        "return_at": f"{return_date}T09:00:00-05:00" if return_date else None,
        "departure_date": departure_date,
        "return_date": return_date,
        "departure_hour": 9,
        "airline": airline,
        "flight_number": 100,
        "price": price,
        "currency": "USD",
        "stops": 0,
        "return_stops": 0 if return_date else None,
        "max_stops": 0 if return_date else None,
        "found_at": "2026-10-30",
        "source": "travelpayouts",
        "trip_type": "round_trip" if return_date else "one_way",
        "source_endpoint": "prices_for_dates",
        "flight_duration_min": 200,
        "origin_airport": "YYZ",
        "destination_airport": destination,
        "expires_at": None,
    }
    row.update(extra)
    return row


def write_rounds(root: Path, rounds: list[tuple[datetime, list[dict]]], missing: list[datetime] = ()) -> Path:
    """Write snapshot files plus a runs.jsonl in the repo layout; return the runs.jsonl path."""
    (root / "data/snapshots").mkdir(parents=True)
    (root / "data/logs").mkdir(parents=True)
    lines = []
    for started, rows in rounds:
        name = f"data/snapshots/{int(started.timestamp())}.json"
        (root / name).write_text(json.dumps(rows))
        lines.append(json.dumps({"started_at": started.isoformat(), "snapshot_file": name}))
    for started in missing:
        lines.append(json.dumps({"started_at": started.isoformat(), "snapshot_file": "data/snapshots/gone.json"}))
    runs = root / "data/logs/runs.jsonl"
    runs.write_text("\n".join(lines) + "\n")
    return runs


def one_round(round_at: datetime, fares: list[dict]) -> pd.DataFrame:
    """Fares shaped like load_snapshots() output for a single round."""
    return pd.DataFrame(fares).assign(round_at=round_at.isoformat())


class InputAndCleaningTests(unittest.TestCase):
    """Input + Task 1 (cleaning)."""

    def test_keeps_cheapest_fare_per_trip_and_skips_missing_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs = write_rounds(
                root,
                [
                    (START, [fare("CUN", "2026-12-20", 300), fare("CUN", "2026-12-20", 250, airline="WS")]),
                    (START + timedelta(hours=8), [fare("CUN", "2026-12-20", 260)]),
                ],
                missing=[START + timedelta(hours=16)],
            )
            with self.assertLogs("src.analysis.features", "WARNING"):
                clean = clean_and_encode(load_snapshots(runs, root=root))

        self.assertEqual(clean["price"].tolist(), [250, 260])
        self.assertEqual(clean["airline"].iloc[0], "WS")
        self.assertEqual(clean["return_date"].iloc[0], "")  # one-way trips stay groupable

    def test_parses_types(self) -> None:
        clean = clean_and_encode(one_round(START, [fare("CUN", "2026-12-20", "300")]))
        self.assertEqual(clean["price"].dtype, float)
        self.assertEqual(str(clean["stops"].dtype), "Int64")
        self.assertEqual(clean["fetched_at"].iloc[0], pd.Timestamp(START))  # no fetched_at -> round time
        self.assertEqual(clean["departure_at"].iloc[0], pd.Timestamp("2026-12-20T14:00:00Z"))

    def test_drops_rows_that_break_a_rule(self) -> None:
        fetched = "2026-11-10T01:00:00+00:00"
        raw = one_round(START, [
            fare("CUN", "2026-12-20", 300, fetched_at=fetched),
            fare("CUN", "2026-12-21", 0, fetched_at=fetched),                              # price 0
            fare("LON", "2026-12-20", 500, return_date="2026-12-10", fetched_at=fetched),  # back before leaving
            # Left Toronto at 19:00 = 00:00 UTC, an hour before the fetch.
            fare("NYC", "2026-11-09", 200, departure_at="2026-11-09T19:00:00-05:00", fetched_at=fetched),
            # Leaves at 21:00 Toronto = 02:00 UTC: an hour after the fetch, so it stays.
            fare("BCN", "2026-11-09", 400, departure_at="2026-11-09T21:00:00-05:00", fetched_at=fetched),
        ])
        with self.assertLogs("src.analysis.features", "WARNING") as logs:
            clean = clean_and_encode(raw)

        self.assertEqual(clean["destination"].tolist(), ["BCN", "CUN"])
        self.assertEqual(len(logs.output), 3)

    def test_drops_other_currencies_and_endpoints(self) -> None:
        raw = one_round(START, [
            fare("CUN", "2026-12-20", 300, currency="usd"),  # same currency, lower case
            fare("CUN", "2026-12-21", 400, currency="CAD"),
            fare("CUN", "2026-12-22", 350, source_endpoint="month-matrix"),
        ])
        with self.assertLogs("src.analysis.features", "WARNING") as logs:
            clean = clean_and_encode(raw)

        self.assertEqual(clean["departure_date"].tolist(), ["2026-12-20"])
        self.assertEqual(len(logs.output), 2)

    def test_fills_max_stops_for_one_way_only(self) -> None:
        clean = clean_and_encode(one_round(START, [fare("CUN", "2026-12-20", 300, stops=1)]))
        self.assertEqual(clean["max_stops"].iloc[0], 1)    # its only direction
        self.assertTrue(pd.isna(clean["return_stops"].iloc[0]))  # doesn't apply: stays empty

    def test_keeps_only_useful_columns(self) -> None:
        clean = clean_and_encode(one_round(START, [fare("CUN", "2026-12-20", 300, origin_city="Toronto")]))
        for col in ["origin_city", "expires_at", "source", "source_endpoint", "currency"]:
            self.assertNotIn(col, clean.columns)
        for col in ["origin_airport", "destination_airport", "return_at", "return_hour"]:
            self.assertIn(col, clean.columns)

    def test_return_time_and_local_hour(self) -> None:
        # Leaves Tokyo at 14:10 local time = 05:10 UTC.
        clean = clean_and_encode(one_round(START, [
            fare("TYO", "2026-12-26", 914, return_date="2027-01-03", return_at="2027-01-03T14:10:00+09:00"),
            fare("CUN", "2026-12-20", 300),
        ])).set_index("destination")
        self.assertEqual(clean.loc["TYO", "return_at"], pd.Timestamp("2027-01-03T05:10:00Z"))
        self.assertEqual(clean.loc["TYO", "return_hour"], 14)
        self.assertTrue(pd.isna(clean.loc["CUN", "return_hour"]))  # one-way: no return flight


class EncodingTests(unittest.TestCase):
    """Task 1 (encoding)."""

    def setUp(self) -> None:
        fares = [fare("CUN", f"2026-12-{d:02d}", 300, airline="AC") for d in range(10, 20)]
        fares += [fare("CUN", f"2026-12-{d:02d}", 300, airline="QK") for d in range(20, 25)]
        fares += [fare("LON", "2027-01-05", 500, return_date="2027-01-12", airline="ZZ",
                       origin_airport="YTZ", destination_airport="LCY")]
        self.raw = one_round(START, fares)

    def test_trip_type_destination_and_airline(self) -> None:
        clean = clean_and_encode(self.raw, min_share={"airline": 0.1}).set_index("departure_date")

        self.assertEqual(clean.loc["2026-12-10", "is_round_trip"], 0)
        self.assertEqual(clean.loc["2027-01-05", "is_round_trip"], 1)
        self.assertEqual(clean.loc["2026-12-20", "airline"], "QK")      # the raw code is kept
        self.assertEqual(clean.loc["2026-12-20", "airline_cat"], "AC")  # Jazz flies as Air Canada
        self.assertEqual(clean.loc["2027-01-05", "airline_cat"], "other")  # 1 of 16 rows < 10%

        categories = list(clean["destination_cat"].cat.categories)
        self.assertEqual(len(categories), 20)  # every destination in config/routes.json
        self.assertIn("TYO", categories)       # even ones with no rows here

    def test_airports(self) -> None:
        clean = clean_and_encode(self.raw).set_index("departure_date")
        self.assertEqual(list(clean["origin_airport_cat"].cat.categories), ["YTZ", "YYZ", "other"])
        self.assertEqual(clean.loc["2027-01-05", "destination_airport_cat"], "LCY")  # 1 of 16 rows > 0.1%

        rare = clean_and_encode(self.raw, min_share={"destination_airport": 0.1}).set_index("departure_date")
        self.assertEqual(rare.loc["2027-01-05", "destination_airport_cat"], "other")

    def test_reuses_given_categories(self) -> None:
        clean = clean_and_encode(self.raw, categories={"airline": ["PD"]})
        self.assertEqual(list(clean["airline_cat"].cat.categories), ["PD", "other"])
        self.assertTrue((clean["airline_cat"] == "other").all())

    def test_saved_categories_round_trip(self) -> None:
        train = clean_and_encode(self.raw)
        saved = encoding_categories(train)
        self.assertEqual(set(saved), {"destination", "airline", "origin_airport", "destination_airport"})

        # A new round with an airline and an airport the model never saw.
        new = clean_and_encode(one_round(START, [fare("CUN", "2027-02-01", 300, airline="NEW",
                                                      destination_airport="XXX")]), categories=saved)
        self.assertEqual(encoding_categories(new), saved)
        self.assertEqual(new["airline_cat"].iloc[0], "other")
        self.assertEqual(new["destination_airport_cat"].iloc[0], "other")


class RollingFeatureTests(unittest.TestCase):
    """Task 2: route features that look only at earlier rounds."""

    @staticmethod
    def route_rows(prices_by_day: dict[int, list[float]], destination: str = "LON",
                   trip_type: str = "one_way") -> list[dict]:
        """One round per listed day; the n-th price in a round belongs to the n-th departure date."""
        rows = []
        for day, prices in prices_by_day.items():
            for i, price in enumerate(prices):
                rows.append({
                    "origin": "YTO", "destination": destination, "trip_type": trip_type,
                    "departure_date": f"2027-02-{i + 1:02d}",
                    "return_date": "2027-02-20" if trip_type == "round_trip" else "",
                    "round_at": pd.Timestamp(START + timedelta(days=day)), "price": price,
                })
        return rows

    def test_own_round_is_left_out(self) -> None:
        # Round 0: trips at 100 and 300. Round 1: the same trips at 200 and 50.
        f = add_rolling_features(pd.DataFrame(self.route_rows({0: [100.0, 300.0], 1: [200.0, 50.0]})))
        first = f[f["round_at"] == f["round_at"].min()]
        second = f[f["round_at"] == f["round_at"].max()].set_index("departure_date")

        for col in ["route_avg_30d", "route_min_30d", "route_std_7d"]:
            self.assertTrue(first[col].isna().all(), col)   # nothing to look back at
        self.assertEqual(second["route_avg_30d"].tolist(), [200.0, 200.0])  # mean of 100 and 300
        self.assertEqual(second["route_min_30d"].tolist(), [100.0, 100.0])  # not 50: that's its own round
        self.assertEqual(second["price_vs_route_avg_30d"].tolist(), [1.0, 0.25])
        self.assertEqual(second["price_vs_route_min_30d"].tolist(), [2.0, 0.5])
        self.assertAlmostEqual(second["route_std_7d"].iloc[0], np.log(3) / np.sqrt(2))  # std of log 100, log 300

    def test_30_day_window(self) -> None:
        f = add_rolling_features(pd.DataFrame(self.route_rows({0: [100.0], 10: [500.0], 20: [500.0], 31: [500.0]})))
        by_day = f.set_index((f["round_at"] - pd.Timestamp(START)).dt.days)
        self.assertEqual(by_day.loc[20, "route_avg_30d"], 300.0)  # days 0 and 10
        self.assertEqual(by_day.loc[20, "route_min_30d"], 100.0)
        self.assertEqual(by_day.loc[31, "route_avg_30d"], 500.0)  # day 0 is 31 days back: out
        self.assertEqual(by_day.loc[31, "route_min_30d"], 500.0)

    def test_7_day_std(self) -> None:
        # 1000 on days 0-4, then 100 from day 5.
        f = add_rolling_features(pd.DataFrame(self.route_rows(
            {day: [1000.0 if day < 5 else 100.0] for day in range(13)})))
        std = f.set_index((f["round_at"] - pd.Timestamp(START)).dt.days)["route_std_7d"]
        self.assertTrue(np.isnan(std[1]))   # one earlier price: no spread yet
        self.assertEqual(std[5], 0.0)       # days 0-4, all 1000
        self.assertGreater(std[11], 0.0)    # days 4-10 still include a 1000
        self.assertEqual(std[12], 0.0)      # days 5-11, all 100

    def test_routes_do_not_mix(self) -> None:
        rows = (self.route_rows({0: [100.0], 1: [100.0]})
                + self.route_rows({0: [1000.0], 1: [1000.0]}, trip_type="round_trip")
                + self.route_rows({0: [50.0], 1: [50.0]}, destination="CUN"))
        f = add_rolling_features(pd.DataFrame(rows))
        second = f[f["round_at"] == f["round_at"].max()].set_index(["destination", "trip_type"])
        self.assertEqual(second.loc[("LON", "one_way"), "route_avg_30d"], 100.0)
        self.assertEqual(second.loc[("LON", "round_trip"), "route_avg_30d"], 1000.0)
        self.assertEqual(second.loc[("CUN", "one_way"), "route_min_30d"], 50.0)

    def test_keeps_every_row_in_trip_order(self) -> None:
        rows = self.route_rows({0: [300.0, 100.0], 1: [200.0, 400.0]}, destination="LON") \
            + self.route_rows({0: [50.0], 1: [60.0]}, destination="CUN")
        f = add_rolling_features(pd.DataFrame(rows).sample(frac=1, random_state=0))
        self.assertEqual(len(f), 6)
        expected = f.sort_values(TRIP_KEY + ["round_at"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(f, expected)


class StatelessFeatureTests(unittest.TestCase):
    """Task 3: each value comes from its own row."""

    def setUp(self) -> None:
        fetched = "2026-11-10T00:58:00+00:00"
        fares = [
            # Mon evening flight: 20:30 Toronto = 01:30 UTC, 32 minutes after the fetch.
            fare("BCN", "2026-11-09", 400, departure_at="2026-11-09T20:30:00-05:00",
                 fetched_at=fetched, found_at="2026-11-07"),
            # Fri -> Sat, direct both ways, over the holidays.
            fare("LON", "2026-12-18", 900, return_date="2026-12-26", fetched_at=fetched, found_at="2026-11-10"),
            # Thu -> Fri, 1 stop on the way back, not a holiday.
            fare("PAR", "2027-02-04", 800, return_date="2027-02-05", fetched_at=fetched,
                 return_stops=1, max_stops=1),
            # One-way on Mon Jan 4, the last holiday day, with 1 stop.
            fare("CUN", "2027-01-04", 300, fetched_at=fetched, stops=1),
        ]
        self.f = add_stateless_features(clean_and_encode(one_round(START, fares))).set_index("destination")

    def test_days_until_departure_uses_exact_times(self) -> None:
        self.assertAlmostEqual(self.f.loc["BCN", "days_until_departure"], 32 / 1440, places=6)

    def test_price_age(self) -> None:
        self.assertEqual(self.f.loc["BCN", "price_age_days"], 3)
        self.assertEqual(self.f.loc["LON", "price_age_days"], 0)

    def test_trip_structure(self) -> None:
        self.assertEqual(self.f.loc["LON", "stay_days"], 8)
        self.assertEqual(self.f.loc["PAR", "stay_days"], 1)
        self.assertTrue(np.isnan(self.f.loc["CUN", "stay_days"]))
        self.assertEqual(self.f.loc["LON", "is_direct"], 1)
        self.assertEqual(self.f.loc["PAR", "is_direct"], 0)  # direct out, 1 stop back
        self.assertEqual(self.f.loc["CUN", "is_direct"], 0)

    def test_calendar(self) -> None:
        lon, par, cun = self.f.loc["LON"], self.f.loc["PAR"], self.f.loc["CUN"]
        self.assertEqual((lon["departure_dow"], lon["return_dow"]), (4, 5))  # Fri, Sat
        self.assertEqual(lon["departure_is_weekend"], 1)  # Friday counts for departures
        self.assertEqual(lon["return_is_weekend"], 1)
        self.assertEqual(par["departure_is_weekend"], 0)  # Thursday
        self.assertEqual(par["return_is_weekend"], 0)     # Friday doesn't count for returns
        self.assertTrue(pd.isna(cun["return_is_weekend"]))
        self.assertEqual(lon["departure_month"], 12)
        self.assertEqual(
            self.f["is_holiday_season"].to_dict(), {"BCN": 0, "CUN": 1, "LON": 1, "PAR": 0}
        )


class ModelTableTests(unittest.TestCase):
    """model_matrix(): the feature table as numbers only, with no empty cells."""

    def setUp(self) -> None:
        def fares(extra: float) -> list[dict]:
            return [
                # Round trip Sat Jan 9 -> Sun Jan 10, flying back at 19:30 London time (evening).
                fare("LON", "2027-01-09", 900 + extra, return_date="2027-01-10",
                     return_at="2027-01-10T19:30:00+00:00"),
                fare("CUN", "2027-01-05", 300 + extra, airline="WS"),  # one-way
            ]
        rounds = pd.concat([one_round(START, fares(0)), one_round(START + timedelta(days=1), fares(50))])
        self.features = add_stateless_features(add_rolling_features(clean_and_encode(rounds)))
        f = self.features
        self.first_lon = (f["destination"] == "LON") & (f["round_at"] == f["round_at"].min())
        self.second_lon = (f["destination"] == "LON") & (f["round_at"] == f["round_at"].max())
        self.cun = f["destination"] == "CUN"

    def test_tree_table(self) -> None:
        X = model_matrix(self.features)
        self.assertEqual(list(X.columns), MODEL_CATEGORIES + MODEL_NUMBERS + MODEL_CALENDAR)
        self.assertTrue(X.index.equals(self.features.index))  # row i = row i of the feature table
        self.assertEqual(int(X.isna().sum().sum()), 0)
        self.assertTrue((X.dtypes == float).all())
        self.assertEqual(X["airline_cat"].tolist(), self.features["airline_cat"].cat.codes.astype(float).tolist())

    def test_fills_empty_cells(self) -> None:
        X = model_matrix(self.features)
        one_way = X[self.cun].iloc[0]
        for col, value in {"return_stops": 0, "stay_days": 0, "return_is_weekend": 0,
                           "return_hour": -1, "return_dow": -1}.items():
            self.assertEqual(one_way[col], value, col)
        first = X[self.first_lon].iloc[0]  # the route's first round: no history yet
        self.assertEqual(first["price_vs_route_avg_30d"], 1.0)
        self.assertEqual(first["price_vs_route_min_30d"], 1.0)
        self.assertEqual(first["route_std_7d"], 0.0)
        second = X[self.second_lon].iloc[0]  # real values are kept
        self.assertAlmostEqual(second["price_vs_route_avg_30d"], 950 / 900)
        self.assertEqual(second["return_hour"], 19)

    def test_other_empty_cells_are_an_error(self) -> None:
        broken = self.features.copy()
        broken.loc[self.second_lon, "return_stops"] = pd.NA  # a round trip must have return stops
        with self.assertRaisesRegex(ValueError, "return_stops"):
            model_matrix(broken)

    def test_linear_table(self) -> None:
        X = model_matrix(self.features, kind="linear")
        self.assertEqual(int(X.isna().sum().sum()), 0)
        for col in MODEL_CATEGORIES + MODEL_CALENDAR:
            self.assertNotIn(col, X.columns)  # replaced by 0/1 columns
        for col in MODEL_NUMBERS:
            self.assertIn(col, X.columns)
        self.assertEqual(sorted(c for c in X if c.startswith("airline_")), ["airline_AC", "airline_WS", "airline_other"])

        lon = X[self.second_lon].iloc[0]
        self.assertEqual(lon["airline_AC"], 1.0)
        self.assertEqual(lon["return_time_evening"], 1.0)  # 19:30
        self.assertEqual(lon["return_day_Sun"], 1.0)
        self.assertEqual(lon["departure_day_Sat"], 1.0)
        self.assertEqual(lon["departure_month_Jan"], 1.0)
        one_way = X[self.cun].iloc[0]
        return_columns = [c for c in X if c.startswith(("return_time_", "return_day_"))]
        self.assertEqual(one_way[return_columns].sum(), 0.0)  # no return: all 0

    def test_linear_columns_do_not_depend_on_which_rows(self) -> None:
        # Scoring one new row must give the same columns the model was trained on.
        full = model_matrix(self.features, kind="linear")
        one = model_matrix(self.features[self.cun], kind="linear")
        self.assertEqual(list(one.columns), list(full.columns))

    def test_unknown_kind(self) -> None:
        with self.assertRaises(ValueError):
            model_matrix(self.features, kind="forest")


if __name__ == "__main__":
    unittest.main()
