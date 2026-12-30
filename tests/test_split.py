"""Tests for the time-ordered train / test split."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis.targets import add_targets
from src.ml.split import folds_summary, split_summary, time_split, walk_forward_folds

START = pd.Timestamp("2026-11-03 04:00", tz="UTC")


def daily_rounds(n_days: int, rows_per_round: int = 3) -> pd.DataFrame:
    """One round a day; rows sorted by trip (as build_features returns them), not by time."""
    rows = [
        {"trip": t, "round_at": START + pd.Timedelta(days=d), "price": 100 + d}
        for t in range(rows_per_round)
        for d in range(n_days)
    ]
    return pd.DataFrame(rows, index=pd.RangeIndex(1000, 1000 + len(rows)))


def days(part: pd.DataFrame) -> list[int]:
    return sorted(((part["round_at"].unique() - START) / pd.Timedelta(days=1)).astype(int))


class TimeSplitTests(unittest.TestCase):
    def test_known_case(self) -> None:
        # 30 days, horizon 7: days 0-22 have an outcome (23 rounds); test = round(0.2 * 23) = 5
        # rounds (days 18-22); train stops more than 7 days before day 18 (days 0-10). Day 11
        # is out: its label would use day 18's price, the test's first round.
        train, test = time_split(daily_rounds(30))
        self.assertEqual(days(test), list(range(18, 23)))
        self.assertEqual(days(train), list(range(0, 11)))

    def test_gap_and_horizon_are_respected(self) -> None:
        features = daily_rounds(40)
        for horizon in [1, 3, 7, 10]:
            train, test = time_split(features, horizon_days=horizon)
            gap = test["round_at"].min() - train["round_at"].max()
            self.assertGreater(gap, pd.Timedelta(days=horizon))
            self.assertLessEqual(test["round_at"].max(), features["round_at"].max() - pd.Timedelta(days=horizon))

    def test_whole_rounds_and_no_overlap(self) -> None:
        features = daily_rounds(30)
        train, test = time_split(features)
        self.assertFalse(set(train["round_at"]) & set(test["round_at"]))
        self.assertFalse(set(train.index) & set(test.index))
        for part in (train, test):
            per_round = part.groupby("round_at").size()
            self.assertTrue((per_round == 3).all())  # every row of each round came along

    def test_keeps_the_feature_table_index(self) -> None:
        features = daily_rounds(30)
        train, test = time_split(features)
        pd.testing.assert_frame_equal(train, features.loc[train.index])
        pd.testing.assert_frame_equal(test, features.loc[test.index])

    def test_horizon_zero_is_a_plain_time_split(self) -> None:
        train, test = time_split(daily_rounds(10), horizon_days=0)
        self.assertEqual(days(train), list(range(0, 8)))
        self.assertEqual(days(test), [8, 9])

    def test_too_little_data_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "No round has 7 days"):
            time_split(daily_rounds(5))
        with self.assertRaisesRegex(ValueError, "before the test start"):
            time_split(daily_rounds(10))  # days 0-2 usable, test = day 2, nothing 7 days earlier

    def test_bad_arguments_raise(self) -> None:
        for share in [0, 1, -0.1, 1.5]:
            with self.assertRaises(ValueError):
                time_split(daily_rounds(30), test_share=share)
        with self.assertRaises(ValueError):
            time_split(daily_rounds(30), horizon_days=-1)

    def test_summary_accounts_for_every_row(self) -> None:
        features = daily_rounds(30)
        train, test = time_split(features)
        summary = split_summary(features, train, test)
        self.assertEqual(summary["rows"].sum(), len(features))
        self.assertEqual(summary.loc["train", "rounds"], 11)
        self.assertEqual(summary.loc["gap (left out)", "rounds"], 7)            # days 11-17
        self.assertEqual(summary.loc["test", "rounds"], 5)
        self.assertEqual(summary.loc["after the test (left out)", "rows"], 0)   # only in walk-forward
        self.assertEqual(summary.loc["no outcome yet (left out)", "rounds"], 7)  # days 23-29
        self.assertAlmostEqual(summary["share_of_rows"].sum(), 1.0)


class WalkForwardTests(unittest.TestCase):
    def test_known_case(self) -> None:
        # 40 days, horizon 7: days 0-32 have an outcome. Weeks counted back from day 32:
        # 26-32, 19-25, 12-18, 5-11, 0-4. Training must reach 7 days (first round to 7 days
        # before the test): week 19-25 has 12 days, week 12-18 only 5, so 2 folds.
        folds = walk_forward_folds(daily_rounds(40))
        self.assertEqual(len(folds), 2)
        self.assertEqual([days(test) for _, test in folds], [list(range(19, 26)), list(range(26, 33))])
        self.assertEqual([days(train) for train, _ in folds], [list(range(0, 12)), list(range(0, 19))])

    def test_min_train_days(self) -> None:
        features = daily_rounds(40)
        # Week 12-18 has exactly 5 days of training (days 0-4): kept at 5, dropped at 6.
        self.assertEqual(len(walk_forward_folds(features, min_train_days=5)), 3)
        self.assertEqual(len(walk_forward_folds(features, min_train_days=6)), 2)
        # Week 5-11 would train on days before day -2: there are none, so no fold even at 0.
        folds = walk_forward_folds(features, min_train_days=0)
        self.assertEqual(days(folds[0][0]), list(range(0, 5)))
        self.assertEqual(days(folds[0][1]), list(range(12, 19)))
        self.assertEqual(len(folds), 3)

    def test_every_fold_is_a_valid_split(self) -> None:
        features = daily_rounds(60)
        for horizon in [0, 3, 7]:
            folds = walk_forward_folds(features, horizon_days=horizon)
            newest_usable = features["round_at"].max() - pd.Timedelta(days=horizon)
            for train, test in folds:
                self.assertGreater(test["round_at"].min() - train["round_at"].max(), pd.Timedelta(days=horizon))
                self.assertLess(test["round_at"].max() - test["round_at"].min(), pd.Timedelta(days=7))
                self.assertLessEqual(test["round_at"].max(), newest_usable)
                self.assertFalse(set(train.index) & set(test.index))
                self.assertTrue((test.groupby("round_at").size() == 3).all())  # whole rounds
                pd.testing.assert_frame_equal(test, features.loc[test.index])
            # Test weeks follow each other, oldest first, and never overlap.
            for (_, earlier), (_, later) in zip(folds, folds[1:]):
                self.assertLess(earlier["round_at"].max(), later["round_at"].min())
            self.assertEqual(folds[-1][1]["round_at"].max(), newest_usable)

    def test_a_week_without_rounds_gives_no_fold(self) -> None:
        features = daily_rounds(40)
        stopped = features[~days_of(features).between(19, 25)]  # collection stopped days 19-25
        folds = walk_forward_folds(stopped)
        self.assertEqual([days(test) for _, test in folds], [list(range(26, 33))])

    def test_too_little_data_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "No round has 7 days"):
            walk_forward_folds(daily_rounds(5))
        with self.assertRaisesRegex(ValueError, "No test period has 7 days of training"):
            walk_forward_folds(daily_rounds(10))

    def test_bad_arguments_raise(self) -> None:
        features = daily_rounds(40)
        for kwargs in [{"test_days": 0}, {"test_days": -1}, {"horizon_days": -1}, {"min_train_days": -1}]:
            with self.assertRaises(ValueError):
                walk_forward_folds(features, **kwargs)

    def test_folds_summary(self) -> None:
        summary = folds_summary(walk_forward_folds(daily_rounds(40)))
        self.assertEqual(list(summary.index), [1, 2])
        self.assertEqual(list(summary["train_rounds"]), [12, 19])
        self.assertEqual(list(summary["test_rounds"]), [7, 7])
        self.assertEqual(list(summary["test_rows"]), [21, 21])
        self.assertEqual(summary.loc[1, "gap"], pd.Timedelta(days=8))  # day 11 -> day 19

    def test_split_summary_of_a_fold(self) -> None:
        features = daily_rounds(40)
        train, test = walk_forward_folds(features)[0]
        summary = split_summary(features, train, test)
        self.assertEqual(list(summary["rounds"]), [12, 7, 7, 7, 7])
        # train 0-11, gap 12-18, test 19-25, the next fold's week 26-32, no outcome 33-39
        self.assertEqual(summary["rows"].sum(), len(features))


class NoLeakTests(unittest.TestCase):
    """The reason for the gap: no training label may use a price seen in the test period."""

    def test_training_labels_never_use_test_period_prices(self) -> None:
        features = trips_with_moving_prices()
        full = add_targets(features)
        labels = ["buy", "future_min_price", "future_max_price", "future_checks"]
        for split in walk_forward_folds(features, min_train_days=0) + [time_split(features)]:
            train, test = split
            test_start = test["round_at"].min()
            # The targets as they would look if the data stopped just before the test.
            before = add_targets(features[features["round_at"] < test_start], last_round=test_start)
            pd.testing.assert_frame_equal(full.loc[train.index, labels], before.loc[train.index, labels])


def days_of(features: pd.DataFrame) -> pd.Series:
    return ((features["round_at"] - START) / pd.Timedelta(days=1)).astype(int)


def trips_with_moving_prices(n_days: int = 40, n_trips: int = 4) -> pd.DataFrame:
    """Trips checked once a day at the same time, with prices that go up and down."""
    rng = np.random.default_rng(0)
    rows = []
    for t in range(n_trips):
        for d in range(n_days):
            round_at = START + pd.Timedelta(days=d)
            rows.append({
                "origin": "YTO", "destination": f"D{t}", "trip_type": "one_way",
                "departure_date": "2027-03-01", "return_date": "",
                "round_at": round_at, "price": float(rng.integers(300, 400)),
                "found_at": round_at.normalize(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    unittest.main()
