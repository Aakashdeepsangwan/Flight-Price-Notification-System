"""Tests for src/ml/supervised.py: the grades, the 4 methods and the walk-forward evaluation."""

from __future__ import annotations

import unittest
from datetime import timedelta

import numpy as np
import pandas as pd

from src.analysis.features import add_rolling_features, add_stateless_features, clean_and_encode
from src.analysis.targets import TARGET_COLUMNS, add_targets
from src.ml.split import walk_forward_folds
from src.ml.supervised import (
    ALWAYS_BUY,
    METHODS,
    ROUTE_RULE,
    compare_methods,
    evaluate_buy_wait,
    is_wait,
    logistic_regression,
    random_forest,
    route_price_rule,
    score_wait,
)
from tests.test_features import START, fare, one_round


def falling_and_steady(n_days: int = 30) -> pd.DataFrame:
    """A small feature table with answers: CUN fares fall 1.5% a day (Wait), LON fares never move (Buy).

    One round a day, 8 one-way trips per destination, and every price found on its round's day.
    Enough rows for Random Forest's min_samples_leaf=20: each tree sees only about 2/3 of the
    different training rows, and a split needs 20 on each side.
    """
    rounds = []
    for d in range(n_days):
        day = START + timedelta(days=d)
        found = day.strftime("%Y-%m-%d")
        fares = []
        for departure in [f"2027-02-{day:02d}" for day in range(1, 9)]:
            fares.append(fare("CUN", departure, round(400 * 0.985 ** d, 2), found_at=found))
            fares.append(fare("LON", departure, 900.0, found_at=found))
        rounds.append(one_round(day, fares))
    features = add_stateless_features(add_rolling_features(clean_and_encode(pd.concat(rounds))))
    return add_targets(features)


class ScoreTests(unittest.TestCase):
    def test_perfect_ranking(self) -> None:
        y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
        grades = score_wait(y, np.where(y, 0.9, 0.1), top_share=0.2)
        self.assertAlmostEqual(grades["wait_share"], 0.2)
        self.assertAlmostEqual(grades["pr_auc"], 1.0)
        self.assertAlmostEqual(grades["lift"], 5.0)
        self.assertAlmostEqual(grades["roc_auc"], 1.0)
        self.assertAlmostEqual(grades["precision_top"], 1.0)  # top 2 checks are the 2 Waits
        self.assertAlmostEqual(grades["recall_top"], 1.0)

    def test_same_score_for_everyone_is_guessing(self) -> None:
        y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
        grades = score_wait(y, np.zeros(10))
        self.assertAlmostEqual(grades["pr_auc"], 0.2)  # = the share of Waits
        self.assertAlmostEqual(grades["lift"], 1.0)
        self.assertAlmostEqual(grades["roc_auc"], 0.5)
        self.assertTrue(np.isnan(grades["precision_top"]))  # no "surest" checks to pick
        self.assertTrue(np.isnan(grades["recall_top"]))

    def test_backwards_ranking(self) -> None:
        y = np.array([1, 1, 0, 0, 0], dtype=bool)
        grades = score_wait(y, np.array([0.1, 0.2, 0.7, 0.8, 0.9]), top_share=0.2)
        self.assertAlmostEqual(grades["roc_auc"], 0.0)
        self.assertAlmostEqual(grades["precision_top"], 0.0)
        self.assertAlmostEqual(grades["recall_top"], 0.0)

    def test_ties_at_the_cut_are_all_in_the_top(self) -> None:
        y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
        scores = np.array([3, 2, 2, 1, 1, 1, 1, 1, 1, 1], dtype=float)
        grades = score_wait(y, scores, top_share=0.2)  # cut at the 2nd score (2): 3 checks in
        self.assertAlmostEqual(grades["precision_top"], 2 / 3)
        self.assertAlmostEqual(grades["recall_top"], 1.0)

    def test_lengths_must_match(self) -> None:
        with self.assertRaises(ValueError):
            score_wait(np.array([True, False]), np.array([0.5]))


class MethodTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = falling_and_steady()
        cls.train, cls.test = walk_forward_folds(cls.table)[-1]
        cls.test_no_answers = cls.test.drop(columns=TARGET_COLUMNS)

    def test_the_data_has_both_answers(self) -> None:
        wait = pd.Series(is_wait(self.train), index=self.train.index)
        self.assertTrue(wait[self.train["destination"] == "CUN"].all())
        self.assertFalse(wait[self.train["destination"] == "LON"].any())

    def test_always_buy(self) -> None:
        scores = METHODS[ALWAYS_BUY](self.train, self.test_no_answers)
        self.assertEqual(len(scores), len(self.test))
        self.assertEqual(np.unique(scores).size, 1)

    def test_route_price_rule_is_the_column(self) -> None:
        scores = route_price_rule(self.train, self.test_no_answers)
        expected = self.test["price_vs_route_avg_30d"].fillna(1.0).to_numpy()
        np.testing.assert_allclose(scores, expected)

    def test_models_learn_which_trips_drop(self) -> None:
        cun = (self.test["destination"] == "CUN").to_numpy()
        for method in (logistic_regression, random_forest):
            with self.subTest(method=method.__name__):
                p_wait = method(self.train, self.test_no_answers)
                self.assertEqual(len(p_wait), len(self.test))
                self.assertTrue(((p_wait >= 0) & (p_wait <= 1)).all())
                self.assertGreater(p_wait[cun].mean(), p_wait[~cun].mean() + 0.5)

    def test_rows_without_an_answer_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "no answer yet"):
            is_wait(self.table)  # the last 7 days have no answer


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.table = falling_and_steady(n_days=40)  # 2 folds, each with at least a week of training
        cls.folds = walk_forward_folds(cls.table)
        cls.results = evaluate_buy_wait(cls.table, folds=cls.folds)

    def test_one_line_per_method_and_fold(self) -> None:
        self.assertEqual(len(self.results), len(METHODS) * len(self.folds))
        self.assertEqual(list(self.results["method"].unique()), list(METHODS))
        self.assertEqual(sorted(self.results["fold"].unique()), list(range(1, len(self.folds) + 1)))
        for number, (_, test) in enumerate(self.folds, start=1):
            self.assertTrue((self.results.loc[self.results["fold"] == number, "test_rows"] == len(test)).all())

    def test_default_folds_are_walk_forward(self) -> None:
        results = evaluate_buy_wait(self.table, methods={ALWAYS_BUY: METHODS[ALWAYS_BUY]})
        self.assertEqual(len(results), len(walk_forward_folds(self.table)))

    def test_methods_never_see_the_test_answers(self) -> None:
        seen = []

        def spy(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
            seen.append((set(train.columns), set(test.columns)))
            return np.zeros(len(test))

        evaluate_buy_wait(self.table, methods={"spy": spy}, folds=self.folds)
        for train_columns, test_columns in seen:
            self.assertTrue(set(TARGET_COLUMNS) <= train_columns)
            self.assertFalse(set(TARGET_COLUMNS) & test_columns)

    def test_a_model_beats_always_buy_on_an_easy_case(self) -> None:
        forest = self.results[self.results["method"] == "Random Forest"]
        floor = self.results[self.results["method"] == ALWAYS_BUY]
        self.assertTrue((forest["pr_auc"].to_numpy() > floor["pr_auc"].to_numpy()).all())
        np.testing.assert_allclose(floor["pr_auc"], floor["wait_share"])

    def test_folds_with_unanswered_rows_are_refused(self) -> None:
        train, test = self.folds[0]
        with self.assertRaisesRegex(ValueError, "no answer yet"):
            evaluate_buy_wait(self.table, folds=[(train, self.table)])


class CompareTests(unittest.TestCase):
    def test_counts_wins_per_rule(self) -> None:
        results = pd.DataFrame({
            "method": [ALWAYS_BUY, ROUTE_RULE, "model"] * 2,
            "fold": [1, 1, 1, 2, 2, 2],
            "pr_auc": [0.08, 0.10, 0.12, 0.09, 0.15, 0.11],
        })
        table = compare_methods(results)
        self.assertEqual(list(table.index), [ALWAYS_BUY, ROUTE_RULE, "model"])
        self.assertEqual(list(table.columns[:2]), ["fold 1", "fold 2"])
        self.assertAlmostEqual(table.loc["model", "mean"], 0.115)
        self.assertEqual(table.loc["model", f"beats {ALWAYS_BUY}"], "2/2")
        self.assertEqual(table.loc["model", f"beats {ROUTE_RULE}"], "1/2")  # won fold 1, lost fold 2
        self.assertEqual(table.loc[ALWAYS_BUY, f"beats {ALWAYS_BUY}"], "0/2")


if __name__ == "__main__":
    unittest.main()
