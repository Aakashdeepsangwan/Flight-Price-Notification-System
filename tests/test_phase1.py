"""Tests for the Phase 1 unsupervised models (K-Means, Isolation Forest, DBSCAN)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.features import build_features
from src.ml.unsupervised import (
    ROUTE_CONTEXT,
    ROUTE_FEATURES,
    add_price_history,
    cluster_routes,
    find_trip_outliers,
    fit_anomaly_detector,
    route_behaviour,
    run_phase1,
    score_anomalies,
    trip_behaviour,
)
from tests.test_features import START, fare, write_rounds


def synthetic_history(n_rounds: int = 12, trips_per_route: int = 15, seed: int = 0):
    """Calm fares on most trips, noisy fares on one route, and two big last-round moves."""
    rng = np.random.default_rng(seed)
    rounds = []
    for r in range(n_rounds):
        rows = []
        for i in range(trips_per_route):
            dep = (datetime(2027, 1, 1) + timedelta(days=i)).strftime("%Y-%m-%d")
            ret = (datetime(2027, 1, 8) + timedelta(days=i)).strftime("%Y-%m-%d")
            calm = 300 + 10 * i
            noisy = 200 + 10 * i + rng.choice([0, 0, 0, 15, -15])
            if r == n_rounds - 1 and i == 0:
                calm *= 0.6  # sudden 40% drop
            if r == n_rounds - 1 and i == 1:
                calm *= 1.4  # sudden 40% rise
            rows.append(fare("CUN", dep, round(calm)))
            rows.append(fare("LON", dep, round(noisy), return_date=ret))
            rows.append(fare("NYC", dep, 150 + 5 * i))
        rounds.append((START + timedelta(hours=8 * r), rows))
    return rounds


class UnsupervisedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.runs = write_rounds(cls.root, synthetic_history())
        cls.features = add_price_history(build_features(cls.runs, root=cls.root))

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_isolation_forest_flags_drop_but_only_alerts_on_drops(self) -> None:
        latest = self.features["round_at"].max()
        history = self.features[self.features["round_at"] < latest]
        scored = score_anomalies(fit_anomaly_detector(history, contamination=0.02), self.features)
        last = scored[(scored["round_at"] == latest) & (scored["destination"] == "CUN")].set_index("departure_date")

        drop, rise = last.loc["2027-01-01"], last.loc["2027-01-02"]
        self.assertTrue(drop["is_anomaly"])
        self.assertEqual(drop["kind"], "drop")
        self.assertTrue(drop["drop_alert"])
        self.assertTrue(drop["fresh_drop"])
        self.assertTrue(rise["is_anomaly"])
        self.assertEqual(rise["kind"], "rise")
        self.assertFalse(rise["drop_alert"])

    def test_kmeans_separates_noisy_route_and_skips_thin_routes(self) -> None:
        routes = route_behaviour(self.features)
        thin = pd.DataFrame([{
            "origin": "YTO", "destination": "SIN", "trip_type": "one_way", "n_trips": 1,
            "median_price": 900, "n_steps": 3, **{c: 0.0 for c in ROUTE_FEATURES},
        }])
        clustered, model, k_table = cluster_routes(pd.concat([routes, thin]), k=2, min_steps=10)
        names = clustered.set_index("destination")["cluster_name"]

        self.assertIsNotNone(model)
        self.assertEqual(names["LON"], "volatile")
        self.assertEqual(names["NYC"], "stable")
        self.assertEqual(names["SIN"], "too_little_data")
        self.assertFalse(k_table.empty)

    def test_kmeans_defaults_to_stable_and_volatile(self) -> None:
        clustered, _, _ = cluster_routes(route_behaviour(self.features), min_steps=10)
        self.assertEqual(set(clustered["cluster_name"]), {"stable", "volatile"})

    def test_kmeans_ignores_trend_and_date_spread(self) -> None:
        routes = route_behaviour(self.features)
        self.assertTrue(set(ROUTE_CONTEXT) <= set(routes.columns))  # still made, for later models
        scrambled = routes.copy()
        scrambled[ROUTE_CONTEXT] = np.random.default_rng(1).normal(size=(len(routes), len(ROUTE_CONTEXT))) * 100

        before, _, _ = cluster_routes(routes, min_steps=10)
        after, _, _ = cluster_routes(scrambled, min_steps=10)
        self.assertEqual(before["cluster_name"].tolist(), after["cluster_name"].tolist())

    def test_dbscan_marks_odd_trips_as_outliers(self) -> None:
        trips, params, kdist = find_trip_outliers(trip_behaviour(self.features, min_rounds=6))
        self.assertGreater(params["eps"], 0)
        self.assertEqual(len(kdist), len(trips))
        self.assertTrue(trips["is_outlier"].any())
        self.assertFalse(trips["is_outlier"].all())

    def test_run_phase1_writes_outputs(self) -> None:
        out_dir = self.root / "phase1"
        summary = run_phase1(self.runs, out_dir, k=2, contamination=0.02)
        for name in [
            "route_clusters.csv", "kmeans_k_selection.csv", "anomaly_scores.csv",
            "anomalies_latest_round.csv", "trip_outliers.csv", "summary.json",
            "route_kmeans.joblib", "price_isoforest.joblib",
        ]:
            self.assertTrue((out_dir / name).exists(), name)
        self.assertEqual(summary["data"]["rounds"], 12)
        self.assertGreaterEqual(summary["isolation_forest"]["latest_round_drop_alerts"], 1)


if __name__ == "__main__":
    unittest.main()
