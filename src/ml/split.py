"""Train / test splits of the feature table, ordered by time, for the supervised models.

    time_split(features)          -> (train, test): one split, test = the newest 20% of rounds
    walk_forward_folds(features)  -> [(train, test), ...]: one split per test week, oldest first
    split_summary(...)            -> one line per part of one split: rounds, rows, first and last round
    folds_summary(folds)          -> one line per walk-forward fold

The split never shuffles. Shuffling would put later rounds in training and earlier rounds
in testing, so the model would be tested on the past using knowledge of the future
(ML_STRUCTURE.md, Layer 1). Whole rounds go to one side; a round is never cut in two.

Every supervised target here looks ahead: the Buy/Wait label asks whether the trip's price
falls more than 5% in the next 7 days, and the regression target is the cheapest price in
those 7 days. That has two consequences, both handled by `horizon_days`:

    1. A row from the last `horizon_days` has no outcome yet, so it can't be in train or test.
       It becomes usable once that many days have passed.
    2. A training row's label is made from the `horizon_days` of prices after it. A training
       row just before the test period would have a label made from test-period prices,
       which a real model trained on that day could not have seen. So training stops more
       than `horizon_days` before the test starts (the gap, also called a purge). In a check
       on Nov 3-10 data, a split without it let trees learn which trips were about to drop
       (ROC-AUC 0.83); honest splits scored 0.5-0.65.

    |------ train ------|--- gap ---|-- test --|-- no outcome yet --|
                        <-horizon->            <----- horizon ----->

One test period is noisy (two test weeks once scored ROC-AUC 0.43 and 0.90), so
walk_forward_folds() repeats the split once per week. Each fold trains on everything that
was finished before its test week, as a model retrained every week would:

    fold 1  |-- train --|- gap -|-test-|
    fold 2  |------ train ------|- gap -|-test-|
    fold 3  |----------- train ---------|- gap -|-test-|-- no outcome yet --|

All sides keep the feature table's index, so `model_matrix(train)` and `model_matrix(test)`
link back to their trips, and all have the same columns.

Cross Validation Split Types : 
1) Time_Split
2) walk_forward_folds
"""

from __future__ import annotations

import pandas as pd

from src.analysis.targets import HORIZON_DAYS

TEST_SHARE = 0.2         # ML_STRUCTURE.md: 80% train, 20% test, time-ordered
LABEL_HORIZON_DAYS = HORIZON_DAYS  # the targets look 7 days ahead (N = 7), set in targets.py
FOLD_DAYS = 7            # walk-forward: each test period is one week
MIN_TRAIN_DAYS = 7       # walk-forward: a fold needs at least a week of rounds to train on


def time_split(
    features: pd.DataFrame,
    test_share: float = TEST_SHARE,
    horizon_days: float = LABEL_HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split the feature table into (train, test) by `round_at`.

    1. Rows within `horizon_days` of the latest round are left out (no outcome yet).
    2. Test = the latest `test_share` of the remaining rounds (at least one round).
    3. Train = rounds more than `horizon_days` before the test's first round.

    `horizon_days=0` gives a plain time-ordered split with no gap, for a target that
    doesn't look ahead. Raises ValueError if there are too few rounds for both sides.
    """
    if not 0 < test_share < 1:
        raise ValueError(f"test_share must be between 0 and 1, not {test_share}")
    if horizon_days < 0:
        raise ValueError(f"horizon_days can't be negative, not {horizon_days}")

    usable = _usable_rounds(features, horizon_days)
    n_test = max(1, round(test_share * len(usable)))
    test_rounds = usable.iloc[-n_test:]
    train_rounds = _train_rounds(usable.iloc[:-n_test], test_rounds.iloc[0], horizon_days)
    if train_rounds.empty:
        raise ValueError(
            f"No round is more than {horizon_days} days before the test start ({test_rounds.iloc[0]}). "
            f"Collect more data, or lower test_share or horizon_days"
        )

    train = features[features["round_at"].isin(train_rounds)]
    test = features[features["round_at"].isin(test_rounds)]
    return train, test


def walk_forward_folds(
    features: pd.DataFrame,
    test_days: float = FOLD_DAYS,
    horizon_days: float = LABEL_HORIZON_DAYS,
    min_train_days: float = MIN_TRAIN_DAYS,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Several (train, test) splits of the feature table, one per test period, oldest first.

    1. Rows within `horizon_days` of the latest round are left out (no outcome yet), as in
       time_split.
    2. The remaining rounds are cut into test periods of `test_days`, counted back from the
       newest one, so the newest test period is always complete. A period with no rounds
       (collection stopped) gives no fold.
    3. Each fold's train = every round more than `horizon_days` before its test's first round.
    4. A fold is kept only if its training has at least `min_train_days`: the time from the
       first round to `horizon_days` before the test starts.

    Score a model on every fold and look at all the scores, not only their average: they
    show how much the result moves from week to week. Raises ValueError if no fold has
    enough training.
    """
    if test_days <= 0:
        raise ValueError(f"test_days must be above 0, not {test_days}")
    if horizon_days < 0:
        raise ValueError(f"horizon_days can't be negative, not {horizon_days}")
    if min_train_days < 0:
        raise ValueError(f"min_train_days can't be negative, not {min_train_days}")

    usable = _usable_rounds(features, horizon_days)
    first_round = usable.iloc[0]
    period = (usable.iloc[-1] - usable) // pd.Timedelta(days=test_days)  # 0 = the newest test period

    folds = []
    for p in sorted(period.unique(), reverse=True):  # oldest period first
        test_rounds = usable[period == p]
        test_start = test_rounds.iloc[0]
        if test_start - pd.Timedelta(days=horizon_days) - first_round < pd.Timedelta(days=min_train_days):
            continue
        train_rounds = _train_rounds(usable, test_start, horizon_days)
        if train_rounds.empty:
            continue
        folds.append((
            features[features["round_at"].isin(train_rounds)],
            features[features["round_at"].isin(test_rounds)],
        ))

    if not folds:
        raise ValueError(
            f"No test period has {min_train_days} days of training before it "
            f"(rounds with an outcome cover {first_round} to {usable.iloc[-1]}). "
            f"Collect more data, or lower min_train_days, test_days or horizon_days"
        )
    return folds


def split_summary(
    features: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    horizon_days: float = LABEL_HORIZON_DAYS,
) -> pd.DataFrame:
    """Rounds, rows and dates of each part of one split, including the rows it left out.

    Works for time_split and for one fold of walk_forward_folds. "after the test" holds the
    rounds that are later test periods in walk-forward; it is empty for time_split.
    """
    left_out = features[~features.index.isin(train.index) & ~features.index.isin(test.index)]
    test_start = test["round_at"].min()
    no_outcome_after = features["round_at"].max() - pd.Timedelta(days=horizon_days)
    parts = {
        "train": train,
        "gap (left out)": left_out[left_out["round_at"] < test_start],
        "test": test,
        "after the test (left out)": left_out[
            (left_out["round_at"] > test_start) & (left_out["round_at"] <= no_outcome_after)
        ],
        "no outcome yet (left out)": left_out[left_out["round_at"] > no_outcome_after],
    }
    rows = []
    for name, part in parts.items():
        rows.append({
            "part": name,
            "rounds": part["round_at"].nunique(),
            "rows": len(part),
            "share_of_rows": len(part) / len(features),
            "first_round": part["round_at"].min(),
            "last_round": part["round_at"].max(),
        })
    return pd.DataFrame(rows).set_index("part")

def folds_summary(folds: list[tuple[pd.DataFrame, pd.DataFrame]]) -> pd.DataFrame:
    """One line per walk-forward fold: how much it trains on, the gap, and what it tests.

    Training always starts at the first round, so only its last round is shown. `gap` is the
    time from the last training round to the first test round; it is always above the horizon.
    """
    rows = []
    for number, (train, test) in enumerate(folds, start=1):
        rows.append({
            "fold": number,
            "train_rounds": train["round_at"].nunique(),
            "train_rows": len(train),
            "train_last": train["round_at"].max(),
            "gap": test["round_at"].min() - train["round_at"].max(),
            "test_first": test["round_at"].min(),
            "test_last": test["round_at"].max(),
            "test_rounds": test["round_at"].nunique(),
            "test_rows": len(test),
        })
    return pd.DataFrame(rows).set_index("fold")


def _usable_rounds(features: pd.DataFrame, horizon_days: float) -> pd.Series:
    """The rounds whose `horizon_days` have passed by the latest round, oldest first."""
    rounds = pd.Series(features["round_at"].unique()).sort_values(ignore_index=True)
    if rounds.empty:
        raise ValueError("The feature table has no rounds")
    usable = rounds[rounds <= rounds.iloc[-1] - pd.Timedelta(days=horizon_days)]
    if usable.empty:
        raise ValueError(
            f"No round has {horizon_days} days of data after it yet "
            f"(data covers {rounds.iloc[0]} to {rounds.iloc[-1]})"
        )
    return usable


def _train_rounds(rounds: pd.Series, test_start: pd.Timestamp, horizon_days: float) -> pd.Series:
    """The rounds more than `horizon_days` before `test_start`.

    Strictly more: targets.py counts a later price exactly `horizon_days` after a check, so a
    round exactly `horizon_days` before the test would get a label that uses the test's first
    round. With horizon 0 this is every round before the test.
    """
    return rounds[rounds < test_start - pd.Timedelta(days=horizon_days)]
