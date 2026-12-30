"""Phase 2, supervised models, scored walk-forward. Two questions, each with its own methods:

    Buy or Wait?                  METHODS        -> evaluate_buy_wait -> compare_methods
    What will the price be?       PRICE_METHODS  -> evaluate_price    -> compare_prices

BUY OR WAIT: two simple rules and two models.

    METHODS                   the 4 ways to say how likely a check is to be a Wait
    evaluate_buy_wait(table)  -> one line per (method, test week): how well it found the Waits
    compare_methods(results)  -> one line per method: PR-AUC in every week, and how often it won

`table` is add_targets(build_features()): the feature table with the answer columns.

Every method gets a fold's training rows (with their answers) and its test rows (with the
answer columns removed), and returns one score per test row: higher = more likely Wait, i.e.
the price falls more than 5% in the next 7 days (targets.py). From simplest to most complex:

    always Buy            every check gets the same score. It finds nothing, so its PR-AUC
                          is just the week's share of Waits: the floor every model must beat.
    route price rule      the score is price_vs_route_avg_30d, no training: a price that is
                          high for its route is more likely to fall. On data to Dec 23, the
                          fifth of checks with the highest value had 11.5% Waits, the lowest
                          fifth 6.8%. A model that can't beat one column isn't learning much.
    Logistic Regression   model_matrix(kind="linear"), scaled: the simple model (ML_STRUCTURE.md 4A)
    Random Forest         model_matrix(kind="tree"): the main model in the plan (4B)

Each model is trained from scratch in every fold, on that fold's training rows only.

How each method is graded in each test week (split.walk_forward_folds):

    wait_share      share of the week's checks that really were Wait
    pr_auc          PR-AUC for Wait (average precision): how well the method puts the real
                    Waits at the top of its list. Guessing scores wait_share; 1 is perfect.
                    The main score. Accuracy would reward "always Buy" (about 92% right).
    lift            pr_auc / wait_share: how many times better than guessing
    roc_auc         chance that a random Wait gets a higher score than a random Buy (0.5 = guessing)
    precision_top   of the 10% of checks the method is surest are Wait, the share that were
    recall_top      of all the real Waits, the share caught in that top 10%

Keep a model only if it beats "always Buy" in every week, and ideally the route price rule too.

THE PRICE: one simple rule and two models.

    PRICE_METHODS             the 3 ways to predict future_min_price, the cheapest price of the
                              same trip in the next 7 days (targets.py)
    evaluate_price(table)     -> one line per (method, test week): how many dollars it was off
    compare_prices(results)   -> one line per method: the error in every week, and how often it won

    no change             the price stays what it is today: the rule every model must beat
    Ridge                 model_matrix(kind="linear"), scaled: the simple model (ML_STRUCTURE.md 3A)
    XGBoost               model_matrix(kind="tree"): the main price model in the plan (3D)

The models learn the change, log(future_min_price / price), not the dollars: a $30 fall is big
on a $200 flight and small on a $2,000 one, and the model table has no price column. The
predicted price is then today's price * e^change.

Only checks with a later price are used (future_checks > 0); the others have no future_min_price.

    mae             average dollars off. The main score; lower is better.
    rmse            like mae, but big misses count more

On data to Dec 29, 2026, neither model beat "no change" on average (mae $17.10; XGBoost $17.82,
Ridge $28.21), because for 68% of these checks the cheapest later price is exactly today's price.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.analysis.features import NO_HISTORY_FILL, model_matrix
from src.analysis.targets import TARGET_COLUMNS
from src.ml.split import walk_forward_folds

RULE_COLUMN = "price_vs_route_avg_30d"  # the route price rule's one column
TOP_SHARE = 0.10                        # precision_top / recall_top look at this share of checks
RANDOM_STATE = 0                        # same Random Forest every run

ALWAYS_BUY = "always Buy"
ROUTE_RULE = "route price rule"
NO_CHANGE = "no change"

# A method: (train rows with answers, test rows without) -> one number per test row:
# a Wait score for METHODS, a predicted price in dollars for PRICE_METHODS.
Method = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


def is_wait(table: pd.DataFrame) -> np.ndarray:
    """True where the answer is Wait (buy = 0). Raises if a row has no answer yet."""
    if table["buy"].isna().any():
        raise ValueError(
            f"{int(table['buy'].isna().sum())} rows have no answer yet (has_outcome is False). "
            "Use split.walk_forward_folds or time_split, which leave them out"
        )
    return (table["buy"] == 0).to_numpy()


# ------------------------------------------------------ Buy or Wait: the 4 methods


def always_buy(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The same score for every check: never says Wait."""
    return np.zeros(len(test))


def route_price_rule(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """price_vs_route_avg_30d as the score; a route's first round counts as its usual price (1.0)."""
    return test[RULE_COLUMN].fillna(NO_HISTORY_FILL[RULE_COLUMN]).to_numpy(dtype=float)


def logistic_regression(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Logistic Regression on the linear model table, scaled inside the pipeline."""
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(model_matrix(train, kind="linear"), is_wait(train))
    return _wait_probability(model, model_matrix(test, kind="linear"))


def random_forest(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Random Forest on the tree model table. min_samples_leaf=500 stops trees memorising single trips."""
    model = RandomForestClassifier(n_estimators=300, min_samples_leaf=500, max_depth=5, n_jobs=-1, random_state=RANDOM_STATE)
    model.fit(model_matrix(train, kind="tree"), is_wait(train))
    return _wait_probability(model, model_matrix(test, kind="tree"))


METHODS: dict[str, Method] = {
    ALWAYS_BUY: always_buy,
    ROUTE_RULE: route_price_rule,
    "Logistic Regression": logistic_regression,
    "Random Forest": random_forest,
}


# --------------------------------------------------------- Buy or Wait: grading


def score_wait(y_wait: np.ndarray, scores: np.ndarray, top_share: float = TOP_SHARE) -> dict[str, float]:
    """The grades of one method in one test week (see the module docstring).

    The top `top_share` of checks is every check scoring at least the score at that cut, so
    checks tied at the cut are all in (it can be a little more than 10%). If every check has
    the same score there is no top, so precision_top and recall_top are empty.
    """
    y = np.asarray(y_wait, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"{len(y)} answers but {len(s)} scores")
    wait_share = y.mean()
    both_kinds = 0 < y.sum() < len(y)
    pr_auc = average_precision_score(y, s) if y.any() else np.nan
    precision_top = recall_top = np.nan
    if np.unique(s).size > 1:
        n_top = max(1, int(np.ceil(top_share * len(s))))
        flagged = s >= np.sort(s)[::-1][n_top - 1]
        precision_top = y[flagged].mean()
        recall_top = y[flagged].sum() / y.sum() if y.any() else np.nan
    return {
        "wait_share": wait_share,
        "pr_auc": pr_auc,
        "lift": pr_auc / wait_share if wait_share else np.nan,
        "roc_auc": roc_auc_score(y, s) if both_kinds else np.nan,
        "precision_top": precision_top,
        "recall_top": recall_top,
    }


def evaluate_buy_wait(
    table: pd.DataFrame,
    methods: dict[str, Method] | None = None,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] | None = None,
    top_share: float = TOP_SHARE,
) -> pd.DataFrame:
    """Train and grade every method on every walk-forward fold.

    `methods` defaults to METHODS and `folds` to walk_forward_folds(table). Methods never see
    the test rows' answers: the answer columns are removed before the test rows are passed in.
    Returns one line per (method, fold), in fold order.
    """
    methods = METHODS if methods is None else methods
    folds = walk_forward_folds(table) if folds is None else folds
    rows = []
    for number, (train, test) in enumerate(folds, start=1):
        is_wait(train)  # every training row needs an answer
        y_test = is_wait(test)
        answers_hidden = test.drop(columns=TARGET_COLUMNS, errors="ignore")
        for name, method in methods.items():
            scores = np.asarray(method(train, answers_hidden), dtype=float)
            rows.append({
                "method": name,
                "fold": number,
                "test_first": test["round_at"].min(),
                "test_last": test["round_at"].max(),
                "test_rows": len(test),
                **score_wait(y_test, scores, top_share),
            })
    return pd.DataFrame(rows)


def compare_methods(results: pd.DataFrame) -> pd.DataFrame:
    """One line per method: PR-AUC in each fold, the average, and how many folds it beat each rule.

    "beats always Buy" = "3/4" means a higher PR-AUC than always Buy in 3 of the 4 test weeks.
    """
    order = list(dict.fromkeys(results["method"]))
    pr_auc = results.pivot(index="method", columns="fold", values="pr_auc").loc[order]
    pr_auc.columns = [f"fold {fold}" for fold in pr_auc.columns]
    table = pr_auc.copy()
    table["mean"] = pr_auc.mean(axis=1)
    for rule in (ALWAYS_BUY, ROUTE_RULE):
        if rule in pr_auc.index:
            wins = (pr_auc.gt(pr_auc.loc[rule], axis=1)).sum(axis=1)
            table[f"beats {rule}"] = [f"{w}/{pr_auc.shape[1]}" for w in wins]
    return table


def _wait_probability(model, X: pd.DataFrame) -> np.ndarray:
    """The model's probability of Wait; 0 everywhere if training had no Wait at all."""
    classes = list(model.classes_)
    if True not in classes:
        return np.zeros(len(X))
    return model.predict_proba(X)[:, classes.index(True)]


# --------------------------------------------------------- the price: the 3 methods


def has_future_price(table: pd.DataFrame) -> np.ndarray:
    """True where at least one later price counted, so future_min_price is known."""
    return table["future_checks"].gt(0).fillna(False).to_numpy(dtype=bool)


def price_change(table: pd.DataFrame) -> np.ndarray:
    """The answer the price models learn: log(future_min_price / price). 0 = no change, -0.05 = about 5% cheaper."""
    return np.log(table["future_min_price"] / table["price"]).to_numpy(dtype=float)


def no_change(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The cheapest price of the next 7 days will be today's price."""
    return test["price"].to_numpy(dtype=float)


def ridge(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Ridge on the linear model table, scaled inside the pipeline. alpha is the penalty on big weights."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(model_matrix(train, kind="linear"), price_change(train))
    return _to_dollars(test, model.predict(model_matrix(test, kind="linear")))


def xgboost(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """XGBoost on the tree model table.

    objective="reg:absoluteerror" makes it learn to be few dollars off on average, which is how
    it is graded (mae). The default (squared error) is pulled around by the few very big moves.
    """
    # Imported here so the rest of this file works without it. On a Mac: brew install libomp
    from xgboost import XGBRegressor

    model = XGBRegressor(
        objective="reg:absoluteerror",
        n_estimators=300,      # trees, built one after another
        learning_rate=0.05,    # how much of each tree is added
        max_depth=4,           # questions in a row per tree
        min_child_weight=20,   # like min_samples_leaf in the Random Forest
        subsample=0.8,         # each tree sees 80% of the rows
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )
    model.fit(model_matrix(train, kind="tree"), price_change(train))
    return _to_dollars(test, model.predict(model_matrix(test, kind="tree")))


PRICE_METHODS: dict[str, Method] = {
    NO_CHANGE: no_change,
    "Ridge": ridge,
    "XGBoost": xgboost,
}


def _to_dollars(table: pd.DataFrame, change: np.ndarray) -> np.ndarray:
    """Turn a predicted log change back into a price."""
    return table["price"].to_numpy(dtype=float) * np.exp(np.asarray(change, dtype=float))


# ----------------------------------------------------------- the price: grading


def score_price(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """How many dollars the predictions were off: mae and rmse (see the module docstring)."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError(f"{len(actual)} answers but {len(predicted)} predictions")
    error = predicted - actual
    return {"mae": np.abs(error).mean(), "rmse": np.sqrt((error**2).mean())}


def evaluate_price(
    table: pd.DataFrame,
    methods: dict[str, Method] | None = None,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]] | None = None,
) -> pd.DataFrame:
    """Train and grade every price method on every walk-forward fold.

    Works like evaluate_buy_wait, with the same folds. Rows without a later price are left out
    of both sides after the folds are made. Returns one line per (method, fold), in fold order.
    """
    methods = PRICE_METHODS if methods is None else methods
    folds = walk_forward_folds(table) if folds is None else folds
    rows = []
    for number, (train, test) in enumerate(folds, start=1):
        train, test = train[has_future_price(train)], test[has_future_price(test)]
        if train.empty or test.empty:
            raise ValueError(f"Fold {number} has no rows with a later price in train or test")
        answers_hidden = test.drop(columns=TARGET_COLUMNS, errors="ignore")
        for name, method in methods.items():
            rows.append({
                "method": name,
                "fold": number,
                "test_first": test["round_at"].min(),
                "test_last": test["round_at"].max(),
                "test_rows": len(test),
                **score_price(test["future_min_price"], method(train, answers_hidden)),
            })
    return pd.DataFrame(rows)


def compare_prices(results: pd.DataFrame, score: str = "mae") -> pd.DataFrame:
    """One line per method: `score` ("mae" or "rmse") in each fold, the average, and the folds it won.

    Lower is better. "beats no change" = "2/5" means a smaller error than no change in 2 of 5 test weeks.
    """
    order = list(dict.fromkeys(results["method"]))
    errors = results.pivot(index="method", columns="fold", values=score).loc[order]
    errors.columns = [f"fold {fold}" for fold in errors.columns]
    table = errors.copy()
    table["mean"] = errors.mean(axis=1)
    if NO_CHANGE in errors.index:
        wins = errors.lt(errors.loc[NO_CHANGE], axis=1).sum(axis=1)
        table[f"beats {NO_CHANGE}"] = [f"{w}/{errors.shape[1]}" for w in wins]
    return table
