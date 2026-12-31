"""Decision Engine: one clear answer for every flight in the newest round.

The models give numbers; the engine turns them into an answer. It learns nothing itself.

    build_signals(table, settings)       -> one row per flight: price facts + what each model says
    decide(signals, settings, past)      -> the same rows with an answer, a reason, and send = yes/no
    route_decisions(origin, destination) -> the newest round's answers for one route someone asks about
    replay(table, settings)              -> what the engine would have said in the past test weeks

`table` is add_targets(build_features()). Run directly:

    python -m src.analysis.decision_engine            print the newest round's answers
    python -m src.analysis.decision_engine --replay   grade the engine on the past test weeks

What goes in (SIGNAL_COLUMNS), and what each one is for:

    TRIP_KEY, round_at, price           which flight, when we checked, today's price
    found_at, prev_found_at             is this a new price, or an old one the API sent again?
    prev_price, route_min_30d,
    price_vs_route_min_30d              how good the price is
    fresh_drop       Isolation Forest   the price just fell unusually far
    wait_score       Random Forest      how likely the price is to fall more than 5% in 7 days
    wait_rank                           share of the round's flights with a lower wait_score
    predicted_price  XGBoost            the cheapest new price expected in the next 7 days
    is_outlier       DBSCAN             this flight's prices behave unlike the others

How an answer is chosen, in this order:

    1. Not a new price (found_at is not newer than at the previous check)      -> "No alert"
    2. A model expects it to fall: wait_rank is in the top `hold_share`, or
       predicted_price is more than `expected_fall` below today's price        -> "Wait"
    3. price_vs_route_min_30d is at most `near_low`                            -> "Buy now"
    4. fresh_drop                                                              -> "Price drop"
    5. Anything else                                                           -> "No alert"

is_outlier only adds a warning. `send` then says whether to tell the user: the answer must be in
settings["send"], the flight on one of their routes and within its max_price, and not already
sent in the last `cooldown_days` unless it is cheaper now.

When someone asks about one route (route_decisions), rule 1, the user's routes and the cooldown don't
count: a price the API sent before is still news to them. Prices found more than MAX_FOUND_AGE_DAYS
ago are left out, because the good ones among them are usually gone.

wait_rank is used instead of a fixed wait_score because about 91% of checks are Buy: a rule like
"P(buy) > 0.7" is true for every flight.

Settings are in config/alerts.json; anything left out uses DEFAULT_SETTINGS. A model that is
switched off in "use" is not trained, and its signal says nothing (False or empty).

The engine only marks alerts. src/notifications/notifier.py emails them, and then saves the round to
data/logs/decisions.jsonl, which is what the cooldown reads.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.features import DEFAULT_RUNS_LOG, TRIP_KEY, build_features
from src.analysis.targets import MAX_FOUND_AGE_DAYS, NEW_PRICE_COLUMN, TARGET_COLUMNS, add_new_prices, add_targets
from src.ml.split import LABEL_HORIZON_DAYS, walk_forward_folds
from src.ml.supervised import random_forest, xgboost
from src.ml.unsupervised import (
    add_price_history,
    find_trip_outliers,
    fit_anomaly_detector,
    score_anomalies,
    trip_behaviour,
)

DEFAULT_SETTINGS_FILE = Path("config/alerts.json")
DEFAULT_LOG = Path("data/logs/decisions.jsonl")

BUY_NOW = "Buy now"
PRICE_DROP = "Price drop"
WAIT = "Wait"
NO_ALERT = "No alert"

CHEAPEST_SHOWN = 3  # someone asks about a route without a "Buy now": how many of its cheapest flights to show

DEFAULT_SETTINGS: dict[str, Any] = {
    "routes": [],           # [] = every route; or [{"origin": "YTO", "destination": "CUN", "max_price": 400}]
    "near_low": 1.05,       # "Buy now" up to 5% above the route's 30-day low
    "hold_share": 0.10,     # "Wait" for the 10% of the round's flights with the highest wait_score
    "expected_fall": 0.05,  # "Wait" when predicted_price is more than 5% below today's price
    "cooldown_days": 3,     # don't send the same flight again within 3 days, unless it is cheaper
    "send": [BUY_NOW, PRICE_DROP],
    "use": {"random_forest": True, "xgboost": True, "isolation_forest": True, "dbscan": True},
}

SIGNAL_COLUMNS = TRIP_KEY + [
    "round_at", "price", "found_at", "prev_found_at", "prev_price", "route_min_30d", "price_vs_route_min_30d",
    "fresh_drop", "wait_score", "wait_rank", "predicted_price", "is_outlier",
]
DECISION_COLUMNS = ["answer", "reason", "warning", "send", "not_sent_because"]


# ---------------------------------------------------------------------- settings


def load_settings(path: Path = DEFAULT_SETTINGS_FILE) -> dict[str, Any]:
    """DEFAULT_SETTINGS with the values from the file on top. A missing file means all defaults."""
    return make_settings(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {})


def make_settings(changes: dict[str, Any] | None = None) -> dict[str, Any]:
    """DEFAULT_SETTINGS with `changes` on top. An unknown name raises, so a typo can't go unnoticed."""
    settings = copy.deepcopy(DEFAULT_SETTINGS)
    changes = dict(changes or {})
    use = changes.pop("use", {})
    unknown = (set(changes) - set(settings)) | (set(use) - set(settings["use"]))
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    settings.update(changes)
    settings["use"].update(use)
    not_answers = set(settings["send"]) - {BUY_NOW, PRICE_DROP, WAIT}
    if not_answers:
        raise ValueError(f'"send" can hold {BUY_NOW!r}, {PRICE_DROP!r} and {WAIT!r}, not {sorted(not_answers)}')
    for route in settings["routes"]:
        if not {"origin", "destination"} <= set(route) <= {"origin", "destination", "trip_type", "max_price"}:
            raise ValueError(f"A route needs origin and destination, and may have trip_type and max_price: {route}")
    return settings


# ----------------------------------------------------------------------- signals


def build_signals(
    table: pd.DataFrame, settings: dict[str, Any] | None = None, start: pd.Timestamp | None = None
) -> pd.DataFrame:
    """SIGNAL_COLUMNS for every check from `start` on (default: the newest round only).

    Pass the full history, not only the newest round: the previous price, the 30-day low and the
    models all come from the past. Models only learn from what was known at `start`: checks whose
    7 days were over for Random Forest and XGBoost, earlier rounds for Isolation Forest, and
    rounds up to `start` for DBSCAN. No answer column (what the price did next) is returned.
    """
    settings = make_settings() if settings is None else settings
    use = settings["use"]
    start = table["round_at"].max() if start is None else start

    history = table.sort_values(TRIP_KEY + ["round_at"], kind="stable")
    history["prev_found_at"] = history.groupby(TRIP_KEY, sort=False)["found_at"].shift()
    history["prev_price"] = history.groupby(TRIP_KEY, sort=False)["price"].shift()
    now = history[history["round_at"] >= start].copy()

    now["wait_score"] = now["wait_rank"] = now["predicted_price"] = np.nan
    now["fresh_drop"] = now["is_outlier"] = False

    if use["random_forest"] or use["xgboost"]:
        hidden = now.drop(columns=TARGET_COLUMNS)
        learn = table[table["round_at"] < start - pd.Timedelta(days=LABEL_HORIZON_DAYS)]
        if learn.empty:
            raise ValueError(f"No check is more than {LABEL_HORIZON_DAYS} days before {start}, so there is nothing to train on")
        if use["random_forest"]:
            now["wait_score"] = random_forest(learn, hidden)
            by_round = now.groupby("round_at")["wait_score"]
            now["wait_rank"] = (by_round.rank(method="min") - 1) / by_round.transform("size")
        if use["xgboost"]:
            answers = add_new_prices(table).loc[learn.index]
            now["predicted_price"] = xgboost(answers[answers["future_min_price"].notna()], hidden)

    if use["isolation_forest"] or use["dbscan"]:
        moves = add_price_history(table.drop(columns=TARGET_COLUMNS))
        key = TRIP_KEY + ["round_at"]
        if use["isolation_forest"]:
            forest = fit_anomaly_detector(moves[moves["round_at"] < start])
            scored = score_anomalies(forest, moves[moves["round_at"] >= start]).set_index(key)
            now["fresh_drop"] = scored["fresh_drop"].reindex(pd.MultiIndex.from_frame(now[key])).to_numpy(dtype=bool)
        if use["dbscan"]:
            trips, _, _ = find_trip_outliers(trip_behaviour(moves[moves["round_at"] <= start]))
            odd = pd.MultiIndex.from_frame(trips.loc[trips["is_outlier"], TRIP_KEY])
            now["is_outlier"] = pd.MultiIndex.from_frame(now[TRIP_KEY]).isin(odd)

    return now[SIGNAL_COLUMNS]


# ---------------------------------------------------------------------- decision


def is_new_price(rows: pd.DataFrame) -> pd.Series:
    """True where the price is not a repeat: found_at is newer than at the previous check, or there was none."""
    found = pd.to_datetime(rows["found_at"], utc=True)
    before = pd.to_datetime(rows["prev_found_at"], utc=True)
    return before.isna() | (found > before)


def decide(
    signals: pd.DataFrame,
    settings: dict[str, Any] | None = None,
    past: pd.DataFrame | None = None,
    repeats: bool = False,
) -> pd.DataFrame:
    """The signals of one round with DECISION_COLUMNS added; same rows, same order.

    `past` holds earlier decisions (read_log), used for the cooldown. `repeats=True` skips rule 1, so
    prices seen at an earlier check get an answer too. Rules: see the module docstring.
    """
    settings = make_settings() if settings is None else settings
    missing = [column for column in SIGNAL_COLUMNS if column not in signals]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if signals["round_at"].nunique() > 1:
        raise ValueError("decide() takes one round at a time")

    out = signals.copy()
    is_new = is_new_price(out) | repeats
    likely_to_fall = out["wait_rank"] >= 1 - settings["hold_share"]                       # empty -> False
    lower_expected = out["predicted_price"] < out["price"] * (1 - settings["expected_fall"])  # empty -> False
    near_low = out["price_vs_route_min_30d"] <= settings["near_low"]                      # empty -> False

    out["answer"] = np.select(
        [~is_new, likely_to_fall | lower_expected, near_low, out["fresh_drop"].astype(bool)],
        [NO_ALERT, WAIT, BUY_NOW, PRICE_DROP],
        default=NO_ALERT,
    )
    facts = zip(out.to_dict("records"), is_new, likely_to_fall, lower_expected)
    out["reason"] = [_reason(row, new, fall, lower) for row, new, fall, lower in facts]
    out["warning"] = np.where(out["is_outlier"].astype(bool), "This flight's prices behave unlike the others", "")

    wanted = out["answer"].isin(settings["send"])
    blocked = _why_blocked(out, settings, past)
    out["send"] = wanted & (blocked == "")
    out["not_sent_because"] = blocked.where(wanted, "")
    return out


def _reason(row: dict[str, Any], is_new: bool, likely_to_fall: bool, lower_expected: bool) -> str:
    """The facts behind an answer, in words."""
    if not is_new:
        return f"Old price: found on {row['found_at']:%b %d}, already seen at the last check"
    parts = []
    if likely_to_fall:
        parts.append(f"more likely to fall than {row['wait_rank']:.0%} of flights in this round")
    if lower_expected:
        parts.append(f"a lower price is expected: about ${row['predicted_price']:,.0f} within 7 days")
    if pd.notna(row["price_vs_route_min_30d"]):
        gap = row["price_vs_route_min_30d"] - 1
        low = f"the route's 30-day low of ${row['route_min_30d']:,.0f}"
        parts.append(f"at {low}" if abs(gap) < 0.005 else f"{abs(gap):.0%} {'above' if gap > 0 else 'below'} {low}")
    if row["fresh_drop"] and pd.notna(row["prev_price"]):
        parts.append(f"down {1 - row['price'] / row['prev_price']:.0%} from ${row['prev_price']:,.0f}")
    if pd.notna(row["predicted_price"]) and not lower_expected:
        parts.append(f"lowest price expected within 7 days: ${row['predicted_price']:,.0f}")
    text = "; ".join(parts) or "New price, nothing special about it"
    return text[0].upper() + text[1:]


def _why_blocked(out: pd.DataFrame, settings: dict[str, Any], past: pd.DataFrame | None) -> pd.Series:
    """Why the user should not get each row, or "" if nothing stops it."""
    blocked = pd.Series("", index=out.index)

    if settings["routes"]:
        on_route = pd.Series(False, index=out.index)
        in_budget = pd.Series(False, index=out.index)
        for route in settings["routes"]:
            match = pd.Series(True, index=out.index)
            for column in ("origin", "destination", "trip_type"):
                if route.get(column):
                    match &= out[column] == route[column]
            limit = route.get("max_price")
            on_route |= match
            in_budget |= match & (True if limit is None else out["price"] <= limit)
        blocked[~in_budget] = "over your max price"
        blocked[~on_route] = "not one of your routes"

    if past is not None and len(past) and len(out):
        now = out["round_at"].iloc[0]
        recent = past[
            past["send"].astype(bool)
            & (past["round_at"] < now)
            & (past["round_at"] >= now - pd.Timedelta(days=settings["cooldown_days"]))
        ]
        if len(recent):
            cheapest = recent.groupby(TRIP_KEY)["price"].min()
            sent_at = cheapest.reindex(pd.MultiIndex.from_frame(out[TRIP_KEY])).to_numpy(dtype=float)
            blocked[(out["price"].to_numpy(dtype=float) >= sent_at) & (blocked == "")] = "sent recently"  # NaN -> False
    return blocked


# --------------------------------------------------------------------------- log


def read_log(path: Path = DEFAULT_LOG) -> pd.DataFrame:
    """Every saved decision; empty if there is no log yet."""
    if not path.exists():
        return pd.DataFrame(columns=SIGNAL_COLUMNS + DECISION_COLUMNS)
    lines = path.read_text(encoding="utf-8").splitlines()
    log = pd.DataFrame([json.loads(line) for line in lines if line.strip()], columns=SIGNAL_COLUMNS + DECISION_COLUMNS)
    for column in ("round_at", "found_at", "prev_found_at"):
        log[column] = pd.to_datetime(log[column], utc=True, format="ISO8601")
    return log


def append_log(decisions: pd.DataFrame, path: Path = DEFAULT_LOG) -> int:
    """Save the decisions about new prices, with every signal, and return how many were added.

    Repeated prices are left out, and a round that is already in the log is not saved twice.
    """
    new = decisions[is_new_price(decisions)]
    new = new[~new["round_at"].isin(read_log(path)["round_at"])]
    if new.empty:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    text = new[SIGNAL_COLUMNS + DECISION_COLUMNS].to_json(orient="records", lines=True, date_format="iso", date_unit="us")
    with path.open("a", encoding="utf-8") as file:
        file.write(text.rstrip("\n") + "\n")
    return len(new)


# ------------------------------------------------------------------------ replay


def replay(table: pd.DataFrame, settings: dict[str, Any] | None = None) -> pd.DataFrame:
    """Run the engine on every round of the walk-forward test weeks, as if it had been live.

    The models are trained again for each week, only on what was known when it began. Returns every
    decision with `later_change` added: the cheapest new price of the next 7 days against the
    price then (-0.10 = it got 10% cheaper), empty when no new price came. See replay_summary.
    """
    settings = make_settings() if settings is None else settings
    decisions: list[pd.DataFrame] = []
    for _, test in walk_forward_folds(table):
        known = table[table["round_at"] <= test["round_at"].max()]
        signals = build_signals(known, settings, start=test["round_at"].min())
        for _, one_round in signals.groupby("round_at"):
            sent = [d[d["send"]] for d in decisions if d["send"].any()]
            decisions.append(decide(one_round, settings, pd.concat(sent) if sent else None))
    out = pd.concat(decisions)
    answers = add_new_prices(table).loc[out.index]
    out["later_change"] = (answers["future_min_price"] / answers["price"] - 1).where(answers[NEW_PRICE_COLUMN])
    return out


def replay_summary(decisions: pd.DataFrame) -> pd.DataFrame:
    """One line per answer, counting only new prices.

        checks           how often the engine gave this answer
        sent             how many the user would have got
        new_price_later  checks where a new price came in the next 7 days; the shares use only these
        cheaper_5pct     share that got more than 5% cheaper: bad for "Buy now", right for "Wait"
        dearer_5pct      share whose cheapest new price was more than 5% higher: good for "Buy now"
    """
    new = decisions[is_new_price(decisions)]
    rows = []
    for answer in [BUY_NOW, PRICE_DROP, WAIT, NO_ALERT]:
        part = new[new["answer"] == answer]
        later = part["later_change"].dropna()
        rows.append({
            "answer": answer,
            "checks": len(part),
            "sent": int(part["send"].sum()),
            "new_price_later": len(later),
            "cheaper_5pct": (later < -0.05).mean(),
            "dearer_5pct": (later > 0.05).mean(),
        })
    return pd.DataFrame(rows).set_index("answer")


# --------------------------------------------------------------------------- run


def latest_decisions(
    runs_log: Path = DEFAULT_RUNS_LOG, settings: dict[str, Any] | None = None, log_file: Path = DEFAULT_LOG
) -> pd.DataFrame:
    """Everything in one step: load the prices, run the models and decide about the newest round."""
    settings = make_settings() if settings is None else settings
    return decide(build_signals(add_targets(build_features(runs_log)), settings), settings, read_log(log_file))


def route_decisions(
    origin: str, destination: str, runs_log: Path = DEFAULT_RUNS_LOG, settings: dict[str, Any] | None = None
) -> pd.DataFrame:
    """The newest round's answers for one route, for someone who asks about it.

    There is always something to send: if one way or round trip has no "Buy now" to send, its
    CHEAPEST_SHOWN cheapest flights are sent as well. See the module docstring for what is skipped.
    """
    settings = (make_settings() if settings is None else settings) | {"routes": []}
    signals = build_signals(add_targets(build_features(runs_log)), settings)
    on_route = (signals["origin"] == origin) & (signals["destination"] == destination)
    days_old = (signals["round_at"].dt.normalize() - signals["found_at"].dt.normalize()).dt.days
    recent = signals[on_route & (days_old <= MAX_FOUND_AGE_DAYS)]
    if recent.empty:
        raise ValueError(f"There are no recent prices from {origin} to {destination}")

    out = decide(recent, settings, repeats=True)
    has_buy = (out["send"] & (out["answer"] == BUY_NOW)).groupby(out["trip_type"]).transform("any")
    is_cheapest = out.groupby("trip_type")["price"].rank(method="first") <= CHEAPEST_SHOWN
    out["send"] |= is_cheapest & ~has_buy
    return out


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Decision Engine: Buy now, Price drop, Wait or No alert")
    parser.add_argument("--runs-log", type=Path, default=DEFAULT_RUNS_LOG)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_FILE)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG)
    parser.add_argument("--replay", action="store_true", help="grade the engine on the past test weeks instead")
    args = parser.parse_args()

    settings = load_settings(args.settings)
    if args.replay:
        print(replay_summary(replay(add_targets(build_features(args.runs_log)), settings)).round(3).to_string())
        return

    decisions = latest_decisions(args.runs_log, settings, args.log_file)
    print(f"{len(decisions)} flights checked on {decisions['round_at'].iloc[0]:%b %d %H:%M} UTC")
    print(", ".join(f"{answer}: {count}" for answer, count in decisions["answer"].value_counts().items()))
    for row in decisions[decisions["send"]].sort_values(["answer", "price_vs_route_min_30d"]).to_dict("records"):
        dates = row["departure_date"] + (f" to {row['return_date']}" if row["return_date"] else "")
        print(f"\n{row['answer'].upper()}: {row['origin']} -> {row['destination']}, {dates}, ${row['price']:,.0f}")
        print(f"  {row['reason']}" + (f"\n  Warning: {row['warning']}" if row["warning"] else ""))


if __name__ == "__main__":
    main()
