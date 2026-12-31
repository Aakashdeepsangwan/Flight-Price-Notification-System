"""Predictions: save what the engine says after every collection, and check a week later if it was right.

    python -m src.monitoring.predictions --save    save the newest round's answers (GitHub does this)
    python -m src.monitoring.predictions           the report: were the answers right? (`make report`)

--save adds the answers about new prices to data/logs/predictions.jsonl, in the same form as the
notifier's decisions.jsonl. It sends no email. The two logs are separate because decisions.jsonl may
only hold alerts that were really emailed. `send` in predictions.jsonl means "would have been sent".

The report compares each answer with the cheapest NEW price of the same flight in the next 7 days
(targets.add_new_prices). It covers the last REPORT_WEEKS weeks of answers whose 7 days are over:

    check                 what a good result looks like
    "Buy now"             few of these flights got more than 5% cheaper afterwards
    "Wait"                clearly more of these got more than 5% cheaper than flights in general
    XGBoost               fewer dollars off than guessing "the price stays the same"

The NORMAL values come from decision_engine.replay on the 5 test weeks from Nov 18 to Dec 23, 2026.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.analysis.decision_engine import (
    BUY_NOW,
    DEFAULT_SETTINGS_FILE,
    WAIT,
    append_log,
    is_new_price,
    latest_decisions,
    load_settings,
    read_log,
)
from src.analysis.features import DEFAULT_RUNS_LOG, TRIP_KEY, build_features
from src.analysis.targets import HORIZON_DAYS, NEW_PRICE_COLUMN, WAIT_SAVING, add_new_prices, add_targets

PREDICTIONS_LOG = Path("data/logs/predictions.jsonl")

REPORT_WEEKS = 4
MIN_RESULTS = 30  # with fewer results, a share can be luck, so the report doesn't judge it

NORMAL_CHEAPER = {BUY_NOW: 0.04, WAIT: 0.40, "all": 0.25}  # share that got more than 5% cheaper
BUY_NOW_LIMIT = 0.15  # worry when more than this share of "Buy now" got more than 5% cheaper
WAIT_LEAD = 0.05      # worry when "Wait" isn't at least this far above all flights

OK, WORRY, TOO_FEW = "OK", "CHECK THIS", "too few to tell"


# ------------------------------------------------------------------------ saving


def save_predictions(
    runs_log: Path = DEFAULT_RUNS_LOG, settings: dict[str, Any] | None = None, log_file: Path = PREDICTIONS_LOG
) -> str:
    """Run the engine on the newest round and save its answers; returns what happened. Safe to run twice."""
    decisions = latest_decisions(runs_log, settings, log_file)
    round_at = decisions["round_at"].iloc[0]
    saved = append_log(decisions, log_file)
    if not saved:
        return f"Nothing to save: the round of {round_at:%b %d %H:%M} UTC is already saved, or has no new price"
    return f"Saved {saved} predictions about new prices, from the round of {round_at:%b %d %H:%M} UTC"


# ----------------------------------------------------------------------- grading


def grade(predictions: pd.DataFrame, table: pd.DataFrame, weeks: int = REPORT_WEEKS) -> pd.DataFrame:
    """The predictions whose 7 days are over, from the last `weeks` weeks, with what happened next.

    `table` is add_targets(build_features()). Two columns are added, both empty if no new price came:
    `later_price`, the cheapest new price of the next 7 days, and `later_change`, that price against
    the price then (-0.10 = it got 10% cheaper).
    """
    newest_done = table["round_at"].max() - pd.Timedelta(days=HORIZON_DAYS)
    oldest = newest_done - pd.Timedelta(weeks=weeks)
    done = predictions[(predictions["round_at"] <= newest_done) & (predictions["round_at"] > oldest)]
    done = done[is_new_price(done)]

    key = TRIP_KEY + ["round_at"]
    answers = add_new_prices(table)
    answers["later_price"] = answers["future_min_price"].where(answers[NEW_PRICE_COLUMN])
    out = done.merge(answers[key + ["later_price"]], on=key, how="left", validate="many_to_one")
    out["later_change"] = out["later_price"] / out["price"] - 1
    return out


def checks(graded: pd.DataFrame) -> pd.DataFrame:
    """One line per check: how many results it has, the result, the normal value and a status."""
    known = graded[graded["later_change"].notna()]
    cheaper = known["later_change"] < -WAIT_SAVING
    everyone = cheaper.mean()
    rows = []

    for answer in (BUY_NOW, WAIT):
        part = cheaper[known["answer"] == answer]
        share = part.mean()
        good = share <= BUY_NOW_LIMIT if answer == BUY_NOW else share >= everyone + WAIT_LEAD
        worry = f"above {BUY_NOW_LIMIT:.0%}" if answer == BUY_NOW else f"below {everyone + WAIT_LEAD:.0%}"
        rows.append(_line(f'"{answer}" got over 5% cheaper', len(part), f"{share:.0%}", f"{NORMAL_CHEAPER[answer]:.0%}", worry, good))
    rows.append({
        "check": "All flights got over 5% cheaper", "results": len(known), "result": f"{everyone:.0%}",
        "normal": f"{NORMAL_CHEAPER['all']:.0%}", "worry when": "(to compare with)", "status": "",
    })

    priced = known[known["predicted_price"].notna()]
    model = (priced["predicted_price"] - priced["later_price"]).abs().mean()
    no_change = (priced["price"] - priced["later_price"]).abs().mean()
    rows.append(_line("XGBoost: average dollars off", len(priced), f"${model:.2f}", "", f'above "no change", ${no_change:.2f}', model <= no_change))
    return pd.DataFrame(rows).set_index("check")


def _line(check: str, results: int, result: str, normal: str, worry: str, good: bool) -> dict[str, Any]:
    enough = results >= MIN_RESULTS
    return {
        "check": check, "results": results, "result": result if results else "-", "normal": normal,
        "worry when": worry, "status": (OK if good else WORRY) if enough else TOO_FEW,
    }


def report(predictions: pd.DataFrame, table: pd.DataFrame, weeks: int = REPORT_WEEKS) -> str:
    """The report as text, or why there is none yet."""
    if predictions.empty:
        return "No predictions are saved yet. GitHub saves them after every collection: run `make update` to get them"
    graded = grade(predictions, table, weeks)
    if graded.empty:
        ready = predictions["round_at"].min() + pd.Timedelta(days=HORIZON_DAYS)
        if ready > table["round_at"].max():
            return f"No prediction is {HORIZON_DAYS} days old yet. Run `make update` and `make report` again after {ready:%b %d}"
        return f"There are no finished predictions in the last {weeks} weeks. Is GitHub still saving them?"
    known = int(graded["later_change"].notna().sum())
    start = (
        f"Predictions from {graded['round_at'].min():%b %d} to {graded['round_at'].max():%b %d}: {len(graded):,}. "
        f"For {known:,} of them, a new price came within {HORIZON_DAYS} days, so we know if they were right."
    )
    return f"{start}\n\n{checks(graded).to_string(index_names=False)}" if known else start


# --------------------------------------------------------------------------- run


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Save the engine's predictions, or report if the old ones were right")
    parser.add_argument("--save", action="store_true", help="save the newest round's predictions instead of the report")
    parser.add_argument("--weeks", type=int, default=REPORT_WEEKS, help="how many weeks the report covers")
    parser.add_argument("--runs-log", type=Path, default=DEFAULT_RUNS_LOG)
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_FILE)
    parser.add_argument("--log-file", type=Path, default=PREDICTIONS_LOG)
    args = parser.parse_args()

    if args.save:
        print(save_predictions(args.runs_log, load_settings(args.settings), args.log_file))
        return
    predictions = read_log(args.log_file)
    table = add_targets(build_features(args.runs_log)) if len(predictions) else pd.DataFrame()
    print(report(predictions, table, args.weeks))


if __name__ == "__main__":
    main()
