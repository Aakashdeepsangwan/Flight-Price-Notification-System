"""Check the newest collection, so that a bad one turns the GitHub job red instead of passing unseen.

    python -m src.monitoring.check_run

It reads data/logs/runs.jsonl and fails (exit code 1) if:

    1. the newest collection is more than MAX_AGE_HOURS old: this job saved nothing
    2. any route failed
    3. it found under MIN_SHARE of the usual number of prices (the median of the last USUAL_RUNS runs)

GitHub runs it after the prices are committed, so a failed check never loses data. Only when it passes
does the job ping healthchecks.io, which emails you when no ping comes for too long.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import median
from typing import Any

import pandas as pd

from src.analysis.features import DEFAULT_RUNS_LOG

MAX_AGE_HOURS = 2
MIN_SHARE = 0.70  # the lowest so far was 72%, on Dec 16, 2026
USUAL_RUNS = 20   # about a week
MIN_RUNS = 5      # with fewer earlier runs, "usual" means nothing yet


def read_runs(runs_log: Path = DEFAULT_RUNS_LOG) -> list[dict[str, Any]]:
    """Every collection in the log, oldest first."""
    return [json.loads(line) for line in runs_log.read_text(encoding="utf-8").splitlines() if line.strip()]


def usual_number(runs: list[dict[str, Any]]) -> float | None:
    """How many prices a run normally finds, from the runs before the newest; None if there are too few."""
    before = [run["fetched"] for run in runs[:-1][-USUAL_RUNS:]]
    return median(before) if len(before) >= MIN_RUNS else None


def find_problems(runs: list[dict[str, Any]], now: pd.Timestamp | None = None) -> list[str]:
    """What is wrong with the newest collection, in words. Empty if all is fine."""
    if not runs:
        return ["There is no collection in the log"]
    newest, usual = runs[-1], usual_number(runs)
    problems = []

    age = ((now or pd.Timestamp.now(tz="UTC")) - pd.Timestamp(newest["finished_at"])) / pd.Timedelta(hours=1)
    if age > MAX_AGE_HOURS:
        problems.append(f"The newest collection is {age:.0f} hours old, so this job saved no prices")
    if newest["failed_routes"]:
        names = ", ".join(f"{error['origin']}-{error['destination']}" for error in newest["errors"])
        problems.append(f"{newest['failed_routes']} of {newest['routes']} routes failed: {names}")
    if usual and newest["fetched"] < MIN_SHARE * usual:
        problems.append(f"Only {newest['fetched']} prices, {newest['fetched'] / usual:.0%} of the usual {usual:.0f}")
    return problems


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Fail if the newest collection looks wrong")
    parser.add_argument("--runs-log", type=Path, default=DEFAULT_RUNS_LOG)
    args = parser.parse_args()

    runs = read_runs(args.runs_log)
    problems = find_problems(runs)
    for problem in problems:
        print(f"::error::{problem}")  # GitHub shows these lines at the top of the job's page
    if problems:
        raise SystemExit(1)
    usual = usual_number(runs)
    print(f"All fine: {runs[-1]['fetched']} prices from {runs[-1]['routes']} routes" + (f" (usual: {usual:.0f})" if usual else ""))


if __name__ == "__main__":
    main()
