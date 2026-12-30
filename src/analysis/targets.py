"""The answer columns (y) for the supervised models: what each trip's price did next.

    features.py looks back:   "what did we know at this check?"          -> X
    targets.py looks forward: "what did this trip's price do afterwards?" -> y

add_targets(features) adds, to every (trip, round) row of the feature table:

    future_min_price   cheapest later price of the same trip in the next 7 days
                       (the XGBoost price model learns to predict this)
    future_max_price   highest later price in the same 7 days (to check Isolation Forest
                       drop alerts: did the price go back up?)
    future_checks      how many later prices counted (see the rules below)
    buy                1 = Buy, 0 = Wait (the Random Forest learns to predict this).
                       Wait means waiting would have saved more than 5%:
                       future_min_price < price * (1 - 0.05)
    has_outcome        True when the row's 7 days have fully passed

Rules for which later prices count (all four must be yes):

    1. Is it the same trip? Same origin, destination, trip type, departure date and
       return date.
    2. Did we see it after my check (one row of that trip per round)? Its round_at is after my round_at. The same moment
       doesn't count, so my own price never counts.
    3. Is it at most 7 days after my check? round_at gap <= 7 days.
    4. Is the price recent? Its found_at is no more than 3 days before my check's day (my
       round_at's date, because found_at has no time). Example: for a Nov 25 check, a price
       found Nov 22 or later counts; one found Nov 21 or earlier is too old and is ignored.

If no later price counts (the trip wasn't seen again, or only old prices were), then no
cheaper price turned up, so `buy` = 1 while future_min_price and future_max_price stay
empty. Use `future_checks > 0` to leave those rows out of the price model.

These columns look into the future, so they are never model inputs and never a live alert:
at alert time the next 7 days haven't happened yet.

The API often returns the same old price again (same found_at), which makes prices look like
they never change (overview/problem.md). add_new_prices(targets) corrects future_min_price for
the price models: the cheapest NEW price, one with a newer found_at than the check's own price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analysis.features import TRIP_KEY

HORIZON_DAYS = 7     # N: how far ahead the targets look
WAIT_SAVING = 0.05   # X: waiting must save more than this share of the price to be a Wait
MAX_FOUND_AGE_DAYS = 3  # rule 4: a later price counts if found at most this many days before the check's day

TARGET_COLUMNS = ["future_min_price", "future_max_price", "future_checks", "buy", "has_outcome"]
NEW_PRICE_COLUMN = "has_new_price"  # added by add_new_prices; looks ahead too, so never a model input


def add_targets(
    features: pd.DataFrame,
    horizon_days: float = HORIZON_DAYS,
    wait_saving: float = WAIT_SAVING,
    last_round: pd.Timestamp | None = None,
    max_found_age_days: int = MAX_FOUND_AGE_DAYS,
) -> pd.DataFrame:
    """The feature table with TARGET_COLUMNS added; same rows, same order, same index.

    Needs TRIP_KEY, round_at, price, found_at and departure_date (departure_at is used when
    present). `last_round` is the newest round collected; it defaults to the newest round
    in `features`. Pass it when `features` is only part of the data. `max_found_age_days`
    is rule 4's limit; 0 means a later price must be found on the check's day or later.
    """
    if horizon_days <= 0:
        raise ValueError(f"horizon_days must be above 0, not {horizon_days}")
    if not 0 <= wait_saving < 1:
        raise ValueError(f"wait_saving must be from 0 up to 1, not {wait_saving}")
    if max_found_age_days < 0:
        raise ValueError(f"max_found_age_days must be 0 or more, not {max_found_age_days}")

    df = features.reset_index(drop=True)
    order = df.sort_values(TRIP_KEY + ["round_at"], kind="stable").index.to_numpy()
    s = df.loc[order]

    trip = s.groupby(TRIP_KEY, sort=False).ngroup().to_numpy()
    round_at = _utc_naive(s["round_at"])
    check_day = _utc_naive(s["round_at"].dt.normalize())
    oldest_found = check_day - pd.Timedelta(days=max_found_age_days).to_timedelta64()  # rule 4
    found_day = _utc_naive(s["found_at"])
    price = s["price"].to_numpy(dtype=float)
    horizon = pd.Timedelta(days=horizon_days).to_timedelta64()

    # Walk forward one later check at a time: step 1 = the trip's next check, step 2 = the
    # one after, ... Rows are sorted by trip and time, so once no row has a later check of
    # its own trip inside the window, no further step can have one either.
    n = len(s)
    low = np.full(n, np.inf)
    high = np.full(n, -np.inf)
    checks = np.zeros(n, dtype=int)
    for step in range(1, n):
        gap = round_at[step:] - round_at[:-step]
        in_window = (trip[step:] == trip[:-step]) & (gap > np.timedelta64(0)) & (gap <= horizon) #make sure the check day and found day from the same trip 
        if not in_window.any():
            break
        counts = in_window & (found_day[step:] >= oldest_found[:-step])  # NaT found_at never counts
        later = price[step:]
        low[:-step] = np.where(counts, np.minimum(low[:-step], later), low[:-step])
        high[:-step] = np.where(counts, np.maximum(high[:-step], later), high[:-step])
        checks[:-step] += counts

    # Finished weeks only: the window ends 7 days after the check, or when the flight leaves.
    newest = _utc_naive(pd.Series([last_round if last_round is not None else df["round_at"].max()]))[0]
    window_end = np.minimum(round_at + horizon, _utc_naive(_departure_time(s)))
    has_outcome = window_end <= newest

    seen = checks > 0
    wait = seen & (low < price * (1 - wait_saving))
    buy = pd.array(np.where(wait, 0, 1), dtype="Int64")
    future_checks = pd.array(checks, dtype="Int64")
    buy[~has_outcome] = pd.NA
    future_checks[~has_outcome] = pd.NA

    back = np.argsort(order)  # row i of `features` is row back[i] of the sorted copy
    out = features.copy()
    out["future_min_price"] = np.where(has_outcome & seen, low, np.nan)[back]
    out["future_max_price"] = np.where(has_outcome & seen, high, np.nan)[back]
    out["future_checks"] = future_checks[back]
    out["buy"] = buy[back]
    out["has_outcome"] = has_outcome[back]
    return out


def add_new_prices(
    targets: pd.DataFrame,
    horizon_days: float = HORIZON_DAYS,
    max_found_age_days: int = MAX_FOUND_AGE_DAYS,
) -> pd.DataFrame:
    """The add_targets table with future_min_price taken from new prices, and has_new_price added.

    A later price is new when its found_at is newer than the check's own found_at; rules 1-4
    above still apply. For each check with an outcome:

        a new price came     future_min_price = the cheapest new price     has_new_price = True
        only repeats came    future_min_price stays as it was              has_new_price = False
        nothing came         future_min_price stays empty                  has_new_price = False

    Only future_min_price changes. The other answers, `buy` included, still use the old rule.
    Use the same `horizon_days` and `max_found_age_days` as in add_targets.
    """
    checks = targets[TRIP_KEY + ["round_at", "found_at", "price"]].reset_index(drop=True)
    checks["row"] = checks.index
    pairs = checks.merge(checks, on=TRIP_KEY, suffixes=("", "_later"))  # every check with every check of its trip

    gap = pairs["round_at_later"] - pairs["round_at"]
    in_window = (gap > pd.Timedelta(0)) & (gap <= pd.Timedelta(days=horizon_days))
    oldest_found = pairs["round_at"].dt.normalize() - pd.Timedelta(days=max_found_age_days)  # rule 4
    is_new = (pairs["found_at_later"] > pairs["found_at"]) & (pairs["found_at_later"] >= oldest_found)
    new_min = pairs[in_window & is_new].groupby("row")["price_later"].min().reindex(checks.index).to_numpy()

    has_new = ~np.isnan(new_min) & targets["has_outcome"].to_numpy(dtype=bool)
    out = targets.copy()
    out["future_min_price"] = np.where(has_new, new_min, targets["future_min_price"])
    out[NEW_PRICE_COLUMN] = has_new
    return out


def target_summary(targets: pd.DataFrame) -> pd.Series:
    """A few counts to check the targets look sensible."""
    done = targets[targets["has_outcome"]]
    return pd.Series({
        "rows": len(targets),
        "rows with an outcome": len(done),
        "rows still waiting (newest week)": len(targets) - len(done),
        "Buy share": done["buy"].mean(),
        "Wait rows": int((done["buy"] == 0).sum()),
        "rows with no later price counted": int((done["future_checks"] == 0).sum()),
        "newest round with an outcome": done["round_at"].max(),
    })


def _departure_time(df: pd.DataFrame) -> pd.Series:
    """departure_at, or noon UTC on the departure day when it's missing (as in features.py)."""
    day = pd.to_datetime(df["departure_date"], format="%Y-%m-%d").dt.tz_localize("UTC") + pd.Timedelta(hours=12)
    if "departure_at" not in df:
        return day
    return df["departure_at"].fillna(day)


def _utc_naive(values: pd.Series) -> np.ndarray:
    """UTC times as plain numpy datetimes, so they compare quickly."""
    values = pd.to_datetime(values, utc=True)
    return values.dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
