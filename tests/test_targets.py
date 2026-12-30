"""Tests for src/analysis/targets.py: one test per rule in its docstring."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.analysis.targets import NEW_PRICE_COLUMN, TARGET_COLUMNS, add_new_prices, add_targets, target_summary

DEC_1 = pd.Timestamp("2026-12-01 04:00", tz="UTC")


def check(day: float, price: float, found: str | None = "same day", departure_date: str = "2027-01-20",
          destination: str = "AMS", return_date: str = "") -> dict:
    """One row of the feature table: the trip checked `day` days after Dec 1, 04:00 UTC.

    `found` is the price's found_at day: "same day" = the check's own day, None = missing,
    or a "yyyy-mm-dd" date.
    """
    round_at = DEC_1 + pd.Timedelta(days=day)
    found_at = round_at.normalize() if found == "same day" else (pd.Timestamp(found, tz="UTC") if found else pd.NaT)
    return {
        "origin": "YTO", "destination": destination,
        "trip_type": "round_trip" if return_date else "one_way",
        "departure_date": departure_date, "return_date": return_date,
        "round_at": round_at, "price": float(price), "found_at": found_at,
        "departure_at": pd.Timestamp(f"{departure_date} 14:00", tz="UTC"),
    }


def table(*rows: dict, **kwargs) -> pd.DataFrame:
    return add_targets(pd.DataFrame(rows), **kwargs)


# Rows far enough back that their 7 days have passed: the data runs to day 20.
END = check(20, 999, destination="ZZZ")


class TargetValues(unittest.TestCase):
    def test_example_from_the_explanation(self):
        # Dec 1 at $400; later $410, $395, $370, $400 -> cheapest $370 is 7.5% less -> Wait.
        out = table(check(0, 400), check(1, 410), check(3, 395), check(4, 370), check(6, 400), END)
        first = out.iloc[0]
        self.assertEqual(first["future_min_price"], 370)
        self.assertEqual(first["future_max_price"], 410)
        self.assertEqual(first["future_checks"], 4)
        self.assertEqual(first["buy"], 0)
        self.assertTrue(first["has_outcome"])

    def test_a_drop_of_exactly_5_percent_is_still_buy(self):
        self.assertEqual(table(check(0, 400), check(2, 380), END).iloc[0]["buy"], 1)
        self.assertEqual(table(check(0, 400), check(2, 379), END).iloc[0]["buy"], 0)

    def test_rising_prices_are_buy(self):
        out = table(check(0, 400), check(2, 450), check(5, 500), END)
        self.assertEqual(out.iloc[0]["buy"], 1)
        self.assertEqual(out.iloc[0]["future_min_price"], 450)

    def test_custom_horizon_and_saving(self):
        rows = (check(0, 400), check(2, 390), check(9, 300), END)
        self.assertEqual(table(*rows).iloc[0]["buy"], 1)                       # -2.5% within 7 days
        self.assertEqual(table(*rows, wait_saving=0.02).iloc[0]["buy"], 0)     # -2.5% > 2%
        self.assertEqual(table(*rows, horizon_days=10).iloc[0]["future_min_price"], 300)

    def test_bad_settings_are_refused(self):
        with self.assertRaises(ValueError):
            table(check(0, 400), horizon_days=0)
        with self.assertRaises(ValueError):
            table(check(0, 400), wait_saving=1.5)


class WhichPricesCount(unittest.TestCase):
    def test_rule_1_other_trips_never_count(self):
        out = table(
            check(0, 400),
            check(2, 100, departure_date="2027-01-21"),                 # another date
            check(2, 100, return_date="2027-01-27"),                    # round trip, same dates
            check(2, 100, destination="LON"),                           # another route
            END,
        )
        self.assertEqual(out.iloc[0]["future_checks"], 0)
        self.assertEqual(out.iloc[0]["buy"], 1)

    def test_rule_2_only_later_checks_within_7_days(self):
        out = table(check(-1, 100), check(0, 400), check(7, 390), check(7.5, 100), END)
        row = out.iloc[1]
        self.assertEqual(row["future_min_price"], 390)  # day 7 counts, day 7.5 and day -1 don't
        self.assertEqual(row["future_checks"], 1)

    def test_rule_2_own_price_never_counts(self):
        out = table(check(0, 400), END)
        self.assertTrue(np.isnan(out.iloc[0]["future_min_price"]))
        self.assertEqual(out.iloc[0]["future_checks"], 0)

    def test_rule_4_price_found_more_than_3_days_before_is_ignored(self):
        # $370 shows up on Dec 5 but was found on Nov 27, 4 days before the Dec 1 check.
        out = table(check(0, 400), check(4, 370, found="2026-11-27"), END)
        self.assertEqual(out.iloc[0]["future_checks"], 0)
        self.assertEqual(out.iloc[0]["buy"], 1)

    def test_rule_4_price_found_up_to_3_days_before_counts(self):
        # Found Nov 28, 3 days before the Dec 1 check: still recent enough.
        out = table(check(0, 400), check(4, 370, found="2026-11-28"), END)
        self.assertEqual(out.iloc[0]["future_min_price"], 370)
        self.assertEqual(out.iloc[0]["buy"], 0)

    def test_rule_4_limit_can_be_changed(self):
        rows = (check(0, 400), check(4, 370, found="2026-11-28"), END)
        self.assertEqual(table(*rows, max_found_age_days=0).iloc[0]["buy"], 1)  # must be found Dec 1+
        self.assertEqual(table(*rows, max_found_age_days=4).iloc[0]["buy"], 0)
        with self.assertRaises(ValueError):
            table(*rows, max_found_age_days=-1)

    def test_rule_4_price_found_on_the_check_day_counts(self):
        out = table(check(0, 400), check(4, 370, found="2026-12-01"), END)
        self.assertEqual(out.iloc[0]["future_min_price"], 370)
        self.assertEqual(out.iloc[0]["buy"], 0)

    def test_rule_4_old_but_found_after_the_check_counts(self):
        # Shown on Dec 7, five days old, but found on Dec 2: it was real after the check.
        out = table(check(0, 400), check(6, 370, found="2026-12-02"), END)
        self.assertEqual(out.iloc[0]["buy"], 0)

    def test_rule_4_missing_found_at_does_not_count(self):
        out = table(check(0, 400), check(2, 300, found=None), END)
        self.assertEqual(out.iloc[0]["future_checks"], 0)

    def test_rule_4_is_judged_per_row(self):
        # Found Dec 2: recent for the Dec 2 check, but 4 days old for the Dec 6 check.
        out = table(check(1, 400), check(5, 400), check(6, 300, found="2026-12-02"), END)
        self.assertEqual(out.iloc[0]["buy"], 0)
        self.assertEqual(out.iloc[1]["buy"], 1)


class FinishedWeeksOnly(unittest.TestCase):
    def test_newest_week_has_no_targets(self):
        out = table(check(0, 400), check(5, 300), check(10, 200))
        self.assertEqual(out["has_outcome"].tolist(), [True, False, False])
        late = out.iloc[1]
        self.assertTrue(pd.isna(late["buy"]))
        self.assertTrue(pd.isna(late["future_checks"]))
        self.assertTrue(np.isnan(late["future_min_price"]))

    def test_last_round_can_be_given(self):
        out = table(check(0, 400), check(5, 300), last_round=DEC_1 + pd.Timedelta(days=20))
        self.assertTrue(out["has_outcome"].all())

    def test_flight_that_left_has_a_finished_window(self):
        # Departs Dec 4: the Dec 3 check's window ends at departure, before the data's end.
        out = table(check(0, 400, departure_date="2026-12-04"), check(2, 300, departure_date="2026-12-04"),
                    check(5, 999, destination="ZZZ"))
        self.assertEqual(out["has_outcome"].tolist()[:2], [True, True])
        self.assertEqual(out.iloc[0]["buy"], 0)


class Shape(unittest.TestCase):
    def test_same_rows_order_and_index_and_input_untouched(self):
        rows = pd.DataFrame([check(4, 370), END, check(0, 400), check(2, 410)], index=[30, 10, 20, 40])
        before = rows.copy()
        out = add_targets(rows)
        self.assertEqual(out.index.tolist(), [30, 10, 20, 40])
        self.assertEqual(out["price"].tolist(), rows["price"].tolist())
        self.assertEqual(out.loc[20, "future_min_price"], 370)
        self.assertEqual(out.columns.tolist()[-len(TARGET_COLUMNS):], TARGET_COLUMNS)
        pd.testing.assert_frame_equal(rows, before)

    def test_summary(self):
        summary = target_summary(table(check(0, 400), check(2, 300), check(12, 500), END))
        self.assertEqual(summary["rows with an outcome"], 3)
        self.assertEqual(summary["Wait rows"], 1)


class NewPrices(unittest.TestCase):
    """add_new_prices: a repeat of the check's own price (same found_at) is not a new price."""

    def test_a_repeat_does_not_count_when_a_new_price_came(self):
        # Seen again at $400 (a repeat), then a new price of $450: the old rule says 400, the new one 450.
        old = table(check(0, 400), check(1, 400, "2026-12-01"), check(3, 450), END)
        self.assertEqual(old.iloc[0]["future_min_price"], 400)
        new = add_new_prices(old)
        self.assertEqual(new.iloc[0]["future_min_price"], 450)
        self.assertTrue(new.iloc[0][NEW_PRICE_COLUMN])

    def test_only_repeats_keep_the_old_answer(self):
        out = add_new_prices(table(check(0, 400), check(1, 400, "2026-12-01"), END)).iloc[0]
        self.assertEqual(out["future_min_price"], 400)
        self.assertFalse(out[NEW_PRICE_COLUMN])

    def test_nothing_seen_again_stays_empty(self):
        out = add_new_prices(table(check(0, 400), END)).iloc[0]
        self.assertTrue(np.isnan(out["future_min_price"]))
        self.assertFalse(out[NEW_PRICE_COLUMN])

    def test_the_other_rules_still_apply(self):
        first = check(3, 400, "2026-11-20")
        cases = {
            "another trip": check(5, 300, destination="CUN"),
            "after 7 days": check(10.1, 300),
            "found too long ago": check(6, 300, "2026-11-25"),  # newer than Nov 20, but too old for a Dec 4 check
        }
        self.assertTrue(add_new_prices(table(first, check(5, 300), END)).iloc[0][NEW_PRICE_COLUMN])
        for name, later in cases.items():
            with self.subTest(name):
                self.assertFalse(add_new_prices(table(first, later, END)).iloc[0][NEW_PRICE_COLUMN])

    def test_unfinished_weeks_have_no_new_price(self):
        out = add_new_prices(table(check(0, 400), check(2, 300))).iloc[0]
        self.assertTrue(np.isnan(out["future_min_price"]))
        self.assertFalse(out[NEW_PRICE_COLUMN])

    def test_only_future_min_price_changes_and_rows_keep_their_order(self):
        old = table(check(3, 450), check(0, 400), check(1, 400, "2026-12-01"), END).set_axis([9, 4, 7, 2])
        new = add_new_prices(old)
        self.assertEqual(list(new.index), [9, 4, 7, 2])
        self.assertEqual(new.loc[4, "future_min_price"], 450)
        same = [c for c in old.columns if c != "future_min_price"]
        pd.testing.assert_frame_equal(new[same], old[same])


if __name__ == "__main__":
    unittest.main()
