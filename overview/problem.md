# The repeated price problem

Data to Dec 29, 2026. **Status:** the price models use this now: `add_new_prices` in `targets.py`, and `keep_one_of_k` and `evaluate_price` in
`supervised.py` (K = 7 for Ridge, K = 1 for XGBoost). Buy/Wait still uses the old rule.

## 1. The problem

The API gives us saved prices. When we check a flight again, we often get the **same old price**, not a new one.

- `round_at` = when we checked
- `found_at` = the day the price was really found

If `found_at` hasn't changed, it is the same price again:

| Check | Price | `found_at` | What it is |
|---|---|---|---|
| Dec 16 | $612 | Dec 16 | new price |
| Dec 17 | $612 | Dec 16 | repeat |
| Dec 18 | $612 | Dec 16 | repeat |

**How common it is**

| `found_at` since the last check | Share of checks | Price stayed the same |
|---|---|---|
| Same date (repeat) | 95% | 99.4% |
| Newer date (new price) | 5% | 4.1% |

**Why it's bad:** the data seems to say "prices almost never change". The truth is "we saw no new price". This makes the "no change" guess (future price = today's price) look better than it is.

## 2. The approach

**Step 1: fix the answers.** Look at the flight's next 7 days:

| What we see | Answer (`future_min_price`) | Train | Test |
|---|---|---|---|
| At least one new price | lowest **new** price | yes | yes |
| Only repeats | the old price (almost always "no change") | yes | **no** |

A new price has a `found_at` newer than the current one. The 3-day limit (`MAX_FOUND_AGE_DAYS`) still applies.

**Step 2: keep 1 row from every K repeats, in the training rows only.** Put the rows with the same flight and the same `found_at` in time order. Keep row 1, then row 1 + K, then row 1 + 2K, and so on.

Example with 9 rows of the same price:

| K | Rows kept | How many |
|---|---|---|
| 1 | all | 9 |
| 3 | 1, 4, 7 | 3 |
| 7 | 1, 8 | 2 |

A bigger K keeps fewer rows. Every price keeps at least 1 row.

```python
K = 7
same_price = ["origin", "destination", "trip_type", "departure_date", "return_date", "found_at"]
number = train.sort_values("round_at").groupby(same_price).cumcount()   # 0, 1, 2, ...
train = train[number.reindex(train.index) % K == 0]
```

The test rows are never thinned, so every K is graded on the same rows.

## 3. Results for Ridge

Average dollars off over 5 test weeks, lower is better. "No change" is **$55.59** for every K.

| K | Training rows (average) | Ridge | Weeks won |
|---|---|---|---|
| 1 (keep all) | 26,166 | $55.49 | 2 of 5 |
| 2 | 13,981 | $55.41 | 2 of 5 |
| 3 | 9,845 | $55.55 | 2 of 5 |
| 5 | 6,577 | $55.54 | 2 of 5 |
| **7** | 5,549 | **$55.35** | 3 of 5 |
| 10 | 4,126 | $56.35 | 2 of 5 |

With the old rule, Ridge was $28.21 off and "no change" $17.10. Don't compare those with the numbers above: the old test included the easy repeated prices.

## 4. What we learned

- **Step 1 matters most.** It makes the test honest. Ridge went from clearly worse than "no change" to about equal.
- **K = 7 is a tie, not a win.** It is only $0.24 better than "no change", and it lost the two newest weeks.
- **K saves rows, not errors.** K = 7 needs about a fifth of the rows for the same quality.
- **K does not fix overfitting.** Ridge's gap between train and test error did not get smaller with a bigger K.
- **Don't keep searching for the best K.** All values were compared on the same 5 weeks, so small differences can be luck.

## 5. Still open

- Rows with no new price are still labelled **Buy**, but the honest answer is "we don't know".
- Next idea, not tested: give the model each flight's own recent price history.
