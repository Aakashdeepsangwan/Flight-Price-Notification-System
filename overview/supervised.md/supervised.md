# Phase 2 (supervised Buy/Wait), step by step on tiny data

This walks through the notebook cell below one line at a time, on small made-up data. For every
function it shows what goes in, which new columns (or tables) come out, how each one is
calculated, and what it means.

```python
table = add_targets(build_features())   # features + Buy/Wait answers
folds = walk_forward_folds(table)       # one (train, test) pair per test week
folds_summary(folds)

results = evaluate_buy_wait(table, folds=folds)   # every method on every fold
results
compare_methods(results)                          # optional last line (import it from src.ml.supervised)
```

Every number below was produced by running the real functions from `features.py`, `targets.py`,
`split.py` and `supervised.py` on made-up data, and the worked examples were checked against
that output. Each section ends with "In the real run": the same step on the real data
(rounds from Nov 3 to Dec 28 03:51 UTC).

| function | one datapoint is | what goes in | what comes out |
|---|---|---|---|
| `build_features()` | one **check** (a trip in one round) | the saved snapshots | the feature table: one row per check, 41 columns |
| `add_targets(...)` | one check | the feature table | the same table + 5 answer columns: `future_min_price`, `future_max_price`, `future_checks`, `buy`, `has_outcome` |
| `walk_forward_folds(table)` | one **round** | the table with answers | a list of (train, test) pairs, one per test week |
| `folds_summary(folds)` | one **fold** | the folds | one line per fold: what it trains on, the gap, what it tests |
| `evaluate_buy_wait(...)` | one **(method, fold)** | the table + the folds | one line per method per fold, with 6 grades |
| `compare_methods(results)` | one **method** | the results | one line per method: PR-AUC in every fold, and how often it won |

Words used below:
- **round**: one collection run. Real rounds come about 2–3 times a day; the toy data has one
  a day at 04:00 UTC.
- **trip**: one origin, destination, trip type, departure date and return date.
- **check**: one trip seen in one round, which is one row of the table.
- **route**: all trips with the same origin, destination and trip type (YTO → CUN one-way).
- **Wait**: the trip's price falls more than 5% within the next 7 days. Otherwise it's **Buy**.

---

## 1. `build_features()`: the feature table

### 1.1 What it does

`build_features()` runs four steps. In the toy data, I skip the first step (it reads files) and
feed made-up fares straight into Task 1.

| step | function | what it adds |
|---|---|---|
| Input | `load_snapshots()` | every fare from every round, as stored, plus `round_at` (when the round started) |
| Task 1 | `clean_and_encode()` | parses types and drops broken rows. Keeps **one row per trip per round** (the cheapest fare). Adds `is_round_trip`, `destination_cat`, `airline_cat`, `origin_airport_cat` and `destination_airport_cat` |
| Task 2 | `add_rolling_features()` | the route's recent prices: `route_avg_30d`, `price_vs_route_avg_30d`, `route_min_30d`, `price_vs_route_min_30d`, `route_std_7d` |
| Task 3 | `add_stateless_features()` | facts from the row alone: `days_until_departure`, `price_age_days`, `stay_days`, `is_direct`, `departure_dow`, `departure_is_weekend`, `return_dow`, `return_is_weekend`, `departure_month`, `is_holiday_season` |

### 1.2 The toy data (sections 1 and 2)

One route, **YTO → CUN one-way**, with 2 trips, checked once a day at 04:00 UTC from Dec 1 to
Dec 12. That gives 16 checks.

| trip | Dec 1 | Dec 2 | Dec 3 | Dec 4 | Dec 5 | Dec 6 | Dec 7 | Dec 8 | Dec 9 | Dec 10 | Dec 11 | Dec 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A (departs Jan 20) | 400 | 385 | 385 | **420** | **420** | 390 | 385 | 340* | 395 | 400 | 405 | 410 |
| B (departs Dec 5, 14:00 UTC) | 250 | 230 | 260 | 260 | – | – | – | – | – | – | – | – |

- **Trip A** jumps to $420 on Dec 4–5, then comes back down.
- **\* The Dec 8 price** of $340 is an old cached price. Its `found_at` (the day an Aviasales
  search last saw it) is **Nov 25**. Every other price was found on its own round's day.
- **Trip B** leaves on Dec 5, so it is last seen on Dec 4.

### 1.3 The Task 2 and Task 3 columns the models use most

| trip | round | price | route_avg_30d | price_vs_route_avg_30d | route_min_30d | price_vs_route_min_30d | route_std_7d | days_until_departure | price_age_days |
|---|---|---|---|---|---|---|---|---|---|
| A | Dec 1 | 400 | – | – | – | – | – | 50.42 | 0 |
| A | Dec 2 | 385 | 325.00 | 1.185 | 250 | 1.540 | 0.332 | 49.42 | 0 |
| A | Dec 3 | 385 | 316.25 | 1.217 | 230 | 1.674 | 0.287 | 48.42 | 0 |
| A | Dec 4 | 420 | 318.33 | **1.319** | 230 | 1.826 | 0.255 | 47.42 | 0 |
| A | Dec 5 | 420 | 323.75 | 1.297 | 230 | 1.826 | 0.253 | 46.42 | 0 |
| A | Dec 6 | 390 | 334.44 | 1.166 | 230 | 1.696 | 0.255 | 45.42 | 0 |
| A | Dec 7 | 385 | 340.00 | 1.132 | 230 | 1.674 | 0.247 | 44.42 | 0 |
| A | Dec 8 | 340 | 344.09 | 0.988 | 230 | 1.478 | 0.239 | 43.42 | **13** |
| A | Dec 9 | 395 | 343.75 | 1.149 | 230 | 1.717 | 0.224 | 42.42 | 0 |
| A | Dec 10 | 400 | 347.69 | 1.150 | 230 | 1.739 | 0.189 | 41.42 | 0 |
| A | Dec 11 | 405 | 351.43 | 1.152 | 230 | 1.761 | 0.160 | 40.42 | 0 |
| A | Dec 12 | 410 | 355.00 | 1.155 | 230 | 1.783 | 0.067 | 39.42 | 0 |
| B | Dec 1 | 250 | – | – | – | – | – | 4.42 | 0 |
| B | Dec 2 | 230 | 325.00 | 0.708 | 250 | 0.920 | 0.332 | 3.42 | 0 |
| B | Dec 3 | 260 | 316.25 | 0.822 | 230 | 1.130 | 0.287 | 2.42 | 0 |
| B | Dec 4 | 260 | 318.33 | 0.817 | 230 | 1.130 | 0.255 | 1.42 | 0 |

| column | how it's calculated | what it means | example (A, Dec 4) |
|---|---|---|---|
| `route_avg_30d` | average of **every** price on the route (all trips) in the rounds of the past 30 days, **not counting this round** | what this route usually costs lately | Dec 1–3 prices: (400 + 250 + 385 + 230 + 385 + 260) ÷ 6 = 318.33 |
| `price_vs_route_avg_30d` | price ÷ route_avg_30d | above 1 = dearer than the route's usual; **the route price rule's score** | 420 ÷ 318.33 = 1.319, so 32% above usual |
| `route_min_30d` | lowest route price in the past 30 days, not counting this round | the route's best recent price | 230 (trip B, Dec 2) |
| `price_vs_route_min_30d` | price ÷ route_min_30d | 1 or below = as cheap as the route has been | 420 ÷ 230 = 1.826 |
| `route_std_7d` | std of **log** price over the route's past 7 days | how spread out the route's prices are, in % terms | std of the log of the 6 prices above = 0.255 |
| `days_until_departure` | departure time − fetch time, in days | how far ahead the check is | Jan 20 14:00 − Dec 4 04:00 = 47 days 10 h = 47.42 |
| `price_age_days` | fetch day − `found_at` | how old the price is; 0 = seen that day | 0. On **Dec 8** it's Dec 8 − Nov 25 = **13** |

Things to notice:
- **The first round of a route has no past,** so its Task 2 columns are empty. Before a model
  sees them, they are filled with "the route's usual price" (1.0, 1.0 and 0).
- **The route average mixes both trips.** Trip A always looks dear (above 1) because trip B is
  much cheaper. On real data a route has dozens of trips, so the average is steadier.

### 1.4 `model_matrix`: what a model actually reads

The models never see the feature table directly. Inside each method, `model_matrix` keeps only
the columns a model learns from, turns them into numbers and fills the empty cells. It has two
forms. Here is trip A on Dec 4:

| feature | `kind="tree"` (Random Forest), 24 columns | `kind="linear"` (Logistic Regression), 75 columns |
|---|---|---|
| destination CUN | `destination_cat` = 0 (CUN's code; it's first in `config/routes.json`) | `destination_CUN` = 1; the other 19 `destination_` columns = 0 |
| departs on Wednesday | `departure_dow` = 2 | `departure_day_Wed` = 1, the other 6 days = 0 |
| departs at 09:00 | `departure_hour` = 9 | `departure_time_morning` = 1 (the hour becomes night, morning, afternoon or evening) |
| no return (one-way) | `return_hour` = −1, `return_dow` = −1 | every `return_time_` and `return_day_` column = 0 |
| price vs route | `price_vs_route_avg_30d` = 1.319 | the same, 1.319 (scaled later inside the model) |

**Why two forms:** a linear model multiplies every column by a weight. It would read code 15 as
"15 times more" than code 1, so it gets one 0/1 column per value instead. A tree only asks
yes/no questions ("is the code ≤ 3?"), so codes are fine for it.

**In the real run:** `build_features()` gives **92,027 checks** from **137 rounds** (Nov 3 – Dec 28).

---

## 2. `add_targets`: the answers (what the price did next)

`build_features` only looks **back** ("what did we know at this check?"). `add_targets` looks
**forward** ("what did this trip's price do in the next 7 days?"). That gives the answer the
models learn to predict.

### 2.1 Which later prices count

For each check, a later price of the trip counts only if all four rules say yes:

1. **Same trip:** same origin, destination, trip type, departure date and return date.
2. **Later round:** strictly after this check's round, so the check's own price never counts.
3. **Within 7 days:** at most 7 days after this check's round.
4. **Recent enough:** its `found_at` is no more than 3 days before this check's day.

### 2.2 The 5 new columns

| column | how it's calculated | what it means |
|---|---|---|
| `future_min_price` | the lowest of the prices that count | the best price you could have got by waiting |
| `future_max_price` | the highest of the prices that count | how high it went (to check whether drop alerts recovered) |
| `future_checks` | how many later prices count | how much evidence the answer rests on |
| **`buy`** | **0 (Wait)** if `future_min_price` < price × 0.95, otherwise **1 (Buy)**. Also 1 if no later price counts | **the answer** the classifiers learn |
| `has_outcome` | True if the check's window has ended by the newest round. The window ends 7 days after the check, or when the flight leaves if that's sooner | whether we know the answer yet. If False, `buy` and `future_checks` are empty |

### 2.3 The result on the 16 checks

Newest round = Dec 12.

| trip | round | price | found_at | future_min_price | future_max_price | future_checks | **buy** | has_outcome |
|---|---|---|---|---|---|---|---|---|
| A | Dec 1 | 400 | Dec 1 | 385 | 420 | 6 | 1 (Buy) | True |
| A | Dec 2 | 385 | Dec 2 | 385 | 420 | 6 | 1 (Buy) | True |
| A | Dec 3 | 385 | Dec 3 | 385 | 420 | 6 | 1 (Buy) | True |
| A | Dec 4 | 420 | Dec 4 | 385 | 420 | 6 | **0 (Wait)** | True |
| A | Dec 5 | 420 | Dec 5 | 385 | 410 | 6 | **0 (Wait)** | True |
| A | Dec 6 | 390 | Dec 6 | – | – | – | – | **False** |
| A | Dec 7 | 385 | Dec 7 | – | – | – | – | False |
| A | Dec 8 | 340 | **Nov 25** | – | – | – | – | False |
| A | Dec 9 | 395 | Dec 9 | – | – | – | – | False |
| A | Dec 10 | 400 | Dec 10 | – | – | – | – | False |
| A | Dec 11 | 405 | Dec 11 | – | – | – | – | False |
| A | Dec 12 | 410 | Dec 12 | – | – | – | – | False |
| B | Dec 1 | 250 | Dec 1 | 230 | 260 | 3 | **0 (Wait)** | True |
| B | Dec 2 | 230 | Dec 2 | 260 | 260 | 2 | 1 (Buy) | True |
| B | Dec 3 | 260 | Dec 3 | 260 | 260 | 1 | 1 (Buy) | True |
| B | Dec 4 | 260 | Dec 4 | – | – | **0** | 1 (Buy) | True |

**Worked example: trip A on Dec 4 ($420).** The window runs from just after Dec 4 04:00 to Dec 11 04:00.

| later round | price | found_at | rule 4: found on or after Dec 1? | counts? |
|---|---|---|---|---|
| Dec 5 | 420 | Dec 5 | yes | yes |
| Dec 6 | 390 | Dec 6 | yes | yes |
| Dec 7 | 385 | Dec 7 | yes | yes |
| Dec 8 | 340 | Nov 25 | **no** (too old) | **no** |
| Dec 9 | 395 | Dec 9 | yes | yes |
| Dec 10 | 400 | Dec 10 | yes | yes |
| Dec 11 | 405 | Dec 11 | yes | yes |
| Dec 12 | 410 | Dec 12 | (more than 7 days later) | no |

- `future_checks` = **6**, `future_min_price` = **385**, `future_max_price` = **420**.
- **Wait test:** is 385 < 420 × 0.95 = 399? **Yes**, so `buy` = **0 (Wait)**. Waiting would
  have saved $35 (8.3%).
- `has_outcome`: Dec 4 + 7 days = Dec 11, which is before the newest round (Dec 12), so **True**.

More cases from the table:
- **A, Dec 1 ($400) is a Buy, although the price did fall.** The cheapest later price was $385,
  but 385 < 400 × 0.95 = 380 is false: waiting would only have saved 3.75%. It needs **more than 5%**.
- **The two Waits are the spike days (Dec 4–5).** The price was high for the route, then came
  back down. That's the idea behind the route price rule in section 5.
- **Rule 4 at work:** the $340 on Dec 8 is ignored by every check, because it was found Nov 25.
  That's more than 3 days before any check whose window reaches Dec 8 (Dec 1 to Dec 7). If it
  counted, A's Dec 1–5 checks would **all** be Waits with `future_min_price` = 340. A price
  found on Nov 25 that reappears on Dec 8 is an old search result, not a new lower price that
  appeared after the check, and it may no longer be bookable.
- **A, Dec 6 to Dec 12 have no answer yet** (Dec 6 + 7 days = Dec 13, after the newest round).
  `buy` is empty, and the split in section 3 leaves these rows out.
- **B's checks all have an answer,** because the window ends when the flight leaves (Dec 5 14:00).
- **B, Dec 4 had nothing later** (the flight left the next day), so `future_checks` = 0 and
  `future_min_price` is empty. No cheaper price turned up, so `buy` = 1.

**In the real run:**
- **81,438 checks** have an answer; **10,589** (the newest week) don't yet.
- **91.5% are Buy and 6,949 are Wait** (8.5%).
- **25,919** answered checks have `future_checks` = 0. They're Buy, with `future_min_price` empty.

---

## 3. `walk_forward_folds`: one (train, test) pair per test week

From here on, the 16 checks are too few (a fold needs a week of training, a 7-day gap and a
test week). So sections 3–6 use a bigger toy season.

### 3.1 The toy season

- **Routes and trips:** 3 routes (**CUN** one-way, **LON** and **TYO** round trips), with 6
  trips each departing Feb 1, 3, 5, 7, 9 and 11. Round trips return 7 days later.
- **Rounds:** one a day at 04:00 UTC from **Dec 1 to Jan 7**, which makes 38 rounds × 18 checks
  = **684 checks**.
- **Prices:** made-up random moves that drift back toward each trip's usual price, so a price
  that jumped up tends to come back down. Every price was found on its round's day.
- **After `add_targets`:** 558 checks have an answer and 20% of them are Wait (more than the
  real 8.5%, so the small tables below contain some Waits).

### 3.2 Step by step

**Step 1: leave out the rounds with no answer yet.** The newest round is Jan 7, so every round
after Jan 7 − 7 days = **Dec 31** has no answer. That leaves Dec 1–31 (31 rounds).

**Step 2: cut those rounds into 7-day test periods, counted back from the newest one (Dec 31).**
`period = (Dec 31 − round) ÷ 7 days`, rounded down:

| rounds | days before Dec 31 | period |
|---|---|---|
| Dec 25–31 | 0–6 | 0 |
| Dec 18–24 | 7–13 | 1 |
| Dec 11–17 | 14–20 | 2 |
| Dec 4–10 | 21–27 | 3 |
| Dec 1–3 | 28–30 | 4 |

Counting back from the newest round means the newest test week is always a full 7 days; only
the oldest period can be short.

**Step 3: for each period, oldest first, find its training rounds and check there are enough.**
Training = every round **strictly before** (test start − 7 days). A fold is kept only if that
cutoff is at least 7 days (`min_train_days`) after the first round (Dec 1):

| period | test starts | cutoff (test start − 7 days) | training time (cutoff − Dec 1) | kept? |
|---|---|---|---|---|
| 4 | Dec 1 | Nov 24 | −7 days | no |
| 3 | Dec 4 | Nov 27 | −4 days | no |
| 2 | Dec 11 | Dec 4 | 3 days | no (under 7) |
| 1 | Dec 18 | Dec 11 | 10 days | **yes → fold 1** |
| 0 | Dec 25 | Dec 18 | 17 days | **yes → fold 2** |

### 3.3 What each fold contains

| rounds | checks | fold 1 | fold 2 |
|---|---|---|---|
| Dec 1–3 | 54 | train | train |
| Dec 4–10 | 126 | train | train |
| Dec 11–17 | 126 | gap (left out) | train |
| Dec 18–24 | 126 | **test** | gap (left out) |
| Dec 25–31 | 126 | after the test (left out) | **test** |
| Jan 1–7 | 126 | no answer yet (left out) | no answer yet (left out) |

- **Fold 1** trains on 180 checks (44 Waits) and tests on 126 (12 Waits).
- **Fold 2** trains on 306 checks (72 Waits) and tests on 126 (27 Waits).

The training grows by a week each fold (an "expanding window"), as it would for a model that
is retrained every week on everything it has.

**Why the gap: the Dec 11 round in fold 1.** A Dec 11 check's answer is made from the prices
of Dec 12 to Dec 18 04:00. Dec 18 is the first day of the test week. A model really trained on
Dec 18 could not know those prices yet, so Dec 11 can't be in training. That's also why the
rule is **strictly before** the cutoff: Dec 11 04:00 is exactly 7 days before the test, and rule
3 counts a price exactly 7 days later. Every round from Dec 11 to Dec 17 has the same problem,
so they're all left out.

**In the real run:** rounds come at irregular times, 2–3 a day. Data to Dec 28 gives **4 folds**:

| fold | train rounds | train checks | test week | test rounds | test checks |
|---|---|---|---|---|---|
| 1 | 38 | 25,097 | Nov 23 – Nov 29 | 16 | 10,454 |
| 2 | 56 | 37,967 | Nov 30 – Dec 6 | 13 | 9,657 |
| 3 | 72 | 48,321 | Dec 7 – Dec 14 | 12 | 9,794 |
| 4 | 86 | 59,141 | Dec 14 – Dec 21 | 20 | 12,905 |

Each new round of data moves the newest round forward, so the test weeks shift a little every
time you rerun the cell.

---

## 4. `folds_summary(folds)`: one line per fold

It only counts and reads dates; nothing is calculated from the prices. On the toy season:

| fold | train_rounds | train_rows | train_last | gap | test_first | test_last | test_rounds | test_rows |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 180 | Dec 10 04:00 | 8 days | Dec 18 04:00 | Dec 24 04:00 | 7 | 126 |
| 2 | 17 | 306 | Dec 17 04:00 | 8 days | Dec 25 04:00 | Dec 31 04:00 | 7 | 126 |

| column | how it's calculated | what it means |
|---|---|---|
| `train_rounds`, `train_rows` | distinct rounds and rows in the fold's train | how much the model learns from |
| `train_last` | the last training round (training always starts at the first round, so the start isn't shown) | where training stops |
| `gap` | test_first − train_last | the purge; always more than 7 days. It's 8 here because rounds are a day apart, and about 7 days and a few hours on real data |
| `test_first`, `test_last` | first and last test round | the test week |
| `test_rounds`, `test_rows` | distinct rounds and rows in the test | how many checks the grades are based on |

For a fuller picture of one fold, including the rows it leaves out, use
`split_summary(table, *folds[0])`.

---

## 5. `evaluate_buy_wait`: train, score and grade every method on every fold

### 5.1 What happens inside, for each fold

Here is fold 2 of the toy season:

| step | code | result for toy fold 2 |
|---|---|---|
| 1 | `is_wait(train)` | checks every training row has an answer (it raises an error if one doesn't). 306 rows, 72 Waits |
| 2 | `y_test = is_wait(test)` | the test answers as True (Wait) / False (Buy), **kept aside for grading**. 126 answers, 27 Waits |
| 3 | `test.drop(columns=TARGET_COLUMNS)` | the test rows **without** the 5 answer columns, so no method can peek |
| 4 | `method(train, answers_hidden)` | each of the 4 methods returns **one Wait score per test check** (126 scores). Higher = more likely Wait |
| 5 | `score_wait(y_test, scores)` | compares the scores with the hidden answers and returns 6 grades: one line of `results` |

Steps 4–5 run for every method, and the whole loop runs for every fold. So the toy gives 2 folds
× 4 methods = **8 lines**, and the real data 4 × 4 = 16. The two models are **trained again
from scratch in every fold**, on that fold's training rows only.

### 5.2 The 4 methods on 10 test checks

These are 10 of fold 2's test checks: the round of **Dec 25**, the 6 CUN trips and 4 of the LON trips.

| check | price | price_vs_route_avg_30d | what happened next | answer | always Buy | route price rule | Logistic Regression | Random Forest |
|---|---|---|---|---|---|---|---|---|
| CUN Feb 01 | 342 | 0.967 | never lower | Buy | 0 | 0.967 | 0.344 | 0.263 |
| CUN Feb 03 | 355 | 1.003 | never lower | Buy | 0 | 1.003 | 0.379 | 0.233 |
| CUN Feb 05 | 376 | 1.063 | never lower | Buy | 0 | 1.063 | 0.195 | 0.275 |
| CUN Feb 07 | 296 | 0.837 | never lower | Buy | 0 | 0.837 | 0.063 | 0.144 |
| **CUN Feb 09** | 388 | 1.097 | 371 on Dec 27, **348** on Dec 31 (−10.3%) | **Wait** | 0 | 1.097 | 0.149 | **0.334** |
| **CUN Feb 11** | 377 | 1.066 | fell to **343** (−9.0%) | **Wait** | 0 | 1.066 | 0.196 | 0.289 |
| LON Feb 01 | 856 | 0.941 | never lower | Buy | 0 | 0.941 | 0.056 | 0.247 |
| LON Feb 03 | 931 | 1.023 | never lower | Buy | 0 | 1.023 | 0.236 | 0.262 |
| **LON Feb 05** | 928 | 1.020 | up to 965, then **865** on Dec 31 (−6.8%) | **Wait** | 0 | 1.020 | 0.455 | 0.229 |
| LON Feb 07 | 1027 | **1.129** | 984 on Dec 28 (−4.2%) | Buy | 0 | **1.129** | **0.693** | 0.291 |

How each method makes its score:

| method | how the score is made | what it learned in fold 2 |
|---|---|---|
| **always Buy** | 0 for every check | nothing. It's the floor every other method must beat |
| **route price rule** | the check's `price_vs_route_avg_30d` (1.0 if empty). No training | nothing. One column, read as "dear for its route = likely to fall" |
| **Logistic Regression** | the 75 linear columns are scaled (each becomes "standard deviations from the training average"), then p(Wait) = 1 ÷ (1 + e^−(b + w₁x₁ + w₂x₂ + …)). Training picks the weights w and the intercept b | b = −1.71, so an average check gets p = 0.15. `price_vs_route_avg_30d` got weight +1.39: one std dearer multiplies the odds of Wait by e^1.39 = 4. But weekday columns got weights just as big, from −1.13 (`departure_day_Tue`) to +1.40 (`return_day_Tue`) (see below) |
| **Random Forest** | 300 trees, each grown on a random resample of the 306 training checks, asking yes/no questions until a leaf holds at least 20 checks (`min_samples_leaf=20`). A check's score is the average, over the 300 trees, of the share of Waits in the leaf it lands in | relied most on `price_vs_route_avg_30d` (31% of the forest's feature importance), `price_vs_route_min_30d` (24%) and `days_until_departure` (10%) |

Things to notice:
- **LON Feb 07 is the dearest for its route,** so the rule ranks it first. It did fall, but only
  4.2%, which isn't more than 5%, so it's a Buy. The rule's direction was right, but the drop
  was too small.
- **Logistic Regression learned something false.** I built no weekday effect into the toy
  prices, yet it gave weekday columns weights as large as the price column's. Each trip has one
  departure date, so a weekday column picks out the same few trips, and the model memorised
  which of those trips were often Wait in training. CUN Feb 09 shows the cost. Being dear for
  its route pushed its score up (+2.79 inside the sum b + w₁x₁ + …), but "departs on a Tuesday"
  pulled it down by almost as much (−2.53). So this real Wait ended up 8th of the 10. With 75
  columns and only 306 training rows, memorising like this is easy.
- **Random Forest's scores sit close together (0.14–0.33),** near the training Wait share (72 ÷
  306 = 24%), because each leaf averages at least 20 checks. Only their **order** matters for
  the grades below.

### 5.3 The grades, worked out on the 10 checks

3 of the 10 checks are Waits. Each method's checks are sorted from highest score to lowest:

| rank | route price rule | answer | Random Forest | answer | Logistic Regression | answer |
|---|---|---|---|---|---|---|
| 1 | LON Feb 07 (1.129) | Buy | **CUN Feb 09 (0.334)** | **Wait** | LON Feb 07 (0.693) | Buy |
| 2 | **CUN Feb 09 (1.097)** | **Wait** | LON Feb 07 (0.291) | Buy | **LON Feb 05 (0.455)** | **Wait** |
| 3 | **CUN Feb 11 (1.066)** | **Wait** | **CUN Feb 11 (0.289)** | **Wait** | CUN Feb 03 (0.379) | Buy |
| 4 | CUN Feb 05 (1.063) | Buy | CUN Feb 05 (0.275) | Buy | CUN Feb 01 (0.344) | Buy |
| 5 | LON Feb 03 (1.023) | Buy | CUN Feb 01 (0.263) | Buy | LON Feb 03 (0.236) | Buy |
| 6 | **LON Feb 05 (1.020)** | **Wait** | LON Feb 03 (0.262) | Buy | **CUN Feb 11 (0.196)** | **Wait** |
| 7 | CUN Feb 03 (1.003) | Buy | LON Feb 01 (0.247) | Buy | CUN Feb 05 (0.195) | Buy |
| 8 | CUN Feb 01 (0.967) | Buy | CUN Feb 03 (0.233) | Buy | **CUN Feb 09 (0.149)** | **Wait** |
| 9 | LON Feb 01 (0.941) | Buy | **LON Feb 05 (0.229)** | **Wait** | CUN Feb 07 (0.063) | Buy |
| 10 | CUN Feb 07 (0.837) | Buy | CUN Feb 07 (0.144) | Buy | LON Feb 01 (0.056) | Buy |

**`wait_share`:** the share of checks that really were Wait = 3 ÷ 10 = **0.30**. It's the same
for every method, because it only depends on the answers.

**`pr_auc` (average precision), the main grade:** walk down the list and, **at each Wait**, ask
"of the checks so far, what share were Waits?" Then average those shares.

| method | Waits found at ranks | share of Waits so far, at each Wait | pr_auc |
|---|---|---|---|
| route price rule | 2, 3, 6 | 1/2, 2/3, 3/6 | (0.500 + 0.667 + 0.500) ÷ 3 = **0.556** |
| Random Forest | 1, 3, 9 | 1/1, 2/3, 3/9 | (1.000 + 0.667 + 0.333) ÷ 3 = **0.667** |
| Logistic Regression | 2, 6, 8 | 1/2, 2/6, 3/8 | (0.500 + 0.333 + 0.375) ÷ 3 = **0.403** |
| always Buy | all tied | the whole list at once: 3/10 | **0.300** |

If every Wait were at the top, pr_auc would be 1. With all scores tied (always Buy), it's just
the Wait share. That's why the **Wait share is the score to beat**.

**`lift`:** pr_auc ÷ wait_share, or how many times better than guessing. Random Forest: 0.667 ÷
0.30 = **2.22**. Rule: 0.556 ÷ 0.30 = **1.85**. Logistic Regression: **1.34**. Always Buy: **1.00**.

**`roc_auc`:** take every (Wait, Buy) pair (3 × 7 = 21 pairs). It's the share of pairs where the
Wait got the higher score, with ties counting half. 0.5 = guessing.

| method | pairs the Wait wins (CUN Feb 09 + CUN Feb 11 + LON Feb 05) | roc_auc |
|---|---|---|
| route price rule | 6 + 6 + 4 = 16 | 16 ÷ 21 = **0.762** |
| Random Forest | 7 + 6 + 1 = 14 | 14 ÷ 21 = **0.667** |
| Logistic Regression | 2 + 3 + 6 = 11 | 11 ÷ 21 = **0.524** |
| always Buy | every pair tied: 21 × ½ | **0.500** |

**`precision_top` and `recall_top`:** take the top 10% of checks, rounded up: ceil(0.10 × 10) =
**1 check**. Checks tied with the last one are all included.
- `precision_top` = the share of those top checks that were Wait.
- `recall_top` = the share of all Waits that are in the top.

| method | top 1 | precision_top | recall_top |
|---|---|---|---|
| route price rule | LON Feb 07, a Buy | **0** | **0** (0 of 3) |
| Random Forest | CUN Feb 09, a Wait | **1.0** | **0.333** (1 of 3) |
| Logistic Regression | LON Feb 07, a Buy | **0** | **0** |
| always Buy | every score tied, so there's no top | empty (NaN) | empty (NaN) |

These two grades answer the question an alert asks: "if we flag only the checks we're surest
about, how many are right, and how many Waits do we catch?"

Things to notice:
- **The grades can disagree.** The rule beats Random Forest on roc_auc (0.762 against 0.667)
  but loses on pr_auc. roc_auc counts all pairs equally. pr_auc cares most about the **top**
  of the list, which is where alerts come from. That's why pr_auc is the main grade.
- **10 checks are far too few to judge.** On these 10, Random Forest is best and Logistic
  Regression worst. On the full test week of 126 checks (below), Logistic Regression comes out
  slightly ahead of Random Forest on pr_auc.

### 5.4 `results`: the same grades on every full test week

`evaluate_buy_wait` does exactly the above on all 126 checks of each test week (so the top 10%
is ceil(12.6) = 13 checks), plus the fold's dates and size:

| method | fold | test_first | test_last | test_rows | wait_share | pr_auc | lift | roc_auc | precision_top | recall_top |
|---|---|---|---|---|---|---|---|---|---|---|
| always Buy | 1 | Dec 18 | Dec 24 | 126 | 0.095 | 0.095 | 1.00 | 0.500 | – | – |
| route price rule | 1 | Dec 18 | Dec 24 | 126 | 0.095 | 0.178 | 1.87 | 0.725 | 0.077 | 0.083 |
| Logistic Regression | 1 | Dec 18 | Dec 24 | 126 | 0.095 | 0.193 | 2.03 | 0.746 | 0.154 | 0.167 |
| Random Forest | 1 | Dec 18 | Dec 24 | 126 | 0.095 | **0.351** | 3.68 | 0.779 | 0.231 | 0.250 |
| always Buy | 2 | Dec 25 | Dec 31 | 126 | 0.214 | 0.214 | 1.00 | 0.500 | – | – |
| route price rule | 2 | Dec 25 | Dec 31 | 126 | 0.214 | 0.445 | 2.08 | 0.810 | 0.385 | 0.185 |
| Logistic Regression | 2 | Dec 25 | Dec 31 | 126 | 0.214 | **0.540** | 2.52 | 0.628 | 0.692 | 0.333 |
| Random Forest | 2 | Dec 25 | Dec 31 | 126 | 0.214 | 0.528 | 2.47 | 0.836 | 0.500 | 0.259 |

These toy numbers say nothing about which method is better on real flights: the prices were
made up. They're here so you can see what each column holds.

**In the real run (data to Dec 28):**
- **Wait shares:** the 4 test weeks have 7.3%, 8.0%, 9.2% and 10.3% Waits.
- **Random Forest:** pr_auc 0.163, 0.145, 0.178 and 0.241, which is lift 1.8–2.3. Of its top
  10% of checks, 20–30% are Waits (precision_top), and it catches 25–29% of all Waits
  (recall_top).

---

## 6. `compare_methods(results)`: one line per method

`compare_methods` turns `results` into one line per method:
- one column per fold with that week's **pr_auc**;
- their average (`mean`);
- in how many folds the method's pr_auc was **higher** than each rule's ("2/2" = both weeks).

Toy season:

| method | fold 1 | fold 2 | mean | beats always Buy | beats route price rule |
|---|---|---|---|---|---|
| always Buy | 0.095 | 0.214 | 0.155 | 0/2 | 0/2 |
| route price rule | 0.178 | 0.445 | 0.312 | 2/2 | 0/2 |
| Logistic Regression | 0.193 | 0.540 | 0.367 | 2/2 | 2/2 |
| Random Forest | 0.351 | 0.528 | 0.439 | 2/2 | 2/2 |

**In the real run (data to Dec 28):**

| method | fold 1 | fold 2 | fold 3 | fold 4 | mean | beats always Buy | beats route price rule |
|---|---|---|---|---|---|---|---|
| always Buy | 0.073 | 0.080 | 0.092 | 0.103 | 0.087 | 0/4 | 0/4 |
| route price rule | 0.096 | 0.116 | 0.151 | 0.154 | 0.129 | 4/4 | 0/4 |
| Logistic Regression | 0.156 | 0.117 | 0.134 | 0.222 | 0.157 | 4/4 | 3/4 |
| Random Forest | 0.163 | 0.145 | 0.178 | 0.241 | 0.182 | 4/4 | **4/4** |

How to read it:
- **The keep rule** (from `supervised.py`): keep a model only if it beats always Buy in
  **every** week, and ideally the route price rule too. Random Forest is the only method that
  beats both in all 4 weeks.
- **Look at every fold, not only the mean.** The weeks differ (always Buy alone goes from
  0.073 to 0.103, because the Wait share changes), and the "beats" columns show whether a win
  holds up week after week.
