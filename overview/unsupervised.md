# Phase 1 (unsupervised), step by step on tiny data

This walks through the three Phase 1 models in `src/ml/unsupervised.py` (K-Means, Isolation
Forest and DBSCAN) on about 10 made-up datapoints each. For every step it shows which new
columns appear, how each one is calculated, and what it means.

Every number below was produced by running the real functions from `unsupervised.py` on this
made-up data, not worked out by hand. A few settings were lowered so they work on 10 points;
those are listed in each section under "In the real run".

| model | one datapoint is | inputs | new columns it adds | what it's used for |
|---|---|---|---|---|
| (shared step) `add_price_history` | one check (a trip in one round) | price, the trip's past prices, the route's prices this round | `prev_price`, `log_chg_prev`, `trip_median_7d`, `log_vs_trip_7d`, `route_median`, `log_vs_route` | inputs for all three models |
| K-Means | one **route** | `change_rate`, `move_size`, `volatility` | `cluster`, `cluster_name` (stable / volatile) | a feature for later models: how jumpy the route's prices are |
| Isolation Forest | one **check** | `log_vs_trip_7d`, `log_chg_prev`, `log_vs_route` | `anomaly_score`, `is_anomaly`, `kind`, `drop_alert`, `fresh_drop` | deal alerts: an unusual price drop |
| DBSCAN | one **trip** (all its checks together) | `rel_level`, `volatility`, `change_rate`, `total_change`, `max_drop` | `dbscan_label`, `is_outlier` | a warning: this trip behaves unlike the others |

### A note on logs

Most columns use `log(new / old)` instead of a percentage. For small changes it's almost the
same number: `log(360 / 400) = -0.105`, about -10%. Logs are used because they are symmetric
(a rise and the fall back cancel out exactly) and add up over several steps. To turn a log back
into a percentage, the code uses `expm1(x) = e^x - 1`: `expm1(-0.105) = -0.10` = -10%.

---

## 0. The toy data

One route, **YTO → CUN one-way**, with 2 trips (flights departing Jan 10 and Jan 17), checked
once a day from Dec 1 to Dec 5. That gives 10 checks:

| trip | Dec 1 | Dec 2 | Dec 3 | Dec 4 | Dec 5 |
|---|---|---|---|---|---|
| T1 (departs Jan 10) | $400 | $400 | $360 | $360 | $380 |
| T2 (departs Jan 17) | $300 | $300 | $300 | $330 | $330 |

T1 drops 10% on Dec 3, then partly recovers. T2 rises 10% on Dec 4.

---

## 1. Shared step: `add_price_history`

This adds 6 columns to every check. Each one compares the check's price with something else.

| trip | round | price | prev_price | log_chg_prev | trip_median_7d | log_vs_trip_7d | route_median | log_vs_route |
|---|---|---|---|---|---|---|---|---|
| T1 | Dec 1 | 400 | – | – | – | – | 350 | 0.134 |
| T1 | Dec 2 | 400 | 400 | 0.000 | 400 | 0.000 | 350 | 0.134 |
| T1 | Dec 3 | 360 | 400 | **−0.105** | 400 | **−0.105** | 330 | 0.087 |
| T1 | Dec 4 | 360 | 360 | 0.000 | 400 | −0.105 | 345 | 0.043 |
| T1 | Dec 5 | 380 | 360 | 0.054 | 380 | 0.000 | 355 | 0.068 |
| T2 | Dec 1 | 300 | – | – | – | – | 350 | −0.154 |
| T2 | Dec 2 | 300 | 300 | 0.000 | 300 | 0.000 | 350 | −0.154 |
| T2 | Dec 3 | 300 | 300 | 0.000 | 300 | 0.000 | 330 | −0.095 |
| T2 | Dec 4 | 330 | 300 | **0.095** | 300 | **0.095** | 345 | −0.045 |
| T2 | Dec 5 | 330 | 330 | 0.000 | 300 | 0.095 | 355 | −0.073 |

| column | how it's calculated | what it means | example (T1, Dec 3) |
|---|---|---|---|
| `prev_price` | the same trip's price in the round before | what it cost last time | $400 (Dec 2) |
| `log_chg_prev` | log(price / prev_price) | how much the price just moved | log(360/400) = −0.105 → fell 10% |
| `trip_median_7d` | median of the same trip's prices over the past 7 days, **not counting this round** | the trip's usual recent price | median(400, 400) = 400 |
| `log_vs_trip_7d` | log(price / trip_median_7d) | is it cheap or dear compared with its own recent prices? | log(360/400) = −0.105 → 10% below usual |
| `route_median` | median price of all the route's trips **in this same round** | what the route costs today | median(360, 300) = 330 |
| `log_vs_route` | log(price / route_median) | is this trip cheap or dear compared with the route today? | log(360/330) = 0.087 → 9% above |

Things to notice:
- **The first check of a trip has no history,** so its `prev_` and `trip_` columns are empty.
- **T1 on Dec 4:** the price didn't move (`log_chg_prev` = 0), but it's still 10% below its
  usual price (`log_vs_trip_7d` = −0.105). One column says "it just moved", the other says
  "it's low compared with usual". Both matter later.
- **T1 on Dec 5:** its usual price is now median(400, 400, 360, 360) = $380, so $380 counts
  as normal again.

---

## 2. K-Means: is the route stable or volatile?

K-Means works on **routes**, not checks. First every route is summarised into one row
(`route_behaviour`), then the routes are grouped (`cluster_routes`).

### 2.1 The 10 routes

Each route has 2 trips, with prices for Dec 1 → Dec 5. CUN is the route from section 0.

| route | trip departing Jan 10 | trip departing Jan 17 |
|---|---|---|
| CUN-OW | 400 → 400 → 360 → 360 → 380 | 300 → 300 → 300 → 330 → 330 |
| LON-RT | 900 (never changes) | 950 (never changes) |
| PAR-RT | 800 → 800 → 800 → 820 → 820 | 850 (never changes) |
| MIA-OW | 250 (never changes) | 270 → 270 → 265 → 265 → 265 |
| NYC-RT | 350 (never changes) | 380 (never changes) |
| TYO-RT | 1500 → 1300 → 1650 → 1400 → 1700 | 1600 → 1600 → 1350 → 1700 → 1500 |
| LAX-OW | 300 → 260 → 310 → 250 → 320 | 280 → 330 → 270 → 320 → 260 |
| HKG-OW | 900 → 900 → 700 → 700 → 950 | 850 → 850 → 850 → 650 → 650 |
| DEL-RT | 1100 → 1050 → 1120 → 1080 → 1150 | 1000 → 1060 → 990 → 1050 → 1010 |
| YVR-OW | 200 → 210 → 200 → 215 → 205 | 190 → 200 → 195 → 205 → 190 |

### 2.2 `route_behaviour`: one row per route

A **step** is one trip going from one round to the next. Each route has 2 trips × 4 steps =
8 steps.

| column | how it's calculated | what it means |
|---|---|---|
| `n_trips`, `median_price`, `n_steps` | counts and the median price | how much data the route has; not used for grouping |
| **`change_rate`** | steps where the price changed ÷ all steps | **how often** the price moves |
| **`move_size`** | median size of the moves, counting only steps that changed, as a % | **how big** a typical move is |
| **`volatility`** | for each trip: std of its log prices; then the average over the route's trips | **how much** prices swing overall (often × big) |
| `trend_pct_per_day` | sum of all log changes ÷ days, as a % | which way prices drift; **kept out of K-Means** |
| `date_spread` | each round: std ÷ mean of the trips' prices; then the median over rounds | how much flight dates differ in price; **kept out of K-Means** |

**Worked example: CUN-OW**

- **`change_rate`:** the 8 steps are T1: 400→400 (no), 400→360 (**yes**), 360→360 (no), 360→380 (**yes**);
  T2: no, no, 300→330 (**yes**), no. So 3 changes ÷ 8 steps = **0.375**.
- **`move_size`:** the 3 moves are |−0.105|, 0.054 and 0.095. Their median is 0.095, and
  expm1(0.095) = **0.100**, so a typical move is 10%.
- **`volatility`:** the std of T1's log prices (5.992, 5.992, 5.886, 5.886, 5.940) is 0.0527, and
  T2's is 0.0522. Their average is **0.0524**.
- **`trend_pct_per_day`:** the log changes add up to −0.105 + 0.054 + 0.095 = 0.044 over 8
  trip-days. 0.044 ÷ 8 = 0.0055, so **+0.55% a day**.
- **`date_spread`:** on Dec 1, the std of (400, 300) is 70.7 and the mean is 350, giving 0.202.
  The 5 rounds give 0.202, 0.202, 0.129, 0.062 and 0.100, so the median is **0.129**.

**All 10 routes** (bold = the 3 columns K-Means uses):

| route | n_steps | **change_rate** | **move_size** | **volatility** | trend_pct_per_day | date_spread |
|---|---|---|---|---|---|---|
| CUN-OW | 8 | 0.375 | 0.100 | 0.052 | +0.55% | 0.129 |
| DEL-RT | 8 | 1.000 | 0.060 | 0.033 | +0.68% | 0.067 |
| HKG-OW | 8 | 0.375 | 0.308 | 0.148 | −2.64% | 0.052 |
| LAX-OW | 8 | 1.000 | 0.207 | 0.108 | −0.12% | 0.146 |
| LON-RT | 8 | 0.000 | 0.000 | 0.000 | 0.00% | 0.038 |
| MIA-OW | 8 | 0.125 | 0.019 | 0.005 | −0.23% | 0.041 |
| NYC-RT | 8 | 0.000 | 0.000 | 0.000 | 0.00% | 0.058 |
| PAR-RT | 8 | 0.125 | 0.025 | 0.007 | +0.31% | 0.043 |
| TYO-RT | 8 | 0.875 | 0.185 | 0.100 | +0.76% | 0.137 |
| YVR-OW | 8 | 1.000 | 0.051 | 0.032 | +0.31% | 0.035 |

A route whose prices never change gets `move_size` = 0 (LON, NYC).

### 2.3 Scaling: putting the 3 columns on the same scale

K-Means measures **distances** between routes. `change_rate` runs from 0 to 1, while
`volatility` only runs from 0 to 0.15. Without scaling, `change_rate` would decide almost
everything. So each column becomes a **z-score**:

```
z = (value − column average) ÷ column std
```

| | change_rate | move_size | volatility |
|---|---|---|---|
| average over the 10 routes | 0.4875 | 0.0955 | 0.0485 |
| std | 0.4125 | 0.0989 | 0.0499 |

For example, CUN's change_rate z-score is (0.375 − 0.4875) ÷ 0.4125 = **−0.273**: a little less
often than the average route. A z-score of 0 means "average", +1 means "one std above average".

### 2.4 K-Means with K = 2

1. Start with 2 centres (points in the 3-column space): routes picked at random, but spread
   apart (scikit-learn's "k-means++" start).
2. **Assign** each route to its nearest centre.
3. **Move** each centre to the average of its routes.
4. Repeat steps 2–3 until nothing changes.
5. Do all of this 20 times from different random starts (`n_init=20`) and keep the run with the
   smallest total squared distance to the centres (the inertia).

The final centres, in z-scores (change_rate, move_size, volatility):
- centre 0: (−0.27, −0.60, −0.60), so below average on all three
- centre 1: (+0.64, +1.39, +1.40), so above average on all three

| route | change_rate z | move_size z | volatility z | distance to centre 0 | distance to centre 1 | **cluster** | **cluster_name** |
|---|---|---|---|---|---|---|---|
| CUN-OW | −0.27 | 0.05 | 0.08 | **0.94** | 2.10 | 0 | stable |
| DEL-RT | 1.24 | −0.36 | −0.32 | **1.56** | 2.53 | 0 | stable |
| HKG-OW | −0.27 | 2.15 | 2.00 | 3.78 | **1.32** | 1 | volatile |
| LAX-OW | 1.24 | 1.13 | 1.19 | 2.91 | **0.70** | 1 | volatile |
| LON-RT | −1.18 | −0.97 | −0.97 | **1.05** | 3.81 | 0 | stable |
| MIA-OW | −0.88 | −0.77 | −0.87 | **0.69** | 3.49 | 0 | stable |
| NYC-RT | −1.18 | −0.97 | −0.97 | **1.05** | 3.81 | 0 | stable |
| PAR-RT | −0.88 | −0.71 | −0.84 | **0.66** | 3.43 | 0 | stable |
| TYO-RT | 0.94 | 0.91 | 1.03 | 2.53 | **0.69** | 1 | volatile |
| YVR-OW | 1.24 | −0.45 | −0.32 | **1.55** | 2.60 | 0 | stable |

**Naming the groups:** K-Means numbers its groups in no fixed order, so the code names them from
the values. It averages the 3 z-scores of each group, and the lower group becomes **"stable"**,
the higher one **"volatile"**.

Things to notice:
- **DEL-RT and YVR-OW change in every round** (change_rate = 1.0, the highest) but still land in
  "stable". Their moves are small (5–6%), so on 2 of the 3 columns they're below average. K-Means
  weighs all 3 columns together.
- **HKG-OW moves rarely** (change_rate 0.375) but by 31% when it does, so it's "volatile".
- On the real data the routes don't form clearly separate groups. K-Means cuts one calm-to-jumpy
  scale in two, so routes near the cut can switch groups as data comes in.

**In the real run:** a route needs at least 50 steps to be grouped (`min_steps=50`; here 1, so all
10 routes count). Routes with fewer get `cluster = −1` and the name `too_little_data`.

---

## 3. Isolation Forest: is this price move unusual?

This works on **checks**. Here, the 10 CUN checks from section 1.

### 3.1 Inputs

The 3 columns from section 1: `log_vs_trip_7d`, `log_chg_prev` and `log_vs_route`. The empty
cells of a trip's first check become 0: no earlier price means no evidence of a change.

### 3.2 How it scores a check

The forest builds 300 random trees. Each tree keeps splitting the checks with random cuts
("is `log_chg_prev` below −0.05?") until every check sits alone. **An unusual check gets isolated
after only a few cuts. A normal one, surrounded by similar checks, needs many.**

For example, a cut on `log_chg_prev` at −0.05 leaves **T1 on Dec 3 alone** on one side right away,
because no other check fell that much. T1 on Dec 4 has the same −0.105 in `log_vs_trip_7d`, but
its `log_chg_prev` is 0 like most checks, so it takes more cuts to isolate.

The average number of cuts over the 300 trees becomes the score:

| column | how it's calculated | what it means |
|---|---|---|
| (raw score) | `score_samples`: about −0.4 to −0.5 for normal checks, closer to −1 for unusual ones | lower = isolated faster = more unusual |
| `anomaly_score` | raw score − a cut-off. The cut-off is set so that `contamination` (5%) of the training checks fall below it. Here: −0.607 | **below 0 = flagged** |
| `is_anomaly` | anomaly_score < 0 | the forest flags this check |

### 3.3 Turning a flag into an alert

The forest flags anything unusual: big rises as well as big drops. These columns say which way
the price moved:

| column | how it's calculated | what it means |
|---|---|---|
| `kind` | `drop` if below its own recent prices (`log_vs_trip_7d` < 0), `rise` if above. If neither: `cheap_for_route` or `dear_for_route` by `log_vs_route` | which way the price is unusual |
| `drop_alert` | is_anomaly **and** kind = drop | the only flags worth alerting on |
| `fresh_drop` | drop_alert **and** the price fell since the last round (`log_chg_prev` < 0) | the drop is new, not one from earlier in the week |
| `pct_vs_trip_7d`, `pct_vs_route` | expm1 of the two log columns | the same comparisons as %, for the alert text |

| trip | round | price | log_vs_trip_7d | log_chg_prev | log_vs_route | raw score | **anomaly_score** | **is_anomaly** | **kind** | **drop_alert** | **fresh_drop** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | Dec 1 | 400 | 0 | 0 | 0.134 | −0.430 | 0.177 | no | dear_for_route | no | no |
| T1 | Dec 2 | 400 | 0.000 | 0.000 | 0.134 | −0.430 | 0.177 | no | dear_for_route | no | no |
| T1 | Dec 3 | 360 | −0.105 | −0.105 | 0.087 | **−0.614** | **−0.007** | **yes** | drop | **yes** | **yes** |
| T1 | Dec 4 | 360 | −0.105 | 0.000 | 0.043 | −0.525 | 0.082 | no | drop | no | no |
| T1 | Dec 5 | 380 | 0.000 | 0.054 | 0.068 | −0.504 | 0.103 | no | dear_for_route | no | no |
| T2 | Dec 1 | 300 | 0 | 0 | −0.154 | −0.422 | 0.185 | no | cheap_for_route | no | no |
| T2 | Dec 2 | 300 | 0.000 | 0.000 | −0.154 | −0.422 | 0.185 | no | cheap_for_route | no | no |
| T2 | Dec 3 | 300 | 0.000 | 0.000 | −0.095 | −0.419 | 0.188 | no | cheap_for_route | no | no |
| T2 | Dec 4 | 330 | 0.095 | 0.095 | −0.045 | −0.598 | 0.009 | no | rise | no | no |
| T2 | Dec 5 | 330 | 0.095 | 0.000 | −0.073 | −0.505 | 0.101 | no | rise | no | no |

Things to notice:
- **T1 on Dec 3** is the only flag: a 10% drop that just happened. That makes it a `drop_alert`
  and a `fresh_drop`, so it's alert-worthy.
- **T1 on Dec 4** is still 10% below usual (`kind` = drop), but nothing new happened. It isn't
  flagged, and it wouldn't be a fresh drop even if it were.
- **T2 on Dec 4** (a 10% rise) almost got flagged (0.009). If it had been, `kind` = rise would
  have kept it from becoming an alert.

**In the real run:** the forest is trained on all rounds before the newest one, then scores every
check. With 5% contamination, about 5% of checks are flagged, and only the `drop_alert` /
`fresh_drop` ones matter.

---

## 4. DBSCAN: does this trip behave unlike the others?

This works on **trips**: each trip's whole price history becomes one row.

### 4.1 The 10 trips

One route, **YTO → LON one-way**, with 10 trips checked Dec 1 → Dec 5. On every one of
these days, the route's median price is about $700.

| trip | Dec 1 | Dec 2 | Dec 3 | Dec 4 | Dec 5 |
|---|---|---|---|---|---|
| D1 (Jan 5) | 700 | 700 | 700 | 700 | 700 |
| D2 (Jan 6) | 680 | 680 | 690 | 690 | 690 |
| D3 (Jan 7) | 720 | 720 | 720 | 710 | 710 |
| D4 (Jan 8) | 700 | 705 | 705 | 705 | 700 |
| D5 (Jan 9) | 690 | 690 | 690 | 690 | 700 |
| D6 (Jan 10) | 710 | 710 | 700 | 700 | 700 |
| D7 (Jan 11) | 730 | 730 | 730 | 730 | 730 |
| D8 (Jan 12) | 695 | 695 | 695 | 700 | 700 |
| **D9 (Dec 24)** | 1400 | 1400 | 900 | 1500 | 1600 |
| **D10 (Jan 13)** | 600 | 600 | 600 | 600 | 600 |

D9 is a Christmas-Eve flight: twice the usual price, and it swings wildly. D10 is just cheap and
never moves.

### 4.2 `trip_behaviour`: one row per trip

| column | how it's calculated | what it means | D9 |
|---|---|---|---|
| `rel_level` | median of the trip's `log_vs_route` | is the trip usually cheap (< 0) or dear (> 0) for its route? | median of log(1400/700), …, log(1600/700) = **0.693**, about 2× |
| `volatility` | std of the trip's log prices | how much it swings | **0.227** |
| `change_rate` | steps where the price changed ÷ all steps | how often it moves | 3 of 4 = **0.75** |
| `total_change` | log(last price / first price) | where it ended compared with where it started | log(1600/1400) = **0.134** |
| `max_drop` | the biggest single fall, as a positive log | its worst drop | −log(900/1400) = **0.442** |

The table also keeps `n_rounds`, `first_price`, `last_price`, `min_price` and `max_price` for
reading. They aren't inputs.

| trip | rel_level | volatility | change_rate | total_change | max_drop |
|---|---|---|---|---|---|
| D1 | 0.000 | 0.000 | 0.00 | 0.000 | 0.000 |
| D2 | −0.014 | 0.008 | 0.25 | 0.015 | 0.000 |
| D3 | 0.025 | 0.008 | 0.25 | −0.014 | 0.014 |
| D4 | 0.004 | 0.004 | 0.50 | 0.000 | 0.007 |
| D5 | −0.014 | 0.006 | 0.25 | 0.014 | 0.000 |
| D6 | 0.000 | 0.008 | 0.25 | −0.014 | 0.014 |
| D7 | 0.042 | 0.000 | 0.00 | 0.000 | 0.000 |
| D8 | −0.007 | 0.004 | 0.25 | 0.007 | 0.000 |
| **D9** | **0.693** | **0.227** | **0.75** | **0.134** | **0.442** |
| D10 | −0.154 | 0.000 | 0.00 | 0.000 | 0.000 |

### 4.3 How DBSCAN decides

1. **Scale** the 5 columns to z-scores, as in K-Means, so distances are fair.
2. **Choose `eps`,** the neighbourhood radius. For each trip, measure the distance to its 2nd-nearest
   other trip (`min_samples` = 3, counting the trip itself). Sort those distances:

   0.18, 0.20, 0.20, 0.54, 0.55, 0.71, 0.90, 0.90, **1.17**, 6.79

   They rise slowly, then jump. The code picks the **knee**, the point just before the jump:
   **eps = 1.17**.
3. **Count neighbours:** how many trips (itself included) are within eps of each trip.
4. **Core trip:** at least `min_samples` (3) trips in its neighbourhood.
5. **Clusters:** core trips within eps of each other join the same cluster. A non-core trip within
   eps of a core trip joins that cluster too. Everything else is **noise: label −1 = outlier**.

| trip | distance to 2nd-nearest | trips within eps (itself included) | core? | **dbscan_label** | **is_outlier** |
|---|---|---|---|---|---|
| D1 | 0.71 | 4 | yes | 0 | no |
| D2 | 0.20 | 5 | yes | 0 | no |
| D3 | 0.55 | 5 | yes | 0 | no |
| D4 | 1.17 | 3 | yes | 0 | no |
| D5 | 0.18 | 5 | yes | 0 | no |
| D6 | 0.54 | 6 | yes | 0 | no |
| D7 | 0.90 | 4 | yes | 0 | no |
| D8 | 0.20 | 8 | yes | 0 | no |
| **D9** | **6.79** | **1** (only itself) | no | **−1** | **yes** |
| D10 | 0.90 | 3 | yes | 0 | no |

Things to notice:
- **D9 is the outlier.** Every one of its 5 columns is far from the others, and nothing is within
  eps of it.
- **D10 is not an outlier, even though it's $100 cheaper than the rest.** It differs on only one
  column (`rel_level`). On the other four it behaves exactly like D1 and D7 (it never moves), so
  it's close to them. DBSCAN flags trips whose **whole behaviour** is different, not just their
  price.
- DBSCAN never says how many groups to make. Here all the normal trips form one cluster (label 0).
  That's also what happens on the real data: one main group plus scattered outliers.

**In the real run:** a trip needs at least 6 rounds (`min_rounds=6`; here 5), and `min_samples` is
2 × the 5 columns = 10 (here 3, because there are only 10 trips). `trip_behaviour` uses a trip's
**whole** history, so `is_outlier` would leak future prices if it were used as an input for the
Buy/Wait models.
