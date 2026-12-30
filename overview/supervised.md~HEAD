# Phase 2 (supervised), step by step on tiny data

This walks through the supervised models on about 10 made-up datapoints each. For every step it
shows which new columns appear, how each one is calculated, and what it means. It follows on
from [unsupervised.md](unsupervised.md).

Every result below was produced by running code on this made-up data, not worked out by hand. A
few settings were changed so they work on 10 points; those are listed in each section under "In
the real run".

**Supervised** means the model learns from past checks where we already know the answer (`y`),
then predicts the answer for new checks. There are two questions, so two kinds of model:

| model | question | output | where the code is |
|---|---|---|---|
| always Buy | will the price fall more than 5%? | the same score for every check | `src/ml/supervised.py` |
| route price rule | same | `price_vs_route_avg_30d` as the score | `src/ml/supervised.py` |
| Logistic Regression | same | probability of Wait, 0 to 1 | `src/ml/supervised.py` |
| Random Forest | same | probability of Wait, 0 to 1 | `src/ml/supervised.py` |
| "no change" rule | what will the cheapest price be? | today's price | `src/ml/supervised.py` |
| Ridge | same | a price | `src/ml/supervised.py` |
| XGBoost | same | a price | `src/ml/supervised.py` |

The first four are **classification** (Buy or Wait). The last three are **regression** (a number).
One datapoint is always one **check**: a trip in one round.

The order of the steps:

```
features.py (X) → targets.py (y) → split.py (train / test) → train a model → grade it
                   section 1        section 2                 sections 3, 4, 6   section 5
```

---

## 1. The answers: `add_targets`

### 1.1 The toy data

Two **YTO → CUN one-way** trips, checked on 8 days. The newest round is Dec 12.

| trip | Dec 1 | Dec 2 | Dec 3 | Dec 4 | Dec 5 | Dec 8 | Dec 10 | Dec 12 |
|---|---|---|---|---|---|---|---|---|
| T1 (departs Jan 10) | $400 | $400 | $360 | $360 | $380 | $340* | $370 | $365 |
| T2 (departs Jan 17) | $300 | $300 | $300 | $330 | $330 | $330 | $320 | $350 |

\* This price is old: it was last found on Dec 1 (`found_at`). Every other price was found on the
day of its check.

### 1.2 The new columns

| column | how it's calculated | what it means |
|---|---|---|
| `future_min_price` | lowest later price of the same trip in the next 7 days | the best price you'd get by waiting |
| `future_max_price` | highest later price in the same 7 days | how bad waiting could get |
| `future_checks` | how many later prices counted | how much evidence there is |
| **`buy`** | 0 if `future_min_price` < price × 0.95, else 1 | **0 = Wait** (waiting saves more than 5%), **1 = Buy** |
| `has_outcome` | have the 7 days fully passed? | False = the answer isn't known yet |

| trip | round | price | future_min_price | future_max_price | future_checks | saving by waiting | **buy** |
|---|---|---|---|---|---|---|---|
| T1 | Dec 1 | 400 | 340 | 400 | 5 | 15.0% | **0 (Wait)** |
| T1 | Dec 2 | 400 | 340 | 380 | 4 | 15.0% | **0 (Wait)** |
| T1 | Dec 3 | 360 | 340 | 380 | 4 | 5.6% | **0 (Wait)** |
| T1 | Dec 4 | 360 | 340 | 380 | 3 | 5.6% | **0 (Wait)** |
| T1 | Dec 5 | 380 | 365 | 370 | 2 | 3.9% | **1 (Buy)** |
| T2 | Dec 1 | 300 | 300 | 330 | 5 | 0% | **1 (Buy)** |
| T2 | Dec 2 | 300 | 300 | 330 | 4 | 0% | **1 (Buy)** |
| T2 | Dec 3 | 300 | 320 | 330 | 4 | none, it rises | **1 (Buy)** |
| T2 | Dec 4 | 330 | 320 | 330 | 3 | 3.0% | **1 (Buy)** |
| T2 | Dec 5 | 330 | 320 | 350 | 3 | 3.0% | **1 (Buy)** |

**Worked example: T1 on Dec 3 ($360).** The next 7 days run to Dec 10, with prices 360, 380, 340
and 370. The lowest is $340. The Wait limit is 360 × 0.95 = $342, and 340 < 342, so it's **Wait**.

Things to notice:
- **T1 on Dec 5 is Buy because of the old $340.** A later price only counts if it was found at most
  3 days before the check's day, so from Dec 2 on. The $340 was found on Dec 1, so it's ignored,
  and the lowest price left is $365. With the $340 counted, this check would have been Wait.
- **The checks on Dec 8, 10 and 12 have no answer yet.** Their 7 days end after the newest round,
  so `buy` is empty and they can't be used for training or testing.
- **"Buy" doesn't mean cheap.** It means waiting would not have saved more than 5%.
- **These columns look into the future.** They are only ever the answer, never an input.

**In the real run:** if no later price counts at all, `buy` = 1, because no cheaper price turned up.
That is common: 26,684 of the 83,937 finished checks (data to Dec 29, 2026).

---

## 2. Train and test: `walk_forward_folds`

A model must be graded on checks it has never seen, and they must be **later** than the ones it
learned from. Shuffling would let it learn from the future.

Say there is one round a day for 42 days, Dec 1 to Jan 11:

| fold | train | gap (left out) | test |
|---|---|---|---|
| 1 | Dec 1 – Dec 7 (7 rounds) | Dec 8 – Dec 14 | Dec 15 – Dec 21 |
| 2 | Dec 1 – Dec 14 (14 rounds) | Dec 15 – Dec 21 | Dec 22 – Dec 28 |
| 3 | Dec 1 – Dec 21 (21 rounds) | Dec 22 – Dec 28 | Dec 29 – Jan 4 |

Jan 5 – Jan 11 is left out of every fold: those checks have no answer yet.

Things to notice:
- **Why there is a gap:** the answer for a Dec 10 check uses prices up to Dec 17, which is inside
  fold 1's test week. Training on it would leak test prices into the model.
- **Each fold trains on more data,** like a model that is retrained every week.
- **Several test weeks, not one:** a single week can be lucky or unlucky.

---

## 3. The toy data for the models

The real models use 24 columns (`model_matrix(kind="tree")`). Here only 2 of them vary, and the rest
are the same for every check, so they have no effect:

- `price_vs_route_avg_30d`: 1.30 = 30% above the route's 30-day average
- `days_until_departure`

**10 training checks** (the model sees the answers):

| check | price_vs_route_avg_30d | days_until_departure | price | future_min_price | answer |
|---|---|---|---|---|---|
| A | 1.30 | 60 | 390 | 340 | **Wait** |
| B | 1.20 | 45 | 600 | 540 | **Wait** |
| C | 1.15 | 20 | 230 | 225 | Buy |
| D | 1.10 | 50 | 550 | 510 | **Wait** |
| E | 1.05 | 10 | 315 | 330 | Buy |
| F | 1.00 | 40 | 400 | 392 | Buy |
| G | 0.95 | 55 | 285 | 265 | **Wait** |
| H | 0.90 | 30 | 450 | 445 | Buy |
| I | 0.85 | 15 | 255 | 280 | Buy |
| J | 0.80 | 25 | 320 | 326 | Buy |

**10 test checks** (the answers are hidden from the model and only used for grading):

| check | price_vs_route_avg_30d | days_until_departure | price | future_min_price | answer |
|---|---|---|---|---|---|
| K | 1.25 | 50 | 500 | 440 | **Wait** |
| L | 1.18 | 12 | 295 | 300 | Buy |
| M | 1.12 | 42 | 420 | 395 | **Wait** |
| N | 1.06 | 35 | 530 | 520 | Buy |
| O | 1.02 | 58 | 255 | 245 | Buy |
| P | 0.98 | 28 | 490 | 490 | Buy |
| Q | 0.96 | 48 | 480 | 450 | **Wait** |
| R | 0.92 | 14 | 230 | 240 | Buy |
| S | 0.88 | 38 | 350 | 340 | Buy |
| T | 0.82 | 22 | 410 | 415 | Buy |

The pattern in this made-up data: prices fall when the flight is far away, and a bit more when the
price is high for its route.

---

## 4. Buy or Wait: the 4 methods

Each method gives every test check one **Wait score**. Higher = more likely Wait.

### 4.1 The two simple rules

- **always Buy:** every check scores 0. It learns nothing. A model that can't beat it is useless.
- **route price rule:** the score is `price_vs_route_avg_30d` itself. No training: "a price that is
  high for its route is more likely to fall".

### 4.2 Logistic Regression

It gives each column a **weight**, adds everything up, and turns the sum into a probability.

**Step 1: scale.** Each column becomes a z-score, `(value − average) ÷ std`, using the training
checks only:

| | price_vs_route_avg_30d | days_until_departure |
|---|---|---|
| average | 1.03 | 35 |
| std | 0.152 | 16.58 |

**Step 2: learn the weights.** Training looks for the weights that give Waits a high probability and
Buys a low one, while keeping the weights small. The result:

```
sum = −0.618 + 0.645 × z(price_vs_route_avg) + 1.317 × z(days_until_departure)
```

Both weights are positive: a higher price and a later flight both push towards Wait. Days counts
about twice as much.

**Step 3: turn the sum into a probability** with the sigmoid, which squeezes any number into 0 to 1:

```
P(Wait) = 1 ÷ (1 + e^(−sum))
```

**Worked example: check M** (1.12, 42 days)
- z-scores: (1.12 − 1.03) ÷ 0.152 = 0.592, and (42 − 35) ÷ 16.58 = 0.422
- sum = −0.618 + 0.645 × 0.592 + 1.317 × 0.422 = 0.320
- P(Wait) = 1 ÷ (1 + e^(−0.320)) = **0.579**

### 4.3 Random Forest

It builds many decision trees and averages them. A tree asks yes/no questions about the columns.

**How a tree picks a question: Gini.** Gini measures how mixed a group is: 0 = all the same answer,
0.5 = half and half.

```
Gini = 1 − (share of Wait)² − (share of Buy)²
```

All 10 training checks have 4 Wait and 6 Buy: 1 − 0.4² − 0.6² = **0.48**. The tree tries every cut
and keeps the one with the lowest average Gini of the two sides (weighted by their size):

| question | yes side | no side | average Gini |
|---|---|---|---|
| **days ≤ 42.5?** | 6 checks, 0 Wait | 4 checks, 4 Wait | **0.000** (perfect) |
| days ≤ 27.5? | 4 checks, 0 Wait | 6 checks, 4 Wait | 0.267 |
| price_vs_avg ≤ 1.175? | 8 checks, 2 Wait | 2 checks, 2 Wait | 0.300 |

**Why not just use that one tree?** It fits these 10 checks perfectly, but it may only be luck. So
the forest builds 300 trees that differ in two ways:
1. Each tree trains on 10 checks **drawn at random with repeats** (a bootstrap sample).
2. At each question, a tree may only choose from a **random few of the columns**.

The first 3 trees:

| tree | its random sample | its question | says Wait for |
|---|---|---|---|
| 1 | A A C C D D G H J J | days > 40? | K, M, O, Q |
| 2 | A A B B D E H I I J | price_vs_avg > 1.07? | K, L, M |
| 3 | B B D E F F H H H I | days > 42.5? | K, O, Q |

The forest's score is the average over all 300 trees. K gets Wait from all three trees above, and
**0.888** from the whole forest. M gets it from two of them, and 0.442 from the forest.

### 4.4 All the scores

| check | answer | always Buy | route price rule | Logistic Regression | Random Forest |
|---|---|---|---|---|---|
| K | **Wait** | 0 | 1.25 | 0.819 | 0.888 |
| L | Buy | 0 | 1.18 | 0.141 | 0.329 |
| M | **Wait** | 0 | 1.12 | 0.579 | 0.442 |
| N | Buy | 0 | 1.06 | 0.380 | 0.158 |
| O | Buy | 0 | 1.02 | 0.762 | 0.683 |
| P | Buy | 0 | 0.98 | 0.200 | 0.096 |
| Q | **Wait** | 0 | 0.96 | 0.529 | 0.692 |
| R | Buy | 0 | 0.92 | 0.060 | 0.058 |
| S | Buy | 0 | 0.88 | 0.266 | 0.212 |
| T | Buy | 0 | 0.82 | 0.073 | 0.045 |

Things to notice:
- **L fools the route price rule.** Its price is 18% above average, but the flight leaves in 12 days.
  Both models use the days column too, so they score it low.
- **O fools both models.** It leaves in 58 days, so it looks like a Wait, but its price only fell 4%.

**In the real run:** the forest uses `min_samples_leaf=20` (every end group of a tree needs at least 20
checks; here 2), which stops trees memorising single trips. Logistic Regression gets the
`kind="linear"` table, where each airline, airport, weekday and month has its own 0/1 column (119
columns in all). The forest gets the shorter `kind="tree"` table (24 columns).

---

## 5. Grading: which method finds the Waits?

**Why not accuracy?** 7 of the 10 test checks are Buy, so "always Buy" is 70% right without finding a
single Wait. On the real data it would be about 91% right.

### 5.1 PR-AUC, the main score

Sort the checks from highest to lowest score. At every real Wait, note the **precision**: the share of
the checks so far that were Wait. PR-AUC is the average of those. For the Random Forest:

| place | check | answer | precision here |
|---|---|---|---|
| 1 | K | **Wait** | 1 of 1 = 1.00 |
| 2 | Q | **Wait** | 2 of 2 = 1.00 |
| 3 | O | Buy | |
| 4 | M | **Wait** | 3 of 4 = 0.75 |

PR-AUC = (1.00 + 1.00 + 0.75) ÷ 3 = **0.917**. All the Waits have been found, so the rest doesn't matter.

### 5.2 All the grades (`evaluate_buy_wait`)

| column | how it's calculated | what it means |
|---|---|---|
| `wait_share` | real Waits ÷ all test checks | what guessing would score (here 0.3) |
| **`pr_auc`** | see above | are the real Waits at the top of the list? 1 = perfect |
| `lift` | pr_auc ÷ wait_share | how many times better than guessing |
| `roc_auc` | share of (Wait, Buy) pairs where the Wait scores higher | 0.5 = guessing |
| `precision_top` | of the checks it is surest about, the share that were Wait | can you trust its "Wait"? |
| `recall_top` | of all real Waits, the share in that top group | how many does it catch? |

| method | pr_auc | lift | roc_auc | precision_top | recall_top |
|---|---|---|---|---|---|
| always Buy | 0.300 | 1.00 | 0.500 | – | – |
| route price rule | 0.698 | 2.33 | 0.762 | 0.50 | 0.33 |
| Logistic Regression | 0.806 | 2.69 | 0.905 | 0.50 | 0.33 |
| **Random Forest** | **0.917** | **3.06** | **0.952** | **1.00** | **0.67** |

For example, the forest's top 2 checks are K and Q. Both are Wait, so `precision_top` = 2/2 = 1.00.
There are 3 real Waits, so `recall_top` = 2/3 = 0.67.

**In the real run:** the top group is the top 10% of checks (here 20%, so 2 checks).

### 5.3 The real results (`compare_methods`)

`compare_methods` shows the PR-AUC for each test week. On the real data (to Dec 29, 2026, 5 folds):

| method | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean | beats always Buy | beats route price rule |
|---|---|---|---|---|---|---|---|---|
| always Buy | 0.072 | 0.073 | 0.081 | 0.096 | 0.102 | 0.085 | 0/5 | 0/5 |
| route price rule | 0.086 | 0.103 | 0.120 | 0.152 | 0.149 | 0.122 | 5/5 | 0/5 |
| Logistic Regression | 0.124 | 0.150 | 0.122 | 0.172 | 0.225 | 0.159 | 5/5 | 5/5 |
| **Random Forest** | 0.135 | 0.147 | 0.152 | 0.189 | 0.235 | **0.172** | 5/5 | 5/5 |

Things to notice:
- **Real scores are far lower than the toy ones.** Only about 8.5% of real checks are Wait, and real
  prices are much noisier. Compare each score with "always Buy", not with 1.
- **Random Forest is about 2 times better than guessing.** But of the 10% of checks it is surest about,
  only about 21% really were Wait. It's a useful signal, not a certain answer.

---

## 6. Predicting the price: Ridge and XGBoost

The code is `PRICE_METHODS`, `evaluate_price` and `compare_prices` in `src/ml/supervised.py`. The toy numbers
below come from running scikit-learn's `Ridge` and `XGBRegressor` directly on the checks from section 3.

### 6.1 What to predict

The goal is `future_min_price`. But a $30 fall is a lot on a $230 flight and little on a $600 one, and the
model table has no price column. So here the models predict the **change**, then turn it back into dollars:

```
y = log(future_min_price ÷ price)          predicted price = price × e^(predicted y)
```

For check A: log(340 ÷ 390) = −0.137, about −13%. In the code this is `price_change()`.

| check | A | B | C | D | E | F | G | H | I | J |
|---|---|---|---|---|---|---|---|---|---|---|
| y | −0.137 | −0.105 | −0.022 | −0.076 | 0.047 | −0.020 | −0.073 | −0.011 | 0.093 | 0.019 |

**The rule to beat is "no change":** the predicted price is today's price (y = 0).

### 6.2 Ridge

Like Logistic Regression, it gives each scaled column a weight and adds them up, but the sum is the answer
itself. There is no sigmoid:

```
y = −0.0286 − 0.0261 × z(price_vs_route_avg) − 0.0436 × z(days_until_departure)
```

Both weights are negative: a higher price and a later flight both mean a bigger fall.

**Worked example: check K** (z-scores 1.447 and 0.905; price $500)
- y = −0.0286 − 0.0261 × 1.447 − 0.0436 × 0.905 = **−0.106**
- predicted price = 500 × e^(−0.106) = **$450** (really $440)

**What makes it Ridge** is a penalty on big weights, set by `alpha`. More `alpha` means smaller weights:

| alpha | weight: price_vs_avg | weight: days | test MAE |
|---|---|---|---|
| 0.001 (almost none) | −0.0268 | −0.0476 | $5.87 |
| **1** (used here) | −0.0261 | −0.0436 | $5.88 |
| 10 | −0.0186 | −0.0257 | $7.68 |
| 100 (very strong) | −0.0043 | −0.0053 | $12.63 |

Too much penalty and the model can hardly react to anything. A little helps when there are many similar
columns, as in the real table.

### 6.3 XGBoost

It also uses trees, but not like a Random Forest:

| | Random Forest | XGBoost |
|---|---|---|
| trees are built | separately | **one after another** |
| each tree learns | the answer | **the error that is still left** |
| final prediction | the average of the trees | the **sum** of the trees |

Here: 3 trees, one question each (`max_depth=1`), `learning_rate=0.5`.

1. **Start** with the average y for every check: −0.0286.
2. **Work out the errors** (y − prediction).
3. **Build a small tree on the errors.** Each side of its question gets one value:
   `learning_rate × (sum of errors) ÷ (number of checks + 1)`. The +1 is a penalty (`reg_lambda`) that keeps
   small groups from getting big values.
4. **Add** the tree's values to the predictions, and repeat from step 2.

| tree | question | value if yes | value if no |
|---|---|---|---|
| 1 | days < 45? | +0.0198 | −0.0277 |
| 2 | days < 20? | +0.0263 | −0.0092 |
| 3 | days < 40? | +0.0120 | −0.0109 |

**Worked example: tree 1, "no" side** (A, B, D and G). Their errors add up to −0.277, so the value is
0.5 × (−0.277) ÷ (4 + 1) = **−0.0277**.

How the predictions move towards the answer:

| check | y (the answer) | start | after tree 1 | after tree 2 | after tree 3 |
|---|---|---|---|---|---|
| A | −0.137 | −0.029 | −0.056 | −0.065 | −0.076 |
| D | −0.076 | −0.029 | −0.056 | −0.065 | −0.076 |
| E | 0.047 | −0.029 | −0.009 | 0.018 | 0.030 |
| I | 0.093 | −0.029 | −0.009 | 0.018 | 0.030 |
| **average error, all 10** | | 0.055 | 0.038 | 0.028 | 0.023 |

Every tree makes the training error smaller. That is also the danger: with too many trees it starts to
memorise the training checks. A small `learning_rate` and shallow trees slow this down.

### 6.4 Grading a price

| column | how it's calculated | what it means |
|---|---|---|
| **MAE** | average of the absolute errors | how many dollars off, on average |
| RMSE | square root of the average squared error | the same idea, but big misses count more |

| check | price today | real future_min_price | no change | Ridge | XGBoost |
|---|---|---|---|---|---|
| K | 500 | **440** | 500 | 450 | 463 |
| L | 295 | **300** | 295 | 297 | 304 |
| M | 420 | **395** | 420 | 395 | 408 |
| N | 530 | **520** | 530 | 512 | 527 |
| O | 255 | **245** | 255 | 234 | 236 |
| P | 490 | **490** | 490 | 489 | 487 |
| Q | 480 | **450** | 480 | 456 | 445 |
| R | 230 | **240** | 230 | 241 | 237 |
| S | 350 | **340** | 350 | 346 | 348 |
| T | 410 | **415** | 410 | 427 | 408 |
| **MAE** | | | $16.50 | **$5.88** | $8.24 |
| **RMSE** | | | $23.61 | **$7.26** | $10.06 |

Things to notice:
- **Both beat "no change",** so both learned something.
- **Ridge wins here because the toy pattern is close to a straight line.** Three one-question trees can only
  give a few different values: A, B, D and G all get −0.076. This says nothing about which one wins on the
  real data.

**In the real run:**
- Checks with `future_checks` = 0 are left out: they have no `future_min_price`.
- XGBoost uses 300 trees, `learning_rate` 0.05 and `max_depth` 4. It also learns with
  `objective="reg:absoluteerror"` (be few dollars off on average), not the squared error used in the toy
  example, because it is graded by MAE.

### 6.5 The real results (`compare_prices`)

MAE in dollars for each test week, lower is better (data to Dec 29, 2026):

| method | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | mean | beats no change |
|---|---|---|---|---|---|---|---|
| **no change** | 15.13 | 16.57 | 16.71 | 19.86 | 17.23 | **17.10** | 0/5 |
| Ridge | 29.29 | 28.12 | 27.00 | 29.89 | 26.74 | 28.21 | 0/5 |
| XGBoost | 18.14 | 16.90 | 16.11 | 20.56 | 17.38 | 17.82 | 1/5 |

Things to notice:
- **Neither model beats "no change" yet.** In 68% of these checks the cheapest later price is exactly today's
  price, so "no change" is exactly right most of the time.
- **Ridge is worst** because it predicts at least a small change for almost every check.
- **XGBoost is a little better on RMSE** ($54.09 against $55.07, winning 3 of 5 weeks), so it does catch some of
  the big moves.

---

## 7. How it all fits together

| step | new columns | used for |
|---|---|---|
| `add_targets` | `future_min_price`, `future_max_price`, `future_checks`, `buy`, `has_outcome` | the answers to learn from |
| Ridge / XGBoost | predicted price | shown to the user; maybe an input for the Random Forest |
| Logistic Regression / Random Forest | probability of Wait | the Buy/Wait decision |

- **Keep a model only if it beats the simple rules** in every test week.
- **From the unsupervised side:** the K-Means label could become an extra input column, if it is fitted on
  each fold's training checks only. `drop_alert` and `is_outlier` go to the decision engine instead.
- **If the predicted price becomes a Random Forest input,** the training checks need predictions from a
  model that did not train on them. Otherwise the forest learns to trust it too much.
