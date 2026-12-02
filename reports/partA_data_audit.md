# Part A: Data foundation and statistical audit

All figures below are produced by `scripts/partA_clean_and_audit.py` (seed 42). **Training-only rule:** the split is made before any statistic is computed; IQR fences, imputation medians/mode, skewness, correlations, hypothesis tests and the confidence interval use the training set only. The test files are only transformed with the training-set values and never used to learn anything.

## 1. Cleaning-step log

| step | rows | missing_cells |
|---|---|---|
| raw file | 12,400 | 1,245 |
| 1 remove duplicates | 12,000 | 1,200 |
| 2 standardise strings | 12,000 | 1,440 |
| 3 correct types | 12,000 | 1,440 |
| 4 remove impossible values | 11,960 | 1,437 |
| 5 outlier flag, train + test (no rows removed) | 11,960 | 1,437 |
| 6 train-only imputation, train + test | 11,960 | 0 |

Cleaned row count after step 4: **11,960** (400 duplicates and 40 impossible rows removed; the missing count rises by 240 at step 2 when the text NA becomes missing). Matches the brief's reference run: **True**.

All assertions passed: no duplicates, exactly five cities, items >= 1, distance_km > 0 where present, every order_ts parsed and inside 2026-01-01 00:00..2026-04-30 23:59, order_value_inr numeric, order_id unique.

## 2. Split, outlier flags and imputation

Stratified 80/20 split on `cancelled`, seed 42: train 9,568 rows (cancel rate 0.0654), test 2,392 rows (cancel rate 0.0656).

| quantity | value |
|---|---|
| Q1 (train) | 404.0000 |
| Q3 (train) | 1,066.0000 |
| IQR (train) | 662.0000 |
| lower fence | -589.0000 |
| upper fence | 2,059.0000 |
| rows flagged in train | 124 |
| rows flagged in test | 30 |

Flagged rows are kept (not removed or capped); the extreme baskets are needed in Part C.

Imputation values (learned on train only, applied to train and test):

| column | fill value |
|---|---|
| distance_km | 3.5600 |
| prep_time_min | 18.2000 |
| rider_load | 2.0000 |
| weather_mode | clear |

Zero missing values remain in `train_imputed.csv` and `test_imputed.csv`. `train.csv` and `test.csv` keep their missing values (Part B pipelines impute inside cross-validation).

## 3. Merge check (imputed train + restaurants + customers)

Left joins with `indicator="_merge_restaurant"` and `indicator="_merge_customer"`; `customers.city` dropped before merging. Rows before/after: 9,568/9,568; `left_only` rows: 0 in both indicators.

### 3a. Mean delivery time, orders and cancellation rate by city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |
| Pune | rain | 57.2152 | 428 | 0.0561 |

### 3b. Percentage of orders with delivery_time_min above 60

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

## 4. NumPy cross-check (Boolean masks and matrix products, no row loops)

| city | pct_over_60_numpy |
|---|---|
| Bengaluru | 30.2854 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Mumbai | 30.1085 |
| Pune | 30.0204 |

Mean delivery time (minutes), cities x weather, computed with NumPy:

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 65.6164 | 57.9879 |
| Delhi | 51.3877 | 64.7141 | 57.2132 |
| Hyderabad | 51.4180 | 65.8387 | 56.6504 |
| Mumbai | 51.4955 | 64.6113 | 58.1499 |
| Pune | 51.6214 | 67.6938 | 57.2152 |

Maximum absolute difference to the pandas tables: per-city percentage **0.00e+00**, 5x3 matrix **2.84e-14** (both < 1e-6, asserted).

## 5. Exploratory analysis (train only)

### 5a. Skewness before and after log1p

| variable | skew_raw | skew_after_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

### 5b. Three features most correlated with delivery_time_min (Pearson, on the merged training table)

| feature | pearson_r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

### 5c. Data-quality table

Counts describe the raw file and the cleaning pipeline (an audit of defects, not a statistic learned for modelling).

| dimension | defect found | affected rows/cells | fixed by |
|---|---|---|---|
| Accuracy | impossible values: items = 0 (25 rows), distance_km < 0 (15 rows) | 40 | step 4 (remove impossible values) |
| Completeness | 1,200 empty cells in distance_km/prep_time_min/rider_load plus the text NA in weather (240 rows) | 1,440 | step 2 turns NA into missing; train-median/mode imputation (task 4b) fills the rest |
| Consistency | 2,400 day-first dates + 1,438 city spelling/case/space variants + 1,200 order values stored as text | 5,038 | steps 2 (city) and 3 (dates, values) |
| Timeliness | timestamps outside 2026-01-01..2026-04-30 or after 2026-12-01: 0 outside window, 0 in the future | 0 | none needed (none found) |
| Uniqueness (extra) | exact duplicate rows | 400 | step 1 (remove duplicates) |

## 6. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1: clear vs rain delivery time

| normality check | statistic | p-value |
|---|---|---|
| Shapiro-Wilk, clear (n=500 sample) | W = 0.9658 | 2.175e-09 |
| Shapiro-Wilk, rain (n=500 sample) | W = 0.9823 | 9.232e-06 |

Choice: **Mann-Whitney U test** because normality was rejected for at least one sample (p < 0.05).

- H0: mean (or distribution of) delivery time is the same in clear and rain weather.
- H1: it differs (two-sided).
- Test: Mann-Whitney U test on all 6,759 clear and 2,053 rain orders; statistic = 5,216,525.0000; p-value = 3.270e-65; alpha = 0.05.
- Effect size: mean difference (rain - clear) = 5.95 min; rank-biserial r = -0.248. Same test on the two 500-row samples: p = 3.996e-15.
- Decision: Reject H0: rain orders take 5.95 minutes longer on average than clear-weather orders, so weather belongs in the ETA model.
- Note: Mann-Whitney compares distributions (stochastic dominance), which here supports the difference in means shown by the mean difference above.

### Test 2: delivery time across the five cities

| city | mean | std | count |
|---|---|---|---|
| Bengaluru | 54.1136 | 14.3717 | 1,892 |
| Delhi | 53.7337 | 14.5452 | 1,862 |
| Hyderabad | 53.5103 | 14.4851 | 1,733 |
| Mumbai | 54.0002 | 14.7226 | 2,119 |
| Pune | 54.1688 | 14.6363 | 1,962 |

Choice: **Kruskal-Wallis H test** (same normality evidence as test 1).

- H0: delivery time is the same in all five cities.
- H1: at least one city differs.
- Test: Kruskal-Wallis H test; H = 2.9936; p-value = 0.5589; alpha = 0.05.
- Decision: Fail to reject H0: the five cities do not differ detectably in delivery time, so one shared ETA model without city adjustments is reasonable.

### Test 3: payment_mode and cancelled (chi-square test of independence)

Observed frequencies:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1,810.2700 | 126.7300 |
| cod | 1,701.8600 | 119.1400 |
| upi | 4,577.5400 | 320.4600 |
| wallet | 852.3300 | 59.6700 |

- H0: payment_mode and cancelled are independent.
- H1: they are associated.
- Test: chi-square = 182.2249, dof = 3, p-value = 2.917e-39, alpha = 0.05; smallest expected count = 59.7 (>= 5 so the approximation is valid); Cramer's V = 0.138.
- Decision: Reject H0: cancellation rates differ by payment mode, so payment mode is worth including in the cancellation-risk model and in operations rules.
- Caution: association is not causation; for example cash-on-delivery orders may also differ in value, distance or customer type, and any such factor could drive both payment choice and cancellation.

### Test 4: 95% confidence interval for mean delivery_time_min

| n | mean | std (ddof=1) | margin 1.96*s/sqrt(n) | CI lower | CI upper |
|---|---|---|---|---|---|
| 9,568 | 53.9166 | 14.5575 | 0.2917 | 53.6249 | 54.2083 |

- Interpretation: if we repeated the sampling and built an interval the same way many times, about 95% of such intervals would contain the true mean delivery time; this one runs from 53.62 to 54.21 minutes.
- Type I error for test 1: concluding that rain changes delivery time when it really does not (a false alarm, probability alpha = 0.05).
- Type II error for test 1: concluding that rain makes no difference when it actually does (a missed effect, so the ETA model could wrongly ignore weather).

## 7. Output files (SHA-256)

| file | sha256 |
|---|---|
| train.csv | 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411 |
| test.csv | 7efa4fba692c32f4277c14718c4eb686a9bb0ebaa07d390e413f9f4f007cdaed |
| train_imputed.csv | 4c45191b9080deb7c1fd3a2fa2414e60695024636d067137de62e9f62cc6856f |
| test_imputed.csv | d629e990b3c404a4b693f5e22dbaef05d026da1119b25966fcf7b9bd2e234adc |

## 8. My analysis

