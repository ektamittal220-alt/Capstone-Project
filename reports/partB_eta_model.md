# Part B, Stage 1: delivery-time (ETA) regression

All numbers are produced by `scripts/partB_eta.py` (seed 42). The test set was not used to fit, tune, select or stop anything; it was evaluated once for the single model chosen by cross-validation on the training set.

## 1. Problem framing

- Business brief: show customers a delivery time they can trust.
- ML problem: supervised **regression**; target `delivery_time_min` (minutes), predicted from information known when the estimate is shown.
- Success metric: **RMSE in minutes** (MAE and R-squared are also reported). Baseline: predict the training-set mean for every order.
- Baseline RMSE on the test set (reporting figure, not used for any choice): **14.750 min**.
- Success criterion: the final model must reduce test RMSE by at least 30%, i.e. RMSE <= **10.325 min**.
- Result (FINAL row of the experiment log): test RMSE **5.573 min**, a reduction of **62.2%**. Criterion met: **YES**.

## 2. Features and leakage register

`build_features(df, freq_counts)` (in `src/features.py`) joins restaurant attributes, extracts hour and a peak flag (19 to 21 inclusive), encodes the hour with sine and cosine, frequency-encodes `restaurant_id` (0 for unseen ids), and adds interactions (`dist_x_rain`, `dist_x_peak`) and a binned feature (`dist_band`: short < 3 km, medium 3 to < 6 km, long >= 6 km, or `missing`). It is the first step of every saved pipeline (`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`), followed by a column transformer (median imputation + scaling for numbers, mode imputation + one-hot with unknown categories ignored for categories), all fitted on training data only. `freq_counts` is computed once on the whole training set; it uses no target, so this leaks nothing.

| column | decision | reason |
|---|---|---|
| order_id | excluded | Identifier with no causal link to delivery time; a flexible model could memorise it. |
| customer_id | excluded | High-cardinality identifier: memorisation and privacy risk; behaviour is captured by city, payment and so on. |
| restaurant_id | transformed | Raw id excluded; used only through training-set frequency encoding and the joined restaurant attributes. |
| order_ts | transformed | Replaced by hour, peak flag and sine/cosine of the hour; the calendar date is not used (no trend to extrapolate). |
| delivery_time_min | excluded | The target itself. |
| cancelled | excluded | An outcome of the order that is unknown when the estimate is shown; cancelled orders also never complete. |
| refund_issued | excluded | Recorded after the order outcome (leaky on purpose): it reveals whether the order was cancelled. |
| prep_time_min | excluded | NOT known when the estimate is shown: it is the realised kitchen time. The restaurant's historical avg_prep_min (joined from restaurants.csv) is used instead. |
| rider_load | KEPT | Known when the estimate is shown: it is the dispatch system's current count of orders already assigned to the rider. Missing values are imputed with the training median. |
| is_value_outlier | excluded | Part A bookkeeping flag derived from order value; redundant with order_value_inr. |
| city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | kept | All known at checkout (weather is the observed weather at order time). |

Linear-family models use `OneHotEncoder(drop="first")`. Design matrix incl. intercept: rank **33** for **33** columns (`X.shape[1] + 1`), so it has full column rank. Tree models use the full one-hot encoding.

## 3. Linear regression and k-nearest neighbours

Mean 5-fold CV RMSE (shuffle, seed 42) on the training set for each k:

| k | cv_rmse_mean | cv_rmse_std |
|---|---|---|
| 3 | 8.0788 | 0.2013 |
| 5 | 7.6176 | 0.2150 |
| 7 | 7.4645 | 0.2174 |
| 9 | 7.4025 | 0.2476 |
| 11 | 7.3714 | 0.2681 |
| 13 | 7.3775 | 0.2641 |
| 15 | 7.3810 | 0.2664 |
| 17 | 7.3916 | 0.2672 |
| 19 | 7.4054 | 0.2635 |
| 21 | 7.4241 | 0.2651 |
| 23 | 7.4435 | 0.2592 |
| 25 | 7.4719 | 0.2543 |
| 27 | 7.4915 | 0.2493 |
| 29 | 7.5150 | 0.2544 |
| 31 | 7.5362 | 0.2498 |

Best k = **11**. Linear regression CV RMSE = 5.4091 min.

Three largest linear-regression coefficients (numeric features are standardised, so their coefficients are minutes per standard deviation; a dummy coefficient is a difference from its named baseline category, not an absolute effect):

| feature | coefficient | meaning |
|---|---|---|
| weather_heavy_rain | 13.8937 | weather = heavy_rain versus the baseline category weather = clear: +13.89 min |
| distance_km | 11.0389 | +1 standard deviation of distance_km (= 2.71 units) changes the estimate by +11.04 min (+4.071 min per unit), other features held fixed |
| weather_rain | 5.8300 | weather = rain versus the baseline category weather = clear: +5.83 min |

Caution: `distance_km`, `dist_x_rain`, `dist_x_peak` and the distance bands overlap, so the distance effect is shared between them.

## 4. Regularisation (Ridge, Lasso, ElasticNet with l1_ratio 0.5)

Mean 5-fold CV RMSE over 13 log-spaced penalty strengths:

| alpha | Ridge_cv_rmse | Lasso_cv_rmse | ElasticNet_cv_rmse |
|---|---|---|---|
| 1.000e-04 | 5.4091 | 5.4090 | 5.4090 |
| 3.162e-04 | 5.4091 | 5.4088 | 5.4089 |
| 0.0010 | 5.4091 | 5.4083 | 5.4087 |
| 0.0032 | 5.4091 | 5.4070 | 5.4094 |
| 0.0100 | 5.4091 | 5.4052 | 5.4214 |
| 0.0316 | 5.4091 | 5.4098 | 5.4982 |
| 0.1000 | 5.4091 | 5.4606 | 5.7415 |
| 0.3162 | 5.4091 | 5.7786 | 6.2401 |
| 1.0000 | 5.4090 | 6.4933 | 7.5123 |
| 3.1623 | 5.4090 | 8.6740 | 10.3873 |
| 10.0000 | 5.4098 | 13.5031 | 13.5947 |
| 31.6228 | 5.4180 | 14.5551 | 14.5551 |
| 100.0000 | 5.4706 | 14.5551 | 14.5551 |

| model | chosen alpha |
|---|---|
| Ridge | 1.0000 |
| Lasso | 0.0100 |
| ElasticNet | 0.0010 |

Lasso at its chosen alpha sets **11** coefficients exactly to zero out of 32: items, hour, hour_sin, rest_freq, rating, city_Delhi, city_Mumbai, city_Pune, payment_mode_cod, payment_mode_wallet, cuisine_Pizza. (A zeroed dummy means that category is no different from its baseline category.)

Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the optimum can sit exactly on zero for weak features; the L2 penalty (sum of squares) is smooth and only shrinks coefficients towards zero without reaching it.

## 5. Tree ensembles

Random forest (200 trees, min_samples_leaf 10, out-of-bag scoring) on the 80% part of the training set; XGBoost with early stopping on the 20% ETA validation split.

| measure | value |
|---|---|
| out-of-bag R-squared (80% part) | 0.8364 |
| R-squared on the 20% validation split | 0.8330 |
| R-squared on the test set (reporting figure only) | 0.8326 |

Out-of-bag and validation R-squared agree to within 0.0034, so OOB is a reliable internal estimate here. XGBoost best iteration: **180** (validation RMSE 5.5279 min).

Top five random-forest features by two methods (permutation importance is the RMSE increase when a feature is shuffled on the validation split):

| rank | impurity_feature | impurity_importance | permutation_feature | permutation_rmse_increase |
|---|---|---|---|---|
| 1 | distance_km | 0.6825 | distance_km | 9.2885 |
| 2 | avg_prep_min | 0.1284 | avg_prep_min | 2.8432 |
| 3 | dist_x_rain | 0.0568 | dist_x_rain | 1.3661 |
| 4 | dist_x_peak | 0.0322 | rider_load | 0.6776 |
| 5 | rider_load | 0.0271 | dist_x_peak | 0.5218 |

They can disagree because impurity importance is computed on training data and favours features with many split points, while permutation importance measures the real loss in held-out accuracy and splits credit differently between correlated features.

## 6. Validation protocol, tuning and experiment log

Selection used only 5-fold CV on the training set (`cv_rmse_*`). `val_rmse` is the RMSE on the 20% ETA validation split for a fit on the other 80%. Exhaustive grid search: random forest (3x3). Randomised search: XGBoost (20 sampled configurations). No estimator inside a CV or a search has `early_stopping_rounds`. Every configuration of both searches is logged; for k, Ridge, Lasso and ElasticNet the best value of each sweep is logged and the full sweeps are in sections 3 and 4.

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse |
|---|---|---|---|---|
| lasso_cv | Lasso | 5.4052 | 0.1649 | 5.4088 |
| elasticnet_cv | ElasticNet | 5.4087 | 0.1653 | 5.4153 |
| ridge_cv | Ridge | 5.4090 | 0.1652 | 5.4172 |
| linreg | LinearRegression | 5.4091 | 0.1651 | 5.4177 |
| xgb_rs_20 | XGBRegressor | 5.5248 | 0.2089 | 5.5044 |
| xgb_es | XGBRegressor | 5.5450 | 0.1739 | 5.5279 |
| xgb_rs_15 | XGBRegressor | 5.5679 | 0.1867 | 5.5296 |
| xgb_rs_19 | XGBRegressor | 5.6024 | 0.1822 | 5.5577 |
| xgb_rs_05 | XGBRegressor | 5.6060 | 0.1872 | 5.5971 |
| xgb_rs_13 | XGBRegressor | 5.6139 | 0.1816 | 5.6028 |
| xgb_rs_04 | XGBRegressor | 5.6147 | 0.1967 | 5.6000 |
| xgb_rs_14 | XGBRegressor | 5.6163 | 0.1798 | 5.5899 |

(Top 12 of 36 non-FINAL runs by CV RMSE; the full table is `experiments/experiment_log.csv`, data_version = SHA-256 of `data/train.csv` = `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`.)

Chosen model: **lasso_cv** (Lasso), params `{"alpha": 0.01}`, CV RMSE 5.4052, validation RMSE 5.4088. Refit on the whole training set and evaluated once on the test set:

| FINAL (test) | value |
|---|---|
| RMSE (min) | 5.5730 |
| MAE (min) | 4.1542 |
| R-squared | 0.8572 |
| baseline RMSE (min) | 14.7496 |
| reduction vs baseline | 62.2% |

## 7. Residual and segment analysis (test set; residual = actual - predicted)

| n | resid_mean | resid_sd | rmse | mae |
|---|---|---|---|---|
| 2,392 | 0.0124 | 5.5742 | 5.5730 | 4.1542 |

By city:

| city | n | rmse | resid_mean | resid_sd | p05 | p95 |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 5.3280 | -0.0012 | 5.3332 | -8.4345 | 8.2422 |
| Delhi | 450 | 5.4198 | 0.1963 | 5.4222 | -8.2725 | 8.3592 |
| Hyderabad | 426 | 5.4245 | -0.0559 | 5.4306 | -8.1932 | 7.9990 |
| Mumbai | 525 | 5.4171 | 0.2039 | 5.4184 | -8.2731 | 9.7031 |
| Pune | 473 | 6.2417 | -0.2989 | 6.2412 | -9.5060 | 8.9210 |

By distance band (cut points 3 km and 6 km; the rows with missing distance_km are in no band and shown separately):

| band | n | rmse | resid_mean | resid_sd | p05 | p95 |
|---|---|---|---|---|---|---|
| short (<3 km) | 943 | 4.3500 | 0.1149 | 4.3508 | -6.9577 | 7.4583 |
| medium (3 to <6 km) | 869 | 4.9438 | -0.0834 | 4.9459 | -8.5579 | 8.2721 |
| long (>=6 km) | 489 | 5.9273 | -0.0482 | 5.9332 | -9.7395 | 9.7752 |
| distance missing | 91 | 14.0754 | 0.1905 | 14.1521 | -15.2837 | 26.3820 |

(91 test orders have a missing distance_km.)

By weather (extra):

| weather | n | rmse | resid_mean | resid_sd | p05 | p95 |
|---|---|---|---|---|---|---|
| clear | 1,670 | 5.6041 | 0.0148 | 5.6057 | -8.8515 | 8.3195 |
| heavy_rain | 184 | 5.0828 | -0.4105 | 5.0800 | -8.3383 | 8.2087 |
| missing | 46 | 6.4615 | 2.4960 | 6.0258 | -6.1612 | 12.8970 |
| rain | 492 | 5.5529 | -0.0699 | 5.5581 | -8.7424 | 8.5408 |

- Does the error spread grow with distance? Residual standard deviation for short, medium and long trips is 4.35, 4.95 and 5.93 min: **yes, it widens**.
- Presentation: show a range instead of one number for longer trips. For example, the 5th to 95th percentile of residuals per band (columns p05 and p95 above) gives an empirical 90% window around the point estimate.
- Business language: a typical estimate is off by about **4.2 minutes** (MAE); RMSE is 5.6 minutes, and the average bias is +0.01 minutes.
- Limitations: the model is least reliable for **distance missing** (RMSE 14.08 min) and, among cities, for **Pune** (RMSE 6.24 min). It uses the restaurant's average prep time, not the realised one, so a slow kitchen on a given day cannot be seen, and it was trained on four months of synthetic data.

## 8. Artefact

| item | value |
|---|---|
| file | models\eta_pipeline.joblib |
| size (MB) | 0.00 |
| sha256 | 1b3c91757a1926433adf5ff364f7375b37461043371ff53b906896c55e7cfe3f |
| reload + prediction on 5 test rows | matches the in-memory model within 1e-9 |

**Security:** a joblib/pickle file can run arbitrary code when loaded. Never load a model file from an untrusted source; load only files you built yourself or can verify against this hash.

## 9. My analysis

# Part B — Delivery-Time (ETA) Regression

## Executive summary
I built a delivery-time ETA model that predicts that estimate time before the food is delivered . The final model is a Lasso linear regression using order preperation time , restaurant,
distance, weather, time-of-day, and rider-load information . 

What trying to improve is :
The basic baseline is very simple: it predicts the average delivery time for every order.
For example, if the average delivery time in the training data is 35 minutes, the baseline says “35 minutes” for every order, whether it is a 1 km order or a 15 km order.
So, That baseline is wrong by about 14.75 minutes on average in a squared-error sense (RMSE).
The project’s goal is to reduce this error by at least 30%.
The final model got the error down to 5.57 minutes, which is a 62.2% improvement. So the goal  easily met.

What MAE and RMSE means : 
| Term      | Simple meaning                                                |
| --------- | ------------------------------------------------------------- |
| MAE       | On average, how many minutes was the prediction wrong?        |
| RMSE      | Like MAE, but it punishes big mistakes more strongly          |
| R-squared | How much of the variation in delivery time the model explains |

For the final model:
MAE = 4.15 minutes: typically, the prediction is off by about 4 minutes.
RMSE = 5.57 minutes: there are some larger mistakes, so this number is higher.
R-squared = 0.857: the model explains about 86% of why delivery times differ.
So if the model says “32 minutes,” the food may actually arrive around 28–36 minutes which is OK. It is good, but not perfect.

## 2. Data ,Features and leakage prevention

The model may use only information available when the customer sees the ETA.
features/facts that become known only after delivery, or that identify individual
orders/customers, are excluded . 
1 . order_id - excluded 
2 . customer_id - excluded | memorisation and privacy risk
3 . restaurant_id - Transformed | restaurant attributes retained
4 . order_ts - Transformed  | Converted to hour, peak flag, and sine/cosine hour
5 . cancelled - excluded | A Outcome that knows after ETA
6 . refund_issued - excluded
7 . Restaurant’s average preparation time - Included 
8 . rider_load - Included 
9 . delivery_time_min - excluded | target
10 .Distance - Included 
11 .Weather - Included 
12 .Number of items - Included
13 .Order value - Included 
14 .Payment method - Included 
15 .Time of day - Included 
16 .refund_issued - excluded
17 .prep_time_min - excluded

The features created : 
Peak flag: marks 7 PM to 9 PM as a busy period.
Distance × peak: long distance during peak hours may be slower.
Distance bands: short, medium, and long trips.
Distance × rain: long distance plus rain may be especially slow.
Restaurant frequency: popular restaurants may behave differently from rare ones.
Sine and cosine of hour: helps to the model understand that time repeats every day.
Hour: delivery may take longer during dinner time.

All preprocessing is fitted on the training set only:
- Median/mode imputation
- Scaling
- One-hot encoding
- Restaurant-frequency encoding

The test set is not used for fitting, tuning, feature selection, early stopping,
or model selection. Data split before fitting preprocessing, and test data not used in fit or fit_transform as a standard leakage-prevention practice .

## 3. Which model won?

Several models were tested:
| Model             | Simple idea                                                               |
| ----------------- | ------------------------------------------------------------------------- |
| Linear regression | Draws a straight-line relationship between inputs and delivery time       |
| Ridge             | Like linear regression, but prevents coefficients from becoming too large |
| Lasso             | Like linear regression, but can remove weak features completely           |
| ElasticNet        | A mix of Ridge and Lasso                                                  |
| k-NN              | Predicts based on similar past orders                                     |
| Random forest     | Many decision trees vote together                                         |
| XGBoost           | A powerful tree-based model that learns from previous mistakes            |

The Lasso regressor is WINNER .
because it has low cv_rmse = 5.4052 minutes
while XGBRegressor have cv_rmse =  5.5248 minutes
Lasso is slightly more accurate and simpler . 

## 4 . How the model was tested fairly ?
The project did not use the test set while choosing the model.
The process was:
1 . Split data into training and test sets.
2 . Use only the training set to compare and tune models.
3 . Use 5-fold cross-validation: split training data into five parts, train on four, test on the   remaining one, and repeat.
4 . Choose the model with the best cross-validation score.
5 . Refit that winning model on all training data.

- Test it once on the untouched test set.

This prevents cheating. If you tune the model using the test set, the test score becomes overly optimistic. ( and it's a form of leakage)

| Measure       | Result         |
| ------------- | -------------- |
| Test RMSE     | 5.573 minutes  |
| Test MAE      | 4.154 minutes  |
| R-squared     | 0.857          |
| Baseline RMSE | 14.750 minutes |
| Improvement   | 62.2%          |
| Goal met?     | Yes            |
the model predicts delivery time much better than just guessing the average.

## 5. Where it makes mistakes
The model is not equally good for every order.

- By distance
Trip  type	            |  RMSE	       |  Meaning
Short trip,under 3 km	  4.35 min	     Most accurate
Medium trip, 3–6 km 	  4.94 min	      Still good
Long trip,6 km or more	  5.93 min	     Less accurate
Missing distance          14.08 min	       Very unreliable
So longer trips have more uncertainty. That makes sense because longer trips have more chances for traffic, rider delays, and restaurant delays.

- Business suggestion: for long trips, do not show one exact minute. Show a range, such as “approximately 35–45 minutes.”

- By city
Pune has the highest error:
Pune RMSE: 6.24 minutes
while , Other cities: around 5.3–5.4 minutes

This means the model is less accurate in Pune. Maybe Pune has different traffic, restaurant behaviour, or rider availability that the current data does not capture well.

- Missing distance
If distance is missing, the model performs badly:
RMSE: 14.08 minutes
This is almost bad as original baseline and this is the biggest practical improvement  to fix missing distance data or find another way to estimate it.

- What the residuals mean
A residual is simply:  actual time − predicted time
interpretation : 
.If residual is positive, food arrived later than predicted.
.If residual is negative, food arrived earlier than predicted.
.If residual is near zero, the prediction was accurate.

The average residual is only +0.01 minutes, meaning the model is not systematically too early or too late overall.

- Main limitations
The model is useful, but it has limits:
1 .It cannot see a restaurant having an unusually bad day.
2 .It cannot see live traffic or a rider getting delayed.
3 .It cannot see sudden demand surges.
4 .It is trained on synthetic data, so real-world results may differ.
5 .It struggles when distance is missing.
6 .It is less accurate for long-distance deliveries.
7 .It is less accurate in Pune.

- What to do next
To make the model better:
1 .Fix or estimate missing distance.
2 .Investigate why Pune has higher error.
3 .Add live traffic and real-time restaurant load if available.
5 .Use actual current kitchen workload, not only historical average prep time.
6 .Show ETA ranges instead of exact minutes for long trips.
7 .Keep monitoring the model after deployment.

## In this project the Lasso win(RMSE = 5.405) , with the stand-in XGBoost slightly behind (best 5.516). Real XGBoost might beat Lasso on your data, or it might not.


