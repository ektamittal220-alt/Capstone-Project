# Part B, Stage 2: cancellation-risk classifier (rare event)

All numbers are produced by `scripts/partB_cancel.py` (seed 42). Model selection used only stratified 5-fold CV on the training set; the threshold was chosen on training out-of-fold predictions; the test set is used only to report figures after those choices.

## 1. Framing and imbalance diagnostics

Positive class = **cancelled = 1** (the order falls apart before delivery). Business costs: false negative INR 120, false positive INR 15.

| set | orders | cancelled (1) | completed (0) | positive rate |
|---|---|---|---|---|
| train | 9,568 | 626 | 8,942 | 0.0654 |
| test | 2,392 | 157 | 2,235 | 0.0656 |

- Accuracy of a "never cancelled" dummy classifier: **0.9344** on the test set (0.9346 on train).
- Precision-recall AUC of a no-skill classifier = the positive rate = **0.0656** (test).

Why accuracy and ROC-AUC are poor headline metrics: with about 6.5% positives, a model that never flags anything already scores about 93% accuracy, and ROC-AUC can look good because the huge number of easy negatives keeps the false-positive rate low even when most flags are wrong. Precision-recall AUC ignores true negatives and measures how many flagged orders are real cancellations at each level of recall, so it reflects the rare class the business cares about.

## 2. Leakage audit with evidence

A plain logistic regression trained with `refund_issued` and `delivery_time_min` added as features reaches test ROC-AUC **0.9978** (reporting figure) versus **0.8030** for the same model on the leak-free features. That near-perfect score is the leak, not skill: `refund_issued` is recorded after the outcome and `delivery_time_min` exists only after delivery, so neither is available at order time. Both are removed for everything that follows.

| column | decision | reason |
|---|---|---|
| order_id, customer_id | excluded | Identifiers: no causal link, memorisation and privacy risk. |
| restaurant_id | transformed | Raw id excluded; frequency encoding and joined restaurant attributes only. |
| order_ts | transformed | Replaced by hour, peak flag and sine/cosine of the hour. |
| cancelled | excluded | The target itself. |
| refund_issued | excluded (NEW in Stage 2) | Recorded after the order outcome and equal to 1 for every cancelled order (leaky on purpose); it would reveal the answer. |
| delivery_time_min | excluded (NEW in Stage 2) | Observed only after delivery, and cancelled orders have no real delivery; at order time only the ETA model's estimate exists. |
| prep_time_min | excluded | Same decision as Stage 1: it is the realised kitchen time, not known at order time; avg_prep_min is used instead. |
| rider_load | KEPT | Same decision as Stage 1: the dispatch system's current load is known at order time. |
| is_value_outlier | excluded | Part A bookkeeping flag derived from order value. |
| city, items, order_value_inr, distance_km, weather, payment_mode, promo_used | kept | All known at checkout. |

## 3. Logistic regression at the default 0.5 threshold (test set)

Default settings:

|  | predicted completed | predicted cancelled |
|---|---|---|
| actual completed | 2,228 | 7 |
| actual cancelled | 144 | 13 |

| precision | recall | F1 |
|---|---|---|
| 0.6500 | 0.0828 | 0.1469 |

Precision, recall and F1 were also computed by hand from the confusion-matrix cells and asserted equal to the scikit-learn values (tolerance 1e-12). At 0.5 this model flags only 20 of 2,392 test orders and finds 8% of the cancellations: most real cancellations never reach a probability of 0.5, which is the lesson for a rare class.

Class predictions versus predicted probabilities for five test orders picked at different places in the probability ranking (from the top, through the cut-off, to further down): the class is just 'probability >= 0.5', so two orders with almost the same probability can get different classes, 1 of these five orders was an actual cancellation that received the class 'completed'.

| rank by probability | order_id | predicted_probability | class_at_0.5 | actual_cancelled |
|---|---|---|---|---|
| 1 | 108,498 | 0.8352 | 1 | 1 |
| 11 | 101,759 | 0.5581 | 1 | 0 |
| 20 | 106,445 | 0.5149 | 1 | 1 |
| 21 | 109,950 | 0.4875 | 0 | 1 |
| 41 | 104,462 | 0.4102 | 0 | 0 |

With `class_weight="balanced"` (weights inversely proportional to class frequency):

|  | predicted completed | predicted cancelled |
|---|---|---|
| actual completed | 1,648 | 587 |
| actual cancelled | 45 | 112 |

| precision | recall | F1 |
|---|---|---|
| 0.1602 | 0.7134 | 0.2617 |

## 4. Five approaches under stratified 5-fold cross-validation

`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, the same folds for every approach; precision, recall and F1 are at the 0.5 threshold. Approach (c) uses an `imblearn.pipeline.Pipeline` so SMOTE is fitted only on each training fold; the validation fold and the test set are never oversampled. Pipeline structure: `fe -> pre -> smote -> model`. (SMOTE runs after one-hot encoding, so synthetic rows can contain fractional dummy values.)

| approach | precision | recall | f1 | pr_auc_mean | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| a) LogReg, default | 0.4969 | 0.0495 | 0.0896 | 0.2652 | 0.0359 | 0.7788 |
| b) LogReg, class_weight=balanced | 0.1527 | 0.6870 | 0.2498 | 0.2525 | 0.0316 | 0.7759 |
| c) LogReg + SMOTE inside each training fold | 0.1550 | 0.6854 | 0.2528 | 0.2526 | 0.0312 | 0.7733 |
| d) RandomForest, class_weight=balanced | 0.2412 | 0.4058 | 0.3019 | 0.2477 | 0.0354 | 0.7697 |
| e) XGBoost, scale_pos_weight=neg/pos | 0.1688 | 0.6391 | 0.2670 | 0.2671 | 0.0256 | 0.7803 |

Best by mean cross-validated PR-AUC: **e) XGBoost, scale_pos_weight=neg/pos** (0.2671). The runner-up, a) LogReg, default, is 0.0019 behind, and the fold standard deviation of the winner is 0.0256: **the two best approaches are within one fold standard deviation, so this is a near-tie**; the winner is still chosen by the stated criterion.

Note: class weights, SMOTE and `scale_pos_weight` change the predicted probabilities (they inflate them), which is why the threshold must be chosen by cost rather than assumed to be 0.5.

## 5. Interpretable tree and pruning

| tree | depth | leaves | train PR-AUC | test PR-AUC | train-test gap |
|---|---|---|---|---|---|
| unrestricted | 21 | 755 | 1.0000 | 0.0834 | 0.9166 |
| pruned {'model__max_depth': 4, 'model__min_samples_leaf': 25} | 4 | 15 | 0.2136 | 0.2102 | 0.0034 |

The unrestricted tree memorises the training data (train PR-AUC 1.000) and the train-test gap is 0.917; after pruning (depth and minimum leaf size chosen by 5-fold CV on PR-AUC) the gap is 0.003.

Root Gini impurity by hand: 1 - (p^2 + (1-p)^2) with p = 0.065426 gives **0.122291609574**; the library gives 0.122291609574; assertion within 1e-9 passed.

Pruned tree rules (depth at most 4). `weights` are [completed, cancelled] training orders in each leaf. Numeric features are standardised inside the pipeline, so a threshold t in a rule means original value = t x sd + mean:

| numeric feature in the rules | training mean | training sd |
|---|---|---|
| distance_km | 4.1513 | 2.7114 |
| order_value_inr | 1,017.1064 | 2,708.3531 |
| rider_load | 1.9923 | 1.4057 |

```
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- weights: [3617.00, 61.00] class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- weights: [1564.00, 82.00] class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- weights: [1423.00, 92.00] class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- weights: [220.00, 44.00] class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- weights: [1181.00, 102.00] class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- weights: [232.00, 64.00] class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- weights: [38.00, 15.00] class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- weights: [17.00, 22.00] class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- weights: [285.00, 22.00] class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- weights: [104.00, 23.00] class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- weights: [41.00, 6.00] class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- weights: [34.00, 18.00] class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- weights: [34.00, 2.00] class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- weights: [133.00, 54.00] class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- weights: [19.00, 19.00] class: 0
```

## 6. Threshold tuning by business cost

Out-of-fold predicted probabilities of the chosen model (e) XGBoost, scale_pos_weight=neg/pos) on the training set; thresholds 0.05 to 0.95 in steps of 0.01 (91 values); cost = (120 x false negatives + 15 x false positives) / orders x 1000 (INR per 1,000 orders). Every fifth threshold plus the chosen one are shown; the full sweep is in `experiments/cancel_threshold_sweep.csv`.

| threshold | tp | fp | fn | tn | flagged_per_1000 | recall | precision | cost_per_1000 |
|---|---|---|---|---|---|---|---|---|
| 0.0500 | 624 | 8,657 | 2 | 285 | 970.0042 | 0.9968 | 0.0672 | 13,596.8855 |
| 0.1000 | 609 | 7,774 | 17 | 1,168 | 876.1497 | 0.9728 | 0.0726 | 12,400.7107 |
| 0.1500 | 590 | 6,754 | 36 | 2,188 | 767.5585 | 0.9425 | 0.0803 | 11,039.9247 |
| 0.2000 | 572 | 5,771 | 54 | 3,171 | 662.9390 | 0.9137 | 0.0902 | 9,724.6028 |
| 0.2500 | 546 | 4,913 | 80 | 4,029 | 570.5477 | 0.8722 | 0.1000 | 8,705.5811 |
| 0.3000 | 523 | 4,149 | 103 | 4,793 | 488.2943 | 0.8355 | 0.1119 | 7,796.3002 |
| 0.3500 | 498 | 3,453 | 128 | 5,489 | 412.9390 | 0.7955 | 0.1260 | 7,018.7082 |
| 0.4000 | 469 | 2,910 | 157 | 6,032 | 353.1564 | 0.7492 | 0.1388 | 6,531.1455 |
| 0.4500 | 440 | 2,409 | 186 | 6,533 | 297.7634 | 0.7029 | 0.1544 | 6,109.4273 |
| 0.5000 | 400 | 1,966 | 226 | 6,976 | 247.2826 | 0.6390 | 0.1691 | 5,916.5970 |
| 0.5500 | 365 | 1,558 | 261 | 7,384 | 200.9824 | 0.5831 | 0.1898 | 5,715.9281 |
| 0.6000 | 317 | 1,210 | 309 | 7,732 | 159.5945 | 0.5064 | 0.2076 | 5,772.3662 |
| 0.6300 | 300 | 1,013 | 326 | 7,929 | 137.2283 | 0.4792 | 0.2285 | 5,676.7349 |
| 0.6500 | 281 | 896 | 345 | 8,046 | 123.0142 | 0.4489 | 0.2387 | 5,731.6054 |
| 0.7000 | 239 | 646 | 387 | 8,296 | 92.4958 | 0.3818 | 0.2701 | 5,866.4298 |
| 0.7500 | 192 | 407 | 434 | 8,535 | 62.6045 | 0.3067 | 0.3205 | 6,081.2082 |
| 0.8000 | 138 | 234 | 488 | 8,708 | 38.8796 | 0.2204 | 0.3710 | 6,487.2492 |
| 0.8500 | 72 | 87 | 554 | 8,855 | 16.6179 | 0.1150 | 0.4528 | 7,084.5527 |
| 0.9000 | 33 | 22 | 593 | 8,920 | 5.7483 | 0.0527 | 0.6000 | 7,471.7809 |
| 0.9500 | 2 | 1 | 624 | 8,941 | 0.3135 | 0.0032 | 0.6667 | 7,827.6547 |

Chosen threshold (lowest training out-of-fold cost; ties go to the lower threshold): **0.63** (cost INR 5,677 per 1,000 orders out-of-fold). For perfectly calibrated probabilities the break-even threshold is 15 / (120 + 15) = 0.111; the chosen value is different from it: this model uses class weighting / oversampling / scale_pos_weight, which inflates its probabilities, so its best threshold sits above the calibrated break-even value.

Test-set results (the threshold is fixed from training data, not tuned on the test set):

| policy | flagged per 1000 | recall | precision | cost INR/1000 orders | saving vs never flag |
|---|---|---|---|---|---|
| never flag (do nothing) | 0.0000 | 0.0000 | 0.0000 | 7,876.2542 | 0.0000 |
| flag every order | 1,000.0000 | 1.0000 | 0.0656 | 14,015.4682 | -6,139.2140 |
| model at threshold 0.5 | 246.2375 | 0.6688 | 0.1783 | 5,643.8127 | 2,232.4415 |
| model at chosen threshold 0.63 | 153.0100 | 0.5605 | 0.2404 | 5,204.8495 | 2,671.4047 |

Confusion matrix at the chosen threshold:

|  | predicted completed | predicted cancelled |
|---|---|---|
| actual completed | 1,957 | 278 |
| actual cancelled | 69 | 88 |

Confusion matrix at 0.5:

|  | predicted completed | predicted cancelled |
|---|---|---|
| actual completed | 1,751 | 484 |
| actual cancelled | 52 | 105 |

Test PR-AUC of the chosen model: **0.3434** (no-skill 0.0656); test ROC-AUC 0.7993 (reporting figure). At the chosen threshold the team would flag about 153 orders per 1,000, catching 56% of cancellations, and only 24% of flags are real cancellations; that is acceptable because a wasted call costs INR 15 while a missed cancellation costs INR 120.

## 7. Explanation with SHAP

SHAP values come from `shap.TreeExplainer` for the XGBoost model (fitted on the training set; global importance is computed over the test orders; XGBoost test PR-AUC 0.3434). The raw output of XGBoost is the log-odds margin.

Global importance (mean absolute SHAP value, log-odds):

| rank | feature | mean_abs_shap (log-odds) |
|---|---|---|
| 1 | rider_load | 0.4756 |
| 2 | distance_km | 0.4512 |
| 3 | order_value_inr | 0.4339 |
| 4 | payment_mode_cod | 0.4294 |
| 5 | promo_used | 0.2282 |

Three test orders (highest predicted risk, near the median, lowest). Base value + sum of SHAP values equals the raw margin to within 1e-4 for all three (asserted):

| order | order_id | base value (log-odds) | model raw margin | predicted probability |
|---|---|---|---|---|
| highest risk | 107,570 | 0.0816 | 3.0911 | 0.9565 |
| near median | 103,792 | 0.0816 | -0.8641 | 0.2965 |
| lowest risk | 104,266 | 0.0816 | -4.2820 | 0.0136 |

Top three contributions per order (sign + raises risk, - lowers it):

| order | order_id | feature | shap (log-odds) | sign | feature value |
|---|---|---|---|---|---|
| highest risk | 107,570 | distance_km | 0.9408 | + | distance (km) = 10.66 |
| highest risk | 107,570 | weather_heavy_rain | 0.8184 | + | weather is heavy_rain |
| highest risk | 107,570 | payment_mode_cod | 0.5374 | + | payment_mode is cod |
| near median | 103,792 | payment_mode_cod | 0.8979 | + | payment_mode is cod |
| near median | 103,792 | distance_km | -0.7032 | - | distance (km) = 0.62 |
| near median | 103,792 | order_value_inr | -0.5605 | - | order value (INR) = 248 |
| lowest risk | 104,266 | rider_load | -1.1993 | - | orders already on the rider = 0 |
| lowest risk | 104,266 | avg_prep_min | -0.8773 | - | restaurant's average prep time (min) = 30.9 |
| lowest risk | 104,266 | promo_used | -0.5871 | - | promo used: yes |

Plain-language reading. The scores are the model's output probabilities; because of class weighting they are inflated (the real cancellation rate is 6.6%), so read them as a risk ranking, not as the literal chance of cancellation:

- **Highest risk (order 107570):** model risk score 96% against 52% for an average order; the main drivers are distance (km) = 10.66 (raises risk), weather is heavy_rain (raises risk) and payment_mode is cod (raises risk).
- **Near median (order 103792):** model risk score 30% against 52% for an average order; the main drivers are payment_mode is cod (raises risk), distance (km) = 0.62 (lowers risk) and order value (INR) = 248 (lowers risk).
- **Lowest risk (order 104266):** model risk score 1% against 52% for an average order; the main drivers are orders already on the rider = 0 (lowers risk), restaurant's average prep time (min) = 30.9 (lowers risk) and promo used: yes (lowers risk).


## 8. Artefacts

| item | value |
|---|---|
| model file | models\cancel_pipeline.joblib (e) XGBoost, scale_pos_weight=neg/pos) |
| size (MB) | 0.05 |
| sha256 | 3e227c2c58f5df93dbda93040e6075c80210d960b7ea4f75d30056e2ae12dcde |
| threshold file | models\cancel_threshold.json (threshold 0.63) |
| first pipeline step | FunctionTransformer(build_features, kw_args={'freq_counts': ...}) |

**Security:** never load a joblib/pickle file from an untrusted source; it can run arbitrary code when loaded.
