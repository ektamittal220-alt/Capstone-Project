# Part C: customer segmentation, anomaly detection and restaurant recommendation

All figures are produced by `scripts/partC_customer_intelligence.py` (seed 42), using `src/clustering.py` and `src/recommender.py`.

## 1. Segmentation with K-Means

The four behavioural columns of `customers.csv` (monthly_orders, avg_order_value_inr, promo_share, late_night_share) were standardised (mean 0, standard deviation 1) over all 1,800 customers, then K-Means was run with 10 initialisations and seed 42 for K = 2 to 7. WCSS is the within-cluster sum of squares (`inertia_`). The Dunn index is computed from its definition: the minimum distance between two points in different clusters divided by the maximum distance between two points in the same cluster. The silhouette column is an extra cross-check.

| K | WCSS | Dunn index | silhouette (extra) | WCSS drop vs K-1 (%) |
|---|---|---|---|---|
| 2 | 3,587.0425 | 0.1740 | 0.5319 | - |
| 3 | 900.6426 | 0.3342 | 0.7057 | 74.8918 |
| 4 | 811.7905 | 0.0108 | 0.4637 | 9.8654 |
| 5 | 741.7513 | 0.0138 | 0.2998 | 8.6277 |
| 6 | 702.1487 | 0.0282 | 0.2892 | 5.3391 |
| 7 | 667.2131 | 0.0282 | 0.2832 | 4.9755 |

Elbow: WCSS falls 75% when going from K=2 to K=3 but only 10% from K=3 to K=4, so the curve bends sharply at **K=3**. Dunn index: it is highest at K=3 (0.334, against at most 0.174 for any other K), so clusters are most compact and best separated there. Both columns point to the same K, so **K=3** is chosen.

Stability check: re-running K-Means with ten different random seeds gives the same segments (adjusted Rand index versus the seed-42 solution: minimum 1.000, mean 1.000; 1.0 means identical).

## 2. Segment profiles and PCA

Size and mean of every original (unscaled) feature for the K = 3 segments:

| segment | business name | customers | share_% | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|---|
| 0 | Late-night big spenders | 338 | 18.7778 | 5.0760 | 647.2679 | 0.1501 | 0.4016 | Add late-night rider capacity and a premium late-night restaurant bundle (11 pm to 2 am) with priority delivery slots; track their delay-credit claims. |
| 1 | Light occasional customers | 842 | 46.7778 | 3.0630 | 280.6185 | 0.1008 | 0.0545 | Run a re-activation journey: one low-minimum voucher for the next order after 30 days of inactivity, and stop spending on heavy promos for them. |
| 2 | Promo-driven frequent orderers | 620 | 34.4444 | 9.0079 | 421.3138 | 0.4508 | 0.0974 | Move them from discount codes to a paid loyalty pass (free delivery on repeat orders) and test it against a control group, so frequency no longer depends on promos. |

Actions are hypotheses to test (A/B test against a control group), not guaranteed results.

PCA fitted on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Explained-variance ratios sum to 1.000000 (asserted within 1e-6). Components needed to keep 95% of the variance: **3**.

PCA coordinates of each cluster centroid (first two components):

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night big spenders | 1.4340 | 2.2305 |
| 1 | Light occasional customers | -1.5106 | 0.0398 |
| 2 | Promo-driven frequent orderers | 1.2697 | -1.2700 |

Loadings of the first two components:

| feature | PC1 loading | PC2 loading |
|---|---|---|
| monthly_orders | 0.5505 | -0.4175 |
| avg_order_value_inr | 0.5507 | 0.4267 |
| promo_share | 0.4816 | -0.5205 |
| late_night_share | 0.4021 | 0.6105 |

Limitation of PCA for these data: with only four features the first two components keep 94% of the variance, so a two-dimensional picture drops 6% of the information, and because PCA is linear and follows overall variance it can blur a segment that differs on a low-variance feature. Each component also mixes several business features, so it is harder to explain to the marketing team than the original columns.

## 3. Anomaly detection (abnormal baskets)

Scored on the 11,960 cleaned orders (training and test files together; missing numeric values imputed with the median of the combined data, which uses no labels). Truth: `anomaly_truth.csv` lists 120 injected abnormal baskets, of which 120 are present in the cleaned orders; recall is measured against those 120. z-score: |(x - mean) / sd| > 3 with population sd (cut-off about INR 9,183); IQR fences INR -584 to 2,052, computed on all cleaned orders.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| (a) z-score rule, abs(z) > 3 on order_value_inr | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| (b) IQR rule on order_value_inr | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| (c) isolation forest, contamination 0.01, 5 features | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

Isolation forest on the same five features with three contamination settings:

| contamination | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.0050 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.0100 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.0200 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Extra (not required): a robust z-score built from the median and MAD:

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| extra: modified z-score (median/MAD) > 3.5 | 122 | 120 | 0.9836 | 1.0000 | 0.9917 |

**Which method to deploy (96 words):** Deploy (a) z-score rule: it has the best F1 in my table (1.00; precision 1.00, recall 1.00); next is (c) isolation forest (0.97). A z-score rule fails when strong skew and many extreme values inflate the mean and standard deviation until real anomalies fall inside 3 sigma. Here the skewness is 10.6 and the extremes inflate the standard deviation 6.3x, so both conditions are present, but the smallest anomaly still has an absolute z of 4.9, so the rule catches 120 of 120. On real, milder anomalies re-check and keep a second detector as a cross-check.

Evidence behind the paragraph:

| quantity | value |
|---|---|
| skewness of order_value_inr (training set, as in Part A) | 10.5761 |
| standard deviation with / without the anomalies (INR) | 2,721 / 432  (x6.3) |
| z-score cut-off value (INR) | 9,183 |
| largest non-anomalous order value (INR) | 2,738 |
| smallest absolute z among the true anomalies | 4.8669 |

In production the detector would be fitted on a historical window and then applied to new orders with fixed fences (here it is evaluated on one batch). An alert should go to a human review queue, not block an order automatically, because a genuine large party order would look abnormal too.

## 5. Item-based collaborative filtering

`interactions.csv` has 19,694 ratings from 2,996 users on 80 restaurants. Sparsity of the user-restaurant matrix: **0.9178** (0.9179 on the nominal 3,000 x 80 grid), i.e. each user rated about 6.6 restaurants on average. 20% of the ratings (3,939) were held out at random (seed 42); similarities and user means were fitted on the other 15,755 ratings only.

**Neighbour rule used (exactly as specified):** mean-centre each user's ratings by that user's mean over their training ratings; item-item cosine similarity between the centred restaurant columns (an unrated entry counts as 0). To predict user u on restaurant i: take the restaurants u rated in training that have positive similarity to i, keep the at most 10 with the highest similarity (ties broken by the smaller restaurant_id), and predict u's mean + sum(similarity x u's centred rating) / sum(|similarity|). If u has no such neighbour, predict u's mean; if u has no training rating, predict the global training mean.

| predictor | test RMSE |
|---|---|
| (i) global-mean predictor | 1.1751 |
| (ii) item-based collaborative filtering | 1.0055 |
| extra: user-mean predictor | 1.3102 |
| extra: item-based, predictions clipped to [1, 5] | 1.0055 |

The item-based predictor (1.0055) is lower than the global-mean predictor (1.1751). Reason: with the matrix 92% empty and only about 7 ratings per user, a global average ignores everything we know about each person, while the item-based rule starts from the user's own mean and adjusts it with the few similar restaurants the user did rate, which carries the taste-group signal even at this sparsity.

The extra user-mean baseline (1.3102) is even worse than the global mean (1.1751): with only about 7 ratings per user, a user's own mean is a noisy estimate, so the gain of the item-based rule comes from the similar-restaurant adjustment, not from the user mean alone.

How the held-out predictions were made (coverage):

| how the prediction was made | test ratings | share |
|---|---|---|
| neighbours | 3,356 | 0.8520 |
| user_mean | 573 | 0.1455 |
| global_mean | 10 | 0.0025 |

Users with no neighbour fall back to their own mean and users with no training rating to the global mean (the cold-start cases; new users or restaurants need other signals such as popularity or cuisine).

Top-5 recommendations after refitting on all ratings in `interactions.csv` (restaurants the user already rated anywhere in the file are excluded; ordered by predicted rating rounded to 6 decimals, ties broken by the smaller restaurant_id):

| user | user's ratings | user's mean | rank | restaurant_id | predicted rating |
|---|---|---|---|---|---|
| 1 | 7 | 2.1429 | 1 | 71 | 2.4691 |
| 1 | 7 | 2.1429 | 2 | 58 | 2.3439 |
| 1 | 7 | 2.1429 | 3 | 56 | 2.2886 |
| 1 | 7 | 2.1429 | 4 | 46 | 2.2824 |
| 1 | 7 | 2.1429 | 5 | 6 | 2.2787 |
| 2 | 6 | 3.0000 | 1 | 42 | 4.7815 |
| 2 | 6 | 3.0000 | 2 | 68 | 4.7236 |
| 2 | 6 | 3.0000 | 3 | 10 | 4.6988 |
| 2 | 6 | 3.0000 | 4 | 8 | 4.6801 |
| 2 | 6 | 3.0000 | 5 | 59 | 4.6446 |
| 3 | 3 | 2.6667 | 1 | 1 | 4.0000 |
| 3 | 3 | 2.6667 | 2 | 11 | 4.0000 |
| 3 | 3 | 2.6667 | 3 | 12 | 4.0000 |
| 3 | 3 | 2.6667 | 4 | 13 | 4.0000 |
| 3 | 3 | 2.6667 | 5 | 14 | 4.0000 |

- User 1: restaurants 71, 58, 56, 46, 6

- User 2: restaurants 42, 68, 10, 8, 59

- User 3: restaurants 1, 11, 12, 13, 14


These lists match the brief's reference lists: **True**.

Ties: user 3 has only 3 ratings (2, 4, 2; mean 2.67). 21 unrated restaurants tie at the top predicted value 4.0, and 21 of them have exactly one positive-similarity neighbour among the user's rated restaurants; with one neighbour the formula gives the user's mean plus that neighbour's centred rating, which is simply that neighbour's own rating. So many candidates share one value and the tie-break rule (smaller restaurant_id) decides the list.

## 6. Limits

- Predictions are not clipped to 1-5 in the evaluation (the brief's formula); clipping in production changes the RMSE only slightly (see the extra row).
- The data are synthetic with three clean customer groups and injected anomalies, so real data will be messier: clusters overlap, anomalies are milder and recommenders face more cold-start users.
- Segments and recommendations affect customers, so any use should be tested and monitored for unfair treatment of groups.

## 7. My analysis

