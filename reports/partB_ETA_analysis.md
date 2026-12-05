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


