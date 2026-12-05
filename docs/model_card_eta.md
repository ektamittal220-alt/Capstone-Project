# Model card: delivery-time (ETA) estimate

Version `eta-1b3c9175` · file `models/eta_pipeline.joblib` · model `Lasso` inside a scikit-learn pipeline (`build_features` -> preprocessing -> model). All data are synthetic.

## Intended use
Show a customer an estimate of the delivery time (minutes) at the moment of ordering, and feed operations dashboards. Not for rider performance scoring, pay decisions or promises that are legally binding.

## Training data
`data/train.csv`: 9,568 cleaned orders from 1 Jan to 30 Apr 2026 (80% stratified split; the test set of 2,392 orders was never used to fit or choose anything). Inputs known at order time: order_ts, restaurant_id, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used plus the restaurant's attributes. Excluded on purpose: `prep_time_min` (realised kitchen time, unknown at order time), `refund_issued`, `cancelled`, identifiers.

## Metrics (test set)
| metric | value |
|---|---|
| RMSE (min) | 5.5730 |
| MAE (min) | 4.1542 |
| R-squared | 0.8572 |
| baseline RMSE (training mean) | 14.7496 |
| reduction vs baseline | 62.2% |

By distance band:

| distance band | orders | RMSE (min) | MAE (min) | share within 5 min | residual p05 | residual p95 |
|---|---|---|---|---|---|---|
| short | 943 | 4.3500 | 3.4812 | 0.7529 | -6.9577 | 7.4583 |
| medium | 869 | 4.9438 | 3.9188 | 0.6893 | -8.5579 | 8.2721 |
| long | 489 | 5.9273 | 4.6997 | 0.5971 | -9.7395 | 9.7752 |
| distance missing | 91 | 14.0754 | 10.4450 | 0.2857 | -15.2837 | 26.3820 |

By city:

| city | orders | RMSE (min) | MAE (min) |
|---|---|---|---|
| Bengaluru | 518 | 5.3280 | 4.1228 |
| Delhi | 450 | 5.4198 | 4.0176 |
| Hyderabad | 426 | 5.4245 | 3.8805 |
| Mumbai | 525 | 5.4171 | 4.0950 |
| Pune | 473 | 6.2417 | 4.6306 |

## Limitations
- Uses the restaurant's average prep time, so a slow kitchen on a given day is invisible.
- Errors grow with distance and are largest when `distance_km` is missing (the API requires it).
- Trained on four months of synthetic data: no festivals, holidays or traffic events.
- The `confidence` in the logs is the historical share of orders in the same distance band within 5 minutes, not a statistical guarantee.

## Ethical considerations
An optimistic estimate can mislead customers and a pessimistic one can lose orders; show ranges for long trips. The model must not be used to pressure riders. City is an input; check errors by city (table above) after every retraining.

## Maintenance
Release gates (`mlops/pipeline_gates.py`) must pass before any release; drift is checked with `mlops/drift.py` (retraining rule in the report).

