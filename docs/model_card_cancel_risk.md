# Model card: cancellation-risk flag

Version `cancel-3e227c2c` · file `models/cancel_pipeline.joblib` · model `XGBClassifier` (e) XGBoost, scale_pos_weight=neg/pos) · threshold 0.63 (`models/cancel_threshold.json`). All data are synthetic.

## Intended use
Flag orders likely to be cancelled so operations can send a proactive confirmation message or place a human support call. A person decides on the high-risk band; the score must never be used to refuse service, to penalise a customer or for credit-like decisions.

## Training data
`data/train.csv`: 9,568 orders, 6.5% cancelled (a rare positive class). Leak-free inputs only: `refund_issued` (recorded after the outcome) and `delivery_time_min` (observed after delivery) are excluded, as are identifiers and `prep_time_min`.

## Metrics (test set)
| metric | value |
|---|---|
| precision-recall AUC | 0.3434 |
| no-skill PR-AUC (positive rate) | 0.0656 |
| ROC-AUC (reporting only) | 0.7993 |
| recall at threshold 0.63 | 0.5605 |
| precision at threshold 0.63 | 0.2404 |
| F1 | 0.3365 |
| cost, INR per 1,000 orders, at the chosen threshold | 5,204.8495 |
| cost at threshold 0.5 | 5,643.8127 |
| cost of never flagging | 7,876.2542 |

Confusion matrix at the chosen threshold (tn / fp / fn / tp): 1957 / 278 / 69 / 88.

By city (the same table as the fairness analysis):

| city | orders | cancellations (positives) | selection rate | true-positive rate | TPR 95% interval | false-positive rate | precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1564 | 0.5152 | 0.35 to 0.67 | 0.1320 | 0.2099 |
| Delhi | 450 | 25 | 0.1267 | 0.5600 | 0.37 to 0.73 | 0.1012 | 0.2456 |
| Hyderabad | 426 | 29 | 0.1479 | 0.6207 | 0.44 to 0.77 | 0.1134 | 0.2857 |
| Mumbai | 525 | 29 | 0.1771 | 0.6897 | 0.51 to 0.83 | 0.1472 | 0.2151 |
| Pune | 473 | 41 | 0.1522 | 0.4634 | 0.32 to 0.61 | 0.1227 | 0.2639 |

## Limitations
- Most flagged orders are false alarms (precision 24%); that is intended, because a wasted call costs INR 15 and a missed cancellation INR 120.
- Probabilities may be inflated by class weighting or oversampling: use them as a risk score and rely on the cost-chosen threshold, not on 0.5.
- Few cancellations per city (see the fairness table) make per-city rates noisy.
- Synthetic data: real cancellations have causes this data does not contain.

## Ethical considerations
Fairness by city was measured (selection ratio 0.72; see the report). The oversight policy keeps a human in the loop for the high-risk band. Cancellation risk must not drive pricing, account limits or any penalty. Logs store no identifiers.

## Maintenance
Re-check the threshold when the cost inputs change; release gates and drift checks apply as for the ETA model.

