## Part B, Stage 2 — Cancellation-Risk Classifier

## Executive summary

The project predicts which orders are likely to be cancelled before delivery. So,The operations team can use this to contact high-risk customers early and avoid wasted rider dispatches
This reduces expected cancellation-related cost by approximately INR 2,671 per
1,000 orders compared with taking no action.
It treat's : 
A missed cancellation costs INR 120, while an unnecessary confirmation call
costs INR 15. Therefore, the model should favour catching cancellations while
keeping false alarms manageable.

## Why accuracy is misleading

Accuracy is misleading because only 6.6% of orders are cancelled are rare. A model that predicts ‘no cancellation’ for every order gets 93.44% accuracy but catches zero cancellations.

| Metric                           | Value  | Meaning                           |
| -------------------------------- | ------ | --------------------------------- |
| Dummy “never cancelled” accuracy | 93.44% | Looks high but is useless         |
| No-skill PR-AUC                  | 0.0656 | Equal to the cancellation rate    |
| Final model test PR-AUC          | 0.3434 | Much better than no-skill         |
| Final model test ROC-AUC         | 0.7993 | Reported, but not the main metric |

Because the positive class is rare - Precision-recall AUC focuses on the rare cancelled class and measures the trade-off between finding cancellations and avoiding false alarms.
It is more appropriate for this rare-event classification problem.


## Leakage prevention
`refund_issued` and `delivery_time_min` were removed because they are not
available at order time. Including them - produced an unrealistic ROC-AUC of
0.9978, proving that they leaked future information.

-The final model uses only checkout-time information.

## Model selection

Five approaches were compared using stratified 5-fold cross-validation.
XGBoost achieved the highest mean precision-recall AUC and was selected.
The result was a near-tie with logistic regression, but XGBoost met the
predefined selection criterion.

## Final operating threshold

The threshold was selected as 0.63 because it produced the lowest expected
business cost on training out-of-fold predictions.
At this threshold, the model flags 153 orders per 1,000, catches 56% of
cancellations, and reduces expected cost by INR 2,671 per 1,000 orders
compared with no intervention.

## SHAP explanation
SHAP shows which features increased or decreased the model’s risk score for a particular order and pushed individual order’s risk score up or down .
Using these values for XGBoost raw give log-odds contributions .
The five most influential features, based on mean absolute SHAP value, are :
Rider load
Distance
Order value
Cash-on-delivery payment
Promotion use

## Business recommendation and Impact  

Use the model to proactively confirm high-risk orders before dispatch.
It should support operational decisions, not automatically cancel orders.

At threshold 0.63, the model reduces expected cancellation-related cost by about INR 2,671 per 1,000 orders compared with taking no action.

## Limitations

The model cannot observe live kitchen delays, traffic, rider location, or
customer intent. Its probabilities are inflated due to class weighting and
should be treated as relative risk scores.



