# Part B, Stage 3: neural-network challenger (PyTorch)

## 1. Architecture and parameter count

CancelMLP(nn.Module): input layer having 37 preproceesed features , hidden layer 64 and 32 units, each hidden linear layer followed by batch normalisation and ReLU and  batch norm before the activation, one output unit with neither batch normalisation nor ReLU. All linear layers use He (Kaiming) normal initialisation with zero biases. 
The Total Trainiable paramters : 4,737
Batch-norm running mean and variance are buffers , so they are not counted as trainable parameters.
The network trains on 7,654 rows (501 cancelled) and validates on 1,914 rows (125 cancelled).
The test set (2,392 rows, 157 cancelled) is used once at the end.

## 2. Loss, optimiser and data

Loss : BCEWithLogitsLoss with pos_weight (negative/positive ratio) makes rare cancellations count more.
Optimiser : Adam with learning rate 0.001 and weight decay 1e-5.
Batches : size 256 with drop_last=True , bcz batch norm cannot work on a single row. 
Scheduler and stopping : ReduceLROnPlateau and early stopping , both on validation PR-AUC.
Training took 11 seconds on my Machine .

## 3. Training behaviour

At the epoch 4 the val_re_auc is highest among all epoches , val_pr_auc = 0.3068
After that training loss keep decreasing and validation loss keep rising , Indicating Overfitting.
The learniing rate was half once at 9th epoch .
Early stopping at epoch 12 , bcz no imporovemnet and epoch 4 weights are kept .
checkpoint : best weights are save and are reloade without output differene .
SEED = 42 , reproducibilty .

## 4. Threshold 

The network  threshold is 0.68, chosen on validation predictions by the same cost rule as Stage 2-FN costs INR 120 and FP costs INR 15.
The stage 2 model keep its threshold at 0.63 , chosen on out-of-fold prediction.
Include the caveat that the validation set has only 125 cancellations and was also used for early stopping, so the network's threshold is noisier and slightly optimistic .

## 5. Test set comparision 

The MLP raises 55 fewer false alarms but misses 21 more cancellations. At INR 120 per miss against INR 15 per false alarm, that costs more than it saves. 
Both models beat never flagging (INR 7,876 per 1,000), so the comparison is about which one saves more.

## 6. Bootstrap

neural network scored 0.0697 points lower than XGBoost .Both interval exclude zero . So, XGBoost is  reliably better at catching cancellations.
Using XGBoost saves roughly ₹709 per 1,000 orders (anywhere between ₹169 and ₹1,248) compared to the neural network.
The table calculates (XGBoost cost -  Network cost) = -708.60 . Since a positive number means the network is cheaper, a negative number means the exact opposite — XGBoost is cheaper .

## 7. Opearting Cost 

XGBoost: 0.053 MB, 22.0 ms per 1,000 orders, no PyTorch needed.
MLP: 0.025 MB, 17.3 ms per 1,000 orders, PyTorch needed at serving (large install).
The MLP is a few milliseconds faster, but that doesn't outweight the extra dependency.

## 8. Recommendation, limitations and artefacts

Serve - XGBoost for reasons : low cost , reliable advantag e, easire explanation with SHAP .(Retest the network when more data arrives)

Limitation : 
One seed, so small differences shouldn't be over-read.
Class weighting inflates probabilities.
Model files can run code when loaded, so load only trusted files.
Only 157 test cancellations.
Thresholds were chosen on different data for the two models.

Artefacts :
models/cancel_mlp.pt ,
models/cancel_pipeline.joblib, 
scripts/partB_neural.py, src/mlp.py.



