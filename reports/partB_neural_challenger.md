# Part B, Stage 3: neural-network challenger (PyTorch)

All numbers are produced by `scripts/partB_neural.py` and `src/mlp.py` (seed 42). The network uses the same `data/train.csv` and `data/test.csv` and the same fitted `build_features` + preprocessing objects that are stored inside the Stage 2 pipeline (`models/cancel_pipeline.joblib`), converted to dense arrays. The test set is used only once, at the end, to compare the two models.

## 1. Architecture and parameter count

`CancelMLP(nn.Module)`: input layer of 37 preprocessed features, hidden layers of 64 and 32 units, each hidden linear layer followed by batch normalisation and then ReLU (batch norm before the activation), and one output unit with neither batch normalisation nor ReLU. All linear layers use He (Kaiming) normal initialisation with zero biases.

```
CancelMLP(
  (fc1): Linear(in_features=37, out_features=64, bias=True)
  (bn1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (fc2): Linear(in_features=64, out_features=32, bias=True)
  (bn2): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
  (out): Linear(in_features=32, out_features=1, bias=True)
)
```

| layer | trainable parameters |
|---|---|
| Linear(37, 64) | 2,432 |
| BatchNorm1d(64): scale + shift | 128 |
| Linear(64, 32) | 2,080 |
| BatchNorm1d(32): scale + shift | 64 |
| Linear(32, 1) | 33 |
| TOTAL by formula (linear: inputs x outputs + biases, plus batch-norm scale and shift) | 4,737 |

By `sum(p.numel() for p in model.parameters())`: **4,737**. By formula: **4,737**. Asserted equal. (Batch-norm running mean and variance are buffers, not trainable parameters.)

## 2. Loss, optimiser and data

- Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy in the numerically stable combined form) with `pos_weight` = negative/positive ratio of the network-training labels.
- Optimiser: Adam, learning rate 0.001, weight decay 1e-5. Mini-batches of 256 with shuffling on (`drop_last=True`, because a batch of one row cannot be batch-normalised).
- Per batch, in order: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation uses `model.eval()` and `torch.no_grad()`.
- Split of the training set (stratified on `cancelled`, seed 42): 7,654 rows to train (501 cancelled) and 1,914 rows for validation (125 cancelled).
- Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC: patience 8, at most 60 epochs.
- Training took 8 seconds on this machine.

## 3. Training log (one row per epoch)

`lr` is the learning rate used during that epoch (`optimizer.param_groups[0]["lr"]`).

| epoch | train_loss | val_loss | val_pr_auc | lr | note |
|---|---|---|---|---|---|
| 1 | 1.3435 | 1.1590 | 0.2099 | 0.0010 |  |
| 2 | 1.1615 | 1.0961 | 0.2814 | 0.0010 |  |
| 3 | 1.0882 | 1.0806 | 0.2879 | 0.0010 |  |
| 4 | 1.0608 | 1.0690 | 0.3068 | 0.0010 | best (checkpoint saved) |
| 5 | 1.0259 | 1.0655 | 0.3039 | 0.0010 |  |
| 6 | 1.0013 | 1.0657 | 0.3049 | 0.0010 |  |
| 7 | 0.9856 | 1.0698 | 0.3029 | 0.0010 |  |
| 8 | 0.9576 | 1.0741 | 0.2987 | 0.0010 |  |
| 9 | 0.9453 | 1.0787 | 0.2926 | 5.000e-04 |  |
| 10 | 0.9321 | 1.0880 | 0.2893 | 5.000e-04 |  |
| 11 | 0.9385 | 1.0814 | 0.2941 | 5.000e-04 |  |
| 12 | 0.9177 | 1.0943 | 0.2858 | 5.000e-04 | early stop |

Best validation PR-AUC **0.3068** at epoch **4**. Early stopping triggered at epoch **12** (no improvement for 8 epochs). The scheduler halved the learning rate at epoch(s) 9.

Checkpoint check: the best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`, reloaded into a freshly constructed model, and the validation logits match the in-memory best model to within 1e-6 (maximum difference 0.00e+00; asserted).

## 4. Decision threshold for the network

Same rule as Stage 2: sweep 0.05 to 0.95 in steps of 0.01 and take the lowest expected cost (120 x false negatives + 15 x false positives, per 1,000 orders). For the network the sweep uses its **validation** predictions (never the test set): chosen threshold **0.68** (validation cost INR 5,094 per 1,000 orders). The Stage 2 model keeps its threshold **0.63**, chosen on training out-of-fold predictions. Caveat: the validation set has only 125 cancellations and was also used for early stopping, so the network's threshold is noisier and slightly optimistic compared with Stage 2's.

## 5. Test-set comparison

| model | threshold | PR-AUC | recall | precision | cost INR per 1,000 orders | flagged per 1,000 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| Stage 2 best: e) XGBoost, scale_pos_weight=neg/pos | 0.6300 | 0.3434 | 0.5605 | 0.2404 | 5,204.8495 | 153.0100 | 0.7993 |
| PyTorch MLP (64-32-1) | 0.6800 | 0.2737 | 0.4268 | 0.2310 | 5,913.4615 | 121.2375 | 0.7699 |

Reference: never flagging anything costs INR 7,876 per 1,000 test orders. Confusion counts at the chosen thresholds (tn / fp / fn / tp): Stage 2 1957 / 278 / 69 / 88; network 2012 / 223 / 90 / 67.

With only 157 cancellations in the test set, differences can be noise. Paired bootstrap of the test orders (1,000 resamples, seed 42):

| quantity | point estimate | 95% bootstrap low | 95% bootstrap high |
|---|---|---|---|
| PR-AUC: network minus Stage 2 | -0.0697 | -0.1146 | -0.0252 |
| cost saving per 1,000 orders (INR): Stage 2 minus network (positive = network cheaper) | -708.6120 | -1,248.0665 | -169.3144 |

Operating cost:

| model | file size (MB) | ms per 1,000 orders (batch, this CPU) | serving dependency |
|---|---|---|---|
| Stage 2: e) XGBoost, scale_pos_weight=neg/pos | 0.0533 | 22.6293 | scikit-learn / XGBoost (no PyTorch) |
| PyTorch MLP | 0.0254 | 15.3589 | PyTorch needed at serving (large install) |

## 6. Recommendation

Serve the Stage 2 model: e) XGBoost, scale_pos_weight=neg/pos. On the same 2,392 test orders it costs INR 5,205 per 1,000 orders against 5,913 for the network (PR-AUC 0.343 versus 0.274); the 95% bootstrap interval of the network's saving, INR -1,248 to -169, is below zero, so the network shows no reliable accuracy gain. Stage 2 is easier to explain (linear coefficients or exact TreeSHAP) and simpler to operate: a 0.05 MB file that needs no PyTorch; batch latency is 23 ms versus 15 ms per 1,000 orders. Keep the network as a challenger and retest it when more data arrives.

(100 words)

## 7. Limitations

- One training run (one seed); a network's result varies a little with the seed, so small differences should not be over-read.
- The preprocessing statistics (imputer, scaler) were fitted on the whole training set, including the validation rows' features (no target), as in Stage 2.
- Class weighting inflates the network's probabilities; that is why the threshold is chosen by cost, not set to 0.5.
- A model file can run code when loaded: load `cancel_pipeline.joblib` and `cancel_mlp.pt` only from sources you trust (the checkpoint is loaded with `weights_only=True`).


