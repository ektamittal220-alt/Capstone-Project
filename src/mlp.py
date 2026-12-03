"""Part B, Stage 3: the PyTorch neural-network challenger for cancellation risk.

All torch code lives here so the rest of the pipeline stays torch-free.

Architecture (input = number of preprocessed features d):
    Linear(d, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)
The output layer has neither batch normalisation nor ReLU; it returns a logit (sigmoid is applied inside the
loss, BCEWithLogitsLoss, which is the numerically stable "combined logits" form of sigmoid + BCE).
"""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
H1, H2 = 64, 32


class CancelMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.fc1 = nn.Linear(n_features, H1)
        self.bn1 = nn.BatchNorm1d(H1)            # batch norm BEFORE the activation
        self.fc2 = nn.Linear(H1, H2)
        self.bn2 = nn.BatchNorm1d(H2)
        self.out = nn.Linear(H2, 1)              # no batch norm, no ReLU after the output layer
        for layer in (self.fc1, self.fc2, self.out):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")   # He initialisation
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = torch.relu(self.bn1(self.fc1(x)))
        x = torch.relu(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)            # raw logits, shape (batch,)


def architecture_text(n_features):
    return str(CancelMLP(n_features))


def parameter_counts(n_features):
    """Parameter count two ways. Batch-norm running mean/variance are buffers, not parameters;
    only the scale (weight) and shift (bias) of each batch-norm layer are trainable."""
    d = n_features
    formula = (d * H1 + H1) + (H1 * H2 + H2) + (H2 * 1 + 1) + 2 * H1 + 2 * H2
    library = sum(p.numel() for p in CancelMLP(d).parameters())
    return {"formula": int(formula), "library": int(library)}


def fit(X_tr, y_tr, X_va, y_va, ckpt_path, max_epochs=60, patience=8, batch_size=256, lr=1e-3, seed=SEED):
    """Train with Adam + ReduceLROnPlateau and early stopping on validation precision-recall AUC.

    Returns a dict with the per-epoch history, the best epoch, whether early stopping triggered, and the
    validation logits of the model that carries the best weights (used for the checkpoint check)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_features = X_tr.shape[1]
    model = CancelMLP(n_features)
    X_tr_t = torch.as_tensor(np.asarray(X_tr), dtype=torch.float32)
    y_tr_t = torch.as_tensor(np.asarray(y_tr), dtype=torch.float32)
    X_va_t = torch.as_tensor(np.asarray(X_va), dtype=torch.float32)
    y_va_t = torch.as_tensor(np.asarray(y_va), dtype=torch.float32)
    y_va_np = np.asarray(y_va).astype(int)

    # positive class weighted by the negative-to-positive ratio of the training labels
    pos_weight = torch.tensor([float((np.asarray(y_tr) == 0).sum() / (np.asarray(y_tr) == 1).sum())])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    gen = torch.Generator()
    gen.manual_seed(seed)
    # drop_last=True: a final batch of size 1 would crash batch normalisation in training mode
    loader = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=batch_size, shuffle=True,
                        drop_last=True, generator=gen)

    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    history, best_ap, best_epoch, bad, best_state, early_stopped = [], -1.0, 0, 0, None, False
    for epoch in range(1, max_epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in loader:
            optimizer.zero_grad()                # step 1: zero the gradients
            logits = model(xb)                   # step 2: forward pass
            loss = loss_fn(logits, yb)           # step 3: loss
            loss.backward()                      # step 4: backward pass
            optimizer.step()                     # step 5: optimiser step
            running += loss.item() * len(xb)
            seen += len(xb)
        lr_used = optimizer.param_groups[0]["lr"]            # learning rate used during this epoch

        model.eval()
        with torch.no_grad():                                # evaluation without gradient tracking
            val_logits = model(X_va_t)
            val_loss = float(loss_fn(val_logits, y_va_t).item())
            val_proba = torch.sigmoid(val_logits).numpy()
        val_ap = float(average_precision_score(y_va_np, val_proba))
        scheduler.step(val_ap)                               # reduce the learning rate on a plateau
        history.append({"epoch": epoch, "train_loss": running / seen, "val_loss": val_loss,
                        "val_pr_auc": val_ap, "lr": lr_used})
        print(f"epoch {epoch:2d}  train loss {running / seen:.4f}  val loss {val_loss:.4f}  "
              f"val PR-AUC {val_ap:.4f}  lr {lr_used:.2e}", flush=True)

        if val_ap > best_ap:
            best_ap, best_epoch, bad = val_ap, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(model.state_dict(), str(ckpt_path))   # best weights so far
        else:
            bad += 1
            if bad >= patience:                              # early stopping
                early_stopped = True
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        ref_val_logits = model(X_va_t).numpy()
    return {"history": history, "best_epoch": best_epoch, "stopped_epoch": history[-1]["epoch"],
            "early_stopped": early_stopped, "best_val_pr_auc": best_ap, "ref_val_logits": ref_val_logits}


def load_predictor(ckpt_path, n_features):
    """Build a FRESH model, load the saved weights into it and return a function X -> logits (numpy)."""
    fresh = CancelMLP(n_features)
    fresh.load_state_dict(torch.load(str(ckpt_path), map_location="cpu", weights_only=True))
    fresh.eval()

    def predict_logits(X):
        with torch.no_grad():
            return fresh(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()
    return predict_logits