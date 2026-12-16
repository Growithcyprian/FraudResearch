"""Neural models reproduced from the audited studies, for E1.

du   : Du et al. [7], as in their released code: an autoencoder
       (30 -> 256 -> 128 -> 64, Mish, L2) whose 64-unit encoding feeds LightGBM.
lstm : Sulaiman et al. [6]: one LSTM layer and one dense layer, reading each
       transaction's features as a sequence. Settings the paper does not report
       are filled with mid-range values from the search space it lists.
"""
import os

import numpy as np
import torch
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn

torch.set_num_threads(os.cpu_count() or 1)


def _batches(n, size, rng):
    idx = rng.permutation(n)
    for i in range(0, n, size):
        yield idx[i:i + size]


def _fit_torch(model, loss_fn, X, Y, seed, epochs, batch, lr, weight_decay=0.0, patience=None):
    """Adam training with an optional 10% early-stopping split of the training rows."""
    rng = np.random.default_rng(seed)
    X, Y = torch.as_tensor(X, dtype=torch.float32), torch.as_tensor(Y, dtype=torch.float32)
    if patience:
        cut = rng.permutation(len(X))
        n_val = max(1, len(X) // 10)
        Xv, Yv, X, Y = X[cut[:n_val]], Y[cut[:n_val]], X[cut[n_val:]], Y[cut[n_val:]]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_state, wait = np.inf, None, 0
    for _ in range(epochs):
        model.train()
        for b in _batches(len(X), batch, rng):
            opt.zero_grad()
            loss = loss_fn(model(X[b]), Y[b])
            loss.backward()
            opt.step()
        if patience:
            model.eval()
            with torch.no_grad():
                v = float(loss_fn(model(Xv), Yv))
            if v < best - 1e-6:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                wait += 1
                if wait >= patience:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


class _AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        m = nn.Mish()
        self.encoder = nn.Sequential(nn.Linear(d, 256), m, nn.Linear(256, 128), m, nn.Linear(128, 64))
        self.decoder = nn.Sequential(m, nn.Linear(64, 64), m, nn.Linear(64, 128), m,
                                     nn.Linear(128, 256), m, nn.Linear(256, d))

    def forward(self, x):
        return self.decoder(self.encoder(x))


class DuAELightGBM(BaseEstimator, ClassifierMixin):
    def __init__(self, seed=0, epochs=100):
        self.seed = seed
        self.epochs = epochs

    def _encode(self, X):
        with torch.no_grad():
            return self.ae_.encoder(torch.as_tensor(np.asarray(X), dtype=torch.float32)).numpy()

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        self.ae_ = _fit_torch(_AE(X.shape[1]), nn.MSELoss(), X, X, self.seed,
                              epochs=self.epochs, batch=256, lr=1e-3,
                              weight_decay=1e-4, patience=10)
        self.clf_ = LGBMClassifier(
            num_leaves=5, learning_rate=0.05, n_estimators=720, max_bin=55,
            subsample=0.8, subsample_freq=5, colsample_bytree=0.2319,
            min_child_samples=6, min_child_weight=11,
            random_state=self.seed, n_jobs=-1, verbose=-1,
        ).fit(self._encode(X), y)
        self.classes_ = self.clf_.classes_
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._encode(X))


class _LSTMNet(nn.Module):
    def __init__(self, units, dropout):
        super().__init__()
        self.lstm = nn.LSTM(1, units, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(units, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x.unsqueeze(-1))
        return self.out(self.drop(h[-1])).squeeze(-1)


class SulaimanLSTM(BaseEstimator, ClassifierMixin):
    def __init__(self, seed=0, units=64, dropout=0.2, epochs=10, batch=512, lr=1e-3):
        self.seed, self.units, self.dropout = seed, units, dropout
        self.epochs, self.batch, self.lr = epochs, batch, lr

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.net_ = _fit_torch(_LSTMNet(self.units, self.dropout), nn.BCEWithLogitsLoss(),
                               np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.float32),
                               self.seed, epochs=self.epochs, batch=self.batch, lr=self.lr,
                               patience=2)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        with torch.no_grad():
            p = torch.sigmoid(self.net_(torch.as_tensor(np.asarray(X), dtype=torch.float32))).numpy()
        return np.column_stack([1 - p, p]).astype(np.float64)


def make_neural(name, seed):
    if name == "du":
        return DuAELightGBM(seed=seed)
    if name == "lstm":
        return SulaimanLSTM(seed=seed)
    raise ValueError(name)