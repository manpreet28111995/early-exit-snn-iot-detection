"""Shared data loading, preprocessing and metrics."""
import os, sys, json, time, math
import numpy as np
from sklearn.metrics import (f1_score, matthews_corrcoef, roc_curve, roc_auc_score,
                             average_precision_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'data')
RES = os.path.join(ROOT, 'results')
LOGS = os.path.join(ROOT, 'logs')


def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))


def load_sample(path=None):
    """Block sample. Exact duplicates (64-bit row hash over all 115 columns at float64) are removed within each
    device (first occurrence kept). Rows that also occur in another device are kept and flagged (seen_other)."""
    d = np.load(path or os.path.join(DATA, 'sample_raw.npz'), allow_pickle=False)
    X, y, dev, blk, row, h = (d[k] for k in ('X', 'y', 'dev', 'blk', 'row', 'hash64'))
    seen = np.load(os.path.join(DATA, 'sample_seen_other.npy'))
    n0 = len(y)
    key = np.stack([dev.astype(np.int64), h.view(np.int64)], 1)
    _, uniq = np.unique(key, axis=0, return_index=True)
    keep = np.zeros(n0, bool); keep[uniq] = True
    info = dict(n_raw=int(n0), n_after=int(keep.sum()), n_within_device_dups_removed=int(n0 - keep.sum()),
                seen_other_pct=round(100 * float(seen[keep].mean()), 2))
    return dict(X=X[keep], y=y[keep].astype(np.int64), dev=dev[keep].astype(np.int64),
                blk=blk[keep].astype(np.int64), row=row[keep], seen_other=seen[keep],
                cols=[str(c) for c in d['cols']], classes=[str(c) for c in d['classes']],
                devices=[str(c) for c in d['devices']], info=info)


class Prep:
    """signed log1p + standardisation fitted on training rows only."""
    def __init__(self, use_jit=False, cols=None):
        self.use_jit = use_jit
        jit = [('HH_jit' in c) and (c.endswith('_mean') or c.endswith('_variance')) for c in cols]
        assert sum(jit) == 10
        self.sel = np.array([use_jit or (not j) for j in jit])

    def fit(self, X):
        Z = slog(X[:, self.sel].astype(np.float64))
        self.mu = Z.mean(0); self.sd = Z.std(0); self.sd[self.sd < 1e-6] = 1.0
        return self

    def transform(self, X):
        Z = slog(X[:, self.sel].astype(np.float64))
        return np.clip((Z - self.mu) / self.sd, -8, 8).astype(np.float32)


def binary_metrics(y, score):
    yb = (y > 0).astype(int)
    out = {}
    if yb.min() == yb.max():
        return out
    fpr, tpr, _ = roc_curve(yb, score)
    out['auroc'] = float(roc_auc_score(yb, score))
    out['tpr_at_1fpr'] = float(tpr[fpr <= 0.01].max())
    out['fpr_at_99tpr'] = float(fpr[tpr >= 0.99].min()) if (tpr >= 0.99).any() else 1.0
    out['auprc_attack'] = float(average_precision_score(yb, score))
    out['auprc_benign'] = float(average_precision_score(1 - yb, -score))
    return out


def all_metrics(y, pred, score):
    """y, pred: class ids with 0 = benign; score: higher = more likely attack."""
    labs = np.unique(y)
    m = dict(macro_f1_11=float(f1_score(y, pred, labels=labs, average='macro', zero_division=0)),
             acc=float((y == pred).mean()))
    yb, pb = (y > 0).astype(int), (pred > 0).astype(int)
    m['macro_f1_bin'] = float(f1_score(yb, pb, average='macro', zero_division=0))
    m['mcc_bin'] = float(matthews_corrcoef(yb, pb)) if yb.min() != yb.max() else float('nan')
    m['benign_recall'] = float(((pb == 0) & (yb == 0)).sum() / max(1, (yb == 0).sum()))
    m['attack_recall'] = float(((pb == 1) & (yb == 1)).sum() / max(1, (yb == 1).sum()))
    m.update(binary_metrics(y, score))
    return m


def softmax(z, axis=-1):
    z = z - z.max(axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis, keepdims=True)
