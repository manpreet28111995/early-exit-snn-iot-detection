"""Baselines: equal-width MLP, LightGBM, random forest, benign-only autoencoder (Meidan et al. style)."""
import math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, d_in, K, h1=128, h2=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2, bias=False), nn.ReLU(),
                                 nn.Linear(h2, K, bias=False))
        self.macs = d_in * h1 + h1 * h2 + h2 * K

    def forward(self, x):
        return self.net(x)


def train_mlp(Xtr, ytr, K, seed, epochs=12, bs=256, lr=3e-3, wd=1e-4, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = MLP(Xtr.shape[1], K)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n = len(Xtr)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(n / bs), pct_start=0.15)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            loss = F.cross_entropy(net(Xt[idx]), yt[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
    return net


@torch.no_grad()
def mlp_logits(net, X, bs=4096):
    net.eval()
    return np.concatenate([net(torch.from_numpy(X[i:i + bs])).numpy() for i in range(0, len(X), bs)])


def train_lgbm(Xtr, ytr, K, seed):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=0.1, subsample=0.8, subsample_freq=1,
                           colsample_bytree=0.8, n_jobs=1, random_state=seed, verbose=-1)
    m.fit(Xtr, ytr)
    return m


def train_rf(Xtr, ytr, K, seed):
    from sklearn.ensemble import RandomForestClassifier
    m = RandomForestClassifier(n_estimators=100, n_jobs=1, random_state=seed, min_samples_leaf=1)
    m.fit(Xtr, ytr)
    return m


def proba_full(model, X, K):
    p = model.predict_proba(X)
    out = np.zeros((len(X), K), np.float64)
    out[:, model.classes_] = p
    return out


class AE(nn.Module):
    """Symmetric autoencoder, hidden widths 75%, 50%, 33%, 25% of the input (Meidan et al., 2018)."""
    def __init__(self, d):
        super().__init__()
        w = [d, int(0.75 * d), int(0.5 * d), int(0.33 * d), int(0.25 * d)]
        enc, dec = [], []
        for a, b in zip(w[:-1], w[1:]):
            enc += [nn.Linear(a, b), nn.ReLU()]
        wr = w[::-1]
        for i, (a, b) in enumerate(zip(wr[:-1], wr[1:])):
            dec += [nn.Linear(a, b)] + ([nn.ReLU()] if i < len(wr) - 2 else [])
        self.enc, self.dec = nn.Sequential(*enc), nn.Sequential(*dec)

    def forward(self, x):
        return self.dec(self.enc(x))


def train_ae(Xben, seed, epochs=20, bs=256, lr=1e-3):
    torch.manual_seed(seed)
    net = AE(Xben.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.from_numpy(Xben); g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), bs):
            xb = Xt[perm[i:i + bs]]
            loss = F.mse_loss(net(xb), xb)
            opt.zero_grad(); loss.backward(); opt.step()
    return net


@torch.no_grad()
def ae_scores(net, X, bs=4096):
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs])
        out.append(((net(xb) - xb) ** 2).mean(1).numpy())
    return np.concatenate(out)
