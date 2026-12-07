"""Leaky integrate-and-fire SNN with surrogate-gradient training, per-timestep supervision,
confidence-margin early exit with split-conformal threshold calibration, and operation counting."""
import math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F


class ArctanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v, alpha):
        ctx.save_for_backward(v)
        ctx.alpha = alpha
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        a = ctx.alpha
        return g * (a / 2) / (1 + (math.pi / 2 * a * v) ** 2), None


spike = ArctanSpike.apply


class LIFNet(nn.Module):
    """in -> H1 -> H2 -> K. Hidden layers spike; the readout is a non-spiking accumulator.
    encoding: 'direct' (analog input current, first layer evaluated once) or 'poisson' (Bernoulli spikes)."""
    def __init__(self, d_in, K, h1=128, h2=64, T=16, beta=0.9, theta=1.0, alpha=2.0, encoding='direct'):
        super().__init__()
        self.d_in, self.K, self.h1, self.h2, self.T = d_in, K, h1, h2, T
        self.beta, self.theta, self.alpha, self.encoding = beta, theta, alpha, encoding
        self.fc1 = nn.Linear(d_in, h1, bias=True)
        self.fc2 = nn.Linear(h1, h2, bias=False)
        self.fc3 = nn.Linear(h2, K, bias=False)

    def forward(self, x, T=None, count=False):
        """Returns running-mean logits (B, T, K); with count=True also cumulative operation counts (B, T, 4):
        [mac_first_layer, ac_synaptic, neuron_updates, spikes_total]."""
        T = T or self.T
        B = x.shape[0]
        dev = x.device
        v1 = torch.zeros(B, self.h1, device=dev); v2 = torch.zeros(B, self.h2, device=dev)
        acc = torch.zeros(B, self.K, device=dev)
        if self.encoding == 'direct':
            I1 = self.fc1(x)
        else:
            p = ((x + 3.0) / 6.0).clamp(0, 1)
        outs, ops = [], []
        mac = torch.zeros(B, device=dev); ac = torch.zeros(B, device=dev)
        upd = torch.zeros(B, device=dev); spk = torch.zeros(B, device=dev)
        for t in range(T):
            if self.encoding == 'poisson':
                inp = (torch.rand_like(p) < p).to(x.dtype)
                I1 = self.fc1(inp)
                if count:
                    ac = ac + inp.sum(1) * self.h1
                    spk = spk + inp.sum(1)
            elif count and t == 0:
                mac = mac + self.d_in * self.h1
            v1 = self.beta * v1 + I1
            s1 = spike(v1 - self.theta, self.alpha)
            v1 = v1 - self.theta * s1.detach()
            v2 = self.beta * v2 + self.fc2(s1)
            s2 = spike(v2 - self.theta, self.alpha)
            v2 = v2 - self.theta * s2.detach()
            acc = acc + self.fc3(s2)
            outs.append(acc / (t + 1))
            if count:
                n1 = s1.detach().sum(1); n2 = s2.detach().sum(1)
                ac = ac + n1 * self.h2 + n2 * self.K
                upd = upd + (self.h1 + self.h2 + self.K)
                spk = spk + n1 + n2
                ops.append(torch.stack([mac, ac, upd, spk], 1))
        z = torch.stack(outs, 1)
        if count:
            return z, torch.stack(ops, 1)
        return z


def train_snn(Xtr, ytr, K, seed, T=16, epochs=12, bs=256, lr=3e-3, wd=1e-4, loss_mode='perstep',
              encoding='direct', h1=128, h2=64, log=None):
    torch.manual_seed(seed); np.random.seed(seed)
    net = LIFNet(Xtr.shape[1], K, h1, h2, T=T, encoding=encoding)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n = len(Xtr)
    steps = epochs * math.ceil(n / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    Xt = torch.from_numpy(Xtr); yt = torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=g)
        tot, cnt = 0.0, 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            z = net(Xt[idx])
            if loss_mode == 'perstep':
                loss = F.cross_entropy(z.reshape(-1, K), yt[idx].repeat_interleave(T))
            else:
                loss = F.cross_entropy(z[:, -1], yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step()
            tot += loss.item() * len(idx); cnt += len(idx)
        if log:
            log(f'    ep {ep + 1}/{epochs} loss {tot / cnt:.4f} t={time.time() - t0:.0f}s')
    return net


@torch.no_grad()
def infer_snn(net, X, T=None, bs=2048, seed=0):
    """Returns logits (N, T, K) float32 and cumulative ops (N, T, 4) float64."""
    net.eval()
    torch.manual_seed(seed)
    Z, O = [], []
    Xt = torch.from_numpy(X)
    for i in range(0, len(X), bs):
        z, o = net(Xt[i:i + bs], T=T, count=True)
        Z.append(z.numpy()); O.append(o.double().numpy())
    return np.concatenate(Z), np.concatenate(O)


# ---------------------------------------------------------------- early exit
def margins(Z):
    """Z: (N, T, K) running-mean logits -> top1-top2 margin (N, T) and argmax (N, T)."""
    part = np.partition(Z, -2, axis=-1)
    return part[..., -1] - part[..., -2], Z.argmax(-1)


def maxprob(Z):
    z = Z - Z.max(-1, keepdims=True)
    e = np.exp(z)
    p = e / e.sum(-1, keepdims=True)
    return p.max(-1), Z.argmax(-1)


def disagreement_scores(conf, pred):
    """s_i = largest confidence over steps t<T whose prediction differs from the step-T prediction (0 if none)."""
    N, T = conf.shape
    diff = pred[:, :-1] != pred[:, -1:]
    s = np.where(diff, conf[:, :-1], -np.inf).max(1)
    return np.where(np.isfinite(s), s, 0.0)


def conformal_threshold(s, eps):
    """k-th smallest calibration score, k = ceil((n+1)(1-eps)); +inf (never exit early) if k > n.
    With the strict exit rule conf_t > tau, exchangeability gives P(exit prediction != step-T prediction) <= eps."""
    n = len(s)
    k = math.ceil((n + 1) * (1 - eps))
    if k > n:
        return float('inf')
    return float(np.sort(s)[k - 1])


def exit_step(conf, tau, t_min=1):
    """1-based first step with conf > tau (and t >= t_min); T if none."""
    N, T = conf.shape
    ok = conf > tau
    ok[:, :t_min - 1] = False
    first = np.where(ok.any(1), ok.argmax(1) + 1, T)
    return first


def apply_exit(Z, O, e):
    """Gather prediction, logits and cumulative ops at exit steps e (1-based)."""
    i = np.arange(len(e))
    return Z[i, e - 1], O[i, e - 1]


# ---------------------------------------------------------------- energy proxy
E_MAC_PJ, E_AC_PJ = 4.6, 0.9   # 32-bit float, 45 nm (Horowitz, ISSCC 2014)


def energy_pj(mac, ac, e_mac=E_MAC_PJ, e_ac=E_AC_PJ):
    return mac * e_mac + ac * e_ac
