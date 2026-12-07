"""E6: wall-clock latency at batch size 1 on one CPU thread (fold 0, seed 0 models). Run on an idle machine."""
import os, sys, json, time
import numpy as np, torch
torch.set_num_threads(1)
from common import *
from snn import *
from baselines import *
import run_experiments as R

FOLD, N = 0, 500
s, sp, X, y = None, None, None, None
from run_robust import setup
s, sp, X, y = setup(FOLD)
Xt = X[sp['test']][np.random.RandomState(0).permutation(sp['test'].sum())[:N]]
K = 11

def timeit(fn, xs, warm=30):
    for x in xs[:warm]: fn(x)
    t = []
    for x in xs:
        t0 = time.perf_counter(); fn(x); t.append((time.perf_counter() - t0) * 1e3)
    t = np.array(t)
    return dict(mean_ms=float(t.mean()), median_ms=float(np.median(t)), p95_ms=float(np.percentile(t, 95)))

@torch.no_grad()
def snn_one(net, x, tau, T=16):
    """Single-sample inference with the stopping rule evaluated at every step."""
    xt = torch.from_numpy(x[None]); I1 = net.fc1(xt)
    v1 = torch.zeros(1, net.h1); v2 = torch.zeros(1, net.h2); acc = torch.zeros(1, net.K)
    for t in range(T):
        v1 = net.beta * v1 + I1; s1 = (v1 > net.theta).float(); v1 = v1 - net.theta * s1
        v2 = net.beta * v2 + net.fc2(s1); s2 = (v2 > net.theta).float(); v2 = v2 - net.theta * s2
        acc = acc + net.fc3(s2)
        if tau is not None:
            z = acc / (t + 1); top2 = torch.topk(z, 2).values[0]
            if float(top2[0] - top2[1]) > tau: return int(z.argmax()), t + 1
    return int((acc / T).argmax()), T

res = {}
net = LIFNet(X.shape[1], K, T=16); net.load_state_dict(torch.load(os.path.join(R.CACHE, 'tag-main_p-lodo_v-snn_ps16_f-0_s-0_j-0.pt'))); net.eval()
Zc, _ = infer_snn(net, X[sp['cald']]); cc, pc = margins(Zc)
for eps in (0.01, 0.05):
    tau = conformal_threshold(disagreement_scores(cc, pc), eps)
    steps = []
    def f(x, tau=tau): steps.append(snn_one(net, x, tau)[1])
    r = timeit(f, Xt); r['mean_exit_step'] = float(np.mean(steps[30:])); r['tau'] = tau
    res[f'snn_exit_eps{eps}'] = r
res['snn_T16'] = timeit(lambda x: snn_one(net, x, None, 16), Xt)
res['snn_T4'] = timeit(lambda x: snn_one(net, x, None, 4), Xt)
mlp = train_mlp(X[sp['train']], y[sp['train']], K, 0, epochs=R.EPOCHS)
with torch.no_grad(): res['mlp'] = timeit(lambda x: mlp(torch.from_numpy(x[None])), Xt)
lg = train_lgbm(X[sp['train']], y[sp['train']], K, 0); res['lgbm'] = timeit(lambda x: lg.predict_proba(x[None]), Xt)
rf = train_rf(X[sp['train']], y[sp['train']], K, 0); res['rf'] = timeit(lambda x: rf.predict_proba(x[None]), Xt)
import platform
res['_env'] = dict(torch=torch.__version__, threads=1, machine=platform.processor() or platform.machine(), n=N, fold=FOLD)
json.dump(res, open(os.path.join(RES, 'e6_latency.json'), 'w'), indent=1)
for k, v in res.items(): print(k, v)
