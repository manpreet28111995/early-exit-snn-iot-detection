"""Resumable experiment runner. Usage: python run_experiments.py <worker_id> <n_workers> <suite>
Each job writes results/runs/<job>.json (and cache/<job>.npz for SNN runs); finished jobs are skipped."""
import os, sys, json, time, hashlib
import numpy as np, torch
torch.set_num_threads(1)
from common import *
from snn import *
from baselines import *

RUNS = os.path.join(RES, 'runs'); CACHE = os.path.join(ROOT, 'cache')
os.makedirs(RUNS, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
K = 11
EPOCHS = 12
_S = {}

def sample():
    if 'S' not in _S:
        _S['S'] = load_sample()
    return _S['S']

def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)

# ------------------------------------------------------------------ splits
def split_lodo(s, fold):
    """test device = fold, calibration device = fold+1, 15% of training blocks held out as block-calibration."""
    dev, y, blk = s['dev'], s['y'], s['blk']
    te = dev == fold
    cd = dev == (fold + 1) % 9
    trd = ~te & ~cd
    key = (dev * 100 + y) * 1000 + blk
    ukeys = np.unique(key[trd])
    rng = np.random.RandomState(1000 + fold)
    cal_keys = rng.choice(ukeys, size=int(round(0.15 * len(ukeys))), replace=False)
    calb = trd & np.isin(key, cal_keys)
    tr = trd & ~calb
    return dict(train=tr, calb=calb, cald=cd, test=te)

def split_protocol(s, protocol, seed):
    dev, y, blk = s['dev'], s['y'], s['blk']
    n = len(y)
    rng = np.random.RandomState(seed)
    if protocol == 'random':
        te = np.zeros(n, bool)
        for c in range(K):
            idx = np.where(y == c)[0]
            te[rng.choice(idx, size=int(round(0.2 * len(idx))), replace=False)] = True
    else:
        key = (dev * 100 + y) * 1000 + blk
        uk = np.unique(key)
        tk = rng.choice(uk, size=int(round(0.2 * len(uk))), replace=False)
        te = np.isin(key, tk)
    return dict(train=~te, test=te)

# ------------------------------------------------------------------ evaluation
def eval_probs(y, P, novel=None):
    """P: (N,K) class probabilities."""
    pred = P.argmax(1); score = 1 - P[:, 0]
    m = all_metrics(y, pred, score)
    if novel is not None and novel.any():
        m['novel'] = all_metrics(y[novel], pred[novel], score[novel])
        m['novel_n'] = int(novel.sum())
    return m

def snn_job(job, s, X, y, sp, prep):
    v = job['variant']; seed = job['seed']
    cfg = dict(T=16, loss_mode='perstep', encoding='direct')
    if v.startswith('snn_fin'): cfg.update(T=int(v[7:]), loss_mode='final')
    elif v == 'snn_pois16': cfg.update(encoding='poisson')
    elif v.startswith('snn_ps'): cfg.update(T=int(v[6:]))
    elif v == 'snn_pois16_fin': cfg.update(encoding='poisson', loss_mode='final')
    t0 = time.time()
    net = train_snn(X[sp['train']], y[sp['train']], K, seed, epochs=EPOCHS, **cfg)
    ttrain = time.time() - t0
    T = cfg['T']
    out = {}
    sets = {k: sp[k] for k in ('test', 'calb', 'cald') if k in sp}
    cache = {}
    for name, m in sets.items():
        Z, O = infer_snn(net, X[m], T=T, seed=seed)
        cache[f'{name}_Z'] = Z.astype(np.float16); cache[f'{name}_O'] = O.astype(np.float32); cache[f'{name}_y'] = y[m]
        cache[f'{name}_novel'] = ~s['seen_other'][m]
    Zt = cache['test_Z'].astype(np.float32)
    P = softmax(Zt[:, -1])
    out['metrics'] = eval_probs(y[sp['test']], P, ~s['seen_other'][sp['test']])
    out['ops_full'] = dict(zip(['mac', 'ac', 'upd', 'spikes'], cache['test_O'][:, -1].mean(0).tolist()))
    out['train_time_s'] = ttrain
    out['cfg'] = cfg
    torch.save(net.state_dict(), os.path.join(CACHE, job['id'] + '.pt'))
    if job.get('save_cache', True):
        np.savez_compressed(os.path.join(CACHE, job['id'] + '.npz'), **cache)
    return out, net

def run_job(job):
    s = sample()
    use_jit = job.get('jit', False)
    prep = Prep(use_jit, s['cols'])
    if job['protocol'] == 'lodo':
        sp = split_lodo(s, job['fold'])
    else:
        sp = split_protocol(s, job['protocol'], job['seed'])
    prep.fit(s['X'][sp['train']])
    X = np.zeros((len(s['y']), prep.sel.sum()), np.float32)
    for k in ('train', 'test', 'calb', 'cald'):
        if k in sp:
            X[sp[k]] = prep.transform(s['X'][sp[k]])
    y = s['y']
    v = job['variant']; seed = job['seed']
    novel_te = ~s['seen_other'][sp['test']]
    out = dict(job=job, n_train=int(sp['train'].sum()), n_test=int(sp['test'].sum()), n_features=int(X.shape[1]))
    t0 = time.time()
    if v.startswith('snn'):
        r, net = snn_job(job, s, X, y, sp, prep); out.update(r)
    elif v == 'mlp':
        net = train_mlp(X[sp['train']], y[sp['train']], K, seed, epochs=EPOCHS)
        P = softmax(mlp_logits(net, X[sp['test']]))
        out['metrics'] = eval_probs(y[sp['test']], P, novel_te); out['macs'] = net.macs
    elif v in ('lgbm', 'rf'):
        m = (train_lgbm if v == 'lgbm' else train_rf)(X[sp['train']], y[sp['train']], K, seed)
        P = proba_full(m, X[sp['test']], K)
        out['metrics'] = eval_probs(y[sp['test']], P, novel_te)
    elif v == 'ae':
        trb = sp['train'] & (y == 0)
        net = train_ae(X[trb], seed)
        sc = ae_scores(net, X[sp['test']])
        thr_src = sp['calb'] if 'calb' in sp else sp['train']
        e_b = ae_scores(net, X[thr_src & (y == 0)])
        thr = float(e_b.mean() + e_b.std())
        yt = y[sp['test']]; pred = (sc > thr).astype(int)
        m = dict(binary_metrics(yt, sc)); yb = (yt > 0).astype(int)
        from sklearn.metrics import f1_score, matthews_corrcoef
        m['macro_f1_bin'] = float(f1_score(yb, pred, average='macro')); m['mcc_bin'] = float(matthews_corrcoef(yb, pred))
        m['benign_recall'] = float(((pred == 0) & (yb == 0)).sum() / (yb == 0).sum())
        m['attack_recall'] = float(((pred == 1) & (yb == 1)).sum() / (yb == 1).sum())
        out['metrics'] = m; out['threshold'] = thr
    out['wall_s'] = time.time() - t0
    return out

# ------------------------------------------------------------------ job suites
def jid(**k):
    return '_'.join(f'{a}-{b}' for a, b in k.items())

def mk(protocol, variant, fold, seed, jit=False, tag='main', **extra):
    j = dict(protocol=protocol, variant=variant, fold=fold, seed=seed, jit=jit, tag=tag, **extra)
    j['id'] = jid(tag=tag, p=protocol, v=variant, f=fold, s=seed, j=int(jit))
    return j

def suite(name):
    J = []
    if name == 'main':      # E2: leave-one-device-out main comparison, 3 seeds
        for seed in range(3):
            for f in range(9):
                for v in ('snn_ps16', 'snn_fin16', 'snn_fin8', 'snn_fin4', 'mlp', 'lgbm', 'rf', 'ae'):
                    J.append(mk('lodo', v, f, seed))
    elif name == 'protocol':  # E1: split protocol study
        for seed in range(3):
            for prot in ('random', 'block'):
                for jit in (False, True):
                    for v in ('mlp', 'lgbm', 'snn_ps16'):
                        J.append(mk(prot, v, -1, seed, jit, tag='e1', save_cache=False))
        for f in range(9):
            for v in ('mlp', 'lgbm', 'snn_ps16'):
                J.append(mk('lodo', v, f, 0, True, tag='e1'))
    elif name == 'ablate':    # E4: encoding and horizon ablations, 1 seed
        for f in range(9):
            for v in ('snn_pois16', 'snn_ps8', 'snn_ps32', 'snn_pois16_fin'):
                J.append(mk('lodo', v, f, 0, False, tag='e4'))
    return J

def main():
    wid, nw, sname = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    J = suite(sname)
    mine = J[wid::nw]
    log(f'suite {sname}: {len(J)} jobs, worker {wid}/{nw} has {len(mine)}')
    for i, job in enumerate(mine):
        fp = os.path.join(RUNS, job['id'] + '.json')
        if os.path.exists(fp):
            continue
        t0 = time.time()
        try:
            r = run_job(job)
        except Exception as e:
            import traceback
            log(f'FAILED {job["id"]}: {e}\n{traceback.format_exc()}')
            json.dump(dict(job=job, error=str(e)), open(fp + '.failed', 'w'))
            continue
        json.dump(r, open(fp, 'w'))
        m = r['metrics']
        log(f'[{i + 1}/{len(mine)}] {job["id"]} done {time.time() - t0:.0f}s f1_11={m.get("macro_f1_11", float("nan")):.4f} f1_bin={m.get("macro_f1_bin", float("nan")):.4f} tpr1={m.get("tpr_at_1fpr", float("nan")):.4f}')

if __name__ == '__main__':
    main()
