"""E7: leave-one-attack-family-out on the CIC IoT-2023 Hugging Face mirror (third-party subsample).
Usage: python run_e7.py <worker_id> <n_workers>"""
import os, sys, json, time
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from common import *
from snn import *
from baselines import *

CIC = os.environ.get('CIC_DIR', os.path.join(ROOT, 'data_cic'))
RUNS = os.path.join(RES, 'runs_e7'); CACHE = os.path.join(ROOT, 'cache_e7')
os.makedirs(RUNS, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
EPOCHS = 12
FAM = ['BruteForce', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web-based']   # attack families
CLS = ['Benign'] + FAM                                                           # class ids 0..7
K = len(CLS)
CAP = 10000


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def load_clean():
    cache = os.path.join(CACHE, 'clean.npz')
    if os.path.exists(cache):
        d = np.load(cache); return d['X'], d['y'], json.load(open(os.path.join(CACHE, 'clean_info.json')))
    tr = pd.read_parquet(f'{CIC}/random/train-00000-of-00001.parquet')
    te = pd.read_parquet(f'{CIC}/random/test-00000-of-00001.parquet')
    df = pd.concat([tr, te], ignore_index=True)
    feats = [c for c in df.columns if c not in ('Label', 'attack_class', 'label')]
    h = pd.util.hash_pandas_object(df[feats], index=False).values
    cid = df.attack_class.map({c: i for i, c in enumerate(CLS)}).values
    n0 = len(df)
    g = pd.DataFrame({'h': h, 'c': cid}).groupby('h').c.nunique()
    conflict = np.isin(h, g[g > 1].index.values)
    keep = ~conflict
    idx = np.where(keep)[0]
    _, u = np.unique(h[idx], return_index=True)
    k2 = np.zeros(n0, bool); k2[idx[np.sort(u)]] = True
    info = dict(rows_raw=int(n0), rows_conflict=int(conflict.sum()), rows_after=int(k2.sum()), n_features=len(feats),
                per_class={c: int((cid[k2] == i).sum()) for i, c in enumerate(CLS)})
    X = df.loc[k2, feats].values.astype(np.float32); y = cid[k2].astype(np.int64)
    np.savez_compressed(cache, X=X, y=y); json.dump(info, open(os.path.join(CACHE, 'clean_info.json'), 'w'))
    return X, y, info


def split(y, fam, seed=0):
    """fam: held-out family id (1..7); calibration family = next family (cyclic)."""
    cal_f = (fam % 7) + 1
    rng = np.random.RandomState(500 + fam)
    sp = {k: np.zeros(len(y), bool) for k in ('train', 'calb', 'cald', 'test')}
    ben = np.where(y == 0)[0]; ben = rng.permutation(ben)
    nb = len(ben); a, b, c = int(0.7 * nb), int(0.8 * nb), int(0.9 * nb)
    sp['train'][ben[:a]] = True; sp['calb'][ben[a:b]] = True; sp['cald'][ben[b:c]] = True; sp['test'][ben[c:]] = True
    for f in range(1, 8):
        idx = rng.permutation(np.where(y == f)[0])[:CAP]
        if f == fam:
            sp['test'][idx] = True
        elif f == cal_f:
            sp['cald'][idx] = True
        else:
            m = int(0.85 * len(idx)); sp['train'][idx[:m]] = True; sp['calb'][idx[m:]] = True
    # cap benign sets to keep evaluation sizes comparable
    for k in ('calb', 'cald', 'test'):
        idx = np.where(sp[k] & (y == 0))[0]
        if len(idx) > CAP:
            sp[k][idx[CAP:]] = False
    return sp


def run_job(job, X0, y0):
    fam, v, seed = job['fold'], job['variant'], job['seed']
    sp = split(y0, fam)
    prep = Prep.__new__(Prep)
    Z = slog(X0.astype(np.float64)); mu = Z[sp['train']].mean(0); sd = Z[sp['train']].std(0); sd[sd < 1e-6] = 1
    X = np.clip((Z - mu) / sd, -8, 8).astype(np.float32)
    ytr = y0[sp['train']]
    out = dict(job=job, n_train=int(sp['train'].sum()), n_test=int(sp['test'].sum()), n_features=int(X.shape[1]),
               heldout=CLS[fam])
    t0 = time.time()
    yt = y0[sp['test']]; y01 = (yt > 0).astype(int)
    if v.startswith('snn'):
        cfg = dict(T=16, loss_mode='perstep', encoding='direct')
        if v.startswith('snn_fin'): cfg.update(T=int(v[7:]), loss_mode='final')
        net = train_snn(X[sp['train']], ytr, K, seed, epochs=EPOCHS, **cfg)
        cache = {}
        for name in ('test', 'calb', 'cald'):
            Zl, O = infer_snn(net, X[sp[name]], T=cfg['T'], seed=seed)
            cache[f'{name}_Z'] = Zl.astype(np.float16); cache[f'{name}_O'] = O.astype(np.float32)
            cache[f'{name}_y'] = y0[sp[name]]
        np.savez_compressed(os.path.join(CACHE, job['id'] + '.npz'), **cache)
        P = softmax(cache['test_Z'][:, -1].astype(np.float32))
        out['ops_full'] = dict(zip(['mac', 'ac', 'upd', 'spikes'], cache['test_O'][:, -1].mean(0).tolist()))
    elif v == 'mlp':
        net = train_mlp(X[sp['train']], ytr, K, seed, epochs=EPOCHS)
        P = softmax(mlp_logits(net, X[sp['test']])); out['macs'] = net.macs
    elif v in ('lgbm', 'rf'):
        m = (train_lgbm if v == 'lgbm' else train_rf)(X[sp['train']], ytr, K, seed)
        P = proba_full(m, X[sp['test']], K)
    pred = (P.argmax(1) > 0).astype(int); score = 1 - P[:, 0]
    from sklearn.metrics import f1_score, matthews_corrcoef
    m = dict(binary_metrics(y01, score))
    m['macro_f1_bin'] = float(f1_score(y01, pred, average='macro')); m['mcc_bin'] = float(matthews_corrcoef(y01, pred))
    m['benign_recall'] = float(((pred == 0) & (y01 == 0)).sum() / (y01 == 0).sum())
    m['heldout_recall'] = float(((pred == 1) & (y01 == 1)).sum() / (y01 == 1).sum())
    out['metrics'] = m; out['wall_s'] = time.time() - t0
    return out


def main():
    wid, nw = int(sys.argv[1]), int(sys.argv[2])
    nseeds = int(os.environ.get('NSEEDS', 3))
    X0, y0, info = load_clean()
    log(f'clean data {info}')
    J = []
    for seed in range(nseeds):
        for fam in range(1, 8):
            for v in ('snn_ps16', 'snn_fin16', 'mlp', 'lgbm'):
                J.append(dict(id=f'e7_v-{v}_f-{fam}_s-{seed}', variant=v, fold=fam, seed=seed))
    mine = J[wid::nw]
    for i, job in enumerate(mine):
        fp = os.path.join(RUNS, job['id'] + '.json')
        if os.path.exists(fp): continue
        try:
            r = run_job(job, X0, y0)
        except Exception as e:
            import traceback; log(f'FAILED {job["id"]} {e}\n{traceback.format_exc()}'); continue
        json.dump(r, open(fp, 'w'))
        m = r['metrics']
        log(f'[{i + 1}/{len(mine)}] {job["id"]} {r["wall_s"]:.0f}s tpr1={m["tpr_at_1fpr"]:.4f} heldout_recall={m["heldout_recall"]:.4f} benign_recall={m["benign_recall"]:.4f}')

if __name__ == '__main__':
    main()
