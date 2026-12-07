"""Single pass over the full N-BaIoT download.
For every CSV: row hashes (exact-duplicate audit), lag-k autocorrelation, and a
systematic block sample (up to NBLK blocks of BLK consecutive rows, evenly spaced).
Usage: python data_prep.py <nbaiot_root> <out_dir>
"""
import os, sys, glob, json, time
import numpy as np, pandas as pd
from multiprocessing import Pool

BLK, NBLK = 100, 20
LAGS = (1, 10, 100, 1000)

def slog(x):
    return np.sign(x) * np.log1p(np.abs(x))

def process(args):
    path, dev, cls = args
    df = pd.read_csv(path, dtype=np.float64)
    cols = list(df.columns)
    n = len(df)
    h64 = pd.util.hash_pandas_object(df, index=False).values
    h32 = pd.util.hash_pandas_object(df.astype(np.float32), index=False).values
    X = df.values
    del df
    Z = slog(X).astype(np.float32)
    Zm = Z - Z.mean(0)
    den = (Zm.astype(np.float64) ** 2).sum(0)
    ac = {}
    for k in LAGS:
        if n > 2 * k:
            num = (Zm[:-k].astype(np.float64) * Zm[k:]).sum(0)
            with np.errstate(invalid='ignore', divide='ignore'):
                r = num / den
            ac[k] = float(np.nanmedian(r))
        else:
            ac[k] = float('nan')
    nb = min(NBLK, n // BLK)
    starts = np.unique(np.linspace(0, n - BLK, nb).astype(int)) if nb > 0 else np.array([], int)
    idx = np.concatenate([np.arange(s, s + BLK) for s in starts]) if len(starts) else np.array([], int)
    blk = np.repeat(np.arange(len(starts)), BLK)
    stat = dict(device=dev, cls=cls, rows=n, dup64=int(n - len(np.unique(h64))),
                dup32=int(n - len(np.unique(h32))), **{f'ac_lag{k}': ac[k] for k in LAGS})
    return dict(stat=stat, cols=cols, X=X[idx].astype(np.float32), row=idx.astype(np.int64),
                blk=blk.astype(np.int16), h64=h64, h32=h32, n=n)

def main():
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    jobs = []
    devs = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    for dev in devs:
        jobs.append((os.path.join(root, dev, 'benign_traffic.csv'), dev, 'benign'))
        for fam in ('gafgyt', 'mirai'):
            for f in sorted(glob.glob(os.path.join(root, dev, fam, '*.csv'))):
                jobs.append((f, dev, f'{fam}_{os.path.basename(f)[:-4]}'))
    print('files', len(jobs), flush=True)
    t0 = time.time()
    with Pool(2) as p:
        res = []
        for i, r in enumerate(p.imap(process, jobs, chunksize=1)):
            res.append(r)
            if i % 10 == 0:
                print(i, round(time.time() - t0), 's', flush=True)
    cols = res[0]['cols']
    assert all(r['cols'] == cols for r in res)
    classes = sorted(set(j[2] for j in jobs), key=lambda c: (c != 'benign', c))
    cid = {c: i for i, c in enumerate(classes)}
    did = {d: i for i, d in enumerate(devs)}
    stats = pd.DataFrame([r['stat'] for r in res]); stats.to_csv(f'{out}/e0_file_audit.csv', index=False)
    X = np.concatenate([r['X'] for r in res])
    y = np.concatenate([np.full(len(r['X']), cid[j[2]], np.int16) for r, j in zip(res, jobs)])
    dv = np.concatenate([np.full(len(r['X']), did[j[1]], np.int16) for r, j in zip(res, jobs)])
    row = np.concatenate([r['row'] for r in res])
    blk = np.concatenate([r['blk'] for r in res])
    hs = np.concatenate([r['h64'][r['row']] for r in res])
    np.savez_compressed(f'{out}/sample_raw.npz', X=X, y=y, dev=dv, row=row, blk=blk, hash64=hs,
                        cols=np.array(cols), classes=np.array(classes), devices=np.array(devs))
    # full-data hash table for cross-device / cross-class audit
    H = np.concatenate([r['h64'] for r in res]); H32 = np.concatenate([r['h32'] for r in res])
    HY = np.concatenate([np.full(r['n'], cid[j[2]], np.int8) for r, j in zip(res, jobs)])
    HD = np.concatenate([np.full(r['n'], did[j[1]], np.int8) for r, j in zip(res, jobs)])
    np.savez_compressed(f'{out}/full_hashes.npz', h64=H, h32=H32, y=HY, dev=HD)
    print('sample', X.shape, 'classes', classes, 'time', round(time.time() - t0), flush=True)

if __name__ == '__main__':
    main()
