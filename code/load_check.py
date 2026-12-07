import os, glob, json, sys, hashlib
import numpy as np, pandas as pd
root = sys.argv[1]; out = sys.argv[2]
rows = []; dup = {}; tot = 0; nan = 0; inf = 0; ncols = set()
for dev in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
    files = [(os.path.join(root, dev, 'benign_traffic.csv'), 'benign', 'benign')]
    for fam in ('gafgyt', 'mirai'):
        for f in sorted(glob.glob(os.path.join(root, dev, fam, '*.csv'))):
            files.append((f, fam, os.path.basename(f)[:-4]))
    for path, fam, atk in files:
        df = pd.read_csv(path, dtype=np.float32)
        ncols.add(df.shape[1])
        nan += int(df.isna().sum().sum()); inf += int(np.isinf(df.values).sum())
        d = int(df.duplicated().sum())
        rows.append(dict(device=dev, family=fam, attack=atk, rows=len(df), duplicates=d))
        tot += len(df)
r = pd.DataFrame(rows); r.to_csv(out, index=False)
print('files', len(r), 'total rows', tot, 'column counts', sorted(ncols), 'NaN', nan, 'Inf', inf)
print(r.groupby('family').rows.sum())
print(r.groupby('device').rows.sum())
print(r.groupby(['family', 'attack']).rows.sum())
print('exact duplicate rows within files:', int(r.duplicates.sum()), round(100 * r.duplicates.sum() / tot, 2), '%')
print(r.assign(benign=r.family == 'benign').pivot_table(index='device', columns='family', values='rows', aggfunc='sum'))
