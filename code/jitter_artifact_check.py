import os, glob, sys
import numpy as np, pandas as pd
root, out = sys.argv[1], sys.argv[2]
hdr = pd.read_csv(os.path.join(root, 'Danmini_Doorbell', 'benign_traffic.csv'), nrows=1).columns
cols = [c for c in hdr if c.startswith('HH_jit') and (c.endswith('_mean') or c.endswith('_variance'))]
print(len(cols), cols)
res = []
for dev in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
    files = [(os.path.join(root, dev, 'benign_traffic.csv'), 'benign', 'benign')]
    for fam in ('gafgyt', 'mirai'):
        files += [(f, fam, os.path.basename(f)[:-4]) for f in sorted(glob.glob(os.path.join(root, dev, fam, '*.csv')))]
    for path, fam, atk in files:
        df = pd.read_csv(path, usecols=cols, dtype=np.float64)
        big = (df.values > 1e6).any(axis=1)
        res.append(dict(device=dev, family=fam, attack=atk, rows=len(df), rows_any_gt1e6=int(big.sum())))
r = pd.DataFrame(res); r.to_csv(out, index=False)
g = r.groupby('family')[['rows', 'rows_any_gt1e6']].sum(); g['share'] = (g.rows_any_gt1e6 / g.rows).round(4)
print(g)
a = r.groupby('attack')[['rows', 'rows_any_gt1e6']].sum(); a['share'] = (a.rows_any_gt1e6 / a.rows).round(4); print(a)
