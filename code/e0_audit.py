"""E0: data audit from the full-data hashes and per-file statistics."""
import json, numpy as np, pandas as pd
from common import *

a = pd.read_csv(f'{DATA}/e0_file_audit.csv')
n = a.rows.sum()
out = dict(total_rows=int(n), dup_within_file_f64=int(a.dup64.sum()), dup_within_file_f32=int(a.dup32.sum()),
           dup_pct_f64=round(100 * a.dup64.sum() / n, 2), dup_pct_f32=round(100 * a.dup32.sum() / n, 2))
h = np.load(f'{DATA}/full_hashes.npz')
H, Y, D = h['h64'], h['y'].astype(int), h['dev'].astype(int)
order = np.argsort(H, kind='stable'); Hs, Ys, Ds = H[order], Y[order], D[order]
first = np.r_[True, Hs[1:] != Hs[:-1]]; grp = np.cumsum(first) - 1; G = grp.max() + 1
size = np.bincount(grp, minlength=G)
nuniq = G
out['unique_rows_global'] = int(nuniq)
out['dup_rows_global_pct'] = round(100 * (n - nuniq) / n, 2)
def span(v):
    mn = np.full(G, 10**6); mx = np.full(G, -1)
    np.minimum.at(mn, grp, v); np.maximum.at(mx, grp, v)
    return mn != mx
cross_dev = span(Ds); cross_cls = span(Ys)
out['hash_groups_spanning_devices'] = int(cross_dev.sum())
out['rows_in_groups_spanning_devices'] = int(size[cross_dev].sum())
out['hash_groups_spanning_classes'] = int(cross_cls.sum())
out['rows_in_groups_spanning_classes'] = int(size[cross_cls].sum())
# class-conflict breakdown: benign vs attack
ymin = np.full(G, 10**6); ymax = np.full(G, -1); np.minimum.at(ymin, grp, Ys); np.maximum.at(ymax, grp, Ys)
out['groups_benign_and_attack'] = int(((ymin == 0) & (ymax > 0)).sum())
# per-device: is a sampled row's exact feature vector present in any OTHER device (full data)?
raw = np.load(f'{DATA}/sample_raw.npz')
sh, sd = raw['hash64'], raw['dev'].astype(int)
seen = np.zeros(len(sh), bool)
for d in range(9):
    others = np.unique(H[D != d])
    m = sd == d
    seen[m] = np.isin(sh[m], others)
np.save(f'{DATA}/sample_seen_other.npy', seen)
out['sample_raw_rows_seen_in_other_device_pct'] = round(100 * float(seen.mean()), 2)
out['sample_raw_seen_other_pct_by_class'] = {raw['classes'][c]: round(100 * float(seen[raw['y'] == c].mean()), 1) for c in range(11)}
# autocorrelation (median over 115 transformed features; median over files)
ac = a[['ac_lag1', 'ac_lag10', 'ac_lag100', 'ac_lag1000']].median()
out['autocorr_median_over_files'] = {k: round(float(v), 3) for k, v in ac.items()}
# sample after dedup / conflict removal
s = load_sample()
out['sample'] = s['info']
out['sample_rows_per_class'] = {c: int((s['y'] == i).sum()) for i, c in enumerate(s['classes'])}
out['sample_rows_per_device'] = {c: int((s['dev'] == i).sum()) for i, c in enumerate(s['devices'])}
out['sample_benign_share_pct'] = round(100 * float((s['y'] == 0).mean()), 2)
json.dump(out, open(f'{RES}/e0_audit.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
