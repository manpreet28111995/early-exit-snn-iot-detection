"""Summaries and statistics for E1, E2, E4, E5, E7 from saved run files."""
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from common import *

DEV_SHORT = ['Danmini', 'Ecobee', 'Ennio', 'Philips', 'PT-737E', 'PT-838', 'Samsung', 'SH-1002', 'SH-1003']
MET = ['macro_f1_11', 'macro_f1_bin', 'mcc_bin', 'tpr_at_1fpr', 'fpr_at_99tpr', 'auprc_attack', 'auroc', 'benign_recall', 'attack_recall']

def load_runs(pattern, runs_dir=None):
    rows = []
    for f in glob.glob(os.path.join(runs_dir or os.path.join(RES, 'runs'), pattern)):
        d = json.load(open(f))
        if 'metrics' not in d: continue
        r = dict(d['job']); r.update({k: v for k, v in d['metrics'].items() if not isinstance(v, dict)})
        for k, v in d['metrics'].get('novel', {}).items(): r['novel_' + k] = v
        r['novel_n'] = d['metrics'].get('novel_n'); r['wall_s'] = d.get('wall_s'); r['train_time_s'] = d.get('train_time_s')
        r['ops_ac'] = d.get('ops_full', {}).get('ac'); r['ops_mac'] = d.get('ops_full', {}).get('mac', d.get('macs'))
        rows.append(r)
    return pd.DataFrame(rows)

def holm(p):
    p = np.asarray(p, float); n = len(p); o = np.argsort(p); adj = np.empty(n); run = 0
    for rank, i in enumerate(o):
        run = max(run, (n - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def paired_stats(per_dev, ref, others, metric, n_boot=10000, seed=0):
    """per_dev: DataFrame index=fold, columns=variants (seed-averaged)."""
    rng = np.random.RandomState(seed); out = []
    for o in others:
        a, b = per_dev[ref].values, per_dev[o].values
        d = a - b
        try:
            p = wilcoxon(a, b, zero_method='wilcox', alternative='two-sided', method='exact').pvalue if np.any(d != 0) else 1.0
        except Exception:
            p = np.nan
        bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n_boot)]
        out.append(dict(metric=metric, ref=ref, other=o, mean_diff=d.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5),
                        wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=len(d), p=p))
    df = pd.DataFrame(out)
    if len(df): df['p_holm'] = holm(df.p.fillna(1.0).values)
    return df

def main_summary(df, ref='snn_ps16'):
    d = df[(df.tag == 'main') & (df.protocol == 'lodo') & (df.jit == False)]
    variants = sorted(d.variant.unique())
    pd_all, summ, stats = {}, [], []
    for m in MET + ['novel_benign_recall', 'novel_attack_recall', 'novel_macro_f1_bin']:
        if m not in d: continue
        pf = d.groupby(['fold', 'variant'])[m].mean().unstack('variant')
        pd_all[m] = pf
        for v in pf.columns:
            x = pf[v].dropna()
            summ.append(dict(variant=v, metric=m, mean=x.mean(), sd=x.std(ddof=1), n_dev=len(x)))
        if m in ('macro_f1_11', 'tpr_at_1fpr', 'macro_f1_bin', 'mcc_bin', 'novel_benign_recall') and ref in pf:
            others = [v for v in pf.columns if v != ref and pf[v].notna().all()]
            if m == 'macro_f1_11': others = [v for v in others if v != 'ae']
            stats.append(paired_stats(pf[[ref] + others].dropna(), ref, others, m))
    return pd.DataFrame(summ), (pd.concat(stats) if stats else pd.DataFrame()), pd_all

def protocol_summary(df):
    rows = []
    d = df.copy()
    for (prot, jit, v), g in d[d.variant.isin(['mlp', 'lgbm', 'snn_ps16'])].groupby(['protocol', 'jit', 'variant']):
        # LODO: use seed-0 only to match the single-seed jit runs; random/block: all seeds
        if prot == 'lodo': g = g[g.seed == 0]
        for m in ('macro_f1_11', 'macro_f1_bin', 'tpr_at_1fpr'):
            rows.append(dict(protocol=prot, jit=bool(jit), variant=v, metric=m, mean=g[m].mean(), sd=g[m].std(ddof=1), n=len(g)))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    df = load_runs('*.json')
    print(len(df), 'runs loaded')
    df.to_csv(os.path.join(RES, 'runs_flat.csv'), index=False)
    summ, stats, pdv = main_summary(df)
    summ.to_csv(os.path.join(RES, 'summary_main.csv'), index=False)
    stats.to_csv(os.path.join(RES, 'stats_main.csv'), index=False)
    for m, pf in pdv.items(): pf.to_csv(os.path.join(RES, f'per_device_{m}.csv'))
    protocol_summary(df).to_csv(os.path.join(RES, 'summary_protocol.csv'), index=False)
    print(summ.pivot(index='variant', columns='metric', values='mean').round(4).to_string())
    print(stats.round(4).to_string() if len(stats) else 'no stats yet')
