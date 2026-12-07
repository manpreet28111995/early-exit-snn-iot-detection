"""E3/E4/E6 offline analysis of cached SNN logits: calibrated early exit, fixed prefixes, energy proxy.
Usage: python analysis_exit.py <cache_dir> <runs_dir_glob_prefix_tag> <out_csv_prefix>"""
import os, sys, glob, json, re
import numpy as np, pandas as pd
from common import *
from snn import *

EPS = (0.005, 0.01, 0.02, 0.05)
FIXED_T = (1, 2, 4, 8, 16)

def parse(fn):
    b = os.path.basename(fn)[:-4]
    m = re.search(r'v-(.+?)_f-(-?\d+)_s-(\d+)', b)
    return m.group(1), int(m.group(2)), int(m.group(3))

def summarize_exit(c, e, Z, T, y, confT=None):
    i = np.arange(len(e))
    Ze = Z[i, e - 1]
    P = softmax(Ze); pred = P.argmax(1); score = 1 - P[:, 0]
    full = Z[:, -1].argmax(1)
    O = c['test_O'][i, e - 1]
    m = all_metrics(y, pred, score)
    return dict(mean_exit=float(e.mean()), disagree=float((pred != full).mean()),
                disagree_bin=float(((pred > 0) != (full > 0)).mean()),
                mac=float(O[:, 0].mean()), ac=float(O[:, 1].mean()), upd=float(O[:, 2].mean()),
                energy_nj=float(energy_pj(O[:, 0], O[:, 1]).mean() / 1000.0),
                macro_f1_11=m['macro_f1_11'], macro_f1_bin=m['macro_f1_bin'], mcc_bin=m['mcc_bin'],
                tpr_at_1fpr=m.get('tpr_at_1fpr', np.nan), auprc_attack=m.get('auprc_attack', np.nan),
                attack_recall=m['attack_recall'], benign_recall=m['benign_recall'])

def analyse(npz_path):
    var, fold, seed = parse(npz_path)
    d = np.load(npz_path)
    c = {k: d[k] for k in d.files}
    Zt = c['test_Z'].astype(np.float32); y = c['test_y']
    T = Zt.shape[1]
    rows_exit, rows_fix = [], []
    # fixed prefixes (and the full-T output)
    for t in [t for t in FIXED_T if t <= T]:
        e = np.full(len(y), t)
        r = summarize_exit(c, e, Zt, T, y); r.update(variant=var, fold=fold, seed=seed, t=t)
        rows_fix.append(r)
    for conf_name, fn in (('margin', margins), ('maxprob', maxprob)):
        conft, predt = fn(Zt)
        for calset in ('calb', 'cald'):
            Zc = c[f'{calset}_Z'].astype(np.float32)
            confc, predc = fn(Zc)
            s = disagreement_scores(confc, predc)
            for eps in EPS:
                tau = conformal_threshold(s, eps)
                e = exit_step(conft, tau)
                r = summarize_exit(c, e, Zt, T, y)
                r.update(variant=var, fold=fold, seed=seed, conf=conf_name, calset=calset, eps=eps, tau=tau,
                         n_cal=len(s), cal_disagree_rate=float((s > 0).mean()))
                rows_exit.append(r)
        # uncalibrated reference thresholds
        refs = (2.0, 4.0) if conf_name == 'margin' else (0.9, 0.99)
        for tau in refs:
            e = exit_step(conft, tau)
            r = summarize_exit(c, e, Zt, T, y)
            r.update(variant=var, fold=fold, seed=seed, conf=conf_name, calset='fixed', eps=np.nan, tau=tau, n_cal=0, cal_disagree_rate=np.nan)
            rows_exit.append(r)
    return rows_exit, rows_fix

def main():
    cache_dir, pattern, out = sys.argv[1], sys.argv[2], sys.argv[3]
    files = sorted(glob.glob(os.path.join(cache_dir, pattern)))
    E, Fx = [], []
    for f in files:
        a, b = analyse(f); E += a; Fx += b
    pd.DataFrame(E).to_csv(out + '_exit.csv', index=False)
    pd.DataFrame(Fx).to_csv(out + '_fixed.csv', index=False)
    print(len(files), 'caches analysed ->', out)

if __name__ == '__main__':
    main()
