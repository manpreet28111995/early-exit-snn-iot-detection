"""Generate LaTeX tables (results/tables/*.tex) and results/numbers.json from saved result files only."""
import os, json, glob
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results'); TD = os.path.join(ROOT, 'results', 'tables'); os.makedirs(TD, exist_ok=True)
NUMS = {}
def f3(x): return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.3f}'
def f4(x): return 'n/a' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.4f}'
def pm(m, s, f=f3): return f'{f(m)} ({f(s)})'
def write(name, s): open(os.path.join(TD, name + '.tex'), 'w').write(s)
NAME = {'snn_ps16': 'SNN per-step, $T$=16', 'snn_fin16': 'SNN final-step, $T$=16', 'snn_fin8': 'SNN final-step, $T$=8',
        'snn_fin4': 'SNN final-step, $T$=4', 'mlp': 'MLP', 'lgbm': 'LightGBM', 'rf': 'Random forest', 'ae': 'Autoencoder'}
DEVNAME = ['Danmini', 'Ecobee', 'Ennio', 'Philips', 'PT-737E', 'PT-838', 'Samsung', 'SH-1002', 'SH-1003']

# ---------------------------------------------------------------- Table: main LODO comparison
def table_main():
    s = pd.read_csv(os.path.join(R, 'summary_main.csv'))
    cols = [('macro_f1_11', 'Macro-F1 (11)'), ('macro_f1_bin', 'Binary F1'), ('mcc_bin', 'MCC'), ('tpr_at_1fpr', 'TPR@1\\%FPR'), ('benign_recall', 'Benign recall')]
    order = ['snn_ps16', 'snn_fin16', 'snn_fin8', 'snn_fin4', 'mlp', 'lgbm', 'rf', 'ae']
    L = ['\\begin{table}[t]', '\\caption{Leave-one-device-out results, mean (SD) over nine devices}\\label{tab:main}', '\\footnotesize', '\\setlength{\\tabcolsep}{3pt}',
         '\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}l' + 'c' * len(cols) + '}', '\\toprule',
         'Method & ' + ' & '.join(c[1] for c in cols) + ' \\\\', '\\midrule']
    for v in order:
        row = [NAME[v]]
        for m, _ in cols:
            r = s[(s.variant == v) & (s.metric == m)]
            if len(r) == 0 or np.isnan(r['mean'].iloc[0]): row.append('n/a')
            else: row.append(pm(r['mean'].iloc[0], r['sd'].iloc[0], f3 if m != 'tpr_at_1fpr' and m != 'auprc_attack' else f4))
        L.append(' & '.join(row) + ' \\\\')
    L += ['\\botrule', '\\end{tabular*}',
          '\\footnotetext{Scores are averaged over three seeds within each device, then summarised over devices. AUPRC with attack as positive class is at least 0.9999 for every supervised model. The autoencoder yields no class labels, so its 11-class score is not defined.}', '\\end{table}']
    write('tab_main', '\n'.join(L))
    for v in order:
        for m in ('macro_f1_11', 'macro_f1_bin', 'tpr_at_1fpr', 'benign_recall', 'mcc_bin', 'auroc', 'novel_benign_recall', 'novel_attack_recall', 'novel_macro_f1_bin', 'fpr_at_99tpr', 'attack_recall'):
            r = s[(s.variant == v) & (s.metric == m)]
            if len(r) and not np.isnan(r['mean'].iloc[0]):
                NUMS[f'{v}_{m}'] = f"{r['mean'].iloc[0]:.3f}" if m not in ('tpr_at_1fpr', 'fpr_at_99tpr') else f"{r['mean'].iloc[0]:.4f}"
                NUMS[f'{v}_{m}_sd'] = f"{r['sd'].iloc[0]:.3f}"
    st = pd.read_csv(os.path.join(R, 'stats_main.csv'))
    for _, r in st.iterrows():
        k = f"st_{r.metric}_{r.other}"
        NUMS[k + '_diff'] = f'{r.mean_diff:+.3f}'.replace('-', '$-$'); NUMS[k + '_lo'] = f'{r.ci_lo:.3f}'.replace('-', '$-$'); NUMS[k + '_hi'] = f'{r.ci_hi:.3f}'.replace('-', '$-$')
        NUMS[k + '_p'] = f'{r.p:.3f}'; NUMS[k + '_ph'] = f'{r.p_holm:.3f}'; NUMS[k + '_wins'] = str(int(r.wins))

# ---------------------------------------------------------------- Table: efficiency and exit
def table_exit():
    ex = pd.read_csv(os.path.join(R, 'exit_main_exit.csv')); fx = pd.read_csv(os.path.join(R, 'exit_main_fixed.csv'))
    keys = ['mean_exit', 'mac', 'ac', 'energy_nj', 'macro_f1_11', 'tpr_at_1fpr', 'disagree']
    def agg(df): return df.groupby('fold')[keys].mean().mean()
    mlp_nj = 22336 * 4.6 / 1000
    mlpf1 = pd.read_csv(os.path.join(R, 'runs_flat.csv')); mlpf1 = mlpf1[(mlpf1.tag == 'main') & (mlpf1.variant == 'mlp') & (mlpf1.protocol == 'lodo')]
    mlp_f1 = mlpf1.groupby('fold').macro_f1_11.mean().mean(); mlp_t = mlpf1.groupby('fold').tpr_at_1fpr.mean().mean()
    rows = [('MLP', pd.Series(dict(mean_exit=np.nan, mac=22336., ac=0., energy_nj=mlp_nj, macro_f1_11=mlp_f1, tpr_at_1fpr=mlp_t, disagree=np.nan)), 'mlp')]
    for t in (1, 2, 4, 8, 16):
        rows.append((f'SNN fixed $T$={t}', agg(fx[(fx.variant == 'snn_ps16') & (fx.t == t)]), f'fix{t}'))
    for eps in (0.005, 0.01, 0.02, 0.05):
        rows.append((f'SNN exit $\\varepsilon$={eps*100:g}\\%', agg(ex[(ex.variant == 'snn_ps16') & (ex.conf == 'margin') & (ex.calset == 'calb') & (ex.eps == eps)]), f'exit{int(eps*1000)}'))
    L = ['\\begin{table}[t]', '\\caption{Operation counts, proxy energy and accuracy per flow, mean over nine devices}\\label{tab:exit}', '\\footnotesize',
         '\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccccc}', '\\toprule',
         'Configuration & Step & MACs & ACs & nJ & Macro-F1 & TPR@1\\%FPR & Disagr. \\\\', '\\midrule']
    for i, (n, r, key) in enumerate(rows):
        if i == 1 or i == 6: L.append('\\midrule')
        dis_s = 'n/a' if np.isnan(r.disagree) else f'{100*r.disagree:.2f}' + chr(92) + '%'
        L.append(f"{n} & {'n/a' if np.isnan(r.mean_exit) else f'{r.mean_exit:.2f}'} & {r['mac']:.0f} & {r['ac']:.0f} & {r.energy_nj:.1f} & {r.macro_f1_11:.4f} & {r.tpr_at_1fpr:.4f} & {dis_s} \\\\")
        NUMS[f'ex_{key}_energy'] = f'{r.energy_nj:.1f}'; NUMS[f'ex_{key}_f1'] = f'{r.macro_f1_11:.3f}'; NUMS[f'ex_{key}_tpr'] = f'{r.tpr_at_1fpr:.4f}'
        NUMS[f'ex_{key}_step'] = 'n/a' if np.isnan(r.mean_exit) else f'{r.mean_exit:.2f}'; NUMS[f'ex_{key}_dis'] = 'n/a' if np.isnan(r.disagree) else f'{100*r.disagree:.2f}'
        NUMS[f'ex_{key}_ac'] = f'{r.ac:.0f}'; NUMS[f'ex_{key}_mac'] = f'{r.mac:.0f}'
    L += ['\\botrule', '\\end{tabular*}',
          '\\footnotetext{Exit rows use the margin rule with calibration on withheld training blocks. Step: mean exit step. nJ: proxy energy at $4.6$ pJ per MAC and $0.9$ pJ per AC. Disagr.: share of flows whose decision differs from step $T$=16.}', '\\end{table}']
    write('tab_exit', '\n'.join(L))
    mlp_pct = lambda k: 100 * (1 - float(NUMS[f'ex_{k}_energy']) / mlp_nj)
    NUMS['mlp_nj'] = f'{mlp_nj:.1f}'
    for k in ('fix1', 'fix4', 'fix8', 'fix16', 'exit10', 'exit50', 'exit5', 'exit20'):
        if f'ex_{k}_energy' in NUMS: NUMS[f'sav_mlp_{k}'] = f'{mlp_pct(k):.1f}'
    f16 = float(NUMS['ex_fix16_energy'])
    for k in ('exit5', 'exit10', 'exit20', 'exit50', 'fix4', 'fix8'):
        if f'ex_{k}_energy' in NUMS: NUMS[f'sav_t16_{k}'] = f"{100*(1-float(NUMS[f'ex_{k}_energy'])/f16):.1f}"
    # break-even ratio r* where SNN energy = MLP energy: 4.6*(mac + r ac) = 4.6*22336
    for k in ('fix16', 'fix4', 'exit10'):
        mac, ac = float(NUMS[f'ex_{k}_mac']), float(NUMS[f'ex_{k}_ac']); NUMS[f'breakeven_{k}'] = f'{(22336 - mac) / ac:.2f}'
    NUMS['mp_exit10_step'] = f"{ex[(ex.variant == 'snn_ps16') & (ex.conf == 'maxprob') & (ex.calset == 'calb') & (ex.eps == 0.01)].groupby('fold').mean_exit.mean().mean():.2f}"
    # achieved disagreement per device
    d = ex[ex.variant == 'snn_ps16'].groupby(['conf', 'calset', 'eps', 'fold']).disagree.mean().reset_index()
    for (conf, cs, eps), g in d.groupby(['conf', 'calset', 'eps']):
        key = f'{conf}_{cs}_{int(eps*1000)}'
        NUMS[f'dis_{key}_mean'] = f'{100*g.disagree.mean():.2f}'; NUMS[f'dis_{key}_max'] = f'{100*g.disagree.max():.2f}'
        NUMS[f'dis_{key}_viol'] = str(int((g.disagree > eps).sum()))
    # fixed T per-step vs final-step loss, prefix quality
    for var in ('snn_ps16', 'snn_fin16'):
        for t in (1, 2, 4, 8, 16):
            r = agg(fx[(fx.variant == var) & (fx.t == t)])
            NUMS[f'pre_{var}_{t}_f1'] = f'{r.macro_f1_11:.3f}'; NUMS[f'pre_{var}_{t}_dis'] = f'{100*r.disagree:.1f}'
    return rows

def per_device_numbers():
    for m in ('benign_recall', 'macro_f1_11'):
        pf = pd.read_csv(os.path.join(R, f'per_device_{m}.csv'), index_col=0)
        for v in [c for c in pf.columns if pf[c].notna().any()]:
            for i, dn in enumerate(DEVNAME):
                if i in pf.index and not np.isnan(pf.loc[i, v]): NUMS[f'dev_{m}_{v}_{i}'] = f'{pf.loc[i, v]:.3f}'
            NUMS[f'devmin_{m}_{v}'] = f'{pf[v].min():.3f}'; NUMS[f'devargmin_{m}_{v}'] = DEVNAME[int(pf[v].idxmin())]

def e0_numbers():
    d = json.load(open(os.path.join(R, 'e0_audit.json')))
    NUMS['e0_total'] = f"{d['total_rows']:,}".replace(',', '{,}'); NUMS['e0_dup64'] = f"{d['dup_within_file_f64']:,}".replace(',', '{,}'); NUMS['e0_dup64_pct'] = f"{d['dup_pct_f64']:.2f}"
    NUMS['e0_dup32'] = f"{d['dup_within_file_f32']:,}".replace(',', '{,}'); NUMS['e0_dup32_pct'] = f"{d['dup_pct_f32']:.2f}"
    NUMS['e0_unique'] = f"{d['unique_rows_global']:,}".replace(',', '{,}'); NUMS['e0_dupglob_pct'] = f"{d['dup_rows_global_pct']:.1f}"
    NUMS['e0_span_rows'] = f"{d['rows_in_groups_spanning_devices']:,}".replace(',', '{,}'); NUMS['e0_span_pct'] = f"{100*d['rows_in_groups_spanning_devices']/d['total_rows']:.1f}"
    NUMS['e0_span_groups'] = f"{d['hash_groups_spanning_devices']:,}".replace(',', '{,}'); NUMS['e0_span_class'] = str(d['hash_groups_spanning_classes'])
    NUMS['e0_seen_pct'] = f"{d['sample']['seen_other_pct']:.1f}"
    bc = d['sample_raw_seen_other_pct_by_class']; att = [v for k, v in bc.items() if k != 'benign']
    NUMS['e0_seen_att_min'] = f"{min(att):.1f}"; NUMS['e0_seen_att_max'] = f"{max(att):.1f}"; NUMS['e0_seen_benign'] = f"{bc['benign']:.1f}"
    ac = d['autocorr_median_over_files']; NUMS['e0_ac1'] = f"{ac['ac_lag1']:.2f}"; NUMS['e0_ac10'] = f"{ac['ac_lag10']:.2f}"; NUMS['e0_ac100'] = f"{ac['ac_lag100']:.2f}"
    NUMS['e0_sample_n'] = f"{d['sample']['n_after']:,}".replace(',', '{,}'); NUMS['e0_sample_rm'] = f"{d['sample']['n_within_device_dups_removed']:,}".replace(',', '{,}')
    j = pd.read_csv(os.path.join(R, 'nbaiot_jitter_check.csv')); a = j[j.family != 'benign']; b = j[j.family == 'benign']
    NUMS['jit_att_pct'] = f"{100*a.rows_any_gt1e6.sum()/a.rows.sum():.1f}"; NUMS['jit_ben_pct'] = f"{100*b.rows_any_gt1e6.sum()/b.rows.sum():.2f}"

def table_ablation():
    d = pd.read_csv(os.path.join(R, 'runs_flat.csv'))
    d = d[(d.protocol == 'lodo') & (d.seed == 0) & (d.jit == False) & d.variant.isin(['snn_ps16', 'snn_fin16', 'snn_pois16', 'snn_pois16_fin', 'snn_ps8', 'snn_ps32'])]
    names = {'snn_ps16': 'Direct, per-step, $T$=16', 'snn_fin16': 'Direct, final-step, $T$=16', 'snn_pois16': 'Poisson, per-step, $T$=16',
             'snn_pois16_fin': 'Poisson, final-step, $T$=16', 'snn_ps8': 'Direct, per-step, $T$=8', 'snn_ps32': 'Direct, per-step, $T$=32'}
    L = ['\\begin{table}[t]', '\\caption{Ablation of encoding, loss and horizon, nine devices, seed 0}\\label{tab:ablation}', '\\footnotesize',
         '\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}', '\\toprule',
         'Variant & Energy (nJ) & Macro-F1 & Binary F1 & TPR@1\\%FPR & Benign recall \\\\', '\\midrule']
    for v, n in names.items():
        g = d[d.variant == v].sort_values('fold')
        if len(g) < 9: continue
        en = (4.6 * g.ops_mac + 0.9 * g.ops_ac) / 1000
        L.append(f"{n} & {en.mean():.1f} & {g.macro_f1_11.mean():.3f} & {g.macro_f1_bin.mean():.3f} & {g.tpr_at_1fpr.mean():.4f} & {g.benign_recall.mean():.3f} \\\\")
        NUMS[f'ab_{v}_energy'] = f'{en.mean():.1f}'; NUMS[f'ab_{v}_f1'] = f'{g.macro_f1_11.mean():.3f}'; NUMS[f'ab_{v}_bin'] = f'{g.macro_f1_bin.mean():.3f}'
        NUMS[f'ab_{v}_tpr'] = f'{g.tpr_at_1fpr.mean():.4f}'; NUMS[f'ab_{v}_ben'] = f'{g.benign_recall.mean():.3f}'
    L += ['\\botrule', '\\end{tabular*}', '\\footnotetext{Energy is the proxy at the full horizon. With Poisson input the first layer is counted as accumulations.}', '\\end{table}']
    write('tab_ablation', '\n'.join(L))
    ex = pd.read_csv(os.path.join(R, 'exit_main_exit.csv')); ex = ex[(ex.variant == 'snn_ps16') & (ex.calset == 'fixed')]
    for (conf, tau), g in ex.groupby(['conf', 'tau']):
        k = f"unc_{conf}_{str(tau).replace('.', '')}"
        a = g.groupby('fold')[['mean_exit', 'disagree', 'energy_nj', 'macro_f1_11']].mean()
        NUMS[k + '_step'] = f"{a.mean_exit.mean():.2f}"; NUMS[k + '_dis'] = f"{100*a.disagree.mean():.2f}"; NUMS[k + '_en'] = f"{a.energy_nj.mean():.1f}"; NUMS[k + '_f1'] = f"{a.macro_f1_11.mean():.3f}"
        NUMS[k + '_dismin'] = f"{100*a.disagree.min():.2f}"; NUMS[k + '_dismax'] = f"{100*a.disagree.max():.2f}"

def table_robust():
    A = []; B = []
    for f in glob.glob(os.path.join(R, 'runs_robust', 'e5a_*.json')): A += json.load(open(f))
    for f in glob.glob(os.path.join(R, 'runs_robust', 'e5b_*.json')): B += json.load(open(f))
    A = pd.DataFrame(A); B = pd.DataFrame(B)
    g = A.groupby(['kind', 'level', 'model']).mean(numeric_only=True)
    conds = [('clean', 0.0, 'None'), ('noise', 0.25, 'Noise, $\\sigma$=0.25'), ('noise', 0.5, 'Noise, $\\sigma$=0.5'), ('noise', 1.0, 'Noise, $\\sigma$=1.0'),
             ('missing', 0.1, 'Missing, 10\\%'), ('missing', 0.3, 'Missing, 30\\%'), ('missing', 0.5, 'Missing, 50\\%')]
    L = ['\\begin{table}[t]', '\\caption{Eleven-class macro-F1 under feature noise and missing features, nine devices, seed 0}\\label{tab:robust}', '\\footnotesize',
         '\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lccccc}', '\\toprule',
         'Perturbation & SNN per-step & SNN final & MLP & LightGBM & Exit disagr. \\\\', '\\midrule']
    for kind, lev, lab in conds:
        r = {m: g.loc[(kind, lev, m)] for m in ('snn_ps16', 'snn_fin16', 'mlp', 'lgbm')}
        L.append(f"{lab} & {r['snn_ps16'].full_f1_11:.3f} & {r['snn_fin16'].full_f1_11:.3f} & {r['mlp'].full_f1_11:.3f} & {r['lgbm'].full_f1_11:.3f} & {100*r['snn_ps16'].disagree:.1f}" + chr(92) + "% " + chr(92)*2)
        key = f"rb_{kind}_{int(lev*100)}"
        for m in r: NUMS[f'{key}_{m}'] = f'{r[m].full_f1_11:.3f}'
        NUMS[f'{key}_dis'] = f"{100*r['snn_ps16'].disagree:.1f}"; NUMS[f'{key}_step'] = f"{r['snn_ps16'].mean_exit:.2f}"; NUMS[f'{key}_en'] = f"{r['snn_ps16'].energy_nj:.1f}"
        NUMS[f'{key}_tpr_snn'] = f"{r['snn_ps16'].full_tpr:.3f}"; NUMS[f'{key}_tpr_lgbm'] = f"{r['lgbm'].full_tpr:.3f}"; NUMS[f'{key}_tpr_mlp'] = f"{r['mlp'].full_tpr:.3f}"
    L += ['\\botrule', '\\end{tabular*}', '\\footnotetext{Noise is Gaussian in standardised units; missing features are set to the training mean. The exit uses the margin rule with $\\varepsilon=1\\%$ calibrated on a clean device.}', '\\end{table}']
    write('tab_robust', '\n'.join(L))
    b = B.groupby('model').mean(numeric_only=True)
    NUMS['e5b_n'] = str(B.fold.nunique())
    for m in b.index:
        for c in ('mirai_tpr_at_1fpr', 'mirai_auroc', 'mirai_recall_argmax', 'benign_recall_argmax', 'seen_attack_recall'):
            NUMS[f'e5b_{m}_{c}'] = f'{b.loc[m, c]:.3f}'
    s = b.loc['snn_ps16']
    for c in ('mean_exit_mirai', 'mean_exit_seen', 'disagree_mirai', 'disagree_seen', 'exit_mirai_tpr_at_1fpr', 'exit_mirai_recall_argmax', 'tau'):
        NUMS[f'e5b_{c}'] = (f'{s[c]:.2f}' if c.startswith('mean_exit') else f'{s[c]:.3f}') if not c.startswith('disagree') else f'{100*s[c]:.1f}'
    sn = B[B.model == 'snn_ps16']
    NUMS['e5b_tau0_folds'] = str(int((sn.tau < 0.5).sum())); NUMS['e5b_dismirai_max'] = f"{100*sn.disagree_mirai.max():.1f}"; NUMS['e5b_dismirai_min'] = f"{100*sn.disagree_mirai.min():.1f}"

FAMS = ['BruteForce', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web-based']
def load_e7():
    rows = []
    for f in glob.glob(os.path.join(R, 'runs_e7', '*.json')):
        d = json.load(open(f)); r = dict(d['job']); r.update(d['metrics']); r['heldout'] = d['heldout']; rows.append(r)
    return pd.DataFrame(rows)

def table_cic():
    from scipy.stats import wilcoxon
    d = load_e7()
    if len(d) == 0: return
    names = {'snn_ps16': 'SNN per-step', 'snn_fin16': 'SNN final-step', 'mlp': 'MLP', 'lgbm': 'LightGBM'}
    pf = d.groupby(['heldout', 'variant'])[['tpr_at_1fpr', 'auroc', 'heldout_recall', 'benign_recall', 'macro_f1_bin']].mean()
    pf.reset_index().to_csv(os.path.join(R, 'summary_e7_per_family.csv'), index=False)
    L = ['\\begin{table}[t]', '\\caption{Held-out attack family detection on CIC-IoT-2023 subsample, TPR@1\\%FPR}\\label{tab:cic}', '\\footnotesize',
         '\\begin{tabular*}{\\textwidth}{@{\\extracolsep\\fill}lcccc}', '\\toprule', 'Held-out family & ' + ' & '.join(names.values()) + ' ' + chr(92)*2, '\\midrule']
    for fam in FAMS:
        L.append(fam + ' & ' + ' & '.join(f"{pf.loc[(fam, v), 'tpr_at_1fpr']:.3f}" for v in names) + ' ' + chr(92)*2)
    mean = {v: pf.xs(v, level='variant').loc[FAMS, 'tpr_at_1fpr'] for v in names}
    L.append('\\midrule'); L.append('Mean (SD) & ' + ' & '.join(f"{mean[v].mean():.3f} ({mean[v].std(ddof=1):.3f})" for v in names) + ' ' + chr(92)*2)
    L += ['\\botrule', '\\end{tabular*}', '\\footnotetext{Family absent from training; the next family in the list is the calibration family. Mean over three seeds.}', '\\end{table}']
    write('tab_cic', '\n'.join(L))
    for v in names:
        for m in ('tpr_at_1fpr', 'auroc', 'heldout_recall', 'benign_recall', 'macro_f1_bin'):
            x = pf.xs(v, level='variant').loc[FAMS, m]; NUMS[f'e7_{v}_{m}'] = f'{x.mean():.3f}'; NUMS[f'e7_{v}_{m}_sd'] = f'{x.std(ddof=1):.3f}'
    for fam in FAMS:
        for v in names: NUMS[f'e7_{fam}_{v}_tpr'] = f"{pf.loc[(fam, v), 'tpr_at_1fpr']:.3f}"
    for other in ('snn_fin16', 'mlp', 'lgbm'):
        a = mean['snn_ps16'].values; b = mean[other].values; diff = a - b
        p = wilcoxon(a, b, method='exact').pvalue if np.any(diff != 0) else 1.0
        NUMS[f'e7_st_{other}_diff'] = f'{diff.mean():+.3f}'.replace('-', '$-$'); NUMS[f'e7_st_{other}_p'] = f'{p:.3f}'; NUMS[f'e7_st_{other}_wins'] = str(int((diff > 0).sum()))
    NUMS['e7_nseeds'] = str(int(d.seed.nunique())); NUMS['e7_n_runs'] = str(len(d))
    info = json.load(open(os.path.join(ROOT, 'results', 'e7_clean_info.json')))
    NUMS['e7_rows_raw'] = f"{info['rows_raw']:,}".replace(',', '{,}'); NUMS['e7_rows_conf'] = f"{info['rows_conflict']:,}".replace(',', '{,}'); NUMS['e7_rows_after'] = f"{info['rows_after']:,}".replace(',', '{,}')
    NUMS['e7_conf_pct'] = f"{100*info['rows_conflict']/info['rows_raw']:.1f}"
    ops = []; macs = []
    for f in glob.glob(os.path.join(R, 'runs_e7', 'e7_v-snn_ps16_*.json')):
        j = json.load(open(f)); ops.append(4.6 * j['ops_full']['mac'] + 0.9 * j['ops_full']['ac'])
    for f in glob.glob(os.path.join(R, 'runs_e7', 'e7_v-mlp_*.json')): macs.append(json.load(open(f))['macs'])
    NUMS['e7_full_energy'] = f'{np.mean(ops)/1000:.1f}'; NUMS['e7_mlp_energy'] = f'{4.6*np.mean(macs)/1000:.1f}'; NUMS['e7_mlp_macs'] = f'{int(np.mean(macs)):,}'.replace(',', '{,}')
    NUMS['e7_floor'] = f'{4.6*39*128/1000:.1f}'
    ex = os.path.join(R, 'exit_e7_exit.csv')
    if os.path.exists(ex):
        e = pd.read_csv(ex); e = e[(e.variant == 'snn_ps16') & (e.conf == 'margin') & (e.calset == 'cald') & (e.eps == 0.01)]
        g = e.groupby('fold')[['mean_exit', 'disagree', 'energy_nj']].mean()
        NUMS['e7_exit_step'] = f'{g.mean_exit.mean():.2f}'; NUMS['e7_exit_dis'] = f'{100*g.disagree.mean():.1f}'; NUMS['e7_exit_dis_max'] = f'{100*g.disagree.max():.1f}'
        NUMS['e7_exit_viol'] = str(int((g.disagree > 0.01).sum())); NUMS['e7_exit_en'] = f'{g.energy_nj.mean():.1f}'; NUMS['e7_sav_full'] = f"{100*(1-g.energy_nj.mean()/np.mean(np.array(ops)/1000)):.1f}"; NUMS['e7_sav_mlp'] = f"{100*(1-g.energy_nj.mean()/(4.6*np.mean(macs)/1000)):.1f}"

def latency_numbers():
    d = json.load(open(os.path.join(R, 'e6_latency.json')))
    for k, v in d.items():
        if k.startswith('_'): continue
        kk = k.replace('.', '').replace('snn_exit_eps001', 'lat_exit1').replace('snn_exit_eps005', 'lat_exit5')
        kk = {'snn_T16': 'lat_t16', 'snn_T4': 'lat_t4', 'mlp': 'lat_mlp', 'lgbm': 'lat_lgbm', 'rf': 'lat_rf'}.get(kk, kk)
        NUMS[kk + '_mean'] = f"{v['mean_ms']:.3f}"; NUMS[kk + '_med'] = f"{v['median_ms']:.3f}"; NUMS[kk + '_p95'] = f"{v['p95_ms']:.3f}"
        if 'mean_exit_step' in v: NUMS[kk + '_step'] = f"{v['mean_exit_step']:.2f}"

def protocol_numbers():
    s = pd.read_csv(os.path.join(R, 'summary_protocol.csv'))
    for _, r in s.iterrows():
        k = f"pr_{r.protocol}_{'j' if r.jit else 'n'}_{r.variant}_{r.metric}"
        NUMS[k] = f'{r["mean"]:.3f}' if r.metric != 'tpr_at_1fpr' else f'{r["mean"]:.4f}'
        NUMS[k + '_sd'] = f'{r["sd"]:.3f}'
    g = lambda prot, j, v, m='macro_f1_11': float(s[(s.protocol == prot) & (s.jit == (j == 'j')) & (s.variant == v) & (s.metric == m)]['mean'].iloc[0])
    for v in ('mlp', 'lgbm', 'snn_ps16'):
        NUMS[f'pr_drop_rl_{v}'] = f"{g('random','n',v) - g('lodo','n',v):.3f}"; NUMS[f'pr_drop_bl_{v}'] = f"{g('block','n',v) - g('lodo','n',v):.3f}"
        for prot in ('random', 'block', 'lodo'):
            NUMS[f'pr_jgain_{prot}_{v}'] = f"{g(prot,'j',v) - g(prot,'n',v):+.3f}".replace('-', '$-$')

if __name__ == '__main__':
    latency_numbers(); table_cic(); table_robust(); table_ablation(); protocol_numbers(); e0_numbers(); table_main(); table_exit(); per_device_numbers()
    json.dump(NUMS, open(os.path.join(R, 'numbers.json'), 'w'), indent=1)
    print(len(NUMS), 'numbers')
