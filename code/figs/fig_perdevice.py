"""Fig 4: per-device scores on each held-out device (final-step decision)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results')
DEV = ['Danmini', 'Ecobee', 'Ennio', 'Philips', 'PT-737E', 'PT-838', 'Samsung', 'SH-1002', 'SH-1003']
metric = sys.argv[1] if len(sys.argv) > 1 else 'benign_recall'
ylab = {'benign_recall': 'Benign recall', 'macro_f1_11': '11-class macro-F1'}[metric]
pf = pd.read_csv(os.path.join(R, f'per_device_{metric}.csv'), index_col=0)
var = [('snn_ps16', 'SNN per-step', C['blue'], MARK[1], LS[0]), ('snn_fin16', 'SNN final-step', C['purple'], MARK[3], LS[3]),
       ('mlp', 'MLP', C['black'], MARK[5], LS[1]), ('lgbm', 'LightGBM', C['orange'], MARK[2], LS[2]), ('rf', 'Random forest', C['green'], MARK[4], LS[4])]
fig, ax = plt.subplots(figsize=(W_FULL, 2.6))
x = np.arange(len(DEV))
for i_v, (v, lab, col, mk, ls) in enumerate(var):
    if v in pf: ax.plot(x + (i_v - 2.0) * 0.14, pf[v].reindex(range(9)).values, color=col, marker=mk, ls='none', ms=3.2, label=lab)
ax.set_xticks(x); ax.set_xticklabels(DEV, rotation=0, fontsize=6.5)
ax.set_ylabel(ylab); ax.set_xlabel('Held-out device')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5, fontsize=6.3, columnspacing=1.0, handlelength=1.8); ax.grid(axis='x', lw=0.3, alpha=0.5); ax.margins(x=0.04)
save(fig, 'fig4_per_device' + ('' if metric == 'benign_recall' else '_' + metric))
print('ok')
