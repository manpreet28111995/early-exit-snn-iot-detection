"""Fig 8: TPR@1%FPR on each held-out attack family of the CIC-IoT-2023 subsample (mean over seeds)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
s = pd.read_csv(os.path.join(ROOT, 'results', 'summary_e7_per_family.csv'))
fams = ['BruteForce', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web-based']
var = [('snn_ps16', 'SNN per-step', C['blue'], MARK[1], LS[0]), ('snn_fin16', 'SNN final-step', C['purple'], MARK[3], LS[3]),
       ('mlp', 'MLP', C['black'], MARK[5], LS[1]), ('lgbm', 'LightGBM', C['orange'], MARK[2], LS[2])]
fig, ax = plt.subplots(figsize=(W_FULL, 2.5))
x = np.arange(len(fams))
for i_v, (v, lab, col, mk, ls) in enumerate(var):
    g = s[s.variant == v].set_index('heldout').reindex(fams)
    ax.plot(x + (i_v - 1.5) * 0.14, g.tpr_at_1fpr.values, color=col, marker=mk, ls='none', ms=3.2, label=lab)
ax.set_xticks(x); ax.set_xticklabels(fams, fontsize=6.5)
ax.set_ylabel('TPR@1%FPR'); ax.set_xlabel('Held-out attack family')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=6.3, columnspacing=1.0)
ax.grid(axis='x', lw=0.3, alpha=0.5); ax.margins(x=0.04, y=0.06)
save(fig, 'fig8_cic_families')
print('ok')
