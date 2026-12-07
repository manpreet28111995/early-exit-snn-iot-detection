"""Fig 3: 11-class macro-F1 under random, block and leave-one-device-out protocols, with and without jitter features."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results')
s = pd.read_csv(os.path.join(R, 'summary_protocol.csv'))
s = s[s.metric == 'macro_f1_11']
prots = ['random', 'block', 'lodo']; plab = ['Random', 'Block', 'LODO']
var = [('mlp', 'MLP', C['black'], MARK[5]), ('lgbm', 'LightGBM', C['orange'], MARK[2]), ('snn_ps16', 'SNN ($T$=16)', C['blue'], MARK[1])]
fig, ax = plt.subplots(figsize=(W_HALF, 2.7))
x = np.arange(3)
for k, (v, lab, col, mk) in enumerate(var):
    for jit, ls, fill in ((False, '-', col), (True, '--', 'white')):
        g = s[(s.variant == v) & (s.jit == jit)].set_index('protocol').reindex(prots)
        ax.plot(x, g['mean'].values, color=col, ls=ls, marker=mk, mfc=fill, mec=col,
                    label=f'{lab}' + (', with jitter' if jit else ''))
ax.set_xticks(x); ax.set_xticklabels(plab); ax.set_xlim(-0.25, 2.25)
ax.set_ylabel('11-class macro-F1'); ax.set_xlabel('Evaluation protocol')
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=6.3, columnspacing=1.0, handlelength=2.2)
save(fig, 'fig3_protocol')
print('ok')
