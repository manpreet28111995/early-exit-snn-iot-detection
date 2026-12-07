"""Fig 6: disagreement with the full-horizon decision on the held-out device versus target level epsilon."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
import matplotlib.ticker
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results')
ex = pd.read_csv(os.path.join(R, 'exit_main_exit.csv'))
ex = ex[ex.variant == 'snn_ps16']
fig, ax = plt.subplots(figsize=(W_HALF, 2.7))
eps = np.array(sorted(ex.eps.dropna().unique()))
ax.plot(eps, eps, color=C['black'], lw=0.8, ls='-', label='Target $\\varepsilon$')
spec = [('margin', 'calb', 'Margin, block cal.', C['blue'], MARK[1], LS[1]),
        ('margin', 'cald', 'Margin, device cal.', C['orange'], MARK[2], LS[2]),
        ('maxprob', 'calb', 'Max-prob., block cal.', C['purple'], MARK[3], LS[3]),
        ('maxprob', 'cald', 'Max-prob., device cal.', C['green'], MARK[4], LS[4])]
for conf, cs, lab, col, mk, ls in spec:
    g = ex[(ex.conf == conf) & (ex.calset == cs)].groupby('eps').disagree.mean().reindex(eps)
    ax.plot(eps, g.values, color=col, marker=mk, ls=ls, label=lab)
ax.set_xscale('log'); ax.set_yscale('log')
ax.set_xlabel('Target level $\\varepsilon$'); ax.set_ylabel('Disagreement with step $T$')
ax.set_xticks(eps); ax.set_xticklabels([f'{e:g}' for e in eps]); ax.minorticks_off()
ax.set_yticks(eps); ax.set_yticklabels([f'{e:g}' for e in eps]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.legend(loc='upper left', fontsize=6.5)
save(fig, 'fig6_disagreement')
print('ok')
