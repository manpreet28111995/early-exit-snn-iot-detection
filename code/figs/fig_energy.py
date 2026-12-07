"""Fig 5: operation-energy proxy versus 11-class macro-F1 on held-out devices (seed- and device-averaged)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results')
ex = pd.read_csv(os.path.join(R, 'exit_main_exit.csv')); fx = pd.read_csv(os.path.join(R, 'exit_main_fixed.csv'))
runs = pd.read_csv(os.path.join(R, 'runs_flat.csv')); runs = runs[(runs.tag == 'main') & (runs.protocol == 'lodo')]
MLP_NJ = 22336 * 4.6 / 1000.0
def avg(df):  # mean over folds of seed means
    return df.groupby('fold')[['energy_nj', 'macro_f1_11']].mean().mean()
fig, ax = plt.subplots(figsize=(W_HALF, 2.7))
f = fx[fx.variant == 'snn_ps16'].groupby('t')[['energy_nj', 'macro_f1_11']].mean()
ax.plot(f.energy_nj, f.macro_f1_11, color=C['grey'], ls=LS[1], marker=MARK[0], label='Fixed $T$ (per-step loss)')
for t, r in f.iterrows():
    if t in (1, 4, 16): ax.annotate(f'$T$={t}', (r.energy_nj, r.macro_f1_11), textcoords='offset points', xytext={1: (5, -2), 4: (-4, 6), 16: (-10, 6)}[t], fontsize=6.5)
for conf, mk, col, lab in (('margin', MARK[1], C['blue'], 'Margin exit, block cal.'), ):
    e = ex[(ex.variant == 'snn_ps16') & (ex.conf == conf) & (ex.calset == 'calb')].groupby('eps')[['energy_nj', 'macro_f1_11']].mean()
    ax.plot(e.energy_nj, e.macro_f1_11, color=col, ls=LS[0], marker=mk, label=lab)
e = ex[(ex.variant == 'snn_ps16') & (ex.conf == 'margin') & (ex.calset == 'cald')].groupby('eps')[['energy_nj', 'macro_f1_11']].mean()
ax.plot(e.energy_nj, e.macro_f1_11, color=C['orange'], ls=LS[2], marker=MARK[2], label='Margin exit, device cal.')
e = ex[(ex.variant == 'snn_ps16') & (ex.conf == 'maxprob') & (ex.calset == 'calb')].groupby('eps')[['energy_nj', 'macro_f1_11']].mean()
ax.plot(e.energy_nj, e.macro_f1_11, color=C['purple'], ls=LS[3], marker=MARK[3], label='Max-prob. exit, block cal.')
mlp = runs[runs.variant == 'mlp'].groupby('fold').macro_f1_11.mean().mean()
ax.plot([MLP_NJ], [mlp], ls='none', marker=MARK[5], color=C['black'], ms=5, label='MLP')
ax.set_xlabel('Proxy energy per flow (nJ)'); ax.set_ylabel('11-class macro-F1')
ax.legend(loc='lower right', fontsize=6.5)
ax.margins(0.05)
save(fig, 'fig5_energy_f1')
print('ok')
