"""Fig 7: proxy energy per flow versus the accumulate-to-multiply cost ratio r = E_AC / E_MAC."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, 'results')
ex = pd.read_csv(os.path.join(R, 'exit_main_exit.csv')); fx = pd.read_csv(os.path.join(R, 'exit_main_fixed.csv'))
r = np.linspace(0.0, 1.5, 151)
def line(mac, ac): return (4.6 * (mac + r * ac)) / 1000.0
fig, ax = plt.subplots(figsize=(W_HALF, 2.6))
f16 = fx[(fx.variant == 'snn_ps16') & (fx.t == 16)][['mac', 'ac']].mean()
f4 = fx[(fx.variant == 'snn_ps16') & (fx.t == 4)][['mac', 'ac']].mean()
e1 = ex[(ex.variant == 'snn_ps16') & (ex.conf == 'margin') & (ex.calset == 'calb') & (ex.eps == 0.01)][['mac', 'ac']].mean()
ax.plot(r, line(22336, 0 * r), color=C['black'], ls=LS[0], label='MLP')
ax.plot(r, line(f16.mac, f16.ac), color=C['grey'], ls=LS[1], label='SNN, $T$=16')
ax.plot(r, line(f4.mac, f4.ac), color=C['purple'], ls=LS[3], label='SNN, $T$=4')
ax.plot(r, line(e1.mac, e1.ac), color=C['blue'], ls=LS[2], label='SNN, calibrated exit ($\\varepsilon$=1%)')
ax.axvline(0.9 / 4.6, color=C['lgrey'], lw=0.8, ls=':')
ax.text(0.9 / 4.6 + 0.02, 260, '45 nm\nratio', fontsize=6.5, va='top')
ax.set_xlabel('Cost ratio $E_{\\mathrm{AC}}/E_{\\mathrm{MAC}}$'); ax.set_ylabel('Proxy energy per flow (nJ)')
ax.legend(loc='upper left', fontsize=6.5); ax.margins(0.03)
save(fig, 'fig7_cost_ratio')
print('ok')
