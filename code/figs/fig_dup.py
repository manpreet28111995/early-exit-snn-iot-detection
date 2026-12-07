"""Fig 2: share of sampled rows whose feature vector also occurs on another device, by class (from results/e0_audit.json)."""
import os, json, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from figstyle import *
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
d = json.load(open(os.path.join(ROOT, 'results', 'e0_audit.json')))['sample_raw_seen_other_pct_by_class']
names = {'benign': 'Benign', 'gafgyt_combo': 'BASHLITE combo', 'gafgyt_junk': 'BASHLITE junk', 'gafgyt_scan': 'BASHLITE scan',
         'gafgyt_tcp': 'BASHLITE TCP', 'gafgyt_udp': 'BASHLITE UDP', 'mirai_ack': 'Mirai ACK', 'mirai_scan': 'Mirai scan',
         'mirai_syn': 'Mirai SYN', 'mirai_udp': 'Mirai UDP', 'mirai_udpplain': 'Mirai UDPplain'}
keys = list(names)
vals = [d[k] for k in keys]
fig, ax = plt.subplots(figsize=(W_HALF, 2.5))
y = np.arange(len(keys))[::-1]
col = [C['black'] if k == 'benign' else C['blue'] if k.startswith('gafgyt') else C['orange'] for k in keys]
mk = ['o' if k == 'benign' else 's' if k.startswith('gafgyt') else '^' for k in keys]
for yi, v, c, m in zip(y, vals, col, mk):
    ax.plot([0, v], [yi, yi], color=c, lw=0.8, ls='-')
    ax.plot(v, yi, marker=m, color=c, ms=4)
ax.set_yticks(y); ax.set_yticklabels([names[k] for k in keys])
ax.set_xlim(-3, 108); ax.set_ylim(-0.7, len(keys) - 0.3)
ax.set_xlabel('Rows identical to a row on another device (%)')
ax.grid(axis='y', visible=False)
save(fig, 'fig2_duplicates')
print('ok')
