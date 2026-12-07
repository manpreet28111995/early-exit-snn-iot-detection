"""Fig. 1: monochrome block diagram of the early-exit spiking classifier and its calibration."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from figstyle import *

fig, ax = plt.subplots(figsize=(W_FULL, 2.7))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off'); ax.grid(False)

def box(x, y, w, h, text, fill='white', fs=7, lw=0.8, ls='-'):
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec='black', lw=lw, ls=ls, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, zorder=3, linespacing=1.2)

def arrow(p, q, ls='-', lw=0.8):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=lw, ls=ls, color='black',
                                 shrinkA=0, shrinkB=0, zorder=1))

def line(xs, ys, ls='-', lw=0.8):
    ax.plot(xs, ys, color='black', lw=lw, ls=ls, solid_capstyle='butt', zorder=1)

# dashed grey regions, labels sit at the region's top edge away from arrows
ax.add_patch(Rectangle((18, 17), 50, 31, fc='none', ec=C['grey'], lw=0.7, ls=(0, (4, 2)), zorder=0))
ax.text(19.5, 45.3, 'repeated for $t=1,\\dots,T$', fontsize=7, style='italic', color=C['grey'], va='center')
ax.add_patch(Rectangle((70, 2), 29.5, 46, fc='none', ec=C['grey'], lw=0.7, ls=(0, (4, 2)), zorder=0))
ax.text(71.5, 45.3, 'early-exit rule', fontsize=7, style='italic', color=C['grey'], va='center')

box(0.5, 28, 14, 9, 'Flow features\n$\\mathbf{x}\\in\\mathbb{R}^{105}$')
box(20, 28, 13, 9, 'Dense\n$\\mathbf{W}_1$ (once)', fill='#e6e6e6')
box(37, 28, 11, 9, 'LIF 1\n128 units')
box(52, 28, 11, 9, 'LIF 2\n64 units')
box(20, 19.5, 43, 5.5, 'MAC once, then spike-driven AC', ls=(0, (3, 1.5)), lw=0.6)
box(72, 31, 26, 9, 'Running-mean logits\n$\\bar{\\mathbf{z}}_t$')
box(72, 18, 26, 9, '$m_t=z_{(1)}-z_{(2)}$\nexit if $m_t>\\tau_\\varepsilon$')
box(72, 5, 26, 8, 'Class and\nanomaly score')
box(0.5, 4, 55, 9, 'Calibration split: disagreement scores $s_i$\n$\\tau_\\varepsilon$: $(1-\\varepsilon)$ conformal quantile of $s_i$')

arrow((14.5, 32.5), (20, 32.5))
arrow((33, 32.5), (37, 32.5))
arrow((48, 32.5), (52, 32.5))
arrow((63, 32.5), (72, 35.5))
arrow((85, 31), (85, 27.2))
arrow((85, 18), (85, 13.2))
arrow((26.5, 28), (26.5, 25.2), ls=(0, (3, 1.5)))
# tau path: calibration box -> margin box, elbow routed below the regions
line([55.5, 69], [8.5, 8.5], ls=(0, (1.5, 1.5)))
line([69, 69], [8.5, 22.5], ls=(0, (1.5, 1.5)))
arrow((69, 22.5), (72, 22.5), ls=(0, (1.5, 1.5)))
ax.text(67.8, 15, '$\\tau_\\varepsilon$', fontsize=7, ha='right', va='center')
save(fig, 'fig1_architecture')
print('font', FONT)
