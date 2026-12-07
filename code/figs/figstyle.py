"""Shared figure style: Times-compatible serif, STIX maths, boxed axes, inward ticks, dotted grid.
Figures are drawn at the final printed width (text width of sn-jnl is 372 pt = 5.15 in)."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

W_FULL, W_HALF = 5.15, 3.45
FONT_CANDIDATES = ['Times New Roman', 'Liberation Serif', 'TeX Gyre Termes', 'Nimbus Roman']
_have = {f.name for f in fm.fontManager.ttflist}
FONT = next((f for f in FONT_CANDIDATES if f in _have), 'DejaVu Serif')

# print-safe palette; every series also gets its own marker and linestyle
C = dict(black='#000000', blue='#0072bd', orange='#d95319', purple='#7e2f8e', green='#2f7d32', grey='#6e6e6e', lgrey='#b0b0b0')
MARK = ['o', 's', '^', 'D', 'v', 'P', 'X', '*']
LS = ['-', '--', '-.', ':', (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]

def setup():
    plt.rcParams.update({
        'font.family': 'serif', 'font.serif': [FONT], 'mathtext.fontset': 'stix',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8, 'legend.fontsize': 7,
        'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'axes.linewidth': 0.7, 'lines.linewidth': 1.0, 'lines.markersize': 3.6,
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 3, 'ytick.major.size': 3, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'axes.grid': True, 'grid.linestyle': ':', 'grid.linewidth': 0.4, 'grid.color': '#b8b8b8',
        'legend.frameon': False, 'legend.handlelength': 2.0, 'legend.borderpad': 0.2, 'legend.labelspacing': 0.3,
        'savefig.dpi': 600, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'figure.dpi': 150, 'axes.axisbelow': True,
    })

def save(fig, name, outdir=None, pad=0.03):
    outdir = outdir or os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'figures')
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, name + '.png'), dpi=600, bbox_inches='tight', pad_inches=pad)
    fig.savefig(os.path.join(outdir, name + '.pdf'), bbox_inches='tight', pad_inches=pad)
    return os.path.join(outdir, name + '.png')

def font_note():
    return FONT

setup()
