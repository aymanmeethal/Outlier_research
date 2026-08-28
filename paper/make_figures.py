import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, 'figures')
FP = os.path.join(os.path.dirname(HERE), 'final_pipelines')
PLOTS = os.path.join(FP, 'plots')
os.makedirs(FIG, exist_ok=True)
os.makedirs(PLOTS, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['DejaVu Serif'],
    'font.size': 8,
    'axes.labelsize': 8.5,
    'axes.titlesize': 9,
    'legend.fontsize': 7.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'axes.linewidth': 0.7,
    'lines.linewidth': 1.5,
    'figure.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
})

ORDER = ['AutoGloshNNE', 'shared_covertreeDT', 'hnsw_fast_hdbscan']
LAB = {'AutoGloshNNE': 'Baseline', 'shared_covertreeDT': 'Approach 1 (Cover Tree)',
       'hnsw_fast_hdbscan': 'Approach 2 (HNSW)'}
COL = {'AutoGloshNNE': '#B03A2E', 'shared_covertreeDT': '#1F618D', 'hnsw_fast_hdbscan': '#148F77'}
MRK = {'AutoGloshNNE': 'o', 'shared_covertreeDT': 's', 'hnsw_fast_hdbscan': '^'}

# Load ADBench10 combined benchmark
g2_path = os.path.join(FP, 'benchmark_adbench10_average_combined.csv')
if not os.path.exists(g2_path):
    g2_path = os.path.join(FP, 'benchmark_adbench10_average.csv')
g2 = pd.read_csv(g2_path)
g2 = g2[g2.Pipeline.isin(ORDER)].copy()
for c in ['P@N', 'Total_Time', 'N_Rows', 'D_Cols']:
    g2[c] = pd.to_numeric(g2[c], errors='coerce')

# Load Paper18 GCLM combined benchmark
g1_path = os.path.join(FP, 'benchmark_paper18_gclm_average_combined.csv')
if not os.path.exists(g1_path):
    g1_path = os.path.join(FP, 'benchmark_paper18_gclm_average.csv')
g1 = pd.read_csv(g1_path)
g1 = g1[g1.Pipeline.isin(ORDER)].copy()
g1['P@N'] = pd.to_numeric(g1['P@N'], errors='coerce')

SHORT = {'3_backdoor': 'backdoor', '31_satimage-2': 'satimage-2', '22_magic.gamma': 'magic',
         '12_fault': 'fault', '24_mnist': 'mnist', '27_PageBlocks': 'PageBlocks',
         '35_SpamBase': 'SpamBase', '13_fraud': 'fraud', 'Bryce_cells': 'Bryce',
         'CIFAR10_ViT': 'CIFAR10-ViT', 'FashionMNIST_ViT': 'FashionMNIST-ViT'}


def _scaling(xcol, xlabel, base_name):
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    for k in ORDER:
        sub = g2[g2.Pipeline == k].sort_values(xcol)
        ax.plot(sub[xcol], sub['Total_Time'], marker=MRK[k], color=COL[k], label=LAB[k],
                markersize=4.5, markerfacecolor='white', markeredgewidth=1.2)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Total runtime (s)')
    ax.grid(True, which='major', alpha=0.28, linestyle=':')
    ax.grid(True, which='minor', alpha=0.12, linestyle=':')
    ax.legend(frameon=False, loc='upper left', handlelength=1.6)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g' % v))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v) if v >= 1 else '%.1f' % v))
    
    # Save both PDF and PNG formats in paper/figures and final_pipelines/plots
    for target_dir in [FIG, PLOTS]:
        fig.savefig(os.path.join(target_dir, f'{base_name}.pdf'))
        fig.savefig(os.path.join(target_dir, f'{base_name}.png'), dpi=300)
    plt.close(fig)


def fig_dim():
    _scaling('D_Cols', 'Feature dimension $d$ (log scale)', 'fig_scaling_dim')


def fig_size():
    _scaling('N_Rows', 'Dataset size $n$ (log scale)', 'fig_scaling_size')


def fig_scaling_combined():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.1, 2.55))
    
    # Panel 1: Dimension scaling
    for k in ORDER:
        sub = g2[g2.Pipeline == k].sort_values('D_Cols')
        ax1.plot(sub['D_Cols'], sub['Total_Time'], marker=MRK[k], color=COL[k], label=LAB[k],
                markersize=4.5, markerfacecolor='white', markeredgewidth=1.2)
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.set_xlabel('Feature dimension $d$ (log scale)')
    ax1.set_ylabel('Total runtime (s)')
    ax1.grid(True, which='major', alpha=0.28, linestyle=':')
    ax1.grid(True, which='minor', alpha=0.12, linestyle=':')
    ax1.legend(frameon=False, loc='upper left', handlelength=1.6)
    ax1.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g' % v))
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v) if v >= 1 else '%.1f' % v))

    # Panel 2: Sample size scaling
    for k in ORDER:
        sub = g2[g2.Pipeline == k].sort_values('N_Rows')
        ax2.plot(sub['N_Rows'], sub['Total_Time'], marker=MRK[k], color=COL[k], label=LAB[k],
                markersize=4.5, markerfacecolor='white', markeredgewidth=1.2)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.set_xlabel('Dataset size $n$ (log scale)')
    ax2.set_ylabel('Total runtime (s)')
    ax2.grid(True, which='major', alpha=0.28, linestyle=':')
    ax2.grid(True, which='minor', alpha=0.12, linestyle=':')
    ax2.legend(frameon=False, loc='upper left', handlelength=1.6)
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: '%g' % v))
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: ('%g' % v) if v >= 1 else '%.1f' % v))

    fig.tight_layout()
    for target_dir in [FIG, PLOTS]:
        fig.savefig(os.path.join(target_dir, 'fig_scaling_combined.pdf'))
        fig.savefig(os.path.join(target_dir, 'fig_scaling_combined.png'), dpi=300)
    plt.close(fig)


def fig_precision_all():
    mixed = g1[g1.Variant == 'M'].pivot_table(index='BaseName', columns='Pipeline', values='P@N')
    local = g1[g1.Variant == 'L'].pivot_table(index='BaseName', columns='Pipeline', values='P@N')
    rows = []
    for ds in sorted(g1.BaseName.unique()):
        src = mixed if ds in mixed.index else local
        star = '' if ds in mixed.index else '*'
        rows.append((ds + star, [src.loc[ds, k] for k in ORDER], 'G1'))
    p2 = g2.pivot_table(index='Dataset', columns='Pipeline', values='P@N')
    d2 = g2.groupby('Dataset').D_Cols.first().sort_values()
    for ds in d2.index:
        rows.append((SHORT.get(ds, ds), [p2.loc[ds, k] for k in ORDER], 'G2'))

    names = [r[0] for r in rows]
    vals = np.array([r[1] for r in rows], dtype=float)
    split = sum(1 for r in rows if r[2] == 'G1')

    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    x = np.arange(len(rows))
    w = 0.27
    for i, k in enumerate(ORDER):
        ax.bar(x + (i - 1) * w, vals[:, i], w, label=LAB[k], color=COL[k], edgecolor='none')
    ax.axvline(split - 0.5, color='0.35', linewidth=1.0, linestyle='--')
    ax.text(split / 2 - 0.5, 1.02, 'Group 1 (18 benchmarks, Mixed)', ha='center',
            fontsize=7, color='0.30', transform=ax.get_xaxis_transform())
    ax.text(split + (len(rows) - split) / 2 - 0.5, 1.02, 'Group 2 (11 large-scale)', ha='center',
            fontsize=7, color='0.30', transform=ax.get_xaxis_transform())
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=42, ha='right', fontsize=6.6)
    ax.set_ylabel('Precision@$n$')
    ax.set_ylim(0, 1.0)
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.grid(True, axis='y', alpha=0.25, linestyle=':')
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc='upper center', bbox_to_anchor=(0.5, 1.20))
    for target_dir in [FIG, PLOTS]:
        fig.savefig(os.path.join(target_dir, 'fig_precision_all.pdf'))
        fig.savefig(os.path.join(target_dir, 'fig_precision_all.png'), dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    fig_dim()
    fig_size()
    fig_scaling_combined()
    fig_precision_all()
    print('All figures successfully generated in PDF and PNG:')
    for f in sorted(os.listdir(FIG)):
        print('  paper/figures/%s (%d bytes)' % (f, os.path.getsize(os.path.join(FIG, f))))
