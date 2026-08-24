import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FP = os.path.join(os.path.dirname(HERE), 'final_pipelines')
ORDER = ['AutoGloshNNE', 'shared_covertreeDT', 'hnsw_fast_hdbscan']
VARS = ['G', 'C', 'L', 'M']

g1 = pd.read_csv(os.path.join(FP, 'benchmark_paper18_gclm_average.csv'))
g2 = pd.read_csv(os.path.join(FP, 'benchmark_adbench10_average.csv'))
for d in (g1, g2):
    for c in ['P@N', 'Total_Time', 'N_Rows', 'D_Cols']:
        d[c] = pd.to_numeric(d[c], errors='coerce')
g1 = g1[g1.Pipeline.isin(ORDER)]
g2 = g2[g2.Pipeline.isin(ORDER)]

G1ORD = ['MVTec-AD_zipper', 'HEPATITIS', 'LETTER', 'PIMA', 'STAMPS', 'VERTEBRAL', 'VOWELS',
         'WDBC', 'WINE', 'WPBC', 'YEAST', 'BREASTW', 'CARDIO', 'CARDIOTOCOGRAPHY',
         '20news_3', 'Anisotropic', 'Banana', 'Circular']
G2ORD = list(g2.groupby('Dataset').D_Cols.first().sort_values().index)
NICE = {'MVTec-AD_zipper': 'MVTec-AD zipper', 'CARDIOTOCOGRAPHY': 'CARDIOTOCOGRAPHY',
        '20news_3': '20news\\_3', '27_PageBlocks': 'PageBlocks', '22_magic.gamma': 'magic.gamma',
        '12_fault': 'fault', '13_fraud': 'fraud', '31_satimage-2': 'satimage-2',
        '35_SpamBase': 'SpamBase', 'Bryce_cells': 'Bryce (cells)', '24_mnist': 'mnist',
        '3_backdoor': 'backdoor', 'CIFAR10_ViT': 'CIFAR-10 (ViT)',
        'FashionMNIST_ViT': 'FashionMNIST (ViT)'}


def nm(d):
    return NICE.get(d, d)


def pn(bn, var, k):
    r = g1[(g1.BaseName == bn) & (g1.Variant == var) & (g1.Pipeline == k)]
    return None if r.empty else float(r['P@N'].iloc[0])


def fmt(v, best):
    if v is None:
        return '--'
    s = '%.2f' % v
    return '\\textbf{%s}' % s if best is not None and abs(v - best) < 1e-9 else s


# ---------------- TABLE 1 : ACCURACY ----------------
L = []
L.append('\\begin{table*}[!t]')
L.append('\\centering')
L.append('\\caption{Precision@$n$ across all 29 datasets. B\\,=\\,Baseline (Auto-GLOSH-NNE), '
         'CT\\,=\\,Approach~1 (Cover Tree), HN\\,=\\,Approach~2 (HNSW). Group~1 datasets are '
         'reported under the four synthetic outlier types; Group~2 datasets carry real outliers '
         'and are therefore reported in the Mixed column. The best value in each cell is shown '
         'in bold and awarded one winner count, ties included.}')
L.append('\\label{tab:accuracy}')
L.append('\\footnotesize')
L.append('\\setlength{\\tabcolsep}{3.6pt}')
L.append('\\begin{tabular}{l ccc ccc ccc ccc}')
L.append('\\toprule')
L.append(' & \\multicolumn{3}{c}{Global} & \\multicolumn{3}{c}{Clumps} & '
         '\\multicolumn{3}{c}{Local} & \\multicolumn{3}{c}{Mixed}\\\\')
L.append('\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}')
L.append('Dataset & B & CT & HN & B & CT & HN & B & CT & HN & B & CT & HN\\\\')
L.append('\\midrule')
L.append('\\multicolumn{13}{l}{\\textit{Group 1 --- 18 benchmark datasets from prior work}}\\\\')

w1 = {k: 0 for k in ORDER}
for bn in G1ORD:
    cells = []
    for var in VARS:
        vals = {k: pn(bn, var, k) for k in ORDER}
        have = [v for v in vals.values() if v is not None]
        best = max(have) if have else None
        for k in ORDER:
            cells.append(fmt(vals[k], best))
            if vals[k] is not None and best is not None and abs(vals[k] - best) < 1e-9:
                w1[k] += 1
    L.append('%s & %s\\\\' % (nm(bn), ' & '.join(cells)))
L.append('\\cmidrule(lr){1-13}')
L.append('\\textbf{Winner count} & \\multicolumn{3}{c}{} & \\multicolumn{3}{c}{} & '
         '\\multicolumn{3}{c}{} & \\textbf{%d} & \\textbf{%d} & \\textbf{%d}\\\\'
         % (w1['AutoGloshNNE'], w1['shared_covertreeDT'], w1['hnsw_fast_hdbscan']))
L.append('\\midrule')
L.append('\\multicolumn{13}{l}{\\textit{Group 2 --- 11 large-scale / high-dimensional datasets}}\\\\')

w2 = {k: 0 for k in ORDER}
for ds in G2ORD:
    vals = {k: float(g2[(g2.Dataset == ds) & (g2.Pipeline == k)]['P@N'].iloc[0]) for k in ORDER}
    best = max(vals.values())
    for k in ORDER:
        if abs(vals[k] - best) < 1e-9:
            w2[k] += 1
    cells = ['--'] * 9 + [fmt(vals[k], best) for k in ORDER]
    L.append('%s & %s\\\\' % (nm(ds), ' & '.join(cells)))
L.append('\\cmidrule(lr){1-13}')
L.append('\\textbf{Winner count} & \\multicolumn{3}{c}{} & \\multicolumn{3}{c}{} & '
         '\\multicolumn{3}{c}{} & \\textbf{%d} & \\textbf{%d} & \\textbf{%d}\\\\'
         % (w2['AutoGloshNNE'], w2['shared_covertreeDT'], w2['hnsw_fast_hdbscan']))
L.append('\\bottomrule')
L.append('\\end{tabular}')
L.append('\\end{table*}')
open(os.path.join(HERE, 'table_accuracy.tex'), 'w').write('\n'.join(L) + '\n')

# ---------------- TABLE 2 : RUNTIME ----------------
def rt_g1(bn, k):
    r = g1[(g1.BaseName == bn) & (g1.Pipeline == k)]
    return float(r.Total_Time.mean())


def dims_g1(bn):
    r = g1[(g1.BaseName == bn)]
    m = r[r.Variant == 'M']
    src = m if len(m) else r
    return int(src.N_Rows.iloc[0]), int(src.D_Cols.iloc[0])


def f_t(v):
    if v >= 100:
        return '%.0f' % v
    if v >= 10:
        return '%.1f' % v
    if v >= 1:
        return '%.2f' % v
    return '%.3f' % v


T = []
T.append('\\begin{table*}[!t]')
T.append('\\centering')
T.append('\\caption{Wall-clock runtime and speed-up across all 29 datasets. Runtimes are '
         'per-run means; for Group~1 they are additionally averaged over the four outlier '
         'variants. Speed-up is baseline runtime divided by pipeline runtime, so values above '
         '$1.0$ favour the accelerated pipeline. Group means of the speed-up columns are '
         'geometric.}')
T.append('\\label{tab:runtime}')
T.append('\\footnotesize')
T.append('\\setlength{\\tabcolsep}{5pt}')
T.append('\\begin{tabular}{l rr rrr rr}')
T.append('\\toprule')
T.append(' & & & \\multicolumn{3}{c}{Runtime (s)} & \\multicolumn{2}{c}{Speed-up}\\\\')
T.append('\\cmidrule(lr){4-6}\\cmidrule(lr){7-8}')
T.append('Dataset & $n$ & $d$ & B & CT & HN & CT & HN\\\\')
T.append('\\midrule')
T.append('\\multicolumn{8}{l}{\\textit{Group 1 --- 18 benchmark datasets from prior work}}\\\\')
sct, shn, bs, cs, hs = [], [], [], [], []
for bn in G1ORD:
    n, d = dims_g1(bn)
    b, c, h = (rt_g1(bn, k) for k in ORDER)
    sct.append(b / c); shn.append(b / h); bs.append(b); cs.append(c); hs.append(h)
    T.append('%s & %s & %d & %s & %s & %s & %.2f$\\times$ & %.2f$\\times$\\\\'
             % (nm(bn), '{:,}'.format(n), d, f_t(b), f_t(c), f_t(h), b / c, b / h))
T.append('\\cmidrule(lr){1-8}')
T.append('\\textbf{Group 1 mean} & & & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} & '
         '\\textbf{%.2f$\\times$} & \\textbf{%.2f$\\times$}\\\\'
         % (f_t(np.mean(bs)), f_t(np.mean(cs)), f_t(np.mean(hs)),
            np.exp(np.mean(np.log(sct))), np.exp(np.mean(np.log(shn)))))
T.append('\\midrule')
T.append('\\multicolumn{8}{l}{\\textit{Group 2 --- 11 large-scale / high-dimensional datasets}}\\\\')
sct2, shn2, bs2, cs2, hs2 = [], [], [], [], []
for ds in G2ORD:
    r = g2[g2.Dataset == ds]
    n = int(r.N_Rows.iloc[0]); d = int(r.D_Cols.iloc[0])
    b, c, h = (float(r[r.Pipeline == k].Total_Time.iloc[0]) for k in ORDER)
    sct2.append(b / c); shn2.append(b / h); bs2.append(b); cs2.append(c); hs2.append(h)
    T.append('%s & %s & %d & %s & %s & %s & %.2f$\\times$ & %.0f$\\times$\\\\'
             % (nm(ds), '{:,}'.format(n), d, f_t(b), f_t(c), f_t(h), b / c, b / h))
T.append('\\cmidrule(lr){1-8}')
T.append('\\textbf{Group 2 mean} & & & \\textbf{%s} & \\textbf{%s} & \\textbf{%s} & '
         '\\textbf{%.2f$\\times$} & \\textbf{%.1f$\\times$}\\\\'
         % (f_t(np.mean(bs2)), f_t(np.mean(cs2)), f_t(np.mean(hs2)),
            np.exp(np.mean(np.log(sct2))), np.exp(np.mean(np.log(shn2)))))
T.append('\\bottomrule')
T.append('\\end{tabular}')
T.append('\\end{table*}')
open(os.path.join(HERE, 'table_runtime.tex'), 'w').write('\n'.join(T) + '\n')

print('G1 winner counts  B=%d CT=%d HN=%d (of 69 cells)' % (w1['AutoGloshNNE'], w1['shared_covertreeDT'], w1['hnsw_fast_hdbscan']))
print('G2 winner counts  B=%d CT=%d HN=%d (of 11 cells)' % (w2['AutoGloshNNE'], w2['shared_covertreeDT'], w2['hnsw_fast_hdbscan']))
print('G1 geo speedup    CT=%.2fx HN=%.2fx' % (np.exp(np.mean(np.log(sct))), np.exp(np.mean(np.log(shn)))))
print('G2 geo speedup    CT=%.2fx HN=%.1fx' % (np.exp(np.mean(np.log(sct2))), np.exp(np.mean(np.log(shn2)))))
print('wrote table_accuracy.tex, table_runtime.tex')
