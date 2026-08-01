import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
# Use a non-GUI backend to prevent errors during headless execution
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure workspace root, tirth and Hdbscan_original are in the sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(current_dir)

if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

# Pipelines are imported lazily so each subprocess loads ONLY its own
# CoverTree/hdbscan build and cannot clash with another pipeline's.
PIPELINE_NAMES = ['AutoGloshNNE', 'shared_covertreeDT', 'shared_kdtree',
                  'hnsw_fast_hdbscan']


def get_pipeline(name):
    if name == 'AutoGloshNNE':
        from final_pipelines.AutoGloshNNE import run_autoglosh_nne_pipeline as f
    elif name == 'shared_covertreeDT':
        from final_pipelines.shared_covertreeDT import run_shared_covertree_pipeline as f
    elif name == 'shared_kdtree':
        from final_pipelines.shared_kdtree import run_shared_kdtree_pipeline as f
    elif name == 'hnsw_fast_hdbscan':
        from final_pipelines.hnsw_fast_hdbscan import run_hnsw_fast_hdbscan_pipeline as f
    else:
        raise ValueError('Unknown pipeline: ' + name)
    return f

def load_npz_dataset(filepath):
    data = np.load(filepath)
    X = data['X'].astype(np.float64)
    y = data['y'] if 'y' in data else None
    return X, y

def load_csv_dataset(filepath):
    df = pd.read_csv(filepath)
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])
    X = df.iloc[:, :-1].values.astype(np.float64)
    y = df.iloc[:, -1].values if df.shape[1] > 1 else None
    return X, y

from final_pipelines.load_ubyte import load_idx_ubyte_gz_dataset
from final_pipelines.load_20newsgroup import load_20newsgroup_dataset
from final_pipelines.load_cifar10 import load_cifar10_dataset
from final_pipelines.load_cifar100 import load_cifar100_dataset
from final_pipelines.load_mnistc import load_mnistc_dataset
from final_pipelines.load_mvtec import load_mvtec_dataset
from final_pipelines.load_motif import load_motif_dataset


def load_dataset(filepath):
    if os.path.isdir(filepath) or 'MOTIF' in filepath or filepath.endswith('.dat'):
        return load_motif_dataset(filepath)
    elif filepath.endswith('.npz'):
        return load_npz_dataset(filepath)
    elif filepath.endswith('.csv'):
        return load_csv_dataset(filepath)
    elif filepath.endswith('.gz') or filepath.endswith('.ubyte'):
        return load_idx_ubyte_gz_dataset(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath}")



def cap_10k(X, y, cap=10000):
    if X.shape[0] <= cap:
        return X, y
    rng = np.random.RandomState(0)
    if y is None:
        sel = rng.choice(X.shape[0], cap, replace=False)
        return X[sel], None
    yy = np.asarray(y).astype(int).ravel()
    pos = np.where(yy == 1)[0]
    neg = np.where(yy != 1)[0]
    if len(pos) == 0:
        sel = rng.choice(X.shape[0], cap, replace=False)
        return X[sel], y[sel]
    kpos = min(len(pos), max(100, int(round(cap * len(pos) / len(yy)))))
    kneg = min(len(neg), cap - kpos)
    sel = np.concatenate([rng.choice(pos, kpos, replace=False), rng.choice(neg, kneg, replace=False)])
    rng.shuffle(sel)
    return X[sel], y[sel]


WINNER_L2 = ('fashionmnist', 'mvtec', 'cifar', 'svhn', 'agnews', 'amazon', 'imdb', 'yelp', '20news', 'mnist-c')


def preprocess_winner(X, filepath):
    if 'candidates' not in filepath.replace('\\', '/'):
        return X
    from sklearn.preprocessing import StandardScaler, normalize
    base = os.path.basename(filepath).lower()
    if any(t in base for t in WINNER_L2):
        return normalize(X, norm='l2')
    return StandardScaler().fit_transform(X)

def generate_plots(csv_path, output_dir):
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Modern, premium colors for visualization
    colors = {
        'AutoGloshNNE': '#4F46E5',             # Premium Indigo (Baseline)
        'shared_covertreeDT': '#0D9488',       # Sleek Teal
        'shared_kdtree': '#EC4899',            # Warm Pink/Rose
        'hnsw_fast_hdbscan': '#10B981'         # Emerald Green
    }

    available_pipelines = [p for p in ['AutoGloshNNE', 'shared_covertreeDT', 'shared_kdtree', 'hnsw_fast_hdbscan'] if p in df['Pipeline'].unique()]
    
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    
    # -------------------------------------------------------------
    # 1. Standard Metric Comparison Plots (Grouped Bar Charts)
    # -------------------------------------------------------------
    metrics = {
        'Total_Time': ('Total Time (seconds)', True),
        'NNE_Time': ('NNE Computation Time (seconds)', True),
        'HDBSCAN_Time': ('HDBSCAN Time (seconds)', True),
        'P@N': ('Precision@N Score', False)
    }
    
    for metric, (label, log_scale) in metrics.items():
        pivot_df = df.pivot(index='Dataset', columns='Pipeline', values=metric)
        pipes = [p for p in available_pipelines if p in pivot_df.columns]
        if not pipes:
            continue
        pivot_df = pivot_df[pipes]
        
        fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
        pivot_df.plot(kind='bar', ax=ax, color=[colors.get(p, '#6B7280') for p in pipes], width=0.8, edgecolor='none')
        ax.set_title(f'Pipeline Comparison: {label}', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        ax.set_ylabel(label if not log_scale else f'{label} (Log Scale)', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        if log_scale:
            ax.set_yscale('log')
        ax.tick_params(axis='both', which='major', labelsize=10, colors='#4B5563')
        plt.xticks(rotation=45, ha='right')
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='#E5E7EB', alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.legend(title='Pipeline', title_fontsize='11', fontsize='10', frameon=True, facecolor='#F9FAFB', edgecolor='none')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'{metric.lower()}_comparison.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 2. Time Breakdown (Stacked Bar Chart: NNE vs HDBSCAN Time)
    # -------------------------------------------------------------
    if len(available_pipelines) > 0:
        fig, axes = plt.subplots(len(available_pipelines), 1, figsize=(14, 4 * len(available_pipelines)), sharex=True, dpi=300)
        if len(available_pipelines) == 1:
            axes = [axes]
        
        for idx, pipe in enumerate(available_pipelines):
            pipe_df = df[df['Pipeline'] == pipe].set_index('Dataset')
            if 'NNE_Time' in pipe_df.columns and 'HDBSCAN_Time' in pipe_df.columns:
                breakdown_df = pipe_df[['NNE_Time', 'HDBSCAN_Time']]
                breakdown_df.plot(kind='bar', stacked=True, ax=axes[idx], color=['#3B82F6', '#10B981'], width=0.7, edgecolor='none')
                axes[idx].set_title(f'Time Breakdown: {pipe}', fontsize=14, fontweight='bold', color='#1F2937')
                axes[idx].set_ylabel('Time (s)', fontsize=11, color='#374151')
                axes[idx].set_yscale('log')
                axes[idx].grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
                axes[idx].set_axisbelow(True)
                for spine in ['top', 'right']:
                    axes[idx].spines[spine].set_visible(False)
                axes[idx].legend(['NNE Time', 'HDBSCAN Time'], frameon=True, facecolor='#F9FAFB')
        
        plt.xticks(rotation=45, ha='right')
        plt.xlabel('Dataset', fontsize=12, fontweight='bold', color='#374151')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'time_breakdown_stacked.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 3. Speedup Factor Bar Chart (Relative to AutoGloshNNE Baseline)
    # -------------------------------------------------------------
    baseline_pipe = 'AutoGloshNNE'
    pivot_total_time = df.pivot(index='Dataset', columns='Pipeline', values='Total_Time')
    
    if baseline_pipe in pivot_total_time.columns:
        speedup_df = pd.DataFrame(index=pivot_total_time.index)
        for pipe in available_pipelines:
            if pipe in pivot_total_time.columns:
                speedup_df[pipe] = pivot_total_time[baseline_pipe] / pivot_total_time[pipe]
                
        fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
        speedup_df[available_pipelines].plot(kind='bar', ax=ax, color=[colors.get(p, '#6B7280') for p in available_pipelines], width=0.8, edgecolor='none')
        ax.axhline(1.0, color='#EF4444', linestyle='--', linewidth=1.5, label='Baseline (1.0x)')
        ax.set_title(f'Speedup relative to Baseline ({baseline_pipe})', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        ax.set_ylabel('Speedup Factor (x Baseline)', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        plt.xticks(rotation=45, ha='right')
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
        ax.set_axisbelow(True)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.legend(title='Pipeline', title_fontsize='11', fontsize='10', frameon=True, facecolor='#F9FAFB')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'speedup_relative_to_autogloshnne.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 4. Dimensionality Scaling Line Plot (Total Time vs D_Cols)
    # -------------------------------------------------------------
    from matplotlib.ticker import FuncFormatter
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    pipeline_markers = {'AutoGloshNNE': 'o', 'shared_covertreeDT': 's', 'shared_kdtree': '^', 'hnsw_fast_hdbscan': 'v'}
    
    for pipe in available_pipelines:
        sub = df[df['Pipeline'] == pipe].dropna(subset=['D_Cols', 'Total_Time']).sort_values('D_Cols')
        if not sub.empty:
            color = colors.get(pipe, '#6B7280')
            marker = pipeline_markers.get(pipe, 'o')
            # Light scatter of individual dataset points
            ax.scatter(sub['D_Cols'], sub['Total_Time'], color=color, alpha=0.35, s=30, zorder=2)
            # Line plot of mean total time per dimension
            dim_grouped = sub.groupby('D_Cols')['Total_Time'].mean().reset_index()
            ax.plot(dim_grouped['D_Cols'], dim_grouped['Total_Time'], marker=marker, markersize=7, linewidth=2.2, label=pipe, color=color, alpha=0.9, zorder=3)
            
    ax.set_title('Scaling with Feature Dimension (D_Cols)', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
    ax.set_xlabel('Dimension (D_Cols, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
    ax.set_ylabel('Average Total Time (seconds, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5, color='#CBD5E1')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.legend(title='Pipeline', frameon=True, facecolor='#F9FAFB')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'dimensionality_scaling.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 5. Sample Size Scaling Line Plot (Total Time vs N_Rows)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for pipe in available_pipelines:
        sub = df[df['Pipeline'] == pipe].dropna(subset=['N_Rows', 'Total_Time']).sort_values('N_Rows')
        if not sub.empty:
            color = colors.get(pipe, '#6B7280')
            marker = pipeline_markers.get(pipe, 's')
            # Light scatter of individual dataset points
            ax.scatter(sub['N_Rows'], sub['Total_Time'], color=color, alpha=0.35, s=30, zorder=2)
            # Line plot of mean total time per sample size
            rows_grouped = sub.groupby('N_Rows')['Total_Time'].mean().reset_index()
            ax.plot(rows_grouped['N_Rows'], rows_grouped['Total_Time'], marker=marker, markersize=7, linewidth=2.2, label=pipe, color=color, alpha=0.9, zorder=3)
            
    ax.set_title('Scaling with Dataset Size (N_Rows)', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
    ax.set_xlabel('Number of Rows (N_Rows, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
    ax.set_ylabel('Average Total Time (seconds, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:g}'))
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.5, color='#CBD5E1')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.legend(title='Pipeline', frameon=True, facecolor='#F9FAFB')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'samplesize_scaling.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 6. Accuracy vs Speed Trade-off Scatter Plot (P@N vs Total Time)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    for pipe in available_pipelines:
        sub = df[(df['Pipeline'] == pipe) & (df['P@N'].notna())]
        if not sub.empty:
            ax.scatter(sub['Total_Time'], sub['P@N'], label=pipe, alpha=0.8, s=80, color=colors.get(pipe, '#6B7280'), edgecolors='none')
            
    ax.set_title('Trade-off: Precision@N vs Total Time', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
    ax.set_xlabel('Total Time (seconds, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
    ax.set_ylabel('Precision@N Score', fontsize=12, fontweight='bold', color='#374151')
    ax.set_xscale('log')
    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.7)
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    ax.legend(title='Pipeline', frameon=True, facecolor='#F9FAFB')
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'accuracy_vs_time_tradeoff.png')
    plt.savefig(plot_path, bbox_inches='tight')
    plt.close()
    print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 7. Performance Heatmap (Total Time)
    # -------------------------------------------------------------
    pivot_time = df.pivot(index='Pipeline', columns='Dataset', values='Total_Time')
    pipes = [p for p in available_pipelines if p in pivot_time.index]
    if pipes:
        pivot_time = pivot_time.loc[pipes]
        fig, ax = plt.subplots(figsize=(16, 6), dpi=300)
        cax = ax.matshow(np.log10(pivot_time.fillna(pivot_time.max().max())), cmap='Blues_r')
        fig.colorbar(cax, label='log10(Total Time in seconds)')
        ax.set_xticks(np.arange(len(pivot_time.columns)))
        ax.set_yticks(np.arange(len(pivot_time.index)))
        ax.set_xticklabels(pivot_time.columns, rotation=45, ha='left')
        ax.set_yticklabels(pivot_time.index)
        ax.set_title('Execution Time Heatmap (Log Scale)', fontsize=16, fontweight='bold', pad=30, color='#1F2937')
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'performance_heatmap.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 8. Average Pipeline Rank Bar Chart
    # -------------------------------------------------------------
    pivot_rank = df.pivot(index='Dataset', columns='Pipeline', values='Total_Time').rank(axis=1)
    available_ranks = [p for p in available_pipelines if p in pivot_rank.columns]
    if available_ranks:
        avg_ranks = pivot_rank[available_ranks].mean().sort_values()
        fig, ax = plt.subplots(figsize=(10, 5), dpi=300)
        avg_ranks.plot(kind='barh', ax=ax, color=[colors.get(p, '#6B7280') for p in avg_ranks.index], width=0.6, edgecolor='none')
        ax.set_title('Average Pipeline Rank (Lower is Faster/Better)', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
        ax.set_xlabel('Average Rank (1 = Fastest)', fontsize=12, fontweight='bold', color='#374151')
        ax.grid(True, axis='x', linestyle='--', linewidth=0.5, alpha=0.7)
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'average_pipeline_rank.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

    # -------------------------------------------------------------
    # 9. Multi-Iteration Runtime Variance / Box Plot
    # -------------------------------------------------------------
    if 'Iteration' in df.columns and df['Iteration'].nunique() > 1:
        fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
        data_to_plot = [df[df['Pipeline'] == pipe]['Total_Time'].dropna() for pipe in available_pipelines]
        ax.boxplot(data_to_plot, tick_labels=available_pipelines, patch_artist=True,
                   boxprops=dict(facecolor='#E0E7FF', color='#4F46E5'),
                   medianprops=dict(color='#EF4444', linewidth=2))
        ax.set_title('Runtime Distribution & Variance Across Iterations', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
        ax.set_ylabel('Total Time (seconds, Log Scale)', fontsize=12, fontweight='bold', color='#374151')
        ax.set_yscale('log')
        ax.grid(True, axis='y', linestyle='--', linewidth=0.5, alpha=0.7)
        plt.xticks(rotation=30, ha='right')
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        plt.tight_layout()
        plot_path = os.path.join(output_dir, 'runtime_variance_boxplot.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

def _safe_to_csv(df, path):
    try:
        df.to_csv(path, index=False)
        return path
    except PermissionError:
        alt = path[:-4] + '_new.csv' if path.endswith('.csv') else path + '.new'
        df.to_csv(alt, index=False)
        print('WARNING: %s is locked (open elsewhere?); wrote %s instead.' % (path, alt))
        return alt


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run pipeline benchmarks over multiple iterations.")
    parser.add_argument('--iterations', '-n', type=int, default=None, help="Number of iterations to run")
    parser.add_argument('--metric', '-m', type=str, default=None, help="Distance metric to use (default: euclidean)")
    args, _ = parser.parse_known_args()
    
    num_iterations = args.iterations
    if num_iterations is None:
        try:
            val = input("Enter number of iterations to run [1]: ").strip()
            num_iterations = int(val) if val else 1
        except (EOFError, ValueError, Exception):
            num_iterations = 1
            
    if num_iterations < 1:
        num_iterations = 1

    selected_metric = args.metric
    if selected_metric is None:
        try:
            val = input("Enter metric to use [euclidean]: ").strip()
            selected_metric = val if val else 'euclidean'
        except (EOFError, ValueError, Exception):
            selected_metric = 'euclidean'

    test_datasets_dir = os.path.join(workspace_root, 'ayman', 'test_datasets')
    dataset_new_dir = os.path.join(workspace_root, 'dataset_new')
    paper1_repo_dir = os.path.join(workspace_root, 'paper1_repo', 'paper1_repo', 'datasets')
    candidates_dir = os.path.join(workspace_root, 'ayman', 'candidates')
    datasets_dir = os.path.join(workspace_root, 'datasets')
    
    t10k_ubyte_path = os.path.join(datasets_dir, 't10k-images-idx3-ubyte.gz')
    # Ensure FashionMNIST DINOv2 dataset is generated and saved to datasets/FashionMNIST_dinov2.npz
    load_idx_ubyte_gz_dataset(t10k_ubyte_path)

    t10k_ubyte_datasets = [
        ('t10k-images-idx3-ubyte', t10k_ubyte_path),
    ]

    target_datasets = [
        ('lowrank_100d', os.path.join(test_datasets_dir, 'lowrank_100d_10000n.npz')),
        ('lowrank_300d', os.path.join(test_datasets_dir, 'lowrank_300d_10000n.npz')),
        ('lowrank_500d', os.path.join(test_datasets_dir, 'lowrank_500d_10000n.npz')),
        ('sep_100d', os.path.join(test_datasets_dir, 'sep_100d_10000n.npz')),
        ('sep_300d', os.path.join(test_datasets_dir, 'sep_300d_10000n.npz')),
        ('sep_500d', os.path.join(test_datasets_dir, 'sep_500d_10000n.npz')),
        ('5_campaign', os.path.join(dataset_new_dir, '5_campaign.npz')),
        ('6_cardio_test', os.path.join(dataset_new_dir, '6_cardio_test.csv')),
        ('13_fraud', os.path.join(dataset_new_dir, '13_fraud.npz')),
        ('25_musk', os.path.join(dataset_new_dir, '25_musk.npz')),
        ('26_optdigits', os.path.join(dataset_new_dir, '26_optdigits.npz')),
        ('37_Stamps', os.path.join(dataset_new_dir, '37_Stamps.npz')),
        ('annthyroid', os.path.join(dataset_new_dir, 'annthyroid_21feat_normalised.csv')),
    ]

    test18_datasets = [
        # TAB datasets
        ('HEPATITIS', os.path.join(paper1_repo_dir, 'real', 'Classical', '15_Hepatitis', '15_Hepatitis_test.csv')),
        ('LETTER', os.path.join(paper1_repo_dir, 'real', 'Classical', '20_letter', '20_letter_test.csv')),
        ('PIMA', os.path.join(paper1_repo_dir, 'real', 'Classical', '29_Pima', '29_Pima_test.csv')),
        ('STAMPS', os.path.join(paper1_repo_dir, 'real', 'Classical', '37_Stamps', '37_Stamps_test.csv')),
        ('VOWELS', os.path.join(paper1_repo_dir, 'real', 'Classical', '40_vowels', '40_vowels_test.csv')),
        ('WDBC', os.path.join(paper1_repo_dir, 'real', 'Classical', '43_WDBC', '43_WDBC_test.csv')),
        ('WINE', os.path.join(paper1_repo_dir, 'real', 'Classical', '45_wine', '45_wine_test.csv')),
        ('WPBC', os.path.join(paper1_repo_dir, 'real', 'Classical', '46_WPBC', '46_WPBC_test.csv')),
        ('YEAST', os.path.join(paper1_repo_dir, 'real', 'Classical', '47_yeast', '47_yeast_test.csv')),
        ('BREASTW', os.path.join(paper1_repo_dir, 'real', 'Classical', '4_breastw', '4_breastw_test.csv')),
        ('CARDIO', os.path.join(paper1_repo_dir, 'real', 'Classical', '6_cardio', '6_cardio_test.csv')),
        ('CARDIOGRAPHY', os.path.join(paper1_repo_dir, 'real', 'Classical', '7_Cardiotocography', '7_Cardiotocography_test.csv')),
    ]
    
    syn_datasets = [
        # SYN datasets
        ('Anisotropic', os.path.join(paper1_repo_dir, 'synthetic', 'global', 'anisotropic_1.csv')),
        ('Banana', os.path.join(paper1_repo_dir, 'synthetic', 'global', 'banana_1.csv')),
        ('Circular', os.path.join(paper1_repo_dir, 'synthetic', 'global', 'circular_1.csv')),
    ]
    
    extra_datasets = [
        # EXTRA datasets
        ('synth_300d_10k', os.path.join(test_datasets_dir, 'sep_300d_10000n.npz')),
        ('synth_500d_10k', os.path.join(test_datasets_dir, 'sep_500d_10000n.npz')),
        ('lowrank_100d_10k', os.path.join(test_datasets_dir, 'lowrank_100d_10000n.npz')),
        ('lowrank_300d_10k', os.path.join(test_datasets_dir, 'lowrank_300d_10000n.npz')),
        ('lowrank_500d_10k', os.path.join(test_datasets_dir, 'lowrank_500d_10000n.npz')),
    ]
    
    winner_datasets = [
        # WINNERS datasets
        ('38_thyroid', os.path.join(candidates_dir, '38_thyroid.npz')),
        ('13_fraud', os.path.join(candidates_dir, '13_fraud.npz')),
        ('24_mnist', os.path.join(candidates_dir, '24_mnist.npz')),
    ]

    cifar_path = os.path.join(datasets_dir, 'CIFAR10_dinov2.npz')
    load_cifar10_dataset(save_path=cifar_path)
    cifar_animals_path = os.path.join(datasets_dir, 'CIFAR10_animals_dinov2.npz')
    load_cifar10_dataset(save_path=cifar_animals_path, inlier_classes=(3, 4, 5, 6, 7), outlier_classes=(0,))
    cifar100_path = os.path.join(datasets_dir, 'CIFAR100_dinov2.npz')
    load_cifar100_dataset(save_path=cifar100_path)

    cv_nlp_datasets = [
        ('CIFAR10_dinov2', cifar_path),
        ('CIFAR10_animals_dinov2', cifar_animals_path),
        ('CIFAR100_dinov2', cifar100_path),
    ]

    for _cat in ('bottle', 'zipper'):
        _mv_path = os.path.join(datasets_dir, 'MVTec_%s_dinov2.npz' % _cat)
        try:
            load_mvtec_dataset(save_path=_mv_path, category=_cat)
            cv_nlp_datasets.append(('MVTec_%s_dinov2' % _cat, _mv_path))
        except Exception as e:
            print('Skipping MVTec %s (need raw images):' % _cat, str(e)[:150])

    final_datasets = (t10k_ubyte_datasets + cv_nlp_datasets + syn_datasets
                      + test18_datasets + extra_datasets + winner_datasets) 

    
    pipelines = PIPELINE_NAMES
    
    all_iteration_results = []
    
    print("Starting pipeline benchmark execution...")
    print(f"Number of iterations: {num_iterations}")
    print(f"Target datasets: {len(final_datasets)}")
    print(f"Target pipelines: {pipelines}")
    print("=" * 80)
    
    for iter_idx in range(1, num_iterations + 1):
        print(f"\n>>> ITERATION {iter_idx}/{num_iterations} <<<")
        iter_results = []
        
        for name, filepath in final_datasets:
            if not os.path.exists(filepath):
                print(f"Dataset {name} not found at {filepath}, skipping.")
                continue
                
            print(f"\nProcessing dataset: {name}")
            try:
                X, y = load_dataset(filepath)
                
                # Stratified trim to max 10k rows
                if X.shape[0] > 10000:
                    print(f"  Trimming dataset from {X.shape[0]} to 10000 rows (stratified).")
                    X, y = cap_10k(X, y)
                
                print(f"  Loaded shape: {X.shape}")
                if y is not None:
                    print(f"  Labels shape: {y.shape}, Unique labels: {np.unique(y)}")
                    
                for pipe_name in pipelines:
                    print(f"  -> Running pipeline: {pipe_name} (in isolated subprocess)")
                    try:
                        import tempfile
                        import subprocess
                        import json
                        
                        with tempfile.TemporaryDirectory(prefix='bench_') as temp_dir:
                            out_meta_path = os.path.join(temp_dir, 'meta.json')
                            out_scores_path = os.path.join(temp_dir, 'scores.npy')
                            
                            cmd = [
                                sys.executable,
                                __file__,
                                '--worker',
                                pipe_name,
                                filepath,
                                out_meta_path,
                                out_scores_path,
                                selected_metric
                            ]
                            
                            proc_res = subprocess.run(cmd, capture_output=True, text=True)
                            if proc_res.stdout:
                                print(proc_res.stdout)
                            if proc_res.returncode != 0:
                                raise RuntimeError(f"Subprocess failed with exit code {proc_res.returncode}:\n{proc_res.stderr}")
                            
                            with open(out_meta_path, 'r') as f:
                                res_meta = json.load(f)
                                
                            nne_val = res_meta['nne']
                            min_samples = res_meta['min_samples']
                            min_cluster_size = res_meta['min_cluster_size']
                            p_n = res_meta['precision_at_n']
                            nne_time = res_meta['nne_time']
                            hdbscan_time = res_meta['hdbscan_time']
                            total_time = res_meta['total_time']
                            
                            p_n_str = f"{p_n:.4f}" if p_n is not None else "N/A"
                            print(f"     NNE: {nne_val} | min_samples: {min_samples} | min_cluster_size: {min_cluster_size} | P@N: {p_n_str} | NNE Time: {nne_time:.4f}s | HDBSCAN Time: {hdbscan_time:.4f}s | Total Time: {total_time:.4f}s")
                            
                            row_dict = {
                                'Iteration': iter_idx,
                                'Dataset': name,
                                'Pipeline': pipe_name,
                                'N_Rows': X.shape[0],
                                'D_Cols': X.shape[1],
                                'NNE_Value': nne_val,
                                'min_samples': min_samples,
                                'min_cluster_size': min_cluster_size,
                                'P@N': p_n,
                                'NNE_Time': nne_time,
                                'HDBSCAN_Time': hdbscan_time,
                                'Total_Time': total_time
                            }
                            iter_results.append(row_dict)
                            all_iteration_results.append(row_dict)
                    except Exception as e:
                        print(f"     Error running pipeline {pipe_name}: {e}")
                        
            except Exception as e:
                print(f"  Error loading dataset {name}: {e}")
                
        # Write iteration CSV
        iter_csv_path = os.path.join(current_dir, f'benchmark_results_iter_{iter_idx}.csv')
        df_iter = pd.DataFrame(iter_results)
        _safe_to_csv(df_iter, iter_csv_path)
        print(f"\nIteration {iter_idx} completed! Results written to: {iter_csv_path}")

    # Write overall average CSV
    df_all = pd.DataFrame(all_iteration_results)
    numeric_cols = ['NNE_Value', 'min_samples', 'min_cluster_size', 'P@N', 'NNE_Time', 'HDBSCAN_Time', 'Total_Time']
    group_cols = ['Dataset', 'Pipeline', 'N_Rows', 'D_Cols']
    
    df_avg = df_all.groupby(group_cols, as_index=False)[numeric_cols].mean()
    
    avg_csv_path = os.path.join(current_dir, 'benchmark_results_average.csv')
    _safe_to_csv(df_avg, avg_csv_path)
    print(f"\nAverage results across all {num_iterations} iterations written to: {avg_csv_path}")
    
    # Save standard benchmark_results.csv as well
    csv_path = os.path.join(current_dir, 'benchmark_results.csv')
    _safe_to_csv(df_avg, csv_path)
    
    # Generate graphs
    plots_dir = os.path.join(current_dir, 'plots')
    print("Generating comparison graphs...")
    generate_plots(avg_csv_path, plots_dir)
    print("Graphs generated successfully!")

if __name__ == '__main__':
    # Check if run as a worker
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        pipe_name = sys.argv[2]
        dataset_path = sys.argv[3]
        out_meta_path = sys.argv[4]
        out_scores_path = sys.argv[5]
        selected_metric = sys.argv[6] if len(sys.argv) > 6 else 'euclidean'
        
        # Load dataset
        X, y = load_dataset(dataset_path)
        
        # Stratified trim to max 10k rows, then preprocess winner datasets
        X, y = cap_10k(X, y)
        X = np.ascontiguousarray(preprocess_winner(X, dataset_path), dtype=np.float64)
        X = np.ascontiguousarray(X + np.random.RandomState(42).standard_normal(X.shape) * 1e-6, dtype=np.float64)
                
        # Run pipeline
        pipe_func = get_pipeline(pipe_name)
        res = pipe_func(X, labels=y, metric=selected_metric)
        
        # Save scores to scores path
        np.save(out_scores_path, res['outlier_scores'])
        
        # Save meta to JSON
        import json
        meta = {
            'nne': int(res['nne']),
            'min_samples': int(res['min_samples']),
            'min_cluster_size': int(res['min_cluster_size']),
            'precision_at_n': float(res['precision_at_n']) if res['precision_at_n'] is not None else None,
            'nne_time': float(res['nne_time']),
            'hdbscan_time': float(res['hdbscan_time']),
            'total_time': float(res['total_time'])
        }
        with open(out_meta_path, 'w') as f:
            json.dump(meta, f)
            
        sys.exit(0)
    else:
        main()
