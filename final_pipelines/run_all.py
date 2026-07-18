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
tirth_dir = os.path.join(workspace_root, 'tirth')
hdbscan_dir = os.path.join(workspace_root, 'tirth', 'Hdbscan_original')

if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)
if tirth_dir not in sys.path:
    sys.path.insert(0, tirth_dir)
if hdbscan_dir not in sys.path:
    sys.path.insert(0, hdbscan_dir)

# Import the pipeline runners
from final_pipelines.AutoGloshNNE import run_autoglosh_nne_pipeline
from final_pipelines.shared_covertreeDT import run_shared_covertree_pipeline
from final_pipelines.shared_kdtree import run_shared_kdtree_pipeline
from final_pipelines.covertree_boruvka_ayman import run_covertree_boruvka_ayman_pipeline
from final_pipelines.hnsw_fast_hdbscan import run_hnsw_fast_hdbscan_pipeline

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

def load_dataset(filepath):
    if filepath.endswith('.npz'):
        return load_npz_dataset(filepath)
    elif filepath.endswith('.csv'):
        return load_csv_dataset(filepath)
    else:
        raise ValueError(f"Unsupported file format: {filepath}")

def generate_plots(csv_path, output_dir):
    df = pd.read_csv(csv_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Modern, premium colors for visualization
    colors = {
        'AutoGloshNNE': '#4F46E5',             # Premium Indigo
        'shared_covertreeDT': '#0D9488',       # Sleek Teal
        'shared_kdtree': '#EC4899',            # Warm Pink/Rose
        'covertree_boruvka_ayman': '#F59E0B',  # Amber Orange
        'hnsw_fast_hdbscan': '#10B981'         # Emerald Green
    }
    
    metrics = {
        'Total_Time': ('Total Time (seconds)', True),
        'NNE_Time': ('NNE Computation Time (seconds)', True),
        'HDBSCAN_Time': ('HDBSCAN Time (seconds)', True),
        'P@N': ('Precision@N Score', False)
    }
    
    # Customize matplotlib parameters for premium look
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
    
    for metric, (label, log_scale) in metrics.items():
        # Pivot the dataframe to get Dataset as index and Pipelines as columns
        pivot_df = df.pivot(index='Dataset', columns='Pipeline', values=metric)
        
        # Reorder pipelines if present
        available_pipelines = [p for p in ['AutoGloshNNE', 'shared_covertreeDT', 'shared_kdtree', 'covertree_boruvka_tirth', 'covertree_boruvka_ayman', 'hnsw_fast_hdbscan'] if p in pivot_df.columns]
        pivot_df = pivot_df[available_pipelines]
        
        fig, ax = plt.subplots(figsize=(14, 7), dpi=300)
        
        # Plot grouped bars
        pivot_df.plot(kind='bar', ax=ax, color=[colors[p] for p in available_pipelines], width=0.8, edgecolor='none')
        
        # Style titles and labels
        ax.set_title(f'Pipeline Comparison: {label}', fontsize=16, fontweight='bold', pad=20, color='#1F2937')
        ax.set_xlabel('Dataset', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        ax.set_ylabel(label, fontsize=12, fontweight='bold', labelpad=10, color='#374151')
        
        if log_scale:
            ax.set_yscale('log')
            ax.set_ylabel(f'{label} (Log Scale)', fontsize=12, fontweight='bold', labelpad=10, color='#374151')
            
        # Customize ticks
        ax.tick_params(axis='both', which='major', labelsize=10, colors='#4B5563')
        plt.xticks(rotation=45, ha='right')
        
        # Customize grid
        ax.grid(True, which='both', linestyle='--', linewidth=0.5, color='#E5E7EB', alpha=0.7)
        ax.set_axisbelow(True)  # Grid behind the bars
        
        # Clean borders
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        ax.spines['left'].set_color('#E5E7EB')
        ax.spines['bottom'].set_color('#E5E7EB')
        
        # Style legend
        ax.legend(title='Pipeline', title_fontsize='11', fontsize='10', frameon=True, facecolor='#F9FAFB', edgecolor='none')
        
        plt.tight_layout()
        plot_path = os.path.join(output_dir, f'{metric.lower()}_comparison.png')
        plt.savefig(plot_path, bbox_inches='tight')
        plt.close()
        print(f"Generated plot: {plot_path}")

def main():
    test_datasets_dir = os.path.join(workspace_root, 'ayman', 'test_datasets')
    dataset_new_dir = os.path.join(workspace_root, 'dataset_new')
    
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
    
    pipelines = {
        'AutoGloshNNE': run_autoglosh_nne_pipeline,
        'shared_covertreeDT': run_shared_covertree_pipeline,
        'shared_kdtree': run_shared_kdtree_pipeline,
        'covertree_boruvka_ayman': run_covertree_boruvka_ayman_pipeline,
        'hnsw_fast_hdbscan': run_hnsw_fast_hdbscan_pipeline
    }
    
    results = []
    
    print("Starting pipeline benchmark execution...")
    print(f"Target datasets: {len(target_datasets)}")
    print(f"Target pipelines: {list(pipelines.keys())}")
    print("-" * 80)
    
    for name, filepath in target_datasets:
        if not os.path.exists(filepath):
            print(f"Dataset {name} not found at {filepath}, skipping.")
            continue
            
        print(f"\nProcessing dataset: {name}")
        try:
            X, y = load_dataset(filepath)
            
            # Trim to max 10k rows
            if X.shape[0] > 10000:
                print(f"  Trimming dataset from {X.shape[0]} to 10000 rows.")
                X = X[:10000]
                if y is not None:
                    y = y[:10000]
            
            print(f"  Loaded shape: {X.shape}")
            if y is not None:
                print(f"  Labels shape: {y.shape}, Unique labels: {np.unique(y)}")
                
            for pipe_name in pipelines.keys():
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
                            out_scores_path
                        ]
                        
                        proc_res = subprocess.run(cmd, capture_output=True, text=True)
                        if proc_res.stdout:
                            print(proc_res.stdout)
                        if proc_res.returncode != 0:
                            raise RuntimeError(f"Subprocess failed with exit code {proc_res.returncode}:\n{proc_res.stderr}")
                        
                        with open(out_meta_path, 'r') as f:
                            res_meta = json.load(f)
                            
                        nne_val = res_meta['nne']
                        p_n = res_meta['precision_at_n']
                        nne_time = res_meta['nne_time']
                        hdbscan_time = res_meta['hdbscan_time']
                        total_time = res_meta['total_time']
                        
                        p_n_str = f"{p_n:.4f}" if p_n is not None else "N/A"
                        print(f"     NNE: {nne_val} | P@N: {p_n_str} | NNE Time: {nne_time:.4f}s | HDBSCAN Time: {hdbscan_time:.4f}s | Total Time: {total_time:.4f}s")
                        
                        results.append({
                            'Dataset': name,
                            'Pipeline': pipe_name,
                            'N_Rows': X.shape[0],
                            'D_Cols': X.shape[1],
                            'NNE_Value': nne_val,
                            'P@N': p_n,
                            'NNE_Time': nne_time,
                            'HDBSCAN_Time': hdbscan_time,
                            'Total_Time': total_time
                        })
                except Exception as e:
                    print(f"     Error running pipeline {pipe_name}: {e}")
                    
        except Exception as e:
            print(f"  Error loading dataset {name}: {e}")
            
    # Write to CSV
    csv_path = os.path.join(current_dir, 'benchmark_results.csv')
    df_results = pd.DataFrame(results)
    df_results.to_csv(csv_path, index=False)
    print(f"\nBenchmark completed successfully! Results written to: {csv_path}")
    
    # Generate graphs
    plots_dir = os.path.join(current_dir, 'plots')
    print("Generating comparison graphs...")
    generate_plots(csv_path, plots_dir)
    print("Graphs generated successfully!")

if __name__ == '__main__':
    # Check if run as a worker
    if len(sys.argv) > 1 and sys.argv[1] == '--worker':
        pipe_name = sys.argv[2]
        dataset_path = sys.argv[3]
        out_meta_path = sys.argv[4]
        out_scores_path = sys.argv[5]
        
        # Load dataset
        X, y = load_dataset(dataset_path)
        
        # Trim to max 10k rows
        if X.shape[0] > 10000:
            X = X[:10000]
            if y is not None:
                y = y[:10000]
                
        # Run pipeline
        pipelines_dict = {
            'AutoGloshNNE': run_autoglosh_nne_pipeline,
            'shared_covertreeDT': run_shared_covertree_pipeline,
            'shared_kdtree': run_shared_kdtree_pipeline,
            'covertree_boruvka_ayman': run_covertree_boruvka_ayman_pipeline,
            'hnsw_fast_hdbscan': run_hnsw_fast_hdbscan_pipeline
        }
        
        pipe_func = pipelines_dict[pipe_name]
        res = pipe_func(X, labels=y)
        
        # Save scores to scores path
        np.save(out_scores_path, res['outlier_scores'])
        
        # Save meta to JSON
        import json
        meta = {
            'nne': int(res['nne']),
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
