from pandas.core import algorithms
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Ensure tirth and tirth/covertree_NaN are in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.append(current_dir)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

from CoverTree import CoverTree
from mlpack import knn

def load_annthyroid():
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    path = os.path.join(workspace_root, 'dataset_new', 'annthyroid_21feat_normalised.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"Annthyroid dataset not found at {path}")
    
    df = pd.read_csv(path)
    
    # Select only the continuous columns for preprocessing
    continuous_cols = ['Dim_0', 'Dim_16', 'Dim_17', 'Dim_18', 'Dim_19', 'Dim_20']
    
    X = df[continuous_cols].values
    labels = df['class'].values
    return X, labels

def load_aloi():
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    path = os.path.join(workspace_root, 'dataset_new', 'df_to_consider', 'ALOI_test.csv')
    if not os.path.exists(path):
        raise FileNotFoundError(f"ALOI dataset not found at {path}")
    
    df = pd.read_csv(path)
    if 'Unnamed: 0' in df.columns:
        df.drop(columns=['Unnamed: 0'], inplace=True)
        
    X = df.iloc[:, :-1].values.astype(np.float64)
    labels = df.iloc[:, -1].values.astype(int)
    return X, labels

def run_benchmark(n_runs=5):
    datasets_to_run = {
        'ANNTHYROID': load_annthyroid,
        'ALOI': load_aloi
    }
    
    results = []
    
    print(f"Starting Cover Tree Build and Query Time Benchmarking on ANNTHYROID and ALOI (Iterations: {n_runs})...")
    print(f"{'Dataset':<15} | {'N':<6} | {'D':<4} | {'MLPACK Build':<12} | {'Py Build':<12} | {'Build Speedup':<13} | {'MLPACK Q(10)':<12} | {'Py Q(10)':<12} | {'Q(10) Speedup':<13}")
    print("-" * 125)
    
    for name, load_fn in datasets_to_run.items():
        try:
            X, labels = load_fn()
        except FileNotFoundError as e:
            print(f"Error loading dataset {name}: {e}")
            continue
            
        N, D = X.shape
        
        # Require at least 2 points to query
        if N <= 1:
            continue
            
        # mlpack requires double-precision contiguous float array
        X_double = np.ascontiguousarray(X, dtype=np.float64)
        
        # Set up target k values (10 and sqrt(N))
        k10 = min(10, N - 1)
        ksqrt = min(int(np.sqrt(N)), N - 1)
        
        # Warm up MLPACK
        warm_out = knn(reference=X_double, k=1, tree_type='cover',algorithm='dual_tree')
        warm_model = warm_out['output_model']
        _ = knn(input_model=warm_model, k=int(k10),algorithm='dual_tree')
        
        # Warm up Py CoverTree
        warm_ct = CoverTree.build(X)
        _ = warm_ct.find_all_k_nearest_neighbors(int(k10),algorithm='dual_tree')
        
        # Benchmark MLPACK Build
        mlpack_build_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            init_out = knn(reference=X_double, k=1, tree_type='cover',algorithm='dual_tree')
            _ = init_out['output_model']
            mlpack_build_times.append(time.perf_counter() - t0)
        mlpack_build_time = np.mean(mlpack_build_times)
        
        # Benchmark Py Build
        py_build_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = CoverTree.build(X)
            py_build_times.append(time.perf_counter() - t0)
        py_build_time = np.mean(py_build_times)
        
        # Build models for query tests
        init_out = knn(reference=X_double, k=1, tree_type='cover',algorithm='dual_tree')
        mlpack_model = init_out['output_model']
        py_ct = CoverTree.build(X)
        
        # Benchmark MLPACK Query (K = 10)
        mlpack_q10_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            output_r = knn(input_model=mlpack_model, k=int(k10),algorithm='dual_tree')
            _ = output_r['neighbors']
            mlpack_q10_times.append(time.perf_counter() - t0)
        mlpack_q10_time = np.mean(mlpack_q10_times)
        
        # Benchmark Py Query (K = 10)
        py_q10_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(k10),algorithm="dual_tree")
            py_q10_times.append(time.perf_counter() - t0)
        py_q10_time = np.mean(py_q10_times)
        
        # Benchmark MLPACK Query (K = sqrt(N))
        mlpack_qsqrt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            output_r = knn(input_model=mlpack_model, k=int(ksqrt),algorithm='dual_tree')
            _ = output_r['neighbors']
            mlpack_qsqrt_times.append(time.perf_counter() - t0)
        mlpack_qsqrt_time = np.mean(mlpack_qsqrt_times)
        
        # Benchmark Py Query (K = sqrt(N))
        py_qsqrt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(ksqrt),algorithm="dual_tree")
            py_qsqrt_times.append(time.perf_counter() - t0)
        py_qsqrt_time = np.mean(py_qsqrt_times)
        
        # Calculate speedups (Py_time / MLPACK_time). Value > 1 means MLPACK is faster.
        build_speedup = py_build_time / mlpack_build_time if mlpack_build_time > 0 else 0
        q10_speedup = py_q10_time / mlpack_q10_time if mlpack_q10_time > 0 else 0
        qsqrt_speedup = py_qsqrt_time / mlpack_qsqrt_time if mlpack_qsqrt_time > 0 else 0
        
        row = {
            'Dataset': name,
            'N_Samples': N,
            'N_Features': D,
            'MLPACK_Build_Time': mlpack_build_time,
            'Py_Build_Time': py_build_time,
            'Build_Speedup': build_speedup,
            'K_10': k10,
            'MLPACK_Query_10': mlpack_q10_time,
            'Py_Query_10': py_q10_time,
            'Query_10_Speedup': q10_speedup,
            'K_Sqrt': ksqrt,
            'MLPACK_Query_Sqrt': mlpack_qsqrt_time,
            'Py_Query_Sqrt': py_qsqrt_time,
            'Query_Sqrt_Speedup': qsqrt_speedup
        }
        
        results.append(row)
        print(f"{name:<15} | {N:<6} | {D:<4} | {mlpack_build_time:<12.5f} | {py_build_time:<12.5f} | {build_speedup:<13.2f} | {mlpack_q10_time:<12.5f} | {py_q10_time:<12.5f} | {q10_speedup:<13.2f}")
        
    if not results:
        print("No datasets loaded successfully.")
        return
        
    df_res = pd.DataFrame(results)
    
    # Save CSV
    csv_path = os.path.join(current_dir, 'NaN_CoverTree_Time_Comparison_ALOI_ANNTHYROID.csv')
    df_res.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Generate visualization plots
    generate_plots(df_res)
    
    # Print high-level summary statistics
    print("\n" + "="*50 + " SUMMARY STATISTICS " + "="*50)
    print(f"Average Build Speedup (Py/MLPACK): {df_res['Build_Speedup'].mean():.2f}x")
    print(f"Average Query (K=10) Speedup (Py/MLPACK): {df_res['Query_10_Speedup'].mean():.2f}x")
    print(f"Average Query (K=sqrt(N)) Speedup (Py/MLPACK): {df_res['Query_Sqrt_Speedup'].mean():.2f}x")
    print("="*120)

def generate_plots(df):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Performance Comparison: MLPACK vs. Py Cover Tree', fontsize=16, fontweight='bold', y=0.98)
    
    x = np.arange(len(df))
    width = 0.35
    
    # 1. Build Time Grouped Bar Chart
    axes[0, 0].bar(x - width/2, df['MLPACK_Build_Time'], width, label='MLPACK Build', color='#3498db', alpha=0.9)
    axes[0, 0].bar(x + width/2, df['Py_Build_Time'], width, label='Py Cover Tree Build', color='#e74c3c', alpha=0.9)
    axes[0, 0].set_ylabel('Time (Seconds)', fontsize=10)
    axes[0, 0].set_title('Tree Building Time Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(df['Dataset'])
    axes[0, 0].grid(True, linestyle=':', alpha=0.5)
    axes[0, 0].legend()
    
    # 2. Query Time (K=10) Grouped Bar Chart
    axes[0, 1].bar(x - width/2, df['MLPACK_Query_10'], width, label='MLPACK Query', color='#2980b9', alpha=0.9)
    axes[0, 1].bar(x + width/2, df['Py_Query_10'], width, label='Py Cover Tree Query', color='#c0392b', alpha=0.9)
    axes[0, 1].set_ylabel('Time (Seconds)', fontsize=10)
    axes[0, 1].set_title('Query Time (K=10) Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(df['Dataset'])
    axes[0, 1].grid(True, linestyle=':', alpha=0.5)
    axes[0, 1].legend()
    
    # 3. Speedup Grouped Bar Chart (Py / MLPACK)
    axes[1, 0].bar(x - width/2, df['Build_Speedup'], width, label='Build Speedup', color='#2ecc71', alpha=0.9)
    axes[1, 0].bar(x + width/2, df['Query_10_Speedup'], width, label='Query (K=10) Speedup', color='#9b59b6', alpha=0.9)
    axes[1, 0].axhline(y=1.0, color='red', linestyle='--', linewidth=1, label='Break-even (1.0x)')
    axes[1, 0].set_ylabel('Speedup Factor (Py/MLPACK)', fontsize=10)
    axes[1, 0].set_title('Speedup Factor (Py time / MLPACK time)', fontsize=12, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(df['Dataset'])
    axes[1, 0].grid(True, linestyle=':', alpha=0.5)
    axes[1, 0].legend()
    
    # 4. Summary Text Panel
    axes[1, 1].axis('off')
    
    summary_text = "Performance Analysis Summary:\n"
    summary_text += "============================\n"
    for idx, row in df.iterrows():
        summary_text += f"• {row['Dataset']}: N = {int(row['N_Samples'])}, D = {int(row['N_Features'])}\n"
        summary_text += f"  - Build Speedup: {row['Build_Speedup']:.2f}x (Py: {row['Py_Build_Time']:.5f}s vs ML: {row['MLPACK_Build_Time']:.5f}s)\n"
        summary_text += f"  - Query Speedup (K=10): {row['Query_10_Speedup']:.2f}x (Py: {row['Py_Query_10']:.5f}s vs ML: {row['MLPACK_Query_10']:.5f}s)\n"
        summary_text += f"  - Query Speedup (K=sqrt(N)): {row['Query_Sqrt_Speedup']:.2f}x\n\n"
        
    summary_text += "Note: Speedup > 1.0x indicates MLPACK is faster.\n"
    summary_text += "Speedup < 1.0x indicates Py Cover Tree is faster."
    
    axes[1, 1].text(0.05, 0.5, summary_text, fontsize=10, fontfamily='monospace',
                     verticalalignment='center', bbox=dict(boxstyle='round,pad=1', facecolor='#f8f9f9', edgecolor='#bdc3c7'))
    
    plt.tight_layout()
    plot_path = os.path.join(current_dir, 'covertree_time_comparison_ALOI_ANNTHYROID.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {plot_path}")

if __name__ == "__main__":
    n_runs_arg = 5
    if len(sys.argv) > 1:
        try:
            n_runs_arg = int(sys.argv[1])
        except ValueError:
            pass
    run_benchmark(n_runs=n_runs_arg)