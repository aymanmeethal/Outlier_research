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
from sklearn.neighbors import NearestNeighbors

def load_npz_dataset(filepath):
    data = np.load(filepath)
    X = data['X'].astype(np.float64)
    # Labels y is optional, return it if exists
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

def run_benchmark(n_runs=1):
    workspace_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
    test_datasets_dir = os.path.join(workspace_root, 'ayman', 'test_datasets')
    dataset_new_dir = os.path.join(workspace_root, 'dataset_new')
    
    target_datasets = [
        ('lowrank_100d_10000n', os.path.join(test_datasets_dir, 'lowrank_100d_10000n.npz')),
        ('lowrank_300d_10000n', os.path.join(test_datasets_dir, 'lowrank_300d_10000n.npz')),
        ('lowrank_500d_10000n', os.path.join(test_datasets_dir, 'lowrank_500d_10000n.npz')),
        ('sep_300d_10000n', os.path.join(test_datasets_dir, 'sep_300d_10000n.npz')),
        ('5_campaign', os.path.join(dataset_new_dir, '5_campaign.npz')),
        ('6_cardio_test', os.path.join(dataset_new_dir, '6_cardio_test.csv')),
        ('13_fraud', os.path.join(dataset_new_dir, '13_fraud.npz')),
        ('25_musk', os.path.join(dataset_new_dir, '25_musk.npz')),
        ('26_optdigits', os.path.join(dataset_new_dir, '26_optdigits.npz')),
        ('37_Stamps', os.path.join(dataset_new_dir, '37_Stamps.npz')),
        ('annthyroid', os.path.join(dataset_new_dir, 'annthyroid_21feat_normalised.csv')),
    ]
    
    results = []
    
    print(f"Starting Cover Tree and sklearn KDTree Build and Query Time Benchmarking on ayman/test_datasets (Iterations: {n_runs})...")
    print(f"{'Dataset':<25} | {'N':<6} | {'D':<4} | {'ML Build':<9} | {'Py Build':<9} | {'SK Build':<9} | {'ML Q(10)':<9} | {'Py Q10 DT':<9} | {'Py Q10 ST':<9} | {'SK Q(10)':<9} | {'ML Q(Sqrt)':<10} | {'Py QSq DT':<9} | {'Py QSq ST':<9} | {'SK QSq':<9}")
    print("-" * 180)
    
    for name, filepath in target_datasets:
        if not os.path.exists(filepath):
            print(f"Dataset {name} not found at {filepath}, skipping.")
            continue
            
        try:
            X, _ = load_dataset(filepath)
            if X.shape[0] > 10000:
                print(f"Trimming dataset {name} from {X.shape[0]} to 10000 rows.")
                X = X[:10000]
        except Exception as e:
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
        try:
            warm_out = knn(reference=X_double, k=1, tree_type='cover', algorithm='dual_tree')
            warm_model = warm_out['output_model']
            _ = knn(input_model=warm_model, k=int(k10), algorithm='dual_tree')
        except Exception as e:
            print(f"MLPACK Warmup Error on {name}: {e}")
            continue
            
        # Warm up Py CoverTree
        warm_ct = CoverTree.build(X)
        _ = warm_ct.find_all_k_nearest_neighbors(int(k10), algorithm='single_tree')
        _ = warm_ct.find_all_k_nearest_neighbors(int(k10), algorithm='dual_tree')
        
        # Warm up sklearn KDTree
        warm_sk = NearestNeighbors(algorithm='kd_tree')
        warm_sk.fit(X)
        _ = warm_sk.kneighbors(X, n_neighbors=int(k10))
        
        # Benchmark MLPACK Build
        mlpack_build_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            init_out = knn(reference=X_double, k=1, tree_type='cover', algorithm='dual_tree')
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
        
        # Benchmark SK Build
        sk_build_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            sk_nbrs_fit = NearestNeighbors(algorithm='kd_tree')
            sk_nbrs_fit.fit(X)
            sk_build_times.append(time.perf_counter() - t0)
        sk_build_time = np.mean(sk_build_times)
        
        # Build models for query tests
        init_out = knn(reference=X_double, k=1, tree_type='cover', algorithm='dual_tree')
        mlpack_model = init_out['output_model']
        py_ct = CoverTree.build(X)
        sk_nbrs = NearestNeighbors(algorithm='kd_tree')
        sk_nbrs.fit(X)
        
        # Benchmark MLPACK Query (K = 10)
        mlpack_q10_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            output_r = knn(input_model=mlpack_model, k=int(k10), algorithm='dual_tree')
            _ = output_r['neighbors']
            mlpack_q10_times.append(time.perf_counter() - t0)
        mlpack_q10_time = np.mean(mlpack_q10_times)
        
        # Benchmark Py Query Dual Tree (K = 10)
        py_q10_dt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(k10), algorithm='dual_tree')
            py_q10_dt_times.append(time.perf_counter() - t0)
        py_q10_dt_time = np.mean(py_q10_dt_times)

        # Benchmark Py Query Single Tree (K = 10)
        py_q10_st_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(k10), algorithm='single_tree')
            py_q10_st_times.append(time.perf_counter() - t0)
        py_q10_st_time = np.mean(py_q10_st_times)
        
        # Benchmark SK Query (K = 10)
        sk_q10_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = sk_nbrs.kneighbors(X, n_neighbors=int(k10))
            sk_q10_times.append(time.perf_counter() - t0)
        sk_q10_time = np.mean(sk_q10_times)
        
        # Benchmark MLPACK Query (K = sqrt(N))
        mlpack_qsqrt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            output_r = knn(input_model=mlpack_model, k=int(ksqrt), algorithm='dual_tree')
            _ = output_r['neighbors']
            mlpack_qsqrt_times.append(time.perf_counter() - t0)
        mlpack_qsqrt_time = np.mean(mlpack_qsqrt_times)
        
        # Benchmark Py Query Dual Tree (K = sqrt(N))
        py_qsqrt_dt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(ksqrt), algorithm='dual_tree')
            py_qsqrt_dt_times.append(time.perf_counter() - t0)
        py_qsqrt_dt_time = np.mean(py_qsqrt_dt_times)

        # Benchmark Py Query Single Tree (K = sqrt(N))
        py_qsqrt_st_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = py_ct.find_all_k_nearest_neighbors(int(ksqrt), algorithm='single_tree')
            py_qsqrt_st_times.append(time.perf_counter() - t0)
        py_qsqrt_st_time = np.mean(py_qsqrt_st_times)
        
        # Benchmark SK Query (K = sqrt(N))
        sk_qsqrt_times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _, _ = sk_nbrs.kneighbors(X, n_neighbors=int(ksqrt))
            sk_qsqrt_times.append(time.perf_counter() - t0)
        sk_qsqrt_time = np.mean(sk_qsqrt_times)
        
        # Calculate speedups (Py_time / MLPACK_time). Value > 1 means MLPACK is faster.
        build_speedup = py_build_time / mlpack_build_time if mlpack_build_time > 0 else 0
        sk_build_speedup = sk_build_time / mlpack_build_time if mlpack_build_time > 0 else 0
        q10_dt_speedup = py_q10_dt_time / mlpack_q10_time if mlpack_q10_time > 0 else 0
        q10_st_speedup = py_q10_st_time / mlpack_q10_time if mlpack_q10_time > 0 else 0
        sk_q10_speedup = sk_q10_time / mlpack_q10_time if mlpack_q10_time > 0 else 0
        qsqrt_dt_speedup = py_qsqrt_dt_time / mlpack_qsqrt_time if mlpack_qsqrt_time > 0 else 0
        qsqrt_st_speedup = py_qsqrt_st_time / mlpack_qsqrt_time if mlpack_qsqrt_time > 0 else 0
        sk_qsqrt_speedup = sk_qsqrt_time / mlpack_qsqrt_time if mlpack_qsqrt_time > 0 else 0
        
        row = {
            'Dataset': name,
            'N_Samples': N,
            'N_Features': D,
            'MLPACK_Build_Time': mlpack_build_time,
            'Py_Build_Time': py_build_time,
            'SK_Build_Time': sk_build_time,
            'Build_Speedup': build_speedup,
            'SK_Build_Speedup': sk_build_speedup,
            'K_10': k10,
            'MLPACK_Query_10': mlpack_q10_time,
            'Py_Query_10_DT': py_q10_dt_time,
            'Py_Query_10_ST': py_q10_st_time,
            'SK_Query_10': sk_q10_time,
            'Query_10_DT_Speedup': q10_dt_speedup,
            'Query_10_ST_Speedup': q10_st_speedup,
            'SK_Query_10_Speedup': sk_q10_speedup,
            'K_Sqrt': ksqrt,
            'MLPACK_Query_Sqrt': mlpack_qsqrt_time,
            'Py_Query_Sqrt_DT': py_qsqrt_dt_time,
            'Py_Query_Sqrt_ST': py_qsqrt_st_time,
            'SK_Query_Sqrt': sk_qsqrt_time,
            'Query_Sqrt_DT_Speedup': qsqrt_dt_speedup,
            'Query_Sqrt_ST_Speedup': qsqrt_st_speedup,
            'SK_Query_Sqrt_Speedup': sk_qsqrt_speedup
        }
        
        results.append(row)
        print(f"{name:<25} | {N:<6} | {D:<4} | {mlpack_build_time:<9.4f} | {py_build_time:<9.4f} | {sk_build_time:<9.4f} | {mlpack_q10_time:<9.4f} | {py_q10_dt_time:<9.4f} | {py_q10_st_time:<9.4f} | {sk_q10_time:<9.4f} | {mlpack_qsqrt_time:<10.4f} | {py_qsqrt_dt_time:<9.4f} | {py_qsqrt_st_time:<9.4f} | {sk_qsqrt_time:<9.4f}")
        
    if not results:
        print("No datasets loaded successfully.")
        return
        
    df_res = pd.DataFrame(results)
    
    # Save CSV
    csv_path = os.path.join(current_dir, 'NaN_CoverTree_Time_Comparison.csv')
    df_res.to_csv(csv_path, index=False)
    print(f"\nResults saved to: {csv_path}")
    
    # Generate visualization plots
    generate_plots(df_res)
    
    # Print high-level summary statistics
    print("\n" + "="*50 + " SUMMARY STATISTICS " + "="*50)
    print(f"Average Build Speedup (Py/MLPACK): {df_res['Build_Speedup'].mean():.2f}x")
    print(f"Average Build Speedup (SK/MLPACK): {df_res['SK_Build_Speedup'].mean():.2f}x")
    print(f"Average Query (K=10) DT Speedup (Py/MLPACK): {df_res['Query_10_DT_Speedup'].mean():.2f}x")
    print(f"Average Query (K=10) ST Speedup (Py/MLPACK): {df_res['Query_10_ST_Speedup'].mean():.2f}x")
    print(f"Average Query (K=10) Speedup (SK/MLPACK): {df_res['SK_Query_10_Speedup'].mean():.2f}x")
    print(f"Average Query (K=sqrt(N)) DT Speedup (Py/MLPACK): {df_res['Query_Sqrt_DT_Speedup'].mean():.2f}x")
    print(f"Average Query (K=sqrt(N)) ST Speedup (Py/MLPACK): {df_res['Query_Sqrt_ST_Speedup'].mean():.2f}x")
    print(f"Average Query (K=sqrt(N)) Speedup (SK/MLPACK): {df_res['SK_Query_Sqrt_Speedup'].mean():.2f}x")
    print("="*120)

def generate_plots(df):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Performance Comparison: MLPACK vs. Py Cover Tree vs. sklearn KDTree', fontsize=16, fontweight='bold', y=0.98)
    
    x = np.arange(len(df))
    width = 0.2
    
    # 1. Build Time Grouped Bar Chart
    axes[0, 0].bar(x - width, df['MLPACK_Build_Time'], width, label='MLPACK Build', color='#3498db', alpha=0.9)
    axes[0, 0].bar(x, df['Py_Build_Time'], width, label='Py Cover Tree Build', color='#e74c3c', alpha=0.9)
    axes[0, 0].bar(x + width, df['SK_Build_Time'], width, label='sklearn KDTree Build', color='#2ecc71', alpha=0.9)
    axes[0, 0].set_ylabel('Time (Seconds)', fontsize=10)
    axes[0, 0].set_title('Tree Building Time Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(df['Dataset'], rotation=45, ha='right')
    axes[0, 0].grid(True, linestyle=':', alpha=0.5)
    axes[0, 0].legend()
    
    # 2. Query Time (K=10) Comparison
    axes[0, 1].bar(x - 1.5 * width, df['MLPACK_Query_10'], width, label='MLPACK Q(10)', color='#2980b9', alpha=0.9)
    axes[0, 1].bar(x - 0.5 * width, df['Py_Query_10_DT'], width, label='Py Q(10) DT', color='#c0392b', alpha=0.9)
    axes[0, 1].bar(x + 0.5 * width, df['Py_Query_10_ST'], width, label='Py Q(10) ST', color='#d35400', alpha=0.9)
    axes[0, 1].bar(x + 1.5 * width, df['SK_Query_10'], width, label='sklearn Q(10) KD', color='#27ae60', alpha=0.9)
    axes[0, 1].set_ylabel('Time (Seconds)', fontsize=10)
    axes[0, 1].set_title('Query Time (K=10) Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(df['Dataset'], rotation=45, ha='right')
    axes[0, 1].grid(True, linestyle=':', alpha=0.5)
    axes[0, 1].legend()
    
    # 3. Query Time (K=sqrt(N)) Comparison
    axes[1, 0].bar(x - 1.5 * width, df['MLPACK_Query_Sqrt'], width, label='MLPACK Q(Sqrt)', color='#27ae60', alpha=0.9)
    axes[1, 0].bar(x - 0.5 * width, df['Py_Query_Sqrt_DT'], width, label='Py Q(Sqrt) DT', color='#8e44ad', alpha=0.9)
    axes[1, 0].bar(x + 0.5 * width, df['Py_Query_Sqrt_ST'], width, label='Py Q(Sqrt) ST', color='#16a085', alpha=0.9)
    axes[1, 0].bar(x + 1.5 * width, df['SK_Query_Sqrt'], width, label='sklearn Q(Sqrt) KD', color='#f1c40f', alpha=0.9)
    axes[1, 0].set_ylabel('Time (Seconds)', fontsize=10)
    axes[1, 0].set_title('Query Time (K=sqrt(N)) Comparison', fontsize=12, fontweight='bold')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(df['Dataset'], rotation=45, ha='right')
    axes[1, 0].grid(True, linestyle=':', alpha=0.5)
    axes[1, 0].legend()
    
    # 4. Summary Text Panel
    axes[1, 1].axis('off')
    
    summary_text = "Performance Analysis Summary:\n"
    summary_text += "============================\n"
    # Show summary of first 4 datasets to avoid overflowing the panel
    for idx, row in df.head(4).iterrows():
        summary_text += f"• {row['Dataset']}: N = {int(row['N_Samples'])}, D = {int(row['N_Features'])}\n"
        summary_text += f"  - Build: Py {row['Py_Build_Time']:.4f}s | SK {row['SK_Build_Time']:.4f}s | ML {row['MLPACK_Build_Time']:.4f}s\n"
        summary_text += f"  - Q(10): PyDT {row['Py_Query_10_DT']:.4f}s | PyST {row['Py_Query_10_ST']:.4f}s | SK {row['SK_Query_10']:.4f}s | ML {row['MLPACK_Query_10']:.4f}s\n"
        summary_text += f"  - Q(Sq): PyDT {row['Py_Query_Sqrt_DT']:.4f}s | PyST {row['Py_Query_Sqrt_ST']:.4f}s | SK {row['SK_Query_Sqrt']:.4f}s | ML {row['MLPACK_Query_Sqrt']:.4f}s\n\n"
    if len(df) > 4:
        summary_text += f"... and {len(df)-4} more datasets (see CSV/terminal for details)"
        
    axes[1, 1].text(0.01, 0.5, summary_text, fontsize=9, fontfamily='monospace',
                     verticalalignment='center', bbox=dict(boxstyle='round,pad=0.8', facecolor='#f8f9f9', edgecolor='#bdc3c7'))
    
    plt.tight_layout()
    plot_path = os.path.join(current_dir, 'covertree_time_comparison.png')
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to: {plot_path}")

if __name__ == "__main__":
    n_runs_arg = 1
    if len(sys.argv) > 1:
        try:
            n_runs_arg = int(sys.argv[1])
        except ValueError:
            pass
    run_benchmark(n_runs=n_runs_arg)
