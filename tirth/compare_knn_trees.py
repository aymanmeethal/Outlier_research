import os
import sys
import time
import json
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA

# Check if we should run in subprocess mode
def run_one(dataset_name, tree_type, k, temp_file_path):
    from mlpack import knn
    
    csv_path = get_dataset_path(dataset_name)
    df = pd.read_csv(csv_path, index_col=0)
    X = df.drop(columns=['class']).values
    N = X.shape[0]
    
    if tree_type == 'kd_tree':
        kd_start = time.perf_counter()
        kd_nbrs = NearestNeighbors(n_neighbors=k+1, algorithm='kd_tree')
        kd_nbrs.fit(X)
        kd_fit = time.perf_counter() - kd_start
        
        kd_query_start = time.perf_counter()
        kd_dist, kd_ind = kd_nbrs.kneighbors(X)
        kd_query = time.perf_counter() - kd_query_start
        total_time = kd_fit + kd_query
        
        ind_filt, dist_filt = filter_self_loops(kd_ind, kd_dist, k)
        
    elif tree_type == 'cover_tree':
        X_double = np.ascontiguousarray(X, dtype=np.float64)
        cover_start = time.perf_counter()
        cover_out = knn(reference=X_double, k=k+1, tree_type='cover')
        total_time = time.perf_counter() - cover_start
        
        cover_ind = cover_out['neighbors']
        cover_dist = cover_out['distances']
        
        if cover_dist.shape == (k+1, N):
            cover_dist = cover_dist.T
            
        ind_filt, dist_filt = filter_self_loops(cover_ind, cover_dist, k)
        
    else:
        raise ValueError(f"Unknown tree type: {tree_type}")
        
    results = {
        "total_time": total_time,
        "indices": ind_filt.tolist(),
        "distances": dist_filt.tolist()
    }
    
    # Write output to the temporary file instead of stdout to avoid pipe buffer deadlocks
    with open(temp_file_path, "w") as f:
        json.dump(results, f)


def run_baseline(dataset_name):
    # Minimal work, output isn't read by parent but we load data
    csv_path = get_dataset_path(dataset_name)
    df = pd.read_csv(csv_path, index_col=0)
    X = df.drop(columns=['class']).values
    _ = X.shape


def get_dataset_path(name):
    if name == 'diabetes':
        return os.path.join("dataset_new", "df_to_consider", "diabetes.csv")
    elif name == 'arrhythmia':
        return os.path.join("dataset_new", "df_to_consider", "arrhythmia_train.csv")
    elif name == 'ALOI_test':
        return os.path.join("dataset_new", "df_to_consider", "ALOI_test.csv")
    raise ValueError(f"Unknown dataset name: {name}")


def filter_self_loops(indices, distances, k):
    N = indices.shape[0]
    filtered_indices = np.zeros((N, k), dtype=np.int32)
    filtered_distances = np.zeros((N, k), dtype=np.float64)
    
    for i in range(N):
        row_idx = indices[i]
        row_dist = distances[i]
        
        mask = row_idx != i
        idx_filt = row_idx[mask]
        dist_filt = row_dist[mask]
        
        if len(idx_filt) > k:
            idx_filt = idx_filt[:k]
            dist_filt = dist_filt[:k]
        elif len(idx_filt) < k:
            pad_len = k - len(idx_filt)
            idx_filt = np.pad(idx_filt, (0, pad_len), 'edge')
            dist_filt = np.pad(dist_filt, (0, pad_len), 'edge')
            
        filtered_indices[i] = idx_filt
        filtered_distances[i] = dist_filt
        
    return filtered_indices, filtered_distances


def plot_knn_graph(ax, X_2d, indices, y_labels, title):
    if indices is None or X_2d is None:
        return
    unique_classes = np.unique(y_labels)
    colors = ['#1f77b4', '#d62728', '#2ca02c', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    from matplotlib.collections import LineCollection
    lines = []
    for i in range(len(X_2d)):
        for neighbor in indices[i]:
            if neighbor < len(X_2d):
                lines.append([X_2d[i], X_2d[neighbor]])
            
    line_collection = LineCollection(lines, colors='gray', linewidths=0.15, alpha=0.25, zorder=1)
    ax.add_collection(line_collection)
    
    for idx, cls in enumerate(unique_classes):
        mask = y_labels == cls
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[idx % len(colors)], 
                   label=f"Class {cls}", s=12, alpha=0.75, zorder=2, edgecolors='none')
        
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel('PCA Component 1', fontsize=8)
    ax.set_ylabel('PCA Component 2', fontsize=8)
    ax.grid(True, linestyle=':', alpha=0.4)
    ax.legend(fontsize=7, loc='upper right')


# Parent process monitoring logic
def main():
    if len(sys.argv) > 1:
        if sys.argv[1] == '--run-one':
            run_one(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5])
            return
        elif sys.argv[1] == '--baseline':
            run_baseline(sys.argv[2])
            return

    import psutil
    sys_executable = sys.executable
    os.makedirs("tirth/scratch", exist_ok=True)
    
    datasets = [
        {
            "path": os.path.join("dataset_new", "df_to_consider", "diabetes.csv"),
            "name": "diabetes",
            "display_name": "Diabetes Dataset"
        },
        {
            "path": os.path.join("dataset_new", "df_to_consider", "arrhythmia_train.csv"),
            "name": "arrhythmia",
            "display_name": "Arrhythmia Train Dataset"
        },
        {
            "path": os.path.join("dataset_new", "df_to_consider", "ALOI_test.csv"),
            "name": "ALOI_test",
            "display_name": "ALOI Test Dataset"
        }
    ]
    
    report_path = "tirth/knn_comparison_report.txt"
    joint_report_lines = []
    joint_report_lines.append("KNN SEARCH TREE COMPARISON JOINT REPORT (WITH MEMORY PROFILE)")
    joint_report_lines.append("===============================================================\n")
    
    for dataset in datasets:
        csv_path = dataset["path"]
        name = dataset["name"]
        display_name = dataset["display_name"]
        
        print(f"\nProcessing dataset: {display_name} ({csv_path})")
        if not os.path.exists(csv_path):
            print(f"Error: Dataset not found at {csv_path}")
            continue
            
        df = pd.read_csv(csv_path, index_col=0)
        print(f"Dataset shape: {df.shape}")
        
        X = df.drop(columns=['class']).values
        y = df['class'].values
        
        y_str = []
        for val in y:
            if isinstance(val, bytes):
                y_str.append(val.decode('utf-8'))
            elif isinstance(val, str) and val.startswith("b'"):
                y_str.append(val.replace("b'", "").replace("'", ""))
            else:
                y_str.append(str(val))
        y_labels = np.array(y_str)
        
        N, D = X.shape
        print(f"Number of samples (N): {N}, Number of features (D): {D}")
        
        sqrt_n = int(np.sqrt(N))
        k_values = [1, 3, 5, 10, sqrt_n]
        print(f"K values to evaluate: {k_values}")
        
        print("Measuring baseline memory footprint...")
        baseline_mem = run_and_measure_baseline(sys_executable, name)
        print(f"Baseline process memory footprint: {baseline_mem / (1024*1024):.2f} MB")
        
        results = {
            'k': [],
            'kd_total_time': [],
            'kd_peak_mem': [],
            'kd_net_mem': [],
            'cover_total_time': [],
            'cover_peak_mem': [],
            'cover_net_mem': [],
            'ordered_match_rate': [],
            'unordered_match_rate': [],
            'distance_mae': []
        }
        
        pca = PCA(n_components=2)
        X_2d = pca.fit_transform(X)
        
        viz_k = 5
        viz_kd_indices = None
        viz_cover_indices = None
        
        print("-" * 110)
        print(f"{'K':<5} | {'KD Time (s)':<12} | {'Cover Time (s)':<15} | {'KD Net Mem':<12} | {'Cover Net Mem':<14} | {'Ordered':<8} | {'Unordered':<10} | {'Dist MAE':<10}")
        print("-" * 110)
        
        for k in k_values:
            # 1. Run KD-Tree in subprocess
            kd_time, kd_ind, kd_dist, kd_peak = run_and_measure_one(sys_executable, name, 'kd_tree', k)
            
            # 2. Run Cover Tree in subprocess
            cover_time, cover_ind, cover_dist, cover_peak = run_and_measure_one(sys_executable, name, 'cover_tree', k)
            
            # Net Memory (subtract baseline)
            kd_net = max(0.0, kd_peak - baseline_mem)
            cover_net = max(0.0, cover_peak - baseline_mem)
            
            if k == viz_k:
                viz_kd_indices = kd_ind
                viz_cover_indices = cover_ind
                
            # Calculate match metrics
            ordered_match = np.mean(kd_ind == cover_ind)
            unordered_match_sum = 0
            for i in range(N):
                set_kd = set(kd_ind[i])
                set_cover = set(cover_ind[i])
                unordered_match_sum += len(set_kd.intersection(set_cover))
            unordered_match = unordered_match_sum / (N * k)
            dist_mae = np.mean(np.abs(kd_dist - cover_dist))
            
            results['k'].append(k)
            results['kd_total_time'].append(kd_time)
            results['kd_peak_mem'].append(kd_peak)
            results['kd_net_mem'].append(kd_net)
            
            results['cover_total_time'].append(cover_time)
            results['cover_peak_mem'].append(cover_peak)
            results['cover_net_mem'].append(cover_net)
            
            results['ordered_match_rate'].append(ordered_match)
            results['unordered_match_rate'].append(unordered_match)
            results['distance_mae'].append(dist_mae)
            
            print(f"{k:<5} | {kd_time:<12.5f} | {cover_time:<15.5f} | {kd_net / (1024*1024):<9.2f} MB | {cover_net / (1024*1024):<11.2f} MB | {ordered_match:<8.2%} | {unordered_match:<10.2%} | {dist_mae:<10.2e}")
            
        print("-" * 110)
        
        # Accumulate results in report
        joint_report_lines.append(f"Dataset: {display_name} ({csv_path})")
        joint_report_lines.append(f"Samples: {N}, Features: {D}")
        joint_report_lines.append(f"Baseline Process Memory Footprint: {baseline_mem / (1024*1024):.2f} MB")
        joint_report_lines.append(f"{'K':<5} | {'KD Time (s)':<12} | {'Cover Time (s)':<15} | {'KD Net Mem':<12} | {'Cover Net Mem':<14} | {'Ordered':<8} | {'Unordered':<10} | {'Dist MAE':<10}")
        joint_report_lines.append("-" * 110)
        for i in range(len(k_values)):
            joint_report_lines.append(f"{results['k'][i]:<5} | {results['kd_total_time'][i]:<12.5f} | {results['cover_total_time'][i]:<15.5f} | {results['kd_net_mem'][i] / (1024*1024):<9.2f} MB | {results['cover_net_mem'][i] / (1024*1024):<11.2f} MB | {results['ordered_match_rate'][i]:<8.2%} | {results['unordered_match_rate'][i]:<10.2%} | {results['distance_mae'][i]:<10.2e}")
        joint_report_lines.append("-" * 110 + "\n")
        
        # Create Plots for the current dataset (2 rows, 3 columns)
        fig = plt.figure(figsize=(18, 12))
        
        # Plot 1: Execution Time Comparison
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.plot(k_values, results['kd_total_time'], marker='o', color='#1f77b4', linewidth=2, label='KD-Tree (sklearn)')
        ax1.plot(k_values, results['cover_total_time'], marker='s', color='#ff7f0e', linewidth=2, label='Cover-Tree (mlpack)')
        ax1.set_xlabel('K (Number of Neighbors)', fontsize=10)
        ax1.set_ylabel('Total Time (Seconds)', fontsize=10)
        ax1.set_title(f'Execution Time vs K', fontsize=12, fontweight='bold', pad=10)
        ax1.set_xticks(k_values)
        ax1.grid(True, linestyle='--', alpha=0.6)
        ax1.legend(fontsize=9)
        
        # Plot 2: Memory Consumption (Net) Comparison
        ax2 = fig.add_subplot(2, 3, 2)
        ax2.plot(k_values, [m / (1024*1024) for m in results['kd_net_mem']], marker='o', color='#1f77b4', linewidth=2, label='KD-Tree (sklearn)')
        ax2.plot(k_values, [m / (1024*1024) for m in results['cover_net_mem']], marker='s', color='#ff7f0e', linewidth=2, label='Cover-Tree (mlpack)')
        ax2.set_xlabel('K (Number of Neighbors)', fontsize=10)
        ax2.set_ylabel('Net Memory Allocated (MB)', fontsize=10)
        ax2.set_title(f'Net Memory vs K', fontsize=12, fontweight='bold', pad=10)
        ax2.set_xticks(k_values)
        ax2.grid(True, linestyle='--', alpha=0.6)
        ax2.legend(fontsize=9)
        
        # Plot 3: Neighbor Match Rate vs K
        ax3 = fig.add_subplot(2, 3, 3)
        ax3.plot(k_values, results['ordered_match_rate'], marker='o', color='#2ca02c', linewidth=2, label='Ordered Match')
        ax3.plot(k_values, results['unordered_match_rate'], marker='s', color='#d62728', linewidth=2, label='Unordered Match')
        ax3.set_xlabel('K (Number of Neighbors)', fontsize=10)
        ax3.set_ylabel('Match Rate (Percentage)', fontsize=10)
        ax3.set_title(f'Neighbor Match Rate vs K', fontsize=12, fontweight='bold', pad=10)
        ax3.set_xticks(k_values)
        ax3.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: '{:.0%}'.format(y)))
        ax3.grid(True, linestyle='--', alpha=0.6)
        ax3.legend(fontsize=9)
        
        # Plot 4: KD-Tree KNN Graph for K=5
        ax4 = fig.add_subplot(2, 3, 4)
        plot_knn_graph(ax4, X_2d, viz_kd_indices, y_labels, f"KD-Tree KNN Graph (K={viz_k})")
        
        # Plot 5: Cover-Tree KNN Graph for K=5
        ax5 = fig.add_subplot(2, 3, 5)
        plot_knn_graph(ax5, X_2d, viz_cover_indices, y_labels, f"Cover-Tree KNN Graph (K={viz_k})")
        
        # Plot 6: Summary Panel (Text info)
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('off')
        summary_text = (
            f"Dataset Summary: {display_name}\n"
            f"====================================\n"
            f"• Number of Points (N): {N}\n"
            f"• Feature Dimensions (D): {D}\n"
            f"• Classes: {len(np.unique(y_labels))} ({', '.join(np.unique(y_labels))})\n"
            f"• Baseline Process Memory: {baseline_mem / (1024*1024):.1f} MB\n"
            f"• Max K evaluated: {sqrt_n}\n\n"
            f"Key Memory Insights:\n"
            f"• KD-Tree average net memory: {np.mean(results['kd_net_mem']) / (1024*1024):.2f} MB\n"
            f"• Cover-Tree average net memory: {np.mean(results['cover_net_mem']) / (1024*1024):.2f} MB\n"
            f"• Ordered accuracy overlap: {np.mean(results['ordered_match_rate']):.2%}\n"
            f"• Unordered accuracy overlap: {np.mean(results['unordered_match_rate']):.2%}"
        )
        ax6.text(0.05, 0.5, summary_text, fontsize=11, fontfamily='monospace',
                 verticalalignment='center', bbox=dict(boxstyle='round,pad=1', facecolor='#f5f5f5', edgecolor='#cccccc'))
        
        plt.tight_layout()
        plot_img_path = f"tirth/knn_comparison_plots_{name}.png"
        plt.savefig(plot_img_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved visualization plot to {plot_img_path}")
        
    with open(report_path, "w") as f:
        f.write("\n".join(joint_report_lines))
    print(f"\nSaved joint text report to {report_path}")


def run_and_measure_baseline(sys_executable, dataset_name):
    import psutil
    cmd = [sys_executable, "tirth/compare_knn_trees.py", "--baseline", dataset_name]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    p = psutil.Process(proc.pid)
    peak_rss = 0
    while proc.poll() is None:
        try:
            mem = p.memory_info().peak_wset
            if mem > peak_rss:
                peak_rss = mem
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.005)
        
    try:
        mem = p.memory_info().peak_wset
        if mem > peak_rss:
            peak_rss = mem
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
        
    proc.communicate()
    return peak_rss


def run_and_measure_one(sys_executable, dataset_name, tree_type, k):
    import psutil
    import tempfile
    
    # Generate unique temporary file name inside tirth/scratch/
    temp_fd, temp_file_path = tempfile.mkstemp(suffix=".json", dir="tirth/scratch")
    os.close(temp_fd) # Close file descriptor, Python will reopen it later
    
    cmd = [sys_executable, "tirth/compare_knn_trees.py", "--run-one", dataset_name, tree_type, str(k), temp_file_path]
    # DEVNULL prevents pipe buffer blocking deadlocks
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    p = psutil.Process(proc.pid)
    peak_rss = 0
    while proc.poll() is None:
        try:
            mem = p.memory_info().peak_wset
            if mem > peak_rss:
                peak_rss = mem
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        time.sleep(0.005)
        
    try:
        mem = p.memory_info().peak_wset
        if mem > peak_rss:
            peak_rss = mem
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
        
    proc.communicate()
    
    if proc.returncode != 0:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
        raise RuntimeError(f"Subprocess failed with code {proc.returncode} for {tree_type} (K={k})")
        
    # Read the results from the temporary file
    if not os.path.exists(temp_file_path):
        raise FileNotFoundError(f"Subprocess finished but temp file {temp_file_path} was not created.")
        
    with open(temp_file_path, "r") as f:
        data = json.load(f)
        
    # Clean up temp file
    try:
        os.remove(temp_file_path)
    except OSError:
        pass
        
    return data["total_time"], np.array(data["indices"]), np.array(data["distances"]), peak_rss


if __name__ == "__main__":
    main()
