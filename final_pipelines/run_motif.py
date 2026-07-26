import os
import sys
import time
import json
import numpy as np
import pandas as pd

# Ensure workspace root is in sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
workspace_root = os.path.dirname(current_dir)
if workspace_root not in sys.path:
    sys.path.insert(0, workspace_root)

from sklearn.preprocessing import normalize, StandardScaler
from final_pipelines.load_motif import load_motif_dataset
from final_pipelines.run_all import get_pipeline, PIPELINE_NAMES


def run_motif_benchmark(scaler='l2', metric='euclidean'):
    print("=" * 80)
    print(f"MOTIF DATASET PIPELINE BENCHMARK (NO UMAP REDUCTION, SCALER={scaler.upper()})")
    print("=" * 80)
    
    print(f"Loading MOTIF vectorized features...")
    X_raw, y_binary = load_motif_dataset(return_binary_outliers=True)
    _, y_families = load_motif_dataset(return_binary_outliers=False)
    
    # Feature Scaling Selection
    if scaler == 'l2':
        print("  Applying L2 Normalization (norm='l2')...")
        X = normalize(X_raw, norm='l2').astype(np.float64)
    elif scaler == 'standard':
        print("  Applying StandardScaler (mean=0, std=1)...")
        X = StandardScaler().fit_transform(X_raw).astype(np.float64)
    elif scaler == 'none':
        print("  Using Raw Unscaled Features...")
        X = X_raw.astype(np.float64)
    else:
        raise ValueError(f"Unknown scaler option: {scaler}. Choose 'l2', 'standard', or 'none'.")

    print(f"  Loaded X shape: {X.shape} (N_Rows={X.shape[0]}, D_Cols={X.shape[1]})")
    print(f"  Loaded y shape: {y_binary.shape} (Ground Truth Singletons={np.sum(y_binary == 1)}, Total Malware Families={len(np.unique(y_families))})")
    
    # Load JSONL metadata for sample mapping
    jsonl_candidates = [
        os.path.join(current_dir, 'motif_dataset', 'dataset', 'motif_dataset.jsonl'),
        os.path.join(current_dir, 'motif_dataset', 'MOTIF', 'dataset', 'motif_dataset.jsonl'),
    ]
    jsonl_path = next((p for p in jsonl_candidates if os.path.exists(p)), jsonl_candidates[0])
    metadata = []
    if os.path.exists(jsonl_path):
        print(f"Loading sample metadata from {jsonl_path}...")
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                metadata.append(json.loads(line))
        print(f"  Loaded {len(metadata)} metadata records.")
    else:
        print(f"  Metadata file not found at {jsonl_path}, skipping metadata mapping.")

    benchmark_rows = []
    outlier_details = {}

    for pipe_name in PIPELINE_NAMES:
        print(f"\n" + "-" * 60)
        print(f"Running Pipeline: {pipe_name} (Scaler={scaler}, Metric={metric})")
        print("-" * 60)
        t_start = time.time()
        try:
            pipe_func = get_pipeline(pipe_name)
            res = pipe_func(X, labels=y_binary, metric=metric)
            t_total = time.time() - t_start
            
            nne_val = res.get('nne')
            min_samples = res.get('min_samples')
            min_cluster_size = res.get('min_cluster_size')
            p_n = res.get('precision_at_n')
            nne_time = res.get('nne_time')
            hdbscan_time = res.get('hdbscan_time')
            outlier_scores = res.get('outlier_scores')
            labels_pred = res.get('labels')
            if labels_pred is not None:
                num_clusters = len(set(labels_pred)) - (1 if -1 in labels_pred else 0)
                num_outliers = int(np.sum(labels_pred == -1))
            else:
                num_clusters = 0
                num_outliers = 0
            
            print(f"  -> Success! Total Time: {t_total:.4f}s")
            print(f"     NNE: {nne_val} | min_samples: {min_samples} | min_cluster_size: {min_cluster_size}")
            print(f"     NNE Time: {nne_time:.4f}s | HDBSCAN Time: {hdbscan_time:.4f}s")
            print(f"     Clusters Found: {num_clusters} | Outliers (-1 Label): {num_outliers} ({num_outliers / len(X):.1%})")
            if p_n is not None:
                print(f"     Precision@N: {p_n:.4f}")

            row = {
                'Dataset': 'MOTIF',
                'Scaler': scaler,
                'Pipeline': pipe_name,
                'N_Rows': X.shape[0],
                'D_Cols': X.shape[1],
                'NNE_Value': nne_val,
                'min_samples': min_samples,
                'min_cluster_size': min_cluster_size,
                'Clusters_Found': num_clusters,
                'Outliers_Count': num_outliers,
                'Outlier_Ratio': num_outliers / len(X),
                'P@N': p_n,
                'NNE_Time': nne_time,
                'HDBSCAN_Time': hdbscan_time,
                'Total_Time': t_total
            }
            benchmark_rows.append(row)

            # Map outliers to metadata if available
            if metadata and len(metadata) == len(X) and outlier_scores is not None:
                df_meta = pd.DataFrame(metadata)
                if labels_pred is not None:
                    df_meta['cluster_label'] = labels_pred
                df_meta['outlier_score'] = outlier_scores
                top_outliers = df_meta[df_meta.get('cluster_label', -1) == -1].sort_values(by='outlier_score', ascending=False)
                outlier_details[pipe_name] = top_outliers
                
                print("\n  Top 5 Outliers (Mapped to Sample Metadata):")
                cols_to_show = [c for c in ['md5', 'reported_family', 'outlier_score'] if c in top_outliers.columns]
                print(top_outliers[cols_to_show].head(5).to_string(index=False))

        except Exception as e:
            print(f"  ERROR running {pipe_name}: {e}")
            import traceback
            traceback.print_exc()

    # Save summary CSV
    df_res = pd.DataFrame(benchmark_rows)
    out_csv = os.path.join(current_dir, 'motif_benchmark_results.csv')
    df_res.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"Benchmark completed! Results saved to: {out_csv}")
    print("=" * 80)
    print(df_res.to_string(index=False))
    return df_res, outlier_details


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Run MOTIF pipeline benchmark.")
    parser.add_argument('--scaler', '-s', type=str, choices=['l2', 'standard', 'none'], default='l2', help="Feature scaling option ('l2', 'standard', 'none')")
    parser.add_argument('--metric', '-m', type=str, default='euclidean', help="Distance metric (default: 'euclidean')")
    args = parser.parse_args()
    
    run_motif_benchmark(scaler=args.scaler, metric=args.metric)
