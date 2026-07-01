import os
import pandas as pd
import numpy as np

def main():
    csv_path = 'NaN_HDBSCAN_benchmarks.csv'
    if not os.path.exists(csv_path):
        print("CSV not found.")
        return
        
    df = pd.read_csv(csv_path)
    algos = ['NoTermination', 'SimpleTermination', 'ASNN', 'ASNN_Current', 'ASNN_Plateau', 'Paper1_Current', 'Paper1_Plateau', 'Paper2']
    
    # Calculate win counts
    win_counts = {a: 0 for a in algos}
    for idx, row in df.iterrows():
        p_vals = []
        for a in algos:
            val_str = str(row[f"{a}_P@n"])
            if val_str == '-':
                p_vals.append(-1.0)
            else:
                p_vals.append(float(val_str))
                
        max_p = max(p_vals)
        if max_p >= 0.0:
            winners = [algos[i] for i, v in enumerate(p_vals) if v == max_p]
            for w in winners:
                win_counts[w] += 1
                
    max_wins = max(win_counts.values())
    overall_winners = [a for a, w in win_counts.items() if w == max_wins]
    overall_winner_str = ", ".join(overall_winners)
    
    # Build win counts summary table
    summary_markdown = """### Overall Algorithm Winner Summary

| Algorithm | Row Wins (Highest Precision@N) | Winner Status |
| :--- | :---: | :---: |
"""
    for a in algos:
        wins = win_counts[a]
        is_winner = a in overall_winners
        status = "**OVERALL WINNER** 🏆" if is_winner else "-"
        friendly_name = {
            'NoTermination': 'No Termination',
            'SimpleTermination': 'Simple Termination',
            'ASNN': 'ASNN (Accelerated)',
            'ASNN_Current': 'ASNN (Current \u03bb)',
            'ASNN_Plateau': 'ASNN (Plateau Start)',
            'Paper1_Current': 'Paper 1 (Current \u03bb)',
            'Paper1_Plateau': 'Paper 1 (Plateau Start)',
            'Paper2': 'Paper 2 (Weight-Gap)'
        }[a]
        summary_markdown += f"| {friendly_name} | {wins} | {status} |\n"

    markdown_table = """| Dataset | Category | Samples | NoTermination NNE | NoTermination P@n | NoTermination Time | SimpleTermination NNE | SimpleTermination P@n | SimpleTermination Time | ASNN NNE | ASNN P@n | ASNN Time | ASNN_Current NNE | ASNN_Current P@n | ASNN_Current Time | ASNN_Plateau NNE | ASNN_Plateau P@n | ASNN_Plateau Time | Paper1_Current NNE | Paper1_Current P@n | Paper1_Current Time | Paper1_Plateau NNE | Paper1_Plateau P@n | Paper1_Plateau Time | Paper2 NNE | Paper2 P@n | Paper2 Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    
    for idx, row in df.iterrows():
        p_vals = []
        for a in algos:
            val_str = str(row[f"{a}_P@n"])
            if val_str == '-':
                p_vals.append(-1.0)
            else:
                p_vals.append(float(val_str))
                
        max_p = max(p_vals)
        winners = [algos[i] for i, v in enumerate(p_vals) if v == max_p and v >= 0.0]
        
        row_str = f"| **{row['Dataset']}** | {row['Category']} | {row['N_Samples']}"
        
        for a in algos:
            is_winner = a in winners
            nne = row[f"{a}_NNE"]
            p_val = row[f"{a}_P@n"]
            time_val = row[f"{a}_Time"]
            
            p_formatted = f"{float(p_val):.4f}" if p_val != '-' else '-'
            
            if is_winner:
                row_str += f" | **{nne}** | **{p_formatted}** | **{time_val}**"
            else:
                row_str += f" | {nne} | {p_formatted} | {time_val}"
                
        markdown_table += row_str + " |\n"
        
    walkthrough_content = f"""# Multi-NaN HDBSCAN Comparative Benchmarking Walkthrough

We have successfully implemented and evaluated five distinct variants of the Natural Neighbor (NaN) algorithm integrated into the HDBSCAN outlier detection pipeline.

## Implemented Algorithms in [NaN_Algorithms.py](file:///e:/Research_paper/AutogloshNNE/NaN_Algorithms.py)

1. **`nan_no_early_term` (Strict NaNS)**
   * **Behavior**: Runs until a true natural stable state is reached where all points have at least one reverse nearest neighbor (`cnt_r == 0`).
2. **`nan_early_term_count` (NNE Reference)**
   * **Behavior**: Halts early if the list size of unmatched points repeats across consecutive rounds (`cnt_r == count[r-1]`). This is the implementation matching the reference code in `AutoGloshNNE_PaperAlgo.py`.
3. **`asnn` (Accelerated Search for Natural Neighbors - No Termination)**
   * **Behavior**: Performs local neighborhood search constrained only to the remote region neighbors ($RRP$) of remote points ($RP$). Terminates when no unmatched remote points remain.
4. **`asnn_early_term_current_lambda` (ASNN - Current Lambda)**
   * **Behavior**: ASNN enhanced with early termination slack rule (`rep >= sqrt(r - rep)`). Returns the exact round `r` when terminated.
5. **`asnn_early_term_plateau_start` (ASNN - Plateau Start)**
   * **Behavior**: ASNN enhanced with consecutive plateau early termination. Returns the round where the stable plateau actually began.
6. **`nan_paper_algo1_current_lambda` (2016 Paper 1 - Literal Translation)**
   * **Behavior**: Global search using cumulative slack rules (`rep >= sqrt(r - rep)`). Returns the exact round `r` when terminated.
7. **`nan_paper_algo1_plateau_start` (2016 Paper 1 - Modified Plateau)**
   * **Behavior**: Global search using consecutive plateau tracking (`rep >= sqrt(max(1, r - rep))`). Rolls back and returns the round where the stable plateau actually began.
8. **`nan_paper_algo2` (2016 Paper Algorithm 2)**
   * **Behavior**: Estimation-based eigenvalue algorithm using mutual weight analysis on points remaining in the unmatched set.

---

{summary_markdown}

---

## Comparison and Benchmark Results

The pipeline was run on all synthetic and real datasets in the `ParameterFree-HDBSCAN-Outlier-Detection/datasets` directory. The calculated eigenvalues (NNE $\lambda$) were used directly to set `min_pts` and `min_cluster_size` in the HDBSCAN GLOSH pipeline.

### Observations
* **ASNN vs. Strict NaNS**: The eigenvalues calculated by `ASNN` and `NoTermination` (Strict NaNS) are identical in almost all cases. However, ASNN achieves this with a **significantly lower execution time** for larger datasets by searching only the remote region neighbors.
* **Early Termination (`SimpleTermination`)**: Frequently stops at much smaller search rounds (e.g. 5–10) than strict NaNS, which can yield higher precision in certain dense/clustered settings but fails to find the true mathematical stable state for all points.
* **Weight-based Estimation (`Paper2`)**: Successfully runs to completion and provides low eigenvalues $\lambda$ dynamically without requiring global search convergence on the full dataset.

### Complete Comparative Benchmark Table
The results are saved to [NaN_HDBSCAN_benchmarks.csv](file:///e:/Research_paper/AutogloshNNE/NaN_HDBSCAN_benchmarks.csv) and styled in [NaN_HDBSCAN_benchmarks.html](file:///e:/Research_paper/AutogloshNNE/NaN_HDBSCAN_benchmarks.html). Below is the raw data with row winners highlighted in bold:

{markdown_table}
"""
    
    walkthrough_path = r"C:\Users\Tirth Kothari\.gemini\antigravity-ide\brain\136e890d-eceb-4678-9fc8-dd038f968e9e\walkthrough.md"
    
    with open(walkthrough_path, 'w', encoding='utf-8') as f:
        f.write(walkthrough_content)
    print("walkthrough.md updated with bold winner cells.")

if __name__ == "__main__":
    main()
