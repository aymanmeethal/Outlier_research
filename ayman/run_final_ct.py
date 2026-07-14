import os
import sys
import json
import time
import threading
import numpy as np
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FP = os.path.join(ROOT, "final_pipelines")
sys.path.insert(0, FP)

from shared_covertreeDT import run_shared_covertree_pipeline


def main():
    xin, xout = sys.argv[1], sys.argv[2]
    X = np.ascontiguousarray(np.load(xin), dtype=np.float64)
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    peak = [rss0]
    stop = [False]

    def poll():
        while not stop[0]:
            try:
                peak[0] = max(peak[0], proc.memory_info().rss)
            except Exception:
                pass
            time.sleep(0.005)

    th = threading.Thread(target=poll, daemon=True)
    th.start()
    res = run_shared_covertree_pipeline(X, labels=None, query_algorithm="dual_tree")
    stop[0] = True
    th.join()
    scores = np.nan_to_num(np.asarray(res["outlier_scores"], dtype=np.float64), nan=0.0)
    np.save(xout, np.ascontiguousarray(scores, dtype=np.float64))
    print(json.dumps({"lam": int(res["nne"]), "time": float(res["total_time"]),
                      "mem_mb": round(max(0.0, (peak[0] - rss0) / 1e6), 1)}))


if __name__ == "__main__":
    main()
