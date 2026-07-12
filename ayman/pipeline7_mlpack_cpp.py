import os
import time
import tempfile
import subprocess
import numpy as np
from sklearn.neighbors import KDTree
from nne import reverse_plateau_lambda, nne_cap
from hdbscan._hdbscan_linkage import label
from hdbscan._hdbscan_tree import condense_tree
from glosh_corrected import glosh_from_condensed

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_binary():
    ext = ".exe" if os.name == "nt" else ""
    d = os.path.join(HERE, "p7_mlpack_cpp")
    cands = [os.path.join(d, "build", "Release", "covertree_mrd_boruvka" + ext),
             os.path.join(d, "build", "covertree_mrd_boruvka" + ext),
             os.path.join(d, "covertree_mrd_boruvka" + ext)]
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[-1]


class CoverTreeMlpackCppAutoGlosh:
    def run(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        n, dim = X.shape
        t0 = time.perf_counter()
        cap = nne_cap(n)
        _, idx = KDTree(X).query(X, k=min(cap + 1, n))
        nb = np.empty((n, cap), dtype=np.int64)
        for i in range(n):
            row = idx[i][idx[i] != i]
            nb[i] = row[:cap]
        lam = max(2, reverse_plateau_lambda(nb))
        mpts = int(min(lam, n - 1))
        d = tempfile.mkdtemp(prefix="p7_")
        xin = os.path.join(d, "x.bin")
        mout = os.path.join(d, "m.bin")
        X.tofile(xin)
        binpath = _find_binary()
        try:
            out = subprocess.run([binpath, xin, mout, str(mpts), str(n), str(dim)],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError("P7 mlpack C++ engine failed (binary: %s)\n%s" % (binpath, out.stderr[-2000:]))
            mst = np.fromfile(mout, dtype=np.float64).reshape(-1, 3)
        finally:
            for f in (xin, mout):
                if os.path.exists(f):
                    os.remove(f)
            os.rmdir(d)
        mst = np.ascontiguousarray(mst[np.argsort(mst[:, 2]), :], dtype=np.float64)
        scores = glosh_from_condensed(condense_tree(label(mst), mpts))
        elapsed = time.perf_counter() - t0
        return {"lam": int(lam), "scores": scores, "time": elapsed}
