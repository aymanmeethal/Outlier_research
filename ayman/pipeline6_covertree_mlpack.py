import os
import sys
import json
import tempfile
import subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, 'covertree_engine', 'run_p6.py')


class CoverTreeMlpackAutoGlosh:
    def run(self, X):
        X = np.ascontiguousarray(X, dtype=np.float64)
        d = tempfile.mkdtemp(prefix='p6_')
        xin = os.path.join(d, 'x.npy')
        xout = os.path.join(d, 's.npy')
        np.save(xin, X)
        try:
            out = subprocess.run([sys.executable, WORKER, xin, xout],
                                 capture_output=True, text=True)
            if out.returncode != 0:
                raise RuntimeError('mlpack cover-tree worker failed:\n' + out.stderr[-2000:])
            meta = json.loads(out.stdout.strip().splitlines()[-1])
            scores = np.load(xout)
        finally:
            for f in (xin, xout):
                if os.path.exists(f):
                    os.remove(f)
            os.rmdir(d)
        return {'lam': int(meta['lam']), 'scores': scores,
                'time': float(meta['time']), 'mem_mb': meta.get('mem_mb')}
