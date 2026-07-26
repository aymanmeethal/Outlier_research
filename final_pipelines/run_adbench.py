import os
import sys
import glob
import json
import shutil
import argparse
import tempfile
import subprocess
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, normalize

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ALL = os.path.join(HERE, 'run_all.py')
GEN_HTML = os.path.join(HERE, 'gen_benchmark_html.py')
DEFAULT_ROOT = r'C:\Users\ASUS\ADBench\adbench\datasets'
ALL_PIPELINES = ['AutoGloshNNE', 'shared_covertreeDT', 'shared_kdtree', 'hnsw_fast_hdbscan']


def cap_10k(X, y, cap=10000):
    rng = np.random.RandomState(0)
    if len(X) <= cap:
        return X, y
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    kpos = min(len(pos), max(100, int(round(cap * len(pos) / max(1, len(y))))))
    kneg = min(len(neg), cap - kpos)
    sel = np.concatenate([rng.choice(pos, kpos, replace=False), rng.choice(neg, kneg, replace=False)])
    rng.shuffle(sel)
    return X[sel], y[sel]


def preprocess(X, path):
    p = path.replace('\\', '/').lower()
    if 'cv_by' in p or 'nlp_by' in p:
        return normalize(X, norm='l2')
    return StandardScaler().fit_transform(X)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return np.asarray(d['X'], dtype=np.float64), np.asarray(d['y']).astype(int).ravel()


def group_of(path, root):
    rel = os.path.relpath(path, root).replace('\\', '/')
    return rel.split('/')[0] if '/' in rel else 'root'


def load_keep(keep_from, keep_min):
    df = pd.read_csv(keep_from)
    df = df[df.Pipeline.notna()].copy()
    df['P@N'] = pd.to_numeric(df['P@N'], errors='coerce')
    df = df[df['P@N'] >= keep_min]
    grp_col = 'Group' if 'Group' in df.columns else None
    if grp_col:
        return set((str(r['Dataset']), str(r['Group'])) for _, r in df.iterrows())
    return set((str(d), None) for d in df['Dataset'].unique())


def run_worker(pipe, npz_path):
    with tempfile.TemporaryDirectory(prefix='adb_w_') as td:
        meta_p = os.path.join(td, 'meta.json')
        scores_p = os.path.join(td, 'scores.npy')
        cmd = [sys.executable, RUN_ALL, '--worker', pipe, npz_path, meta_p, scores_p, 'euclidean']
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(meta_p):
            raise RuntimeError((r.stderr or 'worker failed').strip()[-600:])
        with open(meta_p) as f:
            return json.load(f)


def safe_to_csv(df, path):
    try:
        df.to_csv(path, index=False)
    except PermissionError:
        alt = path[:-4] + '_new.csv'
        df.to_csv(alt, index=False)
        print('WARNING: %s locked; wrote %s instead' % (path, alt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root', nargs='?', default=DEFAULT_ROOT)
    ap.add_argument('--pipelines', default='hnsw_fast_hdbscan')
    ap.add_argument('--keep-from', default=None)
    ap.add_argument('--keep-min', type=float, default=0.5)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    pipelines = [p.strip() for p in args.pipelines.split(',') if p.strip()]
    out_csv = os.path.join(HERE, 'adbench_results%s.csv' % args.tag)
    out_html = os.path.join(HERE, 'adbench_comparison%s.html' % args.tag)

    keep = load_keep(args.keep_from, args.keep_min) if args.keep_from else None
    files = sorted(glob.glob(os.path.join(args.root, '**', '*.npz'), recursive=True))
    print('Found %d .npz files | pipelines=%s | keep=%s' % (len(files), pipelines, ('%d datasets' % len(keep)) if keep else 'all'))
    if not files:
        print('No datasets found. Pass the ADBench datasets folder as the first argument.')
        return

    tmpdir = tempfile.mkdtemp(prefix='adb_pre_')
    pre_path = os.path.join(tmpdir, 'current.npz')
    rows = []
    try:
        for i, f in enumerate(files, 1):
            name = os.path.splitext(os.path.basename(f))[0]
            grp = group_of(f, args.root)
            if keep is not None and (name, grp) not in keep and (name, None) not in keep:
                continue
            try:
                X, y = load_npz(f)
            except Exception as e:
                print('SKIP %s (load: %s)' % (name, str(e)[:60])); continue
            if len(np.unique(y)) < 2:
                print('SKIP %s (labels not binary)' % name); continue
            X, y = cap_10k(X, y)
            try:
                Xp = np.ascontiguousarray(preprocess(X, f), dtype=np.float64)
            except Exception as e:
                print('SKIP %s (preprocess: %s)' % (name, str(e)[:60])); continue
            np.savez(pre_path, X=Xp, y=y)
            print('[%d/%d] %-22s [%s] n=%d d=%d out=%d' % (i, len(files), name, grp, Xp.shape[0], Xp.shape[1], int(y.sum())))
            for pipe in pipelines:
                base = {'Dataset': name, 'Group': grp, 'Pipeline': pipe, 'N_Rows': Xp.shape[0], 'D_Cols': Xp.shape[1]}
                try:
                    m = run_worker(pipe, pre_path)
                    base.update({'NNE_Value': m['nne'], 'min_samples': m['min_samples'],
                                 'min_cluster_size': m['min_cluster_size'], 'P@N': m['precision_at_n'],
                                 'NNE_Time': m['nne_time'], 'HDBSCAN_Time': m['hdbscan_time'], 'Total_Time': m['total_time']})
                    pn = m['precision_at_n']
                    print('    %-20s P@N=%s  t=%.2fs' % (pipe, ('%.4f' % pn) if pn is not None else 'NA', m['total_time']))
                except Exception as e:
                    base.update({'NNE_Value': None, 'min_samples': None, 'min_cluster_size': None,
                                 'P@N': None, 'NNE_Time': None, 'HDBSCAN_Time': None, 'Total_Time': None})
                    print('    %-20s FAILED: %s' % (pipe, str(e)[:90]))
                rows.append(base)
            safe_to_csv(pd.DataFrame(rows), out_csv)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    safe_to_csv(pd.DataFrame(rows), out_csv)
    print('\nWrote %s (%d rows)' % (out_csv, len(rows)))
    try:
        subprocess.run([sys.executable, GEN_HTML, out_csv, out_html], check=True)
        print('Wrote %s' % out_html)
    except Exception as e:
        print('HTML generation failed:', str(e)[:120])


if __name__ == '__main__':
    main()
