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
from load_bryce import load_bryce_dataset

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_ALL = os.path.join(HERE, 'run_all.py')
GEN_HTML = os.path.join(HERE, 'gen_benchmark_html.py')
ADBENCH_ROOT = r'C:\Users\ASUS\ADBench\adbench\datasets'
PIPELINES = ['AutoGloshNNE', 'shared_covertreeDT', 'hnsw_fast_hdbscan']
TABULAR = ['3_backdoor', '31_satimage-2', '22_magic.gamma', '12_fault', '24_mnist', '27_PageBlocks', '35_SpamBase', '13_fraud']
NUM = ['NNE_Value', 'P@N', 'NNE_Time', 'HDBSCAN_Time', 'Total_Time']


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


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return np.asarray(d['X'], dtype=np.float64), np.asarray(d['y']).astype(int).ravel()


def preprocess(X, kind):
    return normalize(X, norm='l2') if kind == 'l2' else StandardScaler().fit_transform(X)


def find_one(basename, root):
    for f in sorted(glob.glob(os.path.join(root, '**', '*.npz'), recursive=True)):
        if os.path.splitext(os.path.basename(f))[0] == basename:
            return f
    return None


def find_splits(prefix, root, must_contain='CV_by_ViT'):
    out = []
    for f in sorted(glob.glob(os.path.join(root, '**', '*.npz'), recursive=True)):
        b = os.path.basename(f)
        if b.startswith(prefix) and must_contain.lower() in f.replace('\\', '/').lower():
            out.append(f)
    return out


def run_worker(pipe, npz_path, timeout):
    with tempfile.TemporaryDirectory(prefix='ab10_') as td:
        meta_p = os.path.join(td, 'meta.json')
        scores_p = os.path.join(td, 'scores.npy')
        cmd = [sys.executable, RUN_ALL, '--worker', pipe, npz_path, meta_p, scores_p, 'euclidean']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError('TIMEOUT after %ss' % timeout)
        if r.returncode != 0 or not os.path.exists(meta_p):
            raise RuntimeError((r.stderr or 'worker failed').strip()[-500:])
        with open(meta_p) as f:
            return json.load(f)


def meta_row(disp, pipe, n, d, m):
    return {'Dataset': disp, 'Pipeline': pipe, 'N_Rows': n, 'D_Cols': d,
            'NNE_Value': m['nne'], 'P@N': m['precision_at_n'], 'NNE_Time': m['nne_time'],
            'HDBSCAN_Time': m['hdbscan_time'], 'Total_Time': m['total_time']}


def bench_single(disp, X, y, kind, iters, pre_path, timeout):
    Xc, yc = cap_10k(X, y)
    Xp = np.ascontiguousarray(preprocess(Xc, kind), dtype=np.float64)
    np.savez(pre_path, X=Xp, y=yc)
    print('  %-20s n=%d d=%d out=%d (%s, %d iters)' % (disp, Xp.shape[0], Xp.shape[1], int(yc.sum()), kind, iters))
    rows = []
    for pipe in PIPELINES:
        recs = []
        for _ in range(iters):
            try:
                recs.append(meta_row(disp, pipe, Xp.shape[0], Xp.shape[1], run_worker(pipe, pre_path, timeout)))
            except Exception as e:
                print('    %-20s FAIL: %s' % (pipe, str(e)[:70]))
        if recs:
            r0 = recs[0].copy()
            for c in NUM:
                r0[c] = float(np.nanmean([r[c] for r in recs if r[c] is not None])) if any(r[c] is not None for r in recs) else None
            rows.append(r0)
            print('    %-20s P@N=%.4f' % (pipe, r0['P@N']) if r0['P@N'] is not None else '    %-20s P@N=NA' % pipe)
    return rows


def bench_split_group(disp, split_paths, kind, pre_path, timeout):
    acc = {p: [] for p in PIPELINES}
    ncols = {}
    print('  %s: running %d splits x %d pipelines (1 iter each)...' % (disp, len(split_paths), len(PIPELINES)), flush=True)
    for si, sp in enumerate(split_paths, 1):
        print('    split %d/%d: %s' % (si, len(split_paths), os.path.basename(sp)), flush=True)
        try:
            X, y = load_npz(sp)
        except Exception:
            continue
        Xc, yc = cap_10k(X, y)
        Xp = np.ascontiguousarray(preprocess(Xc, kind), dtype=np.float64)
        np.savez(pre_path, X=Xp, y=yc)
        ncols['n'] = Xp.shape[0]
        ncols['d'] = Xp.shape[1]
        for pipe in PIPELINES:
            print('      -> %s' % pipe, flush=True)
            try:
                acc[pipe].append(meta_row(disp, pipe, Xp.shape[0], Xp.shape[1], run_worker(pipe, pre_path, timeout)))
            except Exception as e:
                print('    %-20s split %s FAIL: %s' % (pipe, os.path.basename(sp), str(e)[:50]))
    print('  %-20s averaged over %d splits (%s, 1 iter each)' % (disp, len(split_paths), kind))
    rows = []
    for pipe in PIPELINES:
        recs = acc[pipe]
        if not recs:
            continue
        r0 = {'Dataset': disp, 'Pipeline': pipe, 'N_Rows': ncols.get('n', 0), 'D_Cols': ncols.get('d', 0)}
        for c in NUM:
            r0[c] = float(np.nanmean([r[c] for r in recs if r[c] is not None])) if any(r[c] is not None for r in recs) else None
        rows.append(r0)
        print('    %-20s mean P@N=%.4f (%d splits)' % (pipe, r0['P@N'], len(recs)) if r0['P@N'] is not None else '    %-20s P@N=NA' % pipe)
    return rows


def safe_to_csv(df, path):
    try:
        df.to_csv(path, index=False)
    except PermissionError:
        df.to_csv(path[:-4] + '_new.csv', index=False)
        print('WARNING: %s locked; wrote _new.csv' % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', '-n', type=int, default=10)
    ap.add_argument('--root', default=ADBENCH_ROOT)
    ap.add_argument('--timeout', type=int, default=300)
    ap.add_argument('--baseline-only', action='store_true', help='Run only the AutoGloshNNE baseline')
    ap.add_argument('--covertree-only', action='store_true', help='Run only the shared_covertreeDT pipeline')
    args = ap.parse_args()
    root = args.root

    global PIPELINES
    if args.baseline_only:
        PIPELINES = ['AutoGloshNNE']
        suffix = '_baseline'
    elif args.covertree_only:
        PIPELINES = ['shared_covertreeDT']
        suffix = '_covertree'
    else:
        suffix = ''

    out_avg = os.path.join(HERE, f'benchmark_adbench10_average{suffix}.csv')
    out_html = os.path.join(HERE, f'benchmark_adbench10{suffix}.html')
    tmpdir = tempfile.mkdtemp(prefix='ab10_pre_')
    pre_path = os.path.join(tmpdir, 'current.npz')
    rows = []
    done_datasets = set()
    if os.path.exists(out_avg):
        try:
            prev = pd.read_csv(out_avg)
            counts = prev.groupby('Dataset').size()
            done_datasets = set(counts[counts >= len(PIPELINES)].index)
            rows = prev[prev['Dataset'].isin(done_datasets)].to_dict('records')
            print('Resuming: %d datasets preserved' % len(done_datasets))
        except Exception:
            pass
    try:
        for name in TABULAR:
            if name in done_datasets:
                print('SKIP %s (already done)' % name, flush=True); continue
            path = find_one(name, root)
            if not path:
                print('SKIP %s (not found under %s)' % (name, root)); continue
            X, y = load_npz(path)
            rows += bench_single(name, X, y, 'std', args.iters, pre_path, args.timeout)
            safe_to_csv(pd.DataFrame(rows), out_avg)

        if 'Bryce_cells' not in done_datasets:
            try:
                Xb, yb = load_bryce_dataset()
                rows += bench_single('Bryce_cells', Xb, yb, 'std', args.iters, pre_path, args.timeout)
                safe_to_csv(pd.DataFrame(rows), out_avg)
            except Exception as e:
                print('SKIP Bryce:', str(e)[:80])

        for disp, prefix in [('CIFAR10_ViT', 'CIFAR10_'), ('FashionMNIST_ViT', 'FashionMNIST_')]:
            if disp in done_datasets:
                continue
            splits = find_splits(prefix, root, 'CV_by_ViT')
            if not splits:
                print('SKIP %s (no ViT splits found)' % disp); continue
            rows += bench_split_group(disp, splits, 'l2', pre_path, args.timeout)
            safe_to_csv(pd.DataFrame(rows), out_avg)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    safe_to_csv(pd.DataFrame(rows), out_avg)
    print('\nWrote %s (%d rows)' % (out_avg, len(rows)))
    try:
        subprocess.run([sys.executable, GEN_HTML, out_avg, out_html], check=True)
        print('Wrote %s' % out_html)
    except Exception as e:
        print('HTML failed:', str(e)[:120])


if __name__ == '__main__':
    main()
