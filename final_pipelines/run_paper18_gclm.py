import os
import sys
import glob
import json
import argparse
import tempfile
import subprocess
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RUN_ALL = os.path.join(HERE, 'run_all.py')
GEN_HTML = os.path.join(HERE, 'gen_benchmark_html.py')
DS = os.path.join(ROOT, 'paper1_repo', 'paper1_repo', 'datasets')
PIPELINES = ['AutoGloshNNE', 'shared_covertreeDT', 'hnsw_fast_hdbscan']

DATASETS = [
    ('MVTec-AD_zipper', 'modal', 'CV_by_ViT/MVTec-AD_zipper'),
    ('HEPATITIS', 'classical', '15_Hepatitis'),
    ('LETTER', 'classical', '20_letter'),
    ('PIMA', 'classical', '29_Pima'),
    ('STAMPS', 'classical', '37_Stamps'),
    ('VERTEBRAL', 'classical', '39_vertebral'),
    ('VOWELS', 'classical', '40_vowels'),
    ('WDBC', 'classical', '43_WDBC'),
    ('WINE', 'classical', '45_wine'),
    ('WPBC', 'classical', '46_WPBC'),
    ('YEAST', 'classical', '47_yeast'),
    ('BREASTW', 'classical', '4_breastw'),
    ('CARDIO', 'classical', '6_cardio'),
    ('CARDIOTOCOGRAPHY', 'classical', '7_Cardiotocography'),
    ('20news_3', 'modal', 'NLP_by_BERT/20news_3'),
    ('Anisotropic', 'synth', 'anisotropic'),
    ('Banana', 'synth', 'banana'),
    ('Circular', 'synth', 'circular'),
]
VARIANTS = ['G', 'C', 'L', 'M']


def resolve(kind, key):
    v = {}
    if kind == 'classical':
        v['G'] = os.path.join(DS, 'semi-synthetic', 'global', 'Classical', key, 'test.csv')
        v['C'] = os.path.join(DS, 'semi-synthetic', 'cluster', 'Classical', key, 'test.csv')
        v['L'] = os.path.join(DS, 'semi-synthetic', 'local', 'Classical', key, 'test.csv')
        v['M'] = os.path.join(DS, 'real', 'Classical', key, key + '_test.csv')
    elif kind == 'modal':
        parts = key.split('/')
        base = parts[-1]
        v['G'] = os.path.join(DS, 'semi-synthetic', 'global', *parts, 'test.csv')
        v['C'] = os.path.join(DS, 'semi-synthetic', 'cluster', *parts, 'test.csv')
        v['L'] = os.path.join(DS, 'semi-synthetic', 'local', *parts, 'test.csv')
        v['M'] = os.path.join(DS, 'real', *parts, base + '_test.csv')
    elif kind == 'synth':
        def first(sub):
            m = sorted(glob.glob(os.path.join(DS, 'synthetic', sub, key + '_*.csv')))
            return m[0] if m else None
        v['G'] = first('global')
        v['C'] = first('clumps')
        v['L'] = first('local')
    return {k: p for k, p in v.items() if p and os.path.exists(p)}


def run_worker(pipe, path, timeout):
    with tempfile.TemporaryDirectory(prefix='p18_') as td:
        meta_p = os.path.join(td, 'meta.json')
        scores_p = os.path.join(td, 'scores.npy')
        cmd = [sys.executable, RUN_ALL, '--worker', pipe, path, meta_p, scores_p, 'euclidean']
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError('TIMEOUT after %ss' % timeout)
        if r.returncode != 0 or not os.path.exists(meta_p):
            raise RuntimeError((r.stderr or 'worker failed').strip()[-500:])
        with open(meta_p) as f:
            return json.load(f)


def safe_to_csv(df, path):
    try:
        df.to_csv(path, index=False)
    except PermissionError:
        df.to_csv(path[:-4] + '_new.csv', index=False)
        print('WARNING: %s locked; wrote _new.csv' % path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', '-n', type=int, default=10)
    ap.add_argument('--timeout', type=int, default=180)
    ap.add_argument('--baseline-only', action='store_true', help='Run only the AutoGloshNNE baseline')
    ap.add_argument('--covertree-only', action='store_true', help='Run only the shared_covertreeDT pipeline')
    args = ap.parse_args()

    global PIPELINES
    if args.baseline_only:
        PIPELINES = ['AutoGloshNNE']
        suffix = '_baseline'
    elif args.covertree_only:
        PIPELINES = ['shared_covertreeDT']
        suffix = '_covertree'
    else:
        suffix = ''

    out_avg = os.path.join(HERE, f'benchmark_paper18_gclm_average{suffix}.csv')
    out_raw = os.path.join(HERE, f'benchmark_paper18_gclm_alliters{suffix}.csv')
    out_html = os.path.join(HERE, f'benchmark_paper18_gclm{suffix}.html')

    raw = []
    done_labels = set()
    if os.path.exists(out_raw):
        try:
            prev = pd.read_csv(out_raw)
            counts = prev.groupby('Dataset').size()
            done_labels = set(counts[counts >= len(PIPELINES) * args.iters].index)
            raw = prev[prev['Dataset'].isin(done_labels)].to_dict('records')
            print('Resuming: %d completed dataset-variants preserved' % len(done_labels))
        except Exception as e:
            print('Could not load previous (%s); starting fresh' % str(e)[:60])

    for name, kind, key in DATASETS:
        vs = resolve(kind, key)
        for var in VARIANTS:
            if var not in vs:
                continue
            path = vs[var]
            label = '%s (%s)' % (name, var)
            try:
                _sh = pd.read_csv(path)
                if str(_sh.columns[0]).startswith('Unnamed'):
                    _sh = _sh.drop(columns=_sh.columns[0])
                n_rows, d_cols = len(_sh), _sh.shape[1] - 1
            except Exception:
                n_rows, d_cols = 0, 0
            if label in done_labels:
                print('%-24s SKIP (already done)' % label)
                continue
            for it in range(1, args.iters + 1):
                for pipe in PIPELINES:
                    try:
                        m = run_worker(pipe, path, args.timeout)
                        raw.append({'Dataset': label, 'BaseName': name, 'Variant': var, 'Pipeline': pipe,
                                    'Iter': it, 'N_Rows': n_rows, 'D_Cols': d_cols,
                                    'NNE_Value': m['nne'], 'P@N': m['precision_at_n'],
                                    'NNE_Time': m['nne_time'], 'HDBSCAN_Time': m['hdbscan_time'], 'Total_Time': m['total_time']})
                    except Exception as e:
                        raw.append({'Dataset': label, 'BaseName': name, 'Variant': var, 'Pipeline': pipe,
                                    'Iter': it, 'N_Rows': n_rows, 'D_Cols': d_cols, 'NNE_Value': None, 'P@N': None,
                                    'NNE_Time': None, 'HDBSCAN_Time': None, 'Total_Time': None})
                        print('  FAIL %-24s %s %s: %s' % (label, pipe, it, str(e)[:70]))
            pn = np.nanmean([r['P@N'] for r in raw if r['Dataset'] == label and r['Pipeline'] == 'hnsw_fast_hdbscan' and r['P@N'] is not None]) if any(r['Dataset'] == label for r in raw) else float('nan')
            print('%-24s done (variant %s)' % (label, var))
            safe_to_csv(pd.DataFrame(raw), out_raw)

    df = pd.DataFrame(raw)
    num = ['NNE_Value', 'P@N', 'NNE_Time', 'HDBSCAN_Time', 'Total_Time']
    for c in num:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    avg = df.groupby(['Dataset', 'BaseName', 'Variant', 'Pipeline'], as_index=False)[num].mean()
    dims = df.groupby('Dataset')[['N_Rows', 'D_Cols']].first().reset_index()
    avg = avg.merge(dims, on='Dataset', how='left')
    avg = avg[['Dataset', 'BaseName', 'Variant', 'Pipeline', 'N_Rows', 'D_Cols'] + num]
    safe_to_csv(avg, out_avg)
    print('\nWrote %s (%d rows)' % (out_avg, len(avg)))
    try:
        subprocess.run([sys.executable, GEN_HTML, out_avg, out_html], check=True)
        print('Wrote %s' % out_html)
    except Exception as e:
        print('HTML failed:', str(e)[:120])


if __name__ == '__main__':
    main()
