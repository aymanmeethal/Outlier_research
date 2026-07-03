import json
R = json.loads(open('newdata_results.json', encoding='utf-8').read().split(chr(0))[0])
CSS = open('refcss.txt', encoding='utf-8').read()
METHODS = [('baseline', 'Auto-GLOSH-NNE', 'M4 · generic HDBSCAN'),
           ('p1', 'Pipeline 1', 'shared KD-tree'),
           ('p2', 'Pipeline 2', 'HNSW + FISHDBC'),
           ('p3', 'Pipeline 3', 'HNSW + sparse-HDBSCAN')]
ORDER = ['arrhythmia', 'ALOI', 'ALOI_nodup']
DISP = {'arrhythmia': 'arrhythmia', 'ALOI': 'ALOI (test)', 'ALOI_nodup': 'ALOI no-dup (15k)'}


def has(rec, k):
    return isinstance(rec, dict) and rec.get(k) is not None


def fpn(rec):
    return f"{rec['pn']:.4f}" if has(rec, 'pn') else "run locally"


def flam(rec):
    return f"{rec['lam']}" if has(rec, 'lam') else "—"


def ft(rec):
    return f"{rec['time']:.4f}s" if has(rec, 'time') else "run locally"


rows = []
cards = []
for name in ORDER:
    d = R.get(name, {})
    base_t = d.get('baseline', {}).get('time') if isinstance(d.get('baseline'), dict) else None
    n, dim, nout = d.get('n'), d.get('dim'), d.get('nout')
    rndf = (nout / n) if (n and nout is not None) else None
    pns = [d[m]['pn'] for m, _, _ in METHODS if has(d.get(m), 'pn')]
    ts = [d[m]['time'] for m, _, _ in METHODS if has(d.get(m), 'time')]
    best_pn, best_t = (max(pns) if pns else None), (min(ts) if ts else None)
    for i, (m, nm, sub) in enumerate(METHODS):
        rec = d.get(m, {})
        pw = ' winner' if has(rec, 'pn') and rec['pn'] == best_pn else ''
        tw = ' winner' if has(rec, 'time') and rec['time'] == best_t else ''
        sp = f"{base_t/rec['time']:.1f}×" if has(rec, 'time') and base_t else "—"
        first = (f"<td rowspan='4' style='vertical-align:top'><b>{DISP.get(name, name)}</b>"
                 f"<br><span style='font-size:.78rem;color:var(--text-muted)'>n={n} · dim={dim}<br>{nout} out · rand {rndf:.3f}</span></td>") if i == 0 else ""
        rows.append(
            f"<tr>{first}<td>{nm}<br><span style='font-size:.75rem;color:var(--text-muted)'>{sub}</span></td>"
            f"<td class='algo-cell nne-cell' style='text-align:center'>{flam(rec)}</td>"
            f"<td class='p-cell{pw}' style='text-align:center'>{fpn(rec)}</td>"
            f"<td class='time-cell{tw}' style='text-align:center'>{ft(rec)}</td>"
            f"<td style='text-align:center'>{sp}</td></tr>")

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>New datasets — Four-Method Comparison</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>arrhythmia &middot; ALOI &middot; ALOI no-dup — Four-Method Comparison</h1>
<p class="subtitle">Auto-GLOSH-NNE vs 3 reverse-plateau pipelines &middot; HDBSCAN-GLOSH Precision@N &amp; wall-clock time &middot; ALOI no-dup = first 15k rows, id/outlier dropped</p></header>
<div class="table-container"><table>
<thead><tr><th>Dataset</th><th>Method</th><th style="text-align:center">NNE &lambda;</th><th style="text-align:center">P@N</th><th style="text-align:center">Time</th><th style="text-align:center">Speedup vs base</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Best P@N / fastest time per dataset &middot; "rand" = random-chance P@N (nout/n)</div></div>
</div></div></body></html>"""
open('newdata_comparison.html', 'w', encoding='utf-8').write(html)
print('wrote newdata_comparison.html')
