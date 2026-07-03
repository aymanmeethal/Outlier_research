import json
R = json.loads(open('census_results.json', encoding='utf-8').read().split(chr(0))[0])
CSS = open('refcss.txt', encoding='utf-8').read()
METHODS = [('baseline', 'Auto-GLOSH-NNE', 'M4 · generic HDBSCAN'),
           ('p1', 'Pipeline 1', 'shared KD-tree · reverse-plateau'),
           ('p2', 'Pipeline 2', 'HNSW + FISHDBC · reverse-plateau'),
           ('p3', 'Pipeline 3', 'HNSW + sparse-HDBSCAN · reverse-plateau')]
n, dim, nout = R['n'], R['dim'], R['nout']
base_t = R.get('baseline', {}).get('time')


def has(rec, k):
    return rec.get(k) is not None


def fpn(rec):
    return f"{rec['pn']:.4f}" if has(rec, 'pn') else "run locally"


def flam(rec):
    return f"{rec['lam']}" if has(rec, 'lam') else "—"


def ft(rec):
    return f"{rec['time']:.4f}s" if has(rec, 'time') else "run locally"


def fsp(rec):
    return f"{base_t/rec['time']:.1f}×" if has(rec, 'time') and base_t else "—"


pns = [R[m]['pn'] for m, _, _ in METHODS if has(R[m], 'pn')]
ts = [R[m]['time'] for m, _, _ in METHODS if has(R[m], 'time')]
best_pn = max(pns) if pns else None
best_t = min(ts) if ts else None

rows = []
for m, nm, sub in METHODS:
    rec = R[m]
    pw = ' winner' if has(rec, 'pn') and rec['pn'] == best_pn else ''
    tw = ' winner' if has(rec, 'time') and rec['time'] == best_t else ''
    rows.append(
        f"<tr><td><b>{nm}</b><br><span style='font-size:.8rem;color:var(--text-muted)'>{sub}</span></td>"
        f"<td class='algo-cell nne-cell' style='text-align:center'>{flam(rec)}</td>"
        f"<td class='p-cell{pw}' style='text-align:center'>{fpn(rec)}</td>"
        f"<td class='time-cell{tw}' style='text-align:center'>{ft(rec)}</td>"
        f"<td style='text-align:center'>{fsp(rec)}</td></tr>")

cards = []
for m, nm, sub in METHODS:
    rec = R[m]
    cards.append(
        f"<div class='summary-card'><h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
        f"<div class='win-count'>{fpn(rec)}</div><div class='win-label'>P@N</div>"
        f"<div style='margin-top:8px;font-size:.85rem;color:var(--text-muted);'>λ={flam(rec)} &middot; {ft(rec)} &middot; {fsp(rec)} vs base</div></div>")

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>census-income (10k) — Four-Method Comparison</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>census-income (first 10k) — Four Pipeline Comparison</h1>
<p class="subtitle">n = {n} &middot; dim = {dim} (binarized) &middot; {nout} outliers &middot; HDBSCAN-GLOSH Precision@N &amp; wall-clock time</p></header>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table>
<thead><tr><th>Method</th><th style="text-align:center">NNE &lambda;</th><th style="text-align:center">P@N</th><th style="text-align:center">Time</th><th style="text-align:center">Speedup vs base</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Best P@N / fastest time</div></div>
<p style="color:var(--text-muted);font-size:.85rem;margin-top:14px;">At dim={dim}, the exact KD-tree (P1) and generic-HDBSCAN (baseline) are dominated by neighbour cost (P1's exact 60-NN query alone ≈ {R['p1'].get('nne_time','?')}s; reverse-plateau λ hit the cap = 60, i.e. no plateau within 60 ranks). Both exceed the in-app 45s/command limit, so run all three locally: <code>python run_census.py baseline p1 p2</code> then <code>python gen_census.py</code>.</p>
</div></div></body></html>"""
open('census_comparison.html', 'w', encoding='utf-8').write(html)
print('wrote census_comparison.html')
