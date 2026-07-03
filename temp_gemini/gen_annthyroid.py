import json
R = json.loads(open('annthyroid_results.json', encoding='utf-8').read().split(chr(0))[0])
CSS = open('refcss.txt', encoding='utf-8').read()
METHODS = [('baseline', 'Auto-GLOSH-NNE', 'M4 · generic HDBSCAN'),
           ('p1', 'Pipeline 1', 'shared KD-tree · reverse-plateau'),
           ('p2', 'Pipeline 2', 'HNSW + FISHDBC · reverse-plateau'),
           ('p3', 'Pipeline 3', 'HNSW + sparse-HDBSCAN · reverse-plateau')]
n, dim, nout = R['n'], R['dim'], R['nout']
base_t = R['baseline'].get('time')


def has_pn(rec):
    return rec.get('pn') is not None


def fpn(rec):
    return f"{rec['pn']:.4f}" if has_pn(rec) else "pending"


def ft(rec):
    return f"{rec['time']:.4f}s" if rec.get('time') is not None else "run locally"


def fsp(rec):
    return f"{base_t/rec['time']:.1f}×" if rec.get('time') and base_t else "—"


best_pn = max((R[m]['pn'] for m, _, _ in METHODS if has_pn(R[m])), default=None)
best_t = min((R[m]['time'] for m, _, _ in METHODS if R[m].get('time')), default=None)

rows = []
for m, nm, sub in METHODS:
    rec = R[m]
    pnw = ' winner' if has_pn(rec) and rec['pn'] == best_pn else ''
    tw = ' winner' if rec.get('time') and rec['time'] == best_t else ''
    rows.append(
        f"<tr><td><b>{nm}</b><br><span style='font-size:.8rem;color:var(--text-muted)'>{sub}</span></td>"
        f"<td class='algo-cell nne-cell' style='text-align:center'>{rec['lam']}</td>"
        f"<td class='p-cell{pnw}' style='text-align:center'>{fpn(rec)}</td>"
        f"<td class='time-cell{tw}' style='text-align:center'>{ft(rec)}</td>"
        f"<td style='text-align:center'>{fsp(rec)}</td></tr>")

cards = []
for m, nm, sub in METHODS:
    rec = R[m]
    cards.append(
        f"<div class='summary-card'><h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
        f"<div class='win-count'>{fpn(rec)}</div><div class='win-label'>P@N</div>"
        f"<div style='margin-top:8px;font-size:.85rem;color:var(--text-muted);'>λ={rec['lam']} &middot; {ft(rec)} &middot; {fsp(rec)} vs base</div></div>")

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>annthyroid — Four-Method Comparison</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>annthyroid — Four Pipeline Comparison</h1>
<p class="subtitle">n = {n} &middot; dim = {dim} &middot; {nout} outliers &middot; HDBSCAN-GLOSH outlier Precision@N &amp; wall-clock time</p></header>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table>
<thead><tr><th>Method</th><th style="text-align:center">NNE &lambda;</th><th style="text-align:center">P@N</th><th style="text-align:center">Time</th><th style="text-align:center">Speedup vs base</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Best P@N / fastest time</div></div>
<p style="color:var(--text-muted);font-size:.85rem;margin-top:14px;">Pipeline 2 shows "pending" until FISHDBC is run locally (reference FISHDBC is pure-Python and exceeds the in-app 45s limit at n={n}). Its NNE-over-HNSW step alone = {R['p2'].get('nne_time','?')}s (λ={R['p2']['lam']}). Rerun <code>python run_annthyroid.py baseline p1 p2</code> then <code>python gen_annthyroid.py</code> to fill it in with same-machine timing.</p>
</div></div></body></html>"""
open('annthyroid_comparison.html', 'w', encoding='utf-8').write(html)
print('wrote annthyroid_comparison.html')
