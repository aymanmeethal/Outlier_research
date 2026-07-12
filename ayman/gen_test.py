import json
R = json.loads(open('test_results.json', encoding='utf-8').read().split(chr(0))[0])
CSS = open('refcss.txt', encoding='utf-8').read()
METHODS = [('baseline', 'Auto-GLOSH-NNE', 'M4 + KD-tree Boruvka · 2 trees'),
           ('p1', 'Pipeline 1', 'shared KD-tree · 1 tree'),
           ('p3', 'Pipeline 3', 'HNSW + sparse-HDBSCAN'),
           ('p4', 'Pipeline 4', 'HNSW + fast_hdbscan'),
           ('p5', 'Pipeline 5', 'shared cover-tree · exact'),
           ('p6', 'Pipeline 6', 'shared cover-tree + mlpack kNN'),
           ('p7', 'Pipeline 7', 'mlpack C++ cover-tree · exact')]
order = sorted(R.keys(), key=lambda k: (1 if ('lowrank' in k or 'mnist' in k) else 0, R[k].get('dim', 0), R[k].get('n', 0)))


def has(r, k):
    return isinstance(r, dict) and r.get(k) is not None


def fpn(r):
    return f"{r['pn']:.4f}" if has(r, 'pn') else "—"


def flam(r):
    return f"{r['lam']}" if has(r, 'lam') else "—"


def ft(r):
    return f"{r['time']:.3f}s" if has(r, 'time') else "—"


def fm(r):
    return f"{r['mem_mb']:.0f} MB" if has(r, 'mem_mb') else "—"


agg = {m: {'pn': [], 't': 0.0, 'wins': 0, 'mem': []} for m, _, _ in METHODS}
rows = []
for name in order:
    d = R[name]
    n, dim, nout = d.get('n'), d.get('dim'), d.get('nout')
    pns = [d[m]['pn'] for m, _, _ in METHODS if has(d.get(m), 'pn')]
    ts = [d[m]['time'] for m, _, _ in METHODS if has(d.get(m), 'time')]
    ms = [d[m]['mem_mb'] for m, _, _ in METHODS if has(d.get(m), 'mem_mb')]
    bp, bt, bm = (max(pns) if pns else None), (min(ts) if ts else None), (min(ms) if ms else None)
    for m, _, _ in METHODS:
        r = d.get(m, {})
        if has(r, 'pn'):
            agg[m]['pn'].append(r['pn'])
            if r['pn'] == bp:
                agg[m]['wins'] += 1
        if has(r, 'time'):
            agg[m]['t'] += r['time']
        if has(r, 'mem_mb'):
            agg[m]['mem'].append(r['mem_mb'])
    cells = [f"<td><b>{name}</b></td><td style='text-align:center;color:var(--text-muted)'>{n}</td>"
             f"<td style='text-align:center;color:var(--text-muted)'>{dim}</td>"
             f"<td style='text-align:center;color:var(--text-muted)'>{nout}</td>"]
    for m, _, _ in METHODS:
        r = d.get(m, {})
        pw = ' winner' if has(r, 'pn') and r['pn'] == bp else ''
        tw = ' winner' if has(r, 'time') and r['time'] == bt else ''
        mw = ' winner' if has(r, 'mem_mb') and r['mem_mb'] == bm else ''
        cells.append(f"<td class='algo-cell nne-cell' data-algo='{m}' style='text-align:center'>{flam(r)}</td>"
                     f"<td class='p-cell{pw}' data-algo='{m}' style='text-align:center'>{fpn(r)}</td>"
                     f"<td class='time-cell{tw}' data-algo='{m}' style='text-align:center'>{ft(r)}</td>"
                     f"<td class='time-cell{mw}' data-algo='{m}' style='text-align:center'>{fm(r)}</td>")
    rows.append("<tr>" + "".join(cells) + "</tr>")

means = {m: (sum(agg[m]['pn']) / len(agg[m]['pn']) if agg[m]['pn'] else -1) for m, _, _ in METHODS}
peakmem = {m: (max(agg[m]['mem']) if agg[m]['mem'] else None) for m, _, _ in METHODS}
top = max(means, key=means.get)
base_t = agg['baseline']['t'] or None
cards = []
for m, nm, sub in METHODS:
    mp = means[m]
    mp_s = f"{mp:.4f}" if mp >= 0 else "—"
    spd = f"{base_t / agg[m]['t']:.1f}× vs base" if base_t and agg[m]['t'] else "—"
    pm = f"peak {peakmem[m]:.0f} MB" if peakmem[m] is not None else "peak —"
    badge = '<div class="winner-badge">TOP</div>' if m == top and mp >= 0 else ''
    wc = 'card-winner' if m == top and mp >= 0 else ''
    cards.append(
        f"<div class='summary-card {wc}' data-algo='{m}'>{badge}<h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
        f"<div class='win-count'>{mp_s}</div><div class='win-label'>mean P@N</div>"
        f"<div style='margin-top:8px;font-size:.85rem;color:var(--text-muted);'>{agg[m]['wins']} wins &middot; total {agg[m]['t']:.2f}s &middot; {spd}<br><b style='color:var(--text)'>{pm}</b></div></div>")

cbs = "".join(f"<label class='cb-label'><input type='checkbox' class='algo-cb' data-algo='{m}' checked> {nm}</label>"
              for m, nm, _ in METHODS)
h1 = "".join(f'<th colspan="4" class="algo-header" data-algo="{m}">{nm}<br><span style="text-transform:none;font-weight:400">({sub})</span></th>' for m, nm, sub in METHODS)
h2 = "".join(f'<th class="algo-header" data-algo="{m}">&lambda;</th><th data-algo="{m}">P@N</th><th class="time-cell" data-algo="{m}">Time</th><th class="time-cell" data-algo="{m}">Mem</th>' for m, _, _ in METHODS)
JS = """document.addEventListener('DOMContentLoaded',()=>{const cbs=document.querySelectorAll('.algo-cb');
function u(){const s=Array.from(cbs).filter(c=>c.checked).map(c=>c.getAttribute('data-algo'));
document.querySelectorAll('th[data-algo],td[data-algo]').forEach(e=>{e.style.display=s.includes(e.getAttribute('data-algo'))?'':'none';});
document.querySelectorAll('.summary-card').forEach(c=>{c.style.display=s.includes(c.getAttribute('data-algo'))?'':'none';});}
cbs.forEach(c=>c.addEventListener('change',u));u();});"""

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0"><title>Real + Synthetic — 7-Method Comparison</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">{CSS}</head>
<body><div class="container"><header><h1>Auto-GLOSH-NNE vs P1–P7 — Real + Synthetic Sweep</h1>
<p class="subtitle">7 methods &middot; P@N &middot; wall-clock time &middot; peak memory &middot; real + synthetic, low-intrinsic sets last</p></header>
<div class="controls"><h3 style="margin-top:0;font-size:1.1rem;color:var(--text-muted);font-weight:500;">Select Methods to Compare</h3>
<div class="checkbox-group">{cbs}</div></div>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table><thead>
<tr><th rowspan="2">Dataset</th><th rowspan="2" style="text-align:center">N</th><th rowspan="2" style="text-align:center">dim</th><th rowspan="2" style="text-align:center">out</th>{h1}</tr>
<tr>{h2}</tr></thead><tbody>{''.join(rows)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Best P@N / fastest time / lowest memory per row</div></div>
</div></div><script>{JS}</script></body></html>"""
open('test_comparison.html', 'w', encoding='utf-8').write(html)
print('wrote test_comparison.html  datasets:', len(order))
print('peak mem (MB):', {m: peakmem[m] for m, _, _ in METHODS})
