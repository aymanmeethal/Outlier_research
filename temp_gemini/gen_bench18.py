import json
R = json.loads(open('nan_bench_results18.json', encoding='utf-8').read().split(chr(0))[0])
MODELS = [('M4','Auto-GLOSH-NNE','first-repeat'),
          ('enan','ENaN Extended','reverse λ=r-1'),
          ('rev_current','NaN-Orig Curr-λ','reverse'),
          ('mut_current','NaN-Orig Curr-λ','mutual'),
          ('rev_plateau','NaN-Orig Plateau','reverse'),
          ('mut_plateau','NaN-Orig Plateau','mutual'),
          ('algo2','NaN Alg-2','weighted-gap')]
ORDER = ['MVTec','HEPATITIS','LETTER','PIMA','STAMPS','VERTEBRAL','VOWELS','WDBC','WINE',
         'WPBC','YEAST','BREASTW','CARDIO','CARDIOGRAPHY','20news','Anisotropic','Banana','Circular']
DISP = {'MVTec':'MVTec-AD zipper','CARDIOGRAPHY':'Cardiotocography','20news':'20news_3'}
VARIANTS = [('G','global'),('C','cluster'),('L','local'),('M','real')]
CSS = open('refcss.txt', encoding='utf-8').read()
JS = open('_winner_js.txt', encoding='utf-8').read()


def f4(x):
    return f'{x:.4f}'


rows_html = []
for name in ORDER:
    d = DISP.get(name, name)
    for vk, vn in VARIANTS:
        if vk not in R[name]:
            continue
        rec = R[name][vk]
        tds = [f"<td>{d}</td>", f"<td style='color:var(--text-muted);'>{vn}</td>",
               f"<td style='text-align:center;color:var(--text-muted);'>{rec['n']}</td>"]
        for mk, _, _ in MODELS:
            c = rec[mk]
            tds.append(f"<td class='algo-cell nne-cell' data-algo='{mk}'>{c['lam']}</td>")
            tds.append(f"<td class='p-cell' data-algo='{mk}'>{f4(c['hdb'])}</td>")
            tds.append(f"<td class='p-cell' data-algo='{mk}'>{f4(c['knn'])}</td>")
            tds.append(f"<td class='time-cell' data-algo='{mk}'>{c['ms']/1000:.4f}s</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")

cards = []
for mk, nm, sub in MODELS:
    cards.append(f"<div class='summary-card' data-algo='{mk}'><h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
                 f"<div class='win-count'>0</div><div class='win-label'>HDBSCAN P@N wins</div></div>")

cbs = []
for mk, nm, sub in MODELS:
    cbs.append(f"<label class='cb-label'><input type='checkbox' class='algo-cb' data-algo='{mk}' checked> {nm} ({sub})</label>")

h1 = '<th colspan="4" class="algo-header" data-algo="{}">{}<br><span style="text-transform:none;font-weight:400">({})</span></th>'
head1 = "".join(h1.format(mk, nm, sub) for mk, nm, sub in MODELS)
head2 = "".join(f'<th class="algo-header" data-algo="{mk}">NNE &lambda;</th>'
                f'<th data-algo="{mk}">HDBSCAN P@N</th><th data-algo="{mk}">kNN P@N</th>'
                f'<th class="time-cell" data-algo="{mk}">Time</th>' for mk, nm, sub in MODELS)

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>NaN HDBSCAN Comparative Benchmark</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>NaN HDBSCAN Comparative Benchmark</h1>
<p class="subtitle">7 Natural-Neighbor λ models &middot; HDBSCAN-GLOSH &amp; kNN outlier Precision@N &middot; 18 datasets (15 × G/C/L/real + 3 synthetic × G/C/L)</p></header>
<div class="controls"><h3 style="margin-top:0;font-size:1.1rem;color:var(--text-muted);font-weight:500;">Select Models to Compare</h3>
<div class="checkbox-group">{''.join(cbs)}</div></div>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table>
<thead><tr><th rowspan="2">Dataset</th><th rowspan="2">Variant</th><th rowspan="2" style="text-align:center;">N</th>{head1}</tr>
<tr>{head2}</tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Highest HDBSCAN P@N among selected models (updates live)</div></div>
</div></div><script>{JS}</script></body></html>"""
open('nan_hdbscan_benchmark18.html', 'w', encoding='utf-8').write(html)
print('wrote nan_hdbscan_benchmark18.html  rows:', len(rows_html))
