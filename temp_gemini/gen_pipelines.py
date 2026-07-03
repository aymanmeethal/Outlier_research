import json
R = json.loads(open('pipeline_results.json', encoding='utf-8').read().split(chr(0))[0])
METHODS = [('baseline','Auto-GLOSH-NNE','M4 · generic HDBSCAN'),
           ('p1','Pipeline 1','shared KD-tree · reverse-plateau'),
           ('p2','Pipeline 2','HNSW + FISHDBC · reverse-plateau'),
           ('p3','Pipeline 3','HNSW + sparse-HDBSCAN · reverse-plateau')]
ORDER = ['MVTec','HEPATITIS','LETTER','PIMA','STAMPS','VERTEBRAL','VOWELS','WDBC','WINE',
         'WPBC','YEAST','BREASTW','CARDIO','CARDIOGRAPHY','20news','Anisotropic','Banana','Circular']
DISP = {'MVTec':'MVTec-AD zipper','CARDIOGRAPHY':'Cardiotocography','20news':'20news_3'}
VARIANTS = [('G','global'),('C','cluster'),('L','local'),('M','real')]
CSS = open('refcss.txt', encoding='utf-8').read()

rows = []
for name in ORDER:
    for vk, vn in VARIANTS:
        if vk in R[name]:
            rows.append((name, vk, vn, R[name][vk]))

agg = {m: {'pn': [], 't': 0.0, 'wins': 0} for m, _, _ in METHODS}
for _, _, _, rec in rows:
    best = max(rec[m]['pn'] for m, _, _ in METHODS)
    for m, _, _ in METHODS:
        agg[m]['pn'].append(rec[m]['pn'])
        agg[m]['t'] += rec[m]['time']
        if rec[m]['pn'] == best:
            agg[m]['wins'] += 1
base_t = agg['baseline']['t']


def f4(x):
    return f'{x:.4f}'


rows_html = []
for name, vk, vn, rec in rows:
    d = DISP.get(name, name)
    tds = [f"<td>{d}</td>", f"<td style='color:var(--text-muted);'>{vn}</td>",
           f"<td style='text-align:center;color:var(--text-muted);'>{rec['n']}</td>",
           f"<td style='text-align:center;color:var(--text-muted);'>{rec['dim']}</td>"]
    for m, _, _ in METHODS:
        c = rec[m]
        tds.append(f"<td class='algo-cell nne-cell' data-algo='{m}'>{c['lam']}</td>")
        tds.append(f"<td class='p-cell' data-algo='{m}'>{f4(c['pn'])}</td>")
        tds.append(f"<td class='time-cell' data-algo='{m}'>{c['time']:.4f}s</td>")
    rows_html.append("<tr>" + "".join(tds) + "</tr>")

cards = []
for m, nm, sub in METHODS:
    cards.append(
        f"<div class='summary-card' data-algo='{m}'><h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
        f"<div class='win-count'>0</div><div class='win-label'>P@N wins</div></div>")

cbs = []
for m, nm, sub in METHODS:
    cbs.append(f"<label class='cb-label'><input type='checkbox' class='algo-cb' data-algo='{m}' checked> {nm}</label>")

h1 = '<th colspan="3" class="algo-header" data-algo="{}">{}<br><span style="text-transform:none;font-weight:400">({})</span></th>'
head1 = "".join(h1.format(m, nm, sub) for m, nm, sub in METHODS)
head2 = "".join(f'<th class="algo-header" data-algo="{m}">NNE &lambda;</th>'
                f'<th data-algo="{m}">P@N</th><th class="time-cell" data-algo="{m}">Time</th>' for m, _, _ in METHODS)

JS = """
document.addEventListener('DOMContentLoaded', () => {
  const cbs = document.querySelectorAll('.algo-cb');
  function upd() {
    const sel = Array.from(cbs).filter(c => c.checked).map(c => c.getAttribute('data-algo'));
    document.querySelectorAll('th[data-algo], td[data-algo]').forEach(el => {
      el.style.display = sel.includes(el.getAttribute('data-algo')) ? '' : 'none';
    });
    document.querySelectorAll('.summary-card').forEach(c => {
      c.style.display = sel.includes(c.getAttribute('data-algo')) ? '' : 'none';
    });
    const winCounts = {}; sel.forEach(a => winCounts[a] = 0);
    document.querySelectorAll('tbody tr').forEach(row => {
      row.querySelectorAll('[data-algo]').forEach(c => c.classList.remove('winner','winner-border-left','winner-border-right'));
      let maxP = -1;
      sel.forEach(a => { const cs = row.querySelectorAll(`[data-algo="${a}"]`);
        if (cs.length >= 2) { const v = parseFloat(cs[1].textContent); if (!isNaN(v) && v > maxP) maxP = v; } });
      sel.forEach(a => { const cs = row.querySelectorAll(`[data-algo="${a}"]`);
        if (cs.length >= 3) { const v = parseFloat(cs[1].textContent);
          if (v === maxP && maxP >= 0) { winCounts[a]++;
            cs[0].classList.add('winner','winner-border-left');
            cs[1].classList.add('winner'); cs[2].classList.add('winner','winner-border-right'); } } });
    });
    let maxWins = -1; sel.forEach(a => { if (winCounts[a] > maxWins) maxWins = winCounts[a]; });
    document.querySelectorAll('.summary-card').forEach(card => {
      const a = card.getAttribute('data-algo'); if (!sel.includes(a)) return;
      const countEl = card.querySelector('.win-count'); if (countEl) countEl.textContent = winCounts[a] || 0;
      if (winCounts[a] === maxWins && maxWins > 0) { card.classList.add('card-winner');
        if (!card.querySelector('.winner-badge')) { const b = document.createElement('div'); b.className='winner-badge'; b.textContent='TOP'; card.prepend(b); }
      } else { card.classList.remove('card-winner'); const b = card.querySelector('.winner-badge'); if (b) b.remove(); }
    });
  }
  cbs.forEach(c => c.addEventListener('change', upd));
  upd();
});
"""

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Auto-GLOSH-NNE vs Reverse-Plateau Pipelines</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>Reverse-Plateau Pipelines vs Auto-GLOSH-NNE</h1>
<p class="subtitle">NNE = NaN-Orig Plateau (reverse) &middot; HDBSCAN-GLOSH outlier Precision@N &amp; wall-clock time &middot; 18 datasets × G/C/L/(real)</p></header>
<div class="controls"><h3 style="margin-top:0;font-size:1.1rem;color:var(--text-muted);font-weight:500;">Select Methods to Compare</h3>
<div class="checkbox-group">{''.join(cbs)}</div></div>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table>
<thead><tr><th rowspan="2">Dataset</th><th rowspan="2">Variant</th><th rowspan="2" style="text-align:center;">N</th><th rowspan="2" style="text-align:center;">dim</th>{head1}</tr>
<tr>{head2}</tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Highest P@N among selected methods (updates live)</div></div>
</div></div><script>{JS}</script></body></html>"""
open('pipeline_comparison.html', 'w', encoding='utf-8').write(html)
print('wrote pipeline_comparison.html  rows:', len(rows_html))
print('mean P@N  base=%.4f p1=%.4f p2=%.4f p3=%.4f' % tuple(sum(agg[m]['pn'])/len(agg[m]['pn']) for m,_,_ in METHODS))
print('total time base=%.2fs p1=%.2fs p2=%.2fs p3=%.2fs  (p1 speedup %.1fx)' % (agg['baseline']['t'], agg['p1']['t'], agg['p2']['t'], agg['p3']['t'], base_t/agg['p1']['t']))
print('P@N wins base=%d p1=%d p2=%d p3=%d' % tuple(agg[m]['wins'] for m,_,_ in METHODS))
