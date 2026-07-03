"""Generate comparison HTML for the two new datasets (arrhythmia + ALOI).

Usage:  python gen_new_datasets.py
Reads:  new_datasets_results.json, refcss.txt
Writes: new_datasets_comparison.html
"""
import json

R = json.loads(open('new_datasets_results.json', encoding='utf-8').read().split(chr(0))[0])
CSS = open('refcss.txt', encoding='utf-8').read()

METHODS = [('baseline', 'Auto-GLOSH-NNE', 'M4 &middot; generic HDBSCAN'),
           ('p1', 'Pipeline 1', 'shared KD-tree &middot; reverse-plateau'),
           ('p2', 'Pipeline 2', 'HNSW + FISHDBC &middot; reverse-plateau'),
           ('p3', 'Pipeline 3', 'HNSW + sparse-HDBSCAN &middot; reverse-plateau')]

DS_ORDER = ['arrhythmia', 'aloi', 'aloi_nodup']
DS_DISP = {
    'arrhythmia': 'Arrhythmia (test)',
    'aloi': 'ALOI (test)',
    'aloi_nodup': 'ALOI (no duplicates, normalised)'
}


def has(rec, k):
    return rec.get(k) is not None


def fpn(rec):
    return f"{rec['pn']:.4f}" if has(rec, 'pn') else "pending"


def flam(rec):
    return f"{rec['lam']}" if has(rec, 'lam') else "&mdash;"


def ft(rec):
    return f"{rec['time']:.4f}s" if has(rec, 'time') else "pending"


# Build table rows
rows_html = []
for ds in DS_ORDER:
    if ds not in R:
        continue
    info = R[ds]
    d = DS_DISP.get(ds, ds)
    tds = [f"<td><b>{d}</b></td>",
           f"<td style='text-align:center;color:var(--text-muted);'>{info.get('n','?')}</td>",
           f"<td style='text-align:center;color:var(--text-muted);'>{info.get('dim','?')}</td>",
           f"<td style='text-align:center;color:var(--text-muted);'>{info.get('nout','?')}</td>"]
    for m, _, _ in METHODS:
        rec = info.get(m, {})
        tds.append(f"<td class='algo-cell nne-cell' data-algo='{m}'>{flam(rec)}</td>")
        tds.append(f"<td class='p-cell' data-algo='{m}'>{fpn(rec)}</td>")
        tds.append(f"<td class='time-cell' data-algo='{m}'>{ft(rec)}</td>")
    rows_html.append("<tr>" + "".join(tds) + "</tr>")

# Summary cards
cards = []
for m, nm, sub in METHODS:
    cards.append(
        f"<div class='summary-card' data-algo='{m}'><h3>{nm}<br><span style='font-size:.8rem'>({sub})</span></h3>"
        f"<div class='win-count'>0</div><div class='win-label'>P@N wins</div></div>")

# Checkboxes
cbs = []
for m, nm, sub in METHODS:
    cbs.append(f"<label class='cb-label'><input type='checkbox' class='algo-cb' data-algo='{m}' checked> {nm}</label>")

# Table headers
h1 = '<th colspan="3" class="algo-header" data-algo="{}">{}<br><span style="text-transform:none;font-weight:400">({})</span></th>'
head1 = "".join(h1.format(m, nm, sub) for m, nm, sub in METHODS)
head2 = "".join(f'<th class="algo-header" data-algo="{m}">NNE &lambda;</th>'
                f'<th data-algo="{m}">P@N</th><th class="time-cell" data-algo="{m}">Time</th>' for m, _, _ in METHODS)

# JS with client-side winner recomputation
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
<title>New Datasets — Four-Pipeline Comparison</title>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
{CSS}</head><body><div class="container">
<header><h1>New Datasets — Four Pipeline Comparison</h1>
<p class="subtitle">NNE = NaN-Orig Plateau (reverse) &middot; HDBSCAN-GLOSH outlier Precision@N &amp; wall-clock time &middot; Arrhythmia (dim=130) + ALOI (dim=28)</p></header>
<div class="controls"><h3 style="margin-top:0;font-size:1.1rem;color:var(--text-muted);font-weight:500;">Select Methods to Compare</h3>
<div class="checkbox-group">{''.join(cbs)}</div></div>
<div class="summary-dashboard">{''.join(cards)}</div>
<div class="table-container"><table>
<thead><tr><th rowspan="2">Dataset</th><th rowspan="2" style="text-align:center;">N</th><th rowspan="2" style="text-align:center;">dim</th><th rowspan="2" style="text-align:center;">#outliers</th>{head1}</tr>
<tr>{head2}</tr></thead>
<tbody>{''.join(rows_html)}</tbody></table>
<div class="legend"><div class="legend-item"><div class="legend-color winner-color"></div>Highest P@N among selected methods (updates live)</div></div>
</div></div><script>{JS}</script></body></html>"""

open('new_datasets_comparison.html', 'w', encoding='utf-8').write(html)
print(f'wrote new_datasets_comparison.html  ({len(rows_html)} rows)')
