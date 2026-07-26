import os
import sys
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "benchmark_results_average.csv")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "benchmark_comparison.html")

METHODS = [
    ("AutoGloshNNE", "Auto-GLOSH-NNE", "baseline &middot; generic HDBSCAN", "#4F46E5"),
    ("shared_kdtree", "Pipeline 1", "shared KD-tree Bor&#367;vka", "#EC4899"),
    ("hnsw_fast_hdbscan", "Pipeline 4", "HNSW + fast_hdbscan", "#10B981"),
    ("shared_covertreeDT", "Pipeline 5.2", "cover-tree dual-tree (AVX2)", "#0D9488"),
]
BASE = "AutoGloshNNE"

df = pd.read_csv(CSV)
df = df[df["Pipeline"].notna()].copy()
for c in ["N_Rows", "D_Cols", "NNE_Value", "P@N", "Total_Time"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
have = set(df["Pipeline"])
methods = [m for m in METHODS if m[0] in have]
pipes = [m[0] for m in methods]

info = df.groupby("Dataset")[["D_Cols", "N_Rows"]].first()
order = sorted(info.index, key=lambda d: (info.loc[d, "D_Cols"], info.loc[d, "N_Rows"]))
PN = df.pivot_table(index="Dataset", columns="Pipeline", values="P@N", aggfunc="mean")
TT = df.pivot_table(index="Dataset", columns="Pipeline", values="Total_Time", aggfunc="mean")
NN = df.pivot_table(index="Dataset", columns="Pipeline", values="NNE_Value", aggfunc="mean")


def f4(v):
    return "&mdash;" if pd.isna(v) else "%.4f" % v


rows = []
for ds in order:
    n, dim = int(info.loc[ds, "N_Rows"]), int(info.loc[ds, "D_Cols"])
    bp = PN.loc[ds, pipes].max()
    bt = TT.loc[ds, pipes].min()
    cells = ["<td class='ds'>%s</td><td class='mut'>%d</td><td class='mut'>%d</td>" % (ds, n, dim)]
    for p in pipes:
        vpn, vtt, vnn = PN.loc[ds, p], TT.loc[ds, p], NN.loc[ds, p]
        pw = " winner" if pd.notna(vpn) and vpn == bp else ""
        tw = " winner" if pd.notna(vtt) and vtt == bt else ""
        cells.append("<td class='sep' data-p='%s'>%s</td><td class='p-cell%s' data-p='%s'>%s</td><td class='t-cell%s' data-p='%s'>%s</td>"
                     % (p, ("&mdash;" if pd.isna(vnn) else "%d" % vnn), pw, p, f4(vpn),
                        tw, p, ("&mdash;" if pd.isna(vtt) else "%.3fs" % vtt)))
    rows.append("<tr>" + "".join(cells) + "</tr>")

means = {p: PN[p].mean(skipna=True) for p in pipes}
totals = {p: TT[p].sum(skipna=True) for p in pipes}
wins = {p: int((PN.loc[order, p] == PN.loc[order, pipes].max(axis=1)).sum()) for p in pipes}
base_t = totals.get(BASE)
top = max((p for p in pipes), key=lambda p: (-1 if pd.isna(means[p]) else means[p]))

cards = []
for pid, name, sub, color in methods:
    mp = means[pid]
    mp_s = "&mdash;" if pd.isna(mp) else "%.4f" % mp
    spd = ("%.1f&times; vs base" % (base_t / totals[pid])) if base_t and totals[pid] else "&mdash;"
    badge = "<div class='winner-badge'>TOP</div>" if pid == top else ""
    wc = " card-winner" if pid == top else ""
    cards.append("<div class='summary-card%s' data-p='%s' style='border-top:4px solid %s'>%s"
                 "<h3>%s<br><span>(%s)</span></h3>"
                 "<div class='win-count'>%s</div><div class='win-label'>mean P@N</div>"
                 "<div class='meta'>%d wins &middot; total %.2fs &middot; %s</div></div>"
                 % (wc, pid, color, badge, name, sub, mp_s, wins[pid], totals[pid], spd))

cbs = "".join("<label class='cb-label'><input type='checkbox' class='cb' data-p='%s' checked> %s</label>" % (pid, name) for pid, name, _, _ in methods)
h1 = "".join("<th colspan='3' class='ph' data-p='%s' style='color:%s'>%s<br><span>(%s)</span></th>" % (pid, color, name, sub) for pid, name, sub, color in methods)
h2 = "".join("<th class='sep' data-p='%s'>NNE</th><th data-p='%s'>P@N</th><th class='t-cell' data-p='%s'>Time</th>" % (pid, pid, pid) for pid, _, _, _ in methods)

CSS = """<style>
:root{--bg:#0f1117;--card:#171b24;--line:#262b36;--text:#e8eaed;--mut:#8b93a1;--win:#4ade80;--winbg:#12351f}
*{box-sizing:border-box}body{font-family:Inter,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--text);margin:0;padding:26px}
h1{font-weight:700;font-size:1.55rem;margin:0 0 4px}.subtitle{color:var(--mut);margin:0 0 20px}
.summary-dashboard{display:flex;flex-wrap:wrap;gap:13px;margin-bottom:22px}
.summary-card{background:var(--card);border-radius:12px;padding:15px 18px;min-width:190px;position:relative}
.summary-card h3{margin:0 0 6px;font-size:1rem;font-weight:600}
.summary-card h3 span{font-weight:400;color:var(--mut);font-size:.78rem}
.win-count{font-size:1.9rem;font-weight:700;line-height:1.1}
.win-label{color:var(--mut);font-size:.75rem;margin-bottom:8px}
.meta{font-size:.82rem;color:var(--mut)}
.card-winner{box-shadow:0 0 0 2px var(--win) inset}
.winner-badge{position:absolute;top:11px;right:13px;background:var(--winbg);color:var(--win);font-size:.62rem;font-weight:700;padding:2px 7px;border-radius:6px;letter-spacing:.05em}
.controls{margin-bottom:14px}.cb-label{margin-right:16px;font-size:.86rem;color:#c7cdd6;cursor:pointer;user-select:none}
table{border-collapse:collapse;font-size:12.5px;width:100%}
th,td{border:1px solid var(--line);padding:5px 9px;text-align:center;white-space:nowrap}
th{background:#151922}.ph{font-size:.9rem}.ph span{font-weight:400;font-size:.7rem;color:var(--mut)}
td.ds{text-align:left;font-weight:600}.mut{color:var(--mut)}.sep{border-left:2px solid #333a48}
.winner{background:var(--winbg);color:var(--win);font-weight:700}
tbody tr:nth-child(even){background:#12151d}
.legend{margin-top:12px;font-size:.8rem;color:var(--mut)}.legend b{color:var(--win)}
</style>"""
JS = """<script>document.querySelectorAll('.cb').forEach(c=>c.addEventListener('change',()=>{
const on=new Set([...document.querySelectorAll('.cb')].filter(x=>x.checked).map(x=>x.dataset.p));
document.querySelectorAll('[data-p]').forEach(e=>{e.style.display=on.has(e.dataset.p)?'':'none';});}));</script>"""

html = "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Pipeline Benchmark &mdash; averaged</title>%s</head><body>" % CSS
html += "<h1>Pipeline Benchmark &mdash; averaged results</h1>"
html += "<p class='subtitle'>%d datasets &middot; %d pipelines &middot; mean P@N + wall-clock time &middot; averaged over the benchmark run</p>" % (len(order), len(pipes))
html += "<div class='summary-dashboard'>%s</div>" % "".join(cards)
html += "<div class='controls'>%s</div>" % cbs
html += "<table><thead><tr><th rowspan='2'>Dataset</th><th rowspan='2'>N</th><th rowspan='2'>dim</th>%s</tr><tr>%s</tr></thead><tbody>%s</tbody></table>" % (h1, h2, "".join(rows))
html += "<div class='legend'><b>green</b> = best P@N / fastest time per row</div>"
html += JS + "</body></html>"
open(OUT, "w", encoding="utf-8").write(html)
print("wrote", OUT, "|", len(order), "datasets,", len(pipes), "pipelines:", pipes)
