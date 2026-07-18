import json, os
R = json.loads(open("candidates_results.json", encoding="utf-8").read())
METHODS = [("p1", "KD-tree"), ("p4", "HNSW->fast_hdbscan"), ("p52", "Cover-tree")]
rows = sorted(R.items(), key=lambda kv: (kv[1].get("dim", 0), kv[1].get("n", 0)))


def cell(v, best=False):
    if v is None:
        return "<td>-</td>"
    return "<td class='%s'>%s</td>" % ("best" if best else "", v)


trs = []
for name, r in rows:
    aurocs = [r.get(m, {}).get("auroc") for m, _ in METHODS if isinstance(r.get(m), dict)]
    ba = max([a for a in aurocs if a is not None], default=None)
    vclass = "keep" if r.get("verdict") == "KEEP" else "dropv"
    tds = ["<td><b>%s</b></td>" % name,
           "<td>%d</td>" % r.get("n", 0), "<td>%d</td>" % r.get("dim", 0),
           "<td>%.1f</td>" % r.get("anom", 0), "<td>%s</td>" % r.get("prep", "-"),
           "<td class='%s'>%.0f%%</td>" % ("bad" if r.get("bin_frac", 0) >= .3 else "", 100 * r.get("bin_frac", 0)),
           "<td class='%s'>%.3f</td>" % ("bad" if r.get("knn_auroc", 0) < .75 else "goodk", r.get("knn_auroc", 0)),
           "<td class='%s'>%s</td>" % (vclass, r.get("verdict", "-"))]
    for m, _ in METHODS:
        d = r.get(m, {})
        if not isinstance(d, dict) or "auroc" not in d:
            tds += ["<td colspan=4 class='err'>%s</td>" % (d.get("error", "-")[:30] if isinstance(d, dict) else "-")]
        else:
            tds += [cell("%.3f" % d["auroc"], d["auroc"] == ba), cell("%.3f" % d["ap"]),
                    cell("%.3f" % d["pn"]), cell("%.2fs" % d["time"])]
    trs.append("<tr>" + "".join(tds) + "</tr>")

h2 = "".join("<th>AUROC</th><th>AP</th><th>P@n</th><th>time</th>" for _ in METHODS)
h1 = "".join("<th colspan=4>%s (%s)</th>" % (nm, m) for m, nm in METHODS)
CSS = """<style>body{font-family:Inter,Arial,sans-serif;background:#0f1117;color:#e6e6e6;padding:20px}
table{border-collapse:collapse;font-size:13px}th,td{border:1px solid #2a2f3a;padding:5px 9px;text-align:center}
th{background:#1a1f2b}.keep{color:#2ecc71;font-weight:700}.dropv{color:#e74c3c;font-weight:700}
.bad{color:#e74c3c}.goodk{color:#2ecc71}.best{background:#153b2a;font-weight:700}.err{color:#e67e22;font-size:11px}
h1{font-weight:600}caption{caption-side:top;text-align:left;color:#8a93a5;padding-bottom:8px}</style>"""
html = """<!DOCTYPE html><html><head><meta charset='utf-8'><title>Candidate dataset filter</title>%s</head><body>
<h1>Candidate datasets - geometry filter + pipeline accuracy</h1>
<p style='color:#8a93a5'>KEEP = binary&lt;30%% AND KNN-AUROC&ge;0.75 (dense clusters, far outliers). Green AUROC = best pipeline per row.</p>
<table><thead><tr><th rowspan=2>Dataset</th><th rowspan=2>N</th><th rowspan=2>dim</th><th rowspan=2>anom%%</th>
<th rowspan=2>prep</th><th rowspan=2>bin%%</th><th rowspan=2>KNN<br>AUROC</th><th rowspan=2>verdict</th>%s</tr>
<tr>%s</tr></thead><tbody>%s</tbody></table></body></html>""" % (CSS, h1, h2, "".join(trs))
open("candidates.html", "w", encoding="utf-8").write(html)
print("wrote candidates.html  (%d datasets)" % len(rows))
