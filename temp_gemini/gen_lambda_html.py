import json
R = json.load(open('lambda_compare_results.json'))
def cell(lam, ms, cls=''):
    return f'<td class="{cls}">&lambda;={lam}<br><span class="t">{ms:.2f} ms</span></td>'
rows = []
for r in R:
    n = r['N']
    # flag inflation: lambda much larger than the AutoGLOSH/NaN moderate value
    m4 = r['M4_autoglosh_lam']
    def cls(lam): return 'bad' if lam >= max(3*m4, 0.4*n) else ''
    rows.append(
        f"<tr><td class='ds'>{r['dataset']}</td><td>{n}</td><td>{r['d']}</td>"
        + cell(r['M1_asnn_strict_lam'], r['M1_ms'], cls(r['M1_asnn_strict_lam']))
        + cell(r['M2_asnn_nanstop_lam'], r['M2_ms'])
        + cell(r['M3_nan_orig_lam'], r['M3_ms'])
        + cell(r['M4_autoglosh_lam'], r['M4_ms'], 'good')
        + f"<td class='ref'>{r['strict_supk']}</td></tr>")
H = ['<!DOCTYPE html><html><head><meta charset="utf-8"><style>',
'body{font-family:Georgia,serif;margin:24px;color:#111}h2{margin-bottom:2px}',
'.sub{color:#555;font-size:13px;margin-bottom:14px;max-width:1080px;line-height:1.5}',
'table{border-collapse:collapse;font-size:13px;margin:10px 0 16px}',
'th,td{border:1px solid #999;padding:6px 12px;text-align:center}th{background:#f0f0f0}',
'td.ds{text-align:left;font-weight:bold}.t{color:#666;font-size:11px}',
'td.bad{background:#fde2e1}td.good{background:#d8f5d8}td.ref{background:#fafafa;color:#555}',
'.note{font-size:12.5px;color:#333;max-width:1080px;line-height:1.55}</style></head><body>',
'<h2>&lambda; (Natural Neighbor Eigenvalue) — 4 stopping rules compared</h2>',
'<div class="sub">Index column dropped. &lambda; is the value fed to HDBSCAN* as mpts. '
'<b>M1</b> ASNN (Cheng 2023) accelerated search, strict stop (remote set empties). '
'<b>M2</b> ASNN search + original-NaN &radic; slack stop on |RP|. '
'<b>M3</b> original NaN (Zhu 2016) global search + &radic; slack stop. '
'<b>M4</b> Auto-GLOSH-NNE NaN (ours) — stop on first repeat. '
'Last column = strict global supk (reference). Time = median of 5 runs.</div>',
'<table><tr><th>Dataset</th><th>N</th><th>d</th>'
'<th>M1<br>ASNN-strict</th><th>M2<br>ASNN+NaN-stop</th><th>M3<br>NaN-original</th>'
'<th>M4<br>AutoGLOSH (ours)</th><th>strict<br>supk</th></tr>',
''.join(rows), '</table>',
'<div class="note"><b>Read-out.</b> <span style="background:#fde2e1">Red</span> = inflated &lambda; '
'(ASNN&rsquo;s strict stop waits for the most isolated outlier: STAMPS &rarr; 100, VOWELS &rarr; 56). '
'<span style="background:#d8f5d8">Green</span> = our Auto-GLOSH NaN (M4): stable, small &lambda; '
'(3&ndash;10) and the fastest here.<br><br>'
'<b>Findings.</b> (1) <b>M1 ASNN-strict inflates</b> &lambda; on data with global outliers (it only '
'stops once every remote point has a reverse neighbor). (2) <b>M2 ASNN+slack is erratic</b> '
'(STAMPS&nbsp;2 too small, VOWELS&nbsp;22 still high) &mdash; applying the slack to the remote-set count '
'is unstable when there are very few/many remote points. (3) <b>M3 NaN-original</b> and '
'<b>M4 Auto-GLOSH</b> both give stable, moderate &lambda;; M4 is the most consistent and fastest. '
'(4) On these sizes ASNN is <i>not</i> faster &mdash; its per-round local search (Python) costs more '
'than the vectorised global count; ASNN&rsquo;s speed-up is asymptotic (large N) in a compiled impl.<br><br>'
'<b>Recommendation for Pipeline 1:</b> keep <b>M4 (our Auto-GLOSH NaN, stop-on-first-repeat)</b> as the '
'&lambda; source &mdash; it is what Paper 2&rsquo;s Auto-GLOSH-NNE effectively uses, avoids the strict-stop '
'inflation, and is stable across datasets.</div>', '</body></html>']
open('comparison_lambda.html', 'w').write('\n'.join(H))
print('wrote comparison_lambda.html')
