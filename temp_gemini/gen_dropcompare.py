import json, sys; sys.path.insert(0,'.')
from repro_compare import PAPER2
CU=json.load(open('results_uploaded_corr.json'))   # Corrected: G/C/L, M(drop), M_art(keep)
NN=json.load(open('results_nne.json'))             # NNE
DISP={'MVTec':'MVTec-AD_zipper','CARDIOGRAPHY':'CARDIOTOCOGRAPHY','20news':'20news_3'}
nd=lambda n:DISP.get(n,n)
ORDER=['MVTec','HEPATITIS','LETTER','PIMA','STAMPS','VOWELS','WPBC','YEAST','BREASTW','CARDIO','CARDIOGRAPHY','20news']
f2=lambda x:f'{x:.2f}'
mt=lambda p,o:abs(p-o)<=0.03

def table(title, sub, gcl, mdrop, mkeep, col):  # col='C' or 'N' in PAPER2
    a={'gcl':0,'md':0,'mk':0}; rows=[]
    for n in ORDER:
        p=PAPER2[n][col]
        g,c,l=gcl(n); md=mdrop(n); mk=mkeep(n)
        cells=[]
        for i,ov in enumerate([g,c,l]):
            ok=mt(p[i],ov); a['gcl']+=ok
            cells.append(f'<td class="{ "ok" if ok else "miss" }">{f2(ov)}</td>')
        okd=mt(p[3],md); okk=mt(p[3],mk); a['md']+=okd; a['mk']+=okk
        pcells=''.join(f'<td class="p">{f2(x)}</td>' for x in p)
        rows.append(f'<tr><td class="ds">{nd(n)}</td>{pcells}{"".join(cells)}'
                    f'<td class="{ "ok" if okd else "miss" }">{f2(md)}</td>'
                    f'<td class="{ "ok" if okk else "miss" }">{f2(mk)}</td></tr>')
    h=[f'<h2>{title}</h2><div class="sub">{sub}</div>',
       '<table><tr><th rowspan="2">Dataset</th><th colspan="4" class="grp">Paper 2</th>'
       '<th colspan="3" class="grp">Ours G/C/L</th>'
       '<th rowspan="2">Ours M<br>index DROPPED</th><th rowspan="2">Ours M<br>index KEPT</th></tr>',
       '<tr><th>G</th><th>C</th><th>L</th><th>M</th><th>G</th><th>C</th><th>L</th></tr>',
       ''.join(rows),
       f'<tr><td class="ds">matches</td><td class="p" colspan="4"></td>'
       f'<td class="tot" colspan="3">{a["gcl"]}/36</td><td class="tot">{a["md"]}/12</td>'
       f'<td class="tot">{a["mk"]}/12</td></tr>','</table>']
    return ''.join(h), a

corrT,ca=table('Auto-GLOSH-Corrected — index dropped vs kept',
    'Pipeline: elbow mpts (ORD-profile) &rarr; HDBSCAN* &rarr; descendant-corrected GLOSH. '
    'G/C/L files have no index column (nothing to drop); only the Mixed column is affected.',
    lambda n:(CU[n]['G']['pn'],CU[n]['C']['pn'],CU[n]['L']['pn']),
    lambda n:CU[n]['M']['pn'], lambda n:CU[n]['M_art']['pn'], 'C')
nneT,na=table('Auto-GLOSH-NNE — index dropped vs kept',
    'Pipeline: NaN-search &lambda; &rarr; HDBSCAN*(mpts=&lambda;) &rarr; descendant-corrected GLOSH.',
    lambda n:(NN[n]['G']['nne_pn'],NN[n]['C']['nne_pn'],NN[n]['L']['nne_pn']),
    lambda n:NN[n]['M']['nne_pn'], lambda n:NN[n]['M_art']['nne_pn'], 'N')

H=['<!DOCTYPE html><html><head><meta charset="utf-8"><style>',
'body{font-family:Georgia,serif;margin:24px;color:#111}h2{margin:18px 0 2px}',
'.sub{color:#555;font-size:12.5px;margin-bottom:12px;max-width:1100px;line-height:1.5}',
'table{border-collapse:collapse;font-size:13px;margin:8px 0 10px}',
'th,td{border:1px solid #999;padding:4px 9px;text-align:center}th{background:#f0f0f0}',
'td.ds{text-align:left;font-weight:bold;white-space:nowrap}td.p{background:#fafafa}',
'td.ok{background:#d8f5d8}td.miss{background:#fde2e1}td.tot{background:#eef;font-weight:bold}',
'.grp{background:#e8e8e8}.legend span{padding:2px 8px;margin-right:8px;border:1px solid #999}',
'.note{font-size:12.5px;color:#333;max-width:1100px;line-height:1.55}</style></head><body>',
'<h2 style="margin-top:0">Index column: dropped vs kept — effect on matching Paper 2</h2>',
'<div class="sub">The G/C/L benchmark CSVs contain <b>no</b> index column, so they are identical either '
'way; only the Mixed/real column has a leading index, shown both dropped and kept.</div>',
corrT, nneT,
'<div class="legend"><span class="ok">green = matches Paper 2 (&le;0.03)</span>'
'<span class="miss">red = differs</span><span class="p">grey = Paper 2 reference</span></div>',
f'<p class="note"><b>What the comparison shows.</b> For both methods the Mixed column matches Paper 2 '
f'better with the index <b>KEPT</b> (Corrected {ca["mk"]}/12, NNE {na["mk"]}/12) than '
f'<b>DROPPED</b> (Corrected {ca["md"]}/12, NNE {na["md"]}/12). Together with Paper 2&apos;s Table II '
'dimensions (every value = true features + 1, which counts the index), this is the evidence that Paper '
'2 computed its Mixed numbers with the index retained. We cannot prove it from their loader (not public), '
'but the files themselves prove the index exists only in the Mixed CSVs. G/C/L are unaffected and match '
f'strongly (Corrected {ca["gcl"]}/36, NNE {na["gcl"]}/36).</p>','</body></html>']
open('comparison_index_dropvskeep.html','w').write('\n'.join(H))
print(f'Corrected: G/C/L {ca["gcl"]}/36, M-drop {ca["md"]}/12, M-keep {ca["mk"]}/12')
print(f'NNE:       G/C/L {na["gcl"]}/36, M-drop {na["md"]}/12, M-keep {na["mk"]}/12')
print('wrote comparison_index_dropvskeep.html')
