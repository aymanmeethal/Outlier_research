import json
from pathlib import Path

# Load results
with open('lambda_compare_results.json', 'r') as f:
    results = json.load(f)

# Styles to match screenshot
html = """
<style>
table { border-collapse: collapse; width: 100%; font-family: 'Georgia', serif; font-size: 14px; text-align: center; }
th, td { border: 2px solid #ccc; padding: 10px; }
th { background-color: #f2f2f2; font-weight: bold; color: #333; }
.time { color: #666; font-size: 11px; margin-top: 4px; }
.lambda { font-weight: bold; font-size: 15px; color: #111; }
.m4-col { background-color: #d4edda; color: #155724; }
.m1-stamps { background-color: #f8d7da; color: #721c24; }
.bold-dataset { font-weight: bold; font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif; font-size: 13px; }
</style>
<table>
  <tr>
    <th>Dataset</th>
    <th>N</th>
    <th>d</th>
    <th>M1<br>ASNN-strict</th>
    <th>M2<br>ASNN+NaN-stop</th>
    <th>M3<br>NaN-original</th>
    <th>M4<br>AutoGLOSH (ours)</th>
    <th>strict<br>supk</th>
  </tr>
"""

for r in results:
    ds = r['dataset']
    n = r['N']
    d = r['d']
    
    # Check if STAMPS M1 needs the red highlight
    m1_style = ' class="m1-stamps"' if ds == 'STAMPS' else ''
    
    # M4 column always green highlighted
    m4_style = ' class="m4-col"'
    
    html += f"""
  <tr>
    <td class="bold-dataset">{ds}</td>
    <td>{n}</td>
    <td>{d}</td>
    <td{m1_style}><div class="lambda">λ={r['M1_asnn_strict_lam']}</div><div class="time">{r['M1_ms']:.2f} ms</div></td>
    <td><div class="lambda">λ={r['M2_asnn_nanstop_lam']}</div><div class="time">{r['M2_ms']:.2f} ms</div></td>
    <td><div class="lambda">λ={r['M3_nan_orig_lam']}</div><div class="time">{r['M3_ms']:.2f} ms</div></td>
    <td{m4_style}><div class="lambda">λ={r['M4_autoglosh_lam']}</div><div class="time">{r['M4_ms']:.2f} ms</div></td>
    <td style="color:#666;">{r['strict_supk']}</td>
  </tr>
"""

html += "</table>\n"

# Save in the artifact directory
artifact_dir = Path("C:/Users/ASUS/.gemini/antigravity/brain/c8138d42-cc80-4726-b3c2-b621dbeb3b10")
artifact_dir.mkdir(parents=True, exist_ok=True)
with open(artifact_dir / "nan_comparison_table.html", 'w', encoding='utf-8') as f:
    f.write(html)

# Also save locally for good measure
with open("nan_comparison_table.html", 'w', encoding='utf-8') as f:
    f.write(html)

print("HTML table generated successfully.")
