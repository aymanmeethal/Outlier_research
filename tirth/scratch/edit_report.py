import re

with open('e:/Research_paper/Implementation/Outlier_research/tirth/generate_html_report.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Update summary card to add data-algo
content = content.replace('<div class="summary-card{winner_class}">', '<div class="summary-card{winner_class}" data-algo="{a}">')

# 2. Add checkboxes generation
checkboxes_code = """
    # Generate checkboxes HTML
    checkboxes_html = '<div class="controls"><h3 style="margin-top:0; font-size:1.1rem; color: var(--text-muted); font-weight:500;">Select Algorithms to Compare</h3><div class="checkbox-group">'
    for a in algos:
        friendly = {
            'NoTermination': 'No Termination',
            'SimpleTermination': 'Simple Termination',
            'ASNN': 'ASNN (Accelerated)',
            'ASNN_Current': 'ASNN (Current &lambda;)',
            'ASNN_Plateau': 'ASNN (Plateau Start)',
            'Paper1_Current': 'Paper 1 (Current &lambda;)',
            'Paper1_Plateau': 'Paper 1 (Plateau Start)',
            'Paper2': 'Paper 2 (Weight-Gap)'
        }[a]
        checkboxes_html += f'<label class="cb-label"><input type="checkbox" class="algo-cb" value="{a}" checked> {friendly}</label>'
    checkboxes_html += '</div></div>'
"""
content = content.replace('    # Generate HTML content', checkboxes_code + '\n    # Generate HTML content')

# 3. Add CSS for controls
css_add = """
        .controls {
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            width: 100%;
            backdrop-filter: blur(10px);
            box-sizing: border-box;
        }
        .checkbox-group {
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
        }
        .cb-label {
            display: flex;
            align-items: center;
            gap: 6px;
            cursor: pointer;
            font-size: 0.9rem;
            color: var(--text-main);
            background: rgba(255,255,255,0.05);
            padding: 8px 12px;
            border-radius: 6px;
            border: 1px solid transparent;
            transition: all 0.2s;
        }
        .cb-label:hover {
            background: rgba(255,255,255,0.1);
            border-color: rgba(255,255,255,0.2);
        }
        .algo-cb {
            accent-color: #34d399;
        }
"""
content = content.replace('        .summary-dashboard {', css_add + '\n        .summary-dashboard {')

# 4. Insert checkboxes_html into HTML
content = content.replace('        </header>\\n\\n        <div class="summary-dashboard">', '        </header>\\n\\n        {checkboxes_html}\\n\\n        <div class="summary-dashboard">')

# 5. Update thead headers with data-algo
content = content.replace('<th colspan="3" class="algo-header">No Termination</th>', '<th colspan="3" class="algo-header" data-algo="NoTermination">No Termination</th>')
content = content.replace('<th colspan="3" class="algo-header">Simple Termination</th>', '<th colspan="3" class="algo-header" data-algo="SimpleTermination">Simple Termination</th>')
content = content.replace('<th colspan="3" class="algo-header">ASNN</th>', '<th colspan="3" class="algo-header" data-algo="ASNN">ASNN</th>')
content = content.replace('<th colspan="3" class="algo-header">ASNN (Current &lambda;)</th>', '<th colspan="3" class="algo-header" data-algo="ASNN_Current">ASNN (Current &lambda;)</th>')
content = content.replace('<th colspan="3" class="algo-header">ASNN (Plateau Start)</th>', '<th colspan="3" class="algo-header" data-algo="ASNN_Plateau">ASNN (Plateau Start)</th>')
content = content.replace('<th colspan="3" class="algo-header">Paper 1 (Current &lambda;)</th>', '<th colspan="3" class="algo-header" data-algo="Paper1_Current">Paper 1 (Current &lambda;)</th>')
content = content.replace('<th colspan="3" class="algo-header">Paper 1 (Plateau Start)</th>', '<th colspan="3" class="algo-header" data-algo="Paper1_Plateau">Paper 1 (Plateau Start)</th>')
content = content.replace('<th colspan="3" class="algo-header">Paper 2</th>', '<th colspan="3" class="algo-header" data-algo="Paper2">Paper 2</th>')

for a in ['NoTermination', 'SimpleTermination', 'ASNN', 'ASNN_Current', 'ASNN_Plateau', 'Paper1_Current', 'Paper1_Plateau', 'Paper2']:
    content = content.replace(
        f'<!-- {a} -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
        f'<!-- {a} -->\\n                        <th class="algo-header" data-algo="{a}">NNE</th>\\n                        <th data-algo="{a}">P@N</th>\\n                        <th data-algo="{a}">Time</th>'
    )
    # Also handle the case where it might be slightly different
    content = content.replace(
        f'<!-- {a.replace("_", " ")} -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
        f'<!-- {a.replace("_", " ")} -->\\n                        <th class="algo-header" data-algo="{a}">NNE</th>\\n                        <th data-algo="{a}">P@N</th>\\n                        <th data-algo="{a}">Time</th>'
    )

# The Paper 1 cases might be named "Paper 1 (Current)" in the comments
content = content.replace(
    '<!-- Paper 1 (Current) -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
    '<!-- Paper 1 (Current) -->\\n                        <th class="algo-header" data-algo="Paper1_Current">NNE</th>\\n                        <th data-algo="Paper1_Current">P@N</th>\\n                        <th data-algo="Paper1_Current">Time</th>'
)
content = content.replace(
    '<!-- Paper 1 (Plateau) -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
    '<!-- Paper 1 (Plateau) -->\\n                        <th class="algo-header" data-algo="Paper1_Plateau">NNE</th>\\n                        <th data-algo="Paper1_Plateau">P@N</th>\\n                        <th data-algo="Paper1_Plateau">Time</th>'
)
content = content.replace(
    '<!-- ASNN (Current) -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
    '<!-- ASNN (Current) -->\\n                        <th class="algo-header" data-algo="ASNN_Current">NNE</th>\\n                        <th data-algo="ASNN_Current">P@N</th>\\n                        <th data-algo="ASNN_Current">Time</th>'
)
content = content.replace(
    '<!-- ASNN (Plateau) -->\\n                        <th class="algo-header">NNE</th>\\n                        <th>P@N</th>\\n                        <th>Time</th>',
    '<!-- ASNN (Plateau) -->\\n                        <th class="algo-header" data-algo="ASNN_Plateau">NNE</th>\\n                        <th data-algo="ASNN_Plateau">P@N</th>\\n                        <th data-algo="ASNN_Plateau">Time</th>'
)

# 6. Update table row generation
content = content.replace('                    <tr>\\n', '                    <tr class=\\"data-row\\">\\n')

# Replace format outputs to capture raw P@N
old_format = "p_formatted = f\\\"{float(p_val):.4f}\\\" if p_val != '-' else '-'"
new_format = "p_formatted = f\\\"{float(p_val):.4f}\\\" if p_val != '-' else '-'\\n            p_raw = float(p_val) if p_val != '-' else -1.0"
content = content.replace(old_format, new_format)

old_td1 = 'html_content += f"                        <td class=\'algo-cell{winner_class}{border_left}\'>{nne_val}</td>\\n"'
old_td2 = 'html_content += f"                        <td class=\'{winner_class}\'>{p_formatted}</td>\\n"'
old_td3 = 'html_content += f"                        <td class=\'time-cell{winner_class}{border_right}\'>{time_val}</td>\\n"'

new_td1 = 'html_content += f"                        <td class=\'algo-cell nne-cell{winner_class}{border_left}\' data-algo=\'{a}\'>{nne_val}</td>\\n"'
new_td2 = 'html_content += f"                        <td class=\'p-cell{winner_class}\' data-algo=\'{a}\' data-val=\'{p_raw}\'>{p_formatted}</td>\\n"'
new_td3 = 'html_content += f"                        <td class=\'time-cell{winner_class}{border_right}\' data-algo=\'{a}\'>{time_val}</td>\\n"'

content = content.replace(old_td1, new_td1)
content = content.replace(old_td2, new_td2)
content = content.replace(old_td3, new_td3)

# 7. Insert Javascript
js_code = """
    <script>
    document.addEventListener('DOMContentLoaded', () => {
        const checkboxes = document.querySelectorAll('.algo-cb');
        
        function updateWinners() {
            const selectedAlgos = Array.from(checkboxes).filter(cb => cb.checked).map(cb => cb.value);
            
            // Hide/Show columns
            document.querySelectorAll('[data-algo]').forEach(el => {
                if (selectedAlgos.includes(el.getAttribute('data-algo'))) {
                    el.style.display = '';
                } else {
                    el.style.display = 'none';
                }
            });
            
            // Hide/Show summary cards
            document.querySelectorAll('.summary-card').forEach(card => {
                if (selectedAlgos.includes(card.getAttribute('data-algo'))) {
                    card.style.display = 'block';
                } else {
                    card.style.display = 'none';
                }
            });

            // Recalculate row winners
            const winCounts = {};
            selectedAlgos.forEach(a => winCounts[a] = 0);
            
            document.querySelectorAll('.data-row').forEach(row => {
                // Find max P@N among selected
                let maxP = -1.0;
                const pCells = Array.from(row.querySelectorAll('.p-cell')).filter(cell => selectedAlgos.includes(cell.getAttribute('data-algo')));
                
                pCells.forEach(cell => {
                    const val = parseFloat(cell.getAttribute('data-val'));
                    if (!isNaN(val) && val > maxP) {
                        maxP = val;
                    }
                });
                
                // Assign winners and update classes
                const rowWinners = [];
                pCells.forEach(cell => {
                    const algo = cell.getAttribute('data-algo');
                    const val = parseFloat(cell.getAttribute('data-val'));
                    const nneCell = row.querySelector(`.nne-cell[data-algo="${algo}"]`);
                    const timeCell = row.querySelector(`.time-cell[data-algo="${algo}"]`);
                    
                    // Clear existing winner classes
                    nneCell.classList.remove('winner', 'winner-border-left');
                    cell.classList.remove('winner');
                    timeCell.classList.remove('winner', 'winner-border-right');
                    
                    if (val === maxP && maxP >= 0) {
                        rowWinners.push(algo);
                        nneCell.classList.add('winner', 'winner-border-left');
                        cell.classList.add('winner');
                        timeCell.classList.add('winner', 'winner-border-right');
                    }
                });
                
                // Increment win counts
                rowWinners.forEach(a => {
                    winCounts[a]++;
                });
            });
            
            // Update summary cards
            let maxWins = -1;
            selectedAlgos.forEach(a => {
                if (winCounts[a] > maxWins) maxWins = winCounts[a];
            });
            
            document.querySelectorAll('.summary-card').forEach(card => {
                const algo = card.getAttribute('data-algo');
                if (!selectedAlgos.includes(algo)) return;
                
                const countEl = card.querySelector('.win-count');
                countEl.textContent = winCounts[algo];
                
                const isWinner = winCounts[algo] === maxWins && maxWins > 0;
                
                if (isWinner) {
                    card.classList.add('card-winner');
                    let badge = card.querySelector('.winner-badge');
                    if (!badge) {
                        badge = document.createElement('span');
                        badge.className = 'winner-badge';
                        badge.textContent = 'OVERALL WINNER';
                        card.prepend(badge);
                    }
                } else {
                    card.classList.remove('card-winner');
                    const badge = card.querySelector('.winner-badge');
                    if (badge) badge.remove();
                }
            });
        }
        
        checkboxes.forEach(cb => cb.addEventListener('change', updateWinners));
        
        // Initial run
        updateWinners();
    });
    </script>
</body>
"""

content = content.replace('</body>\n</html>', js_code + '</html>')

with open('e:/Research_paper/Implementation/Outlier_research/tirth/generate_html_report.py', 'w', encoding='utf-8') as f:
    f.write(content)
