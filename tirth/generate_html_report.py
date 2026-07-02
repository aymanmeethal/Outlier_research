import os
import pandas as pd
import numpy as np

def main():
    script_dir = os.path.dirname(os.path.realpath(__file__))
    csv_path = os.path.join(script_dir, 'NaN_HDBSCAN_benchmarks.csv')
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Define the algorithms
    algos = ['NoTermination', 'SimpleTermination', 'ASNN', 'ASNN_Current', 'ASNN_Plateau', 'Paper1_Current', 'Paper1_Plateau', 'Paper2', 'Paper2_Strict', 'Paper2_Correct'  ,'Paper2_Final_AllR','Paper2_Final_RTh','Nan1_reverse_Plateau_Start']
    
    # Calculate win counts
    win_counts = {a: 0 for a in algos}
    total_valid_rows = 0
    
    for idx, row in df.iterrows():
        p_vals = []
        for a in algos:
            val_str = str(row[f"{a}_P@n"])
            if val_str == '-':
                p_vals.append(-1.0)
            else:
                p_vals.append(float(val_str))
                
        max_p = max(p_vals)
        if max_p >= 0.0:
            total_valid_rows += 1
            # Find the algorithms that achieved the maximum precision
            winners = [algos[i] for i, v in enumerate(p_vals) if v == max_p]
            for w in winners:
                win_counts[w] += 1
                
    # Find overall winner(s)
    max_wins = max(win_counts.values())
    overall_winners = [a for a, w in win_counts.items() if w == max_wins]
    overall_winner_names = ", ".join(overall_winners)
    
    # Generate HTML cards for the algorithms
    summary_cards_html = ""
    for a in algos:
        wins = win_counts[a]
        is_overall_winner = a in overall_winners
        winner_class = " card-winner" if is_overall_winner else ""
        badge_html = "<span class='winner-badge'>OVERALL WINNER</span>" if is_overall_winner else ""
        
        # Human-friendly labels
        friendly_name = {
            'NoTermination': 'No Termination',
            'SimpleTermination': 'Simple Termination',
            'ASNN': 'ASNN (Accelerated)',
            'ASNN_Current': 'ASNN (Current \u03bb)',
            'ASNN_Plateau': 'ASNN (Plateau Start)',
            'Paper1_Current': 'Paper 1 (Current \u03bb)',
            'Paper1_Plateau': 'Paper 1 (Plateau Start)',
            'Paper2': 'Paper 2 (Weight-Gap)',
            'Paper2_Strict': 'Paper 2 (Strict)',
            'Paper2_Correct': 'Paper 2 (Correct)',
            'Paper2_Final_AllR': 'Paper 2 (Final AllR)',
            'Paper2_Final_RTh': 'Paper 2 (Final RTh)',
            'Nan1_reverse_Plateau_Start': 'Nan1 (Reverse Plateau Start)',
        }[a]
        
        summary_cards_html += f"""
            <div class="summary-card{winner_class}" data-algo="{a}">
                {badge_html}
                <h3>{friendly_name}</h3>
                <div class="win-count">{wins}</div>
                <div class="win-label">Row Wins</div>
            </div>"""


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
            'Paper2': 'Paper 2 (Weight-Gap)',
            'Paper2_Strict': 'Paper 2 (Strict)',
            'Paper2_Correct': 'Paper 2 (Correct)',
            'Paper2_Final_AllR': 'Paper 2 (Final AllR)',
            'Paper2_Final_RTh': 'Paper 2 (Final RTh)',
            'Nan1_reverse_Plateau_Start': 'Nan1 (Reverse Plateau Start)',
        }[a]
        checkboxes_html += f'<label class="cb-label"><input type="checkbox" class="algo-cb" value="{a}" checked> {friendly}</label>'
    checkboxes_html += '</div></div>'

    # Generate HTML content
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NaN HDBSCAN Benchmarking Report</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {{
            --bg-color: #0f172a;
            --card-bg: rgba(30, 41, 59, 0.7);
            --border-color: rgba(255, 255, 255, 0.08);
            --text-main: #f8fafc;
            --text-muted: #94a3b8;
            --winner-bg: rgba(16, 185, 129, 0.15);
            --winner-text: #34d399;
            --winner-border: rgba(16, 185, 129, 0.4);
            --accent-glow: radial-gradient(circle at 50% -20%, rgba(59, 130, 246, 0.15), transparent 80%);
            --overall-winner-bg: rgba(245, 158, 11, 0.1);
            --overall-winner-text: #fbbf24;
            --overall-winner-border: rgba(245, 158, 11, 0.4);
        }}

        body {{
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-color);
            background-image: var(--accent-glow);
            color: var(--text-main);
            margin: 0;
            padding: 40px 20px;
            display: flex;
            flex-direction: column;
            align-items: center;
            min-height: 100vh;
        }}

        .container {{
            max-width: 1400px;
            width: 100%;
        }}

        header {{
            margin-bottom: 45px;
            text-align: center;
        }}

        h1 {{
            font-size: 2.5rem;
            font-weight: 700;
            margin: 0 0 10px 0;
            background: linear-gradient(to right, #60a5fa, #34d399);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }}

        p.subtitle {{
            color: var(--text-muted);
            font-size: 1.1rem;
            margin: 0;
        }}

        /* Summary Dashboard */

        .controls {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            width: 100%;
            backdrop-filter: blur(10px);
            box-sizing: border-box;
        }}
        .checkbox-group {{
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
        }}
        .cb-label {{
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
        }}
        .cb-label:hover {{
            background: rgba(255,255,255,0.1);
            border-color: rgba(255,255,255,0.2);
        }}
        .algo-cb {{
            accent-color: #34d399;
        }}

        .summary-dashboard {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
            width: 100%;
        }}

        .summary-card {{
            background: var(--card-bg);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 24px;
            text-align: center;
            position: relative;
            backdrop-filter: blur(10px);
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15);
            overflow: hidden;
        }}

        .summary-card h3 {{
            font-size: 0.95rem;
            color: var(--text-muted);
            margin: 0 0 15px 0;
            font-weight: 500;
        }}

        .summary-card .win-count {{
            font-size: 3rem;
            font-weight: 700;
            color: var(--text-main);
            line-height: 1;
            margin-bottom: 6px;
        }}

        .summary-card .win-label {{
            font-size: 0.8rem;
            color: var(--text-muted);
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}

        .card-winner {{
            border-color: var(--overall-winner-border) !important;
            background: rgba(245, 158, 11, 0.05) !important;
            box-shadow: 0 4px 25px rgba(245, 158, 11, 0.1);
        }}

        .card-winner h3 {{
            color: var(--overall-winner-text) !important;
        }}

        .card-winner .win-count {{
            color: var(--overall-winner-text) !important;
        }}

        .winner-badge {{
            position: absolute;
            top: 0;
            right: 0;
            background: #f59e0b;
            color: #0f172a;
            font-size: 0.6rem;
            font-weight: 700;
            padding: 4px 10px;
            border-bottom-left-radius: 8px;
            letter-spacing: 0.05em;
        }}

        .table-container {{
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            border: 1px solid var(--border-color);
            border-radius: 16px;
            padding: 20px;
            overflow-x: auto;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        }}

        table {{
            width: 100%;
            border-collapse: collapse;
            text-align: left;
            font-size: 0.9rem;
        }}

        th {{
            color: var(--text-muted);
            font-weight: 600;
            padding: 14px 10px;
            border-bottom: 2px solid var(--border-color);
            text-transform: uppercase;
            font-size: 0.75rem;
            letter-spacing: 0.05em;
        }}

        td {{
            padding: 12px 10px;
            border-bottom: 1px solid var(--border-color);
            transition: background-color 0.2s;
        }}

        tr:hover td {{
            background-color: rgba(255, 255, 255, 0.02);
        }}

        .algo-header {{
            text-align: center;
            border-left: 1px solid var(--border-color);
        }}

        .algo-cell {{
            border-left: 1px solid var(--border-color);
            text-align: center;
        }}
        
        .time-cell {{
            color: var(--text-muted);
            font-size: 0.8rem;
        }}

        .winner {{
            background-color: var(--winner-bg) !important;
            color: var(--winner-text) !important;
            font-weight: 600;
        }}
        
        .winner-border-left {{
            border-left: 2px solid var(--winner-border) !important;
        }}
        
        .winner-border-right {{
            border-right: 2px solid var(--winner-border) !important;
        }}

        .legend {{
            display: flex;
            justify-content: center;
            gap: 20px;
            margin-top: 20px;
            font-size: 0.85rem;
            color: var(--text-muted);
        }}

        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}

        .legend-color {{
            width: 16px;
            height: 16px;
            border-radius: 4px;
        }}

        .legend-color.winner-color {{
            background-color: var(--winner-bg);
            border: 1px solid var(--winner-border);
        }}
    </style>
</head>
<body>
    <div class="container">
        <header>
            <h1>NaN HDBSCAN Comparative Benchmark Report</h1>
            <p class="subtitle">Evaluating 5 Natural Neighbor algorithms integrated with HDBSCAN GLOSH outlier detection</p>
        </header>

        {checkboxes_html}

        <div class="summary-dashboard">
            {summary_cards_html}
        </div>

        <div class="table-container">
            <table>
                <thead>
                    <tr>
                        <th rowspan="2">Dataset</th>
                        <th rowspan="2">Category</th>
                        <th rowspan="2" style="text-align: center;">Samples</th>
                        <th colspan="3" class="algo-header" data-algo="NoTermination">No Termination</th>
                        <th colspan="3" class="algo-header" data-algo="SimpleTermination">Simple Termination</th>
                        <th colspan="3" class="algo-header" data-algo="ASNN">ASNN</th>
                        <th colspan="3" class="algo-header" data-algo="ASNN_Current">ASNN (Current &lambda;)</th>
                        <th colspan="3" class="algo-header" data-algo="ASNN_Plateau">ASNN (Plateau Start)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper1_Current">Paper 1 (Current &lambda;)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper1_Plateau">Paper 1 (Plateau Start)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper2">Paper 2</th>
                        <th colspan="3" class="algo-header" data-algo="Paper2_Strict">Paper 2 (Strict)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper2_Correct">Paper 2 (Correct)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper2_Final_AllR">Paper 2 (Final AllR)</th>
                        <th colspan="3" class="algo-header" data-algo="Paper2_Final_RTh">Paper 2 (Final RTh)</th>
                        <th colspan="3" class="algo-header" data-algo="Nan1_reverse_Plateau_Start">Nan1 (Reverse Plateau Start)</th>
                    </tr>
                    <tr>
                        <!-- NoTermination -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- SimpleTermination -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- ASNN -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- ASNN (Current) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- ASNN (Plateau) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 1 (Current) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 1 (Plateau) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 2 -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 2 (Strict) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 2 (Correct) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 2 (Final AllR) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Paper 2 (Final RTh) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                        <!-- Nan1 (Reverse Plateau Start) -->
                        <th class="algo-header">NNE</th>
                        <th>P@N</th>
                        <th>Time</th>
                    </tr>
                </thead>
                <tbody>
"""
    
    for idx, row in df.iterrows():
        # Get precision values
        p_vals = []
        for a in algos:
            val_str = str(row[f"{a}_P@n"])
            if val_str == '-':
                p_vals.append(-1.0)
            else:
                p_vals.append(float(val_str))
                
        max_p = max(p_vals)
        
        # Identify winning algorithms
        winners = [algos[i] for i, v in enumerate(p_vals) if v == max_p and v >= 0.0]
        
        html_content += f"                    <tr class=\"data-row\">\n"
        html_content += f"                        <td>{row['Dataset']}</td>\n"
        html_content += f"                        <td style='color: var(--text-muted);'>{row['Category']}</td>\n"
        html_content += f"                        <td style='text-align: center; color: var(--text-muted);'>{row['N_Samples']}</td>\n"
        
        for a in algos:
            is_winner = a in winners
            winner_class = " winner" if is_winner else ""
            nne_val = row[f"{a}_NNE"]
            p_val = row[f"{a}_P@n"]
            time_val = row[f"{a}_Time"]
            
            # Format outputs
            p_formatted = f"{float(p_val):.4f}" if p_val != '-' else '-'
            p_raw = float(p_val) if p_val != '-' else -1.0            
            # Border styling for winner groups
            border_left = " winner-border-left" if is_winner else ""
            border_right = " winner-border-right" if is_winner else ""
            
            html_content += f"                        <td class='algo-cell nne-cell{winner_class}{border_left}' data-algo='{a}'>{nne_val}</td>\n"
            html_content += f"                        <td class='p-cell{winner_class}' data-algo='{a}' data-val='{p_raw}'>{p_formatted}</td>\n"
            html_content += f"                        <td class='time-cell{winner_class}{border_right}' data-algo='{a}'>{time_val}</td>\n"
            
        html_content += f"                    </tr>\n"
        
    html_content += """                </tbody>
            </table>
        </div>

        <div class="legend">
            <div class="legend-item">
                <div class="legend-color winner-color"></div>
                <span>Highest Precision@N Winner in Row</span>
            </div>
        </div>
    </div>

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
</html>
"""
    
    html_path = os.path.join(script_dir, 'NaN_HDBSCAN_benchmarks.html')
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
        
    print(f"Styled HTML report generated successfully with overall wins summary: {html_path}")

if __name__ == "__main__":
    main()
