"""
update_global_visualizer.py
Updates global_syndicate_interactive_equity_visualizer.html to 4 leagues.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import openpyxl

VISUALIZER_PATH = Path("sports/soccer/reports/global_syndicate_interactive_equity_visualizer.html")

with open(VISUALIZER_PATH, 'r', encoding='utf-8') as f:
    content = f.read()

start_idx = content.find('const datasets = [') + len('const datasets = ')
end_idx = content.find('];\n        const labels =', start_idx) + 1
datasets = json.loads(content[start_idx:end_idx])

uel_data = [d['data'] for d in datasets if 'Europa League' in d['label'] and 'Conference' not in d['label']][0]
uecl_data = [d['data'] for d in datasets if 'Conference' in d['label']][0]
epl_data = [d['data'] for d in datasets if 'Premier League' in d['label']][0]

wb = openpyxl.load_workbook('sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx', data_only=True)
ws1 = wb['Executive Master Dossier']
ucl_match_pnls = [float(ws1.cell(r, 24).value or 0.0) for r in range(2, 302)]
wb.close()

ucl_cum = [round(float(x), 2) for x in np.cumsum(ucl_match_pnls)]
global_cum = [round(uel_data[i] + uecl_data[i] + epl_data[i] + ucl_cum[i], 2) for i in range(300)]

new_datasets = [
    {
        'label': '👑 Global Syndicate Total (+244.36u)',
        'data': global_cum,
        'borderColor': '#38bdf8',
        'backgroundColor': 'rgba(56, 189, 248, 0.12)',
        'fill': True,
        'borderWidth': 3.5,
        'tension': 0.15
    },
    {
        'label': 'UEFA Europa League (+87.39u)',
        'data': uel_data,
        'borderColor': '#10b981',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': 'UEFA Europa Conference League (+69.76u)',
        'data': uecl_data,
        'borderColor': '#f59e0b',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': 'English Premier League (+53.92u)',
        'data': epl_data,
        'borderColor': '#a855f7',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': 'UEFA Champions League (+33.29u)',
        'data': ucl_cum,
        'borderColor': '#6366f1',
        'borderWidth': 2.2,
        'tension': 0.15
    }
]

labels = [f"Slate Match {i+1}" for i in range(300)]

html_template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🌐 Institutional Global Quantitative Syndicate: Master Equity Visualizer</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        :root {{
            --bg: #070b14;
            --surface: #0f172a;
            --surface-border: #1e293b;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --cyan: #38bdf8;
            --emerald: #10b981;
            --amber: #f59e0b;
            --purple: #a855f7;
            --indigo: #6366f1;
            --rose: #f43f5e;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text-primary);
            margin: 0;
            padding: 24px;
        }}
        .container {{
            max-width: 1360px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid var(--surface-border);
            border-radius: 14px;
            padding: 24px 28px;
            margin-bottom: 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }}
        .header-left h1 {{
            margin: 0 0 6px 0;
            font-size: 24px;
            font-weight: 700;
            letter-spacing: -0.5px;
            color: #ffffff;
        }}
        .header-left p {{
            margin: 0;
            color: var(--text-secondary);
            font-size: 14px;
        }}
        .badge {{
            display: inline-block;
            background: rgba(56, 189, 248, 0.12);
            color: var(--cyan);
            border: 1px solid rgba(56, 189, 248, 0.3);
            padding: 6px 14px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .card {{
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 12px;
            padding: 20px;
            transition: transform 0.15s ease, border-color 0.15s ease;
        }}
        .card:hover {{
            transform: translateY(-2px);
        }}
        .card-title {{
            font-size: 12px;
            color: var(--text-secondary);
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.6px;
            margin-bottom: 8px;
        }}
        .card-val {{
            font-size: 26px;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 6px;
        }}
        .card-sub {{
            font-size: 11px;
            color: var(--text-secondary);
            line-height: 1.4;
        }}
        .chart-box {{
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 24px;
        }}
        .chart-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
        }}
        .chart-header h3 {{
            margin: 0;
            font-size: 16px;
            color: #ffffff;
        }}
        .policy-callout {{
            background: rgba(16, 185, 129, 0.08);
            border: 1px solid rgba(16, 185, 129, 0.25);
            border-radius: 10px;
            padding: 14px 18px;
            font-size: 13px;
            color: #a7f3d0;
            line-height: 1.5;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-left">
                <h1>🌐 Institutional Global Quantitative Syndicate: Master Equity Visualizer</h1>
                <p>Combined Multi-League Quantitative Performance across 1,698 Independent Completed Bets (Strict Flat 1.0u)</p>
            </div>
            <div class="badge">Audited 4-League Syndicate (+244.36u)</div>
        </div>

        <div class="grid">
            
        <div class="card" style="border-color: #38bdf8;">
            <div class="card-title">👑 Global Quantitative Syndicate Total</div>
            <div class="card-val" style="color: #38bdf8;">+244.36u</div>
            <div class="card-sub">1,698 bets | 817 wins (48.12% WR) | +14.39% ROI | Strict Flat 1.0u</div>
        </div>
        
        <div class="card" style="border-color: #10b981;">
            <div class="card-title">UEFA Europa League Pure Portfolio</div>
            <div class="card-val" style="color: #10b981;">+87.39u</div>
            <div class="card-sub">396 bets | 194 wins (48.99% WR) | +22.07% ROI | Zero Imputation</div>
        </div>
        
        <div class="card" style="border-color: #f59e0b;">
            <div class="card-title">UEFA Europa Conference League Portfolio</div>
            <div class="card-val" style="color: #f59e0b;">+69.76u</div>
            <div class="card-sub">499 bets | 232 wins (46.49% WR) | +13.98% ROI | Derivatives Alpha</div>
        </div>
        
        <div class="card" style="border-color: #a855f7;">
            <div class="card-title">English Premier League Portfolio</div>
            <div class="card-val" style="color: #a855f7;">+53.92u</div>
            <div class="card-sub">314 bets | 165 wins (52.55% WR) | +17.17% ROI | Tri-Market Balanced</div>
        </div>

        <div class="card" style="border-color: #6366f1;">
            <div class="card-title">UEFA Champions League Portfolio</div>
            <div class="card-val" style="color: #6366f1;">+33.29u</div>
            <div class="card-sub">489 bets | 226 wins (46.22% WR) | +6.81% ROI | Law 8 Consensus</div>
        </div>
        
        </div>

        <div class="chart-box">
            <div class="chart-header">
                <h3>📈 Cumulative Equity Curve (300 Matches Rolling Out-of-Sample)</h3>
                <span style="font-size: 12px; color: var(--text-secondary);">Click legend items to toggle series</span>
            </div>
            <canvas id="synChart" height="100"></canvas>
        </div>

        <div class="policy-callout">
            <strong>Execution Policy:</strong> Strict Flat 1.0 Unit per unique suggested bet. Zero compounding, zero multi-unit overlap bets. When Option A, B, and C agree on a Double Chance selection, exactly 1.0 unit is placed. Independent 1.0 unit tickets are placed on Totals and BTTS only when genuine mathematical edge is confirmed. Unquoted derivative markets are strictly logged as PASS (0 stake, 0 PnL).
        </div>
    </div>

    <script>
        const ctx = document.getElementById('synChart').getContext('2d');
        const datasets = {json.dumps(new_datasets)};
        const labels = {json.dumps(labels)};

        new Chart(ctx, {{
            type: 'line',
            data: {{
                labels: labels,
                datasets: datasets
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: true,
                interaction: {{
                    mode: 'index',
                    intersect: false
                }},
                plugins: {{
                    legend: {{
                        position: 'top',
                        labels: {{
                            color: '#cbd5e1',
                            font: {{ size: 12, weight: 600 }},
                            padding: 18,
                            usePointStyle: true,
                            boxWidth: 8
                        }}
                    }},
                    tooltip: {{
                        backgroundColor: '#1e293b',
                        titleColor: '#f8fafc',
                        bodyColor: '#cbd5e1',
                        borderColor: '#334155',
                        borderWidth: 1,
                        padding: 12,
                        callbacks: {{
                            label: function(context) {{
                                return context.dataset.label + ': ' + (context.parsed.y >= 0 ? '+' : '') + context.parsed.y.toFixed(2) + 'u';
                            }}
                        }}
                    }}
                }},
                scales: {{
                    x: {{
                        grid: {{ color: '#1e293b' }},
                        ticks: {{ color: '#94a3b8', maxTicksLimit: 15 }}
                    }},
                    y: {{
                        grid: {{ color: '#1e293b' }},
                        ticks: {{
                            color: '#94a3b8',
                            callback: function(v) {{ return (v >= 0 ? '+' : '') + v + 'u'; }}
                        }}
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

with open(VISUALIZER_PATH, 'w', encoding='utf-8') as f:
    f.write(html_template)

print("✅ Successfully updated Global Syndicate Equity Visualizer with 4 Leagues (+244.36u across 1,698 bets)!")
