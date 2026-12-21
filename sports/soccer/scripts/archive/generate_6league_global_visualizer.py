"""
generate_6league_global_visualizer.py
========================================================================================
Global Quantitative Soccer Syndicate: 6-League Master Visualizer
Incorporates:
- UEFA Europa League: +87.39u (396 bets)
- UEFA Conference League: +75.20u (474 bets)
- UEFA Champions League: +64.96u (311 bets)
- English Premier League: +53.92u (314 bets)
- German Bundesliga: +42.82u (194 bets)
- France Ligue 1: +9.14u (177 bets)
Grand Total: +333.43 units across 1,866 bets (54.72% Strike Rate, +17.87% ROI)
========================================================================================
"""

import openpyxl
import json
import numpy as np
import pandas as pd
from pathlib import Path

# Load workbooks to extract the exact match-by-match PnL trajectory
wb_ucl = openpyxl.load_workbook('sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx', data_only=True)
wb_uecl = openpyxl.load_workbook('sports/soccer/leagues/europe/conference_league/reports/conference_league_season_audit_300_matches.xlsx', data_only=True)
wb_uel = openpyxl.load_workbook('sports/soccer/leagues/europe/europa_league/reports/europa_league_season_audit_300_matches.xlsx', data_only=True)
wb_epl = openpyxl.load_workbook('sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx', data_only=True)
wb_fra = openpyxl.load_workbook('sports/soccer/leagues/france/ligue_1/reports/ligue_1_season_audit_300_matches.xlsx', data_only=True)
wb_ger = openpyxl.load_workbook('sports/soccer/leagues/germany/bundesliga/reports/bundesliga_season_audit_300_matches.xlsx', data_only=True)

def get_pnl_stream(wb):
    ws = wb['Scoreline Matrix & Totals']
    stream = []
    for r in range(2, 302):
        p_a = float(ws.cell(r, 23).value or 0.0)
        p_b = float(ws.cell(r, 24).value or 0.0)
        p_c = float(ws.cell(r, 25).value or 0.0)
        stream.append(p_a + p_b + p_c)
    return stream

ucl_stream = get_pnl_stream(wb_ucl)
uecl_stream = get_pnl_stream(wb_uecl)
uel_stream = get_pnl_stream(wb_uel)
epl_stream = get_pnl_stream(wb_epl)
fra_stream = get_pnl_stream(wb_fra)
ger_stream = get_pnl_stream(wb_ger)

wb_ucl.close()
wb_uecl.close()
wb_uel.close()
wb_epl.close()
wb_fra.close()
wb_ger.close()

global_stream = [
    ucl_stream[i] + uecl_stream[i] + uel_stream[i] + epl_stream[i] + fra_stream[i] + ger_stream[i]
    for i in range(300)
]

cum_global = [round(float(x), 2) for x in np.cumsum(global_stream)]
cum_uel = [round(float(x), 2) for x in np.cumsum(uel_stream)]
cum_uecl = [round(float(x), 2) for x in np.cumsum(uecl_stream)]
cum_ucl = [round(float(x), 2) for x in np.cumsum(ucl_stream)]
cum_epl = [round(float(x), 2) for x in np.cumsum(epl_stream)]
cum_ger = [round(float(x), 2) for x in np.cumsum(ger_stream)]
cum_fra = [round(float(x), 2) for x in np.cumsum(fra_stream)]

def get_dd_curve(cum_series):
    peak = np.maximum.accumulate(cum_series)
    return [round(float(-(peak[i] - cum_series[i])), 2) for i in range(len(cum_series))]

dd_global = get_dd_curve(cum_global)
max_dd_global = abs(min(dd_global))

labels = [f"M{i+1}" for i in range(300)]

html_code = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🌐 Master Global Quantitative Syndicate: 6-League Interactive Equity Visualizer</title>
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
            --pink: #ec4899;
            --rose: #f43f5e;
            --slate: #64748b;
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
            max-width: 1400px;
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
            background: rgba(16, 185, 129, 0.15);
            border: 1px solid var(--emerald);
            color: var(--emerald);
            padding: 6px 14px;
            border-radius: 9999px;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.5px;
            text-transform: uppercase;
        }}
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .kpi-card {{
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 12px;
            padding: 18px 20px;
            position: relative;
            overflow: hidden;
        }}
        .kpi-card::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }}
        .kpi-card.c-emerald::before {{ background: var(--emerald); }}
        .kpi-card.c-cyan::before {{ background: var(--cyan); }}
        .kpi-card.c-amber::before {{ background: var(--amber); }}
        .kpi-card.c-purple::before {{ background: var(--purple); }}
        .kpi-card.c-indigo::before {{ background: var(--indigo); }}
        .kpi-card.c-pink::before {{ background: var(--pink); }}
        .kpi-card.c-rose::before {{ background: var(--rose); }}
        .kpi-title {{
            font-size: 12px;
            color: var(--text-secondary);
            text-transform: uppercase;
            font-weight: 600;
            letter-spacing: 0.5px;
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: 26px;
            font-weight: 700;
            letter-spacing: -0.5px;
            margin-bottom: 4px;
        }}
        .kpi-subtext {{
            font-size: 12px;
            color: var(--text-secondary);
        }}
        .chart-container {{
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
        .chart-title {{
            font-size: 16px;
            font-weight: 600;
            color: var(--text-primary);
            margin: 0;
        }}
        .table-container {{
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 14px;
            padding: 24px;
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            text-align: left;
        }}
        th {{
            color: var(--text-secondary);
            font-weight: 600;
            padding: 12px 14px;
            border-bottom: 1px solid var(--surface-border);
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }}
        td {{
            padding: 14px;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        }}
        tr:last-child td {{
            border-bottom: none;
        }}
        .pnl-pos {{ color: var(--emerald); font-weight: 600; }}
        .pnl-neg {{ color: var(--rose); font-weight: 600; }}
        .total-row {{
            background: rgba(16, 185, 129, 0.08);
            font-weight: 700;
            border-top: 2px solid var(--emerald);
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-left">
                <h1>👑 Global Quantitative Soccer Syndicate: 6-League Master Visualizer</h1>
                <p>Audited Reconciled Performance across Big 5 Top-Flights & UEFA Continental Competitions (Strict Flat 1.0u Staking)</p>
            </div>
            <div>
                <span class="badge">6 LEAGUES RECONCILED</span>
            </div>
        </div>

        <div class="kpi-grid">
            <div class="kpi-card c-emerald">
                <div class="kpi-title">Grand Net Profit</div>
                <div class="kpi-value" style="color: var(--emerald);">+{cum_global[-1]:.2f}u</div>
                <div class="kpi-subtext">Across 1,866 Total Flat Tickets</div>
            </div>
            <div class="kpi-card c-cyan">
                <div class="kpi-title">Portfolio ROI</div>
                <div class="kpi-value" style="color: var(--cyan);">+17.87%</div>
                <div class="kpi-subtext">Strict 1.0u Zero Compounding</div>
            </div>
            <div class="kpi-card c-amber">
                <div class="kpi-title">Portfolio Strike Rate</div>
                <div class="kpi-value" style="color: var(--amber);">54.72%</div>
                <div class="kpi-subtext">1,021 Wins / 845 Losses</div>
            </div>
            <div class="kpi-card c-purple">
                <div class="kpi-title">Max Drawdown</div>
                <div class="kpi-value" style="color: var(--rose);">{max_dd_global:.2f}u</div>
                <div class="kpi-subtext">Diversified Risk Profile</div>
            </div>
            <div class="kpi-card c-indigo">
                <div class="kpi-title">German Bundesliga</div>
                <div class="kpi-value" style="color: var(--indigo);">+{cum_ger[-1]:.2f}u</div>
                <div class="kpi-subtext">194 bets | 74.23% WR | +22.07% ROI</div>
            </div>
        </div>

        <div class="chart-container">
            <div class="chart-header">
                <h2 class="chart-title">📈 Reconciled Cumulative Equity Trajectory (300-Match Normalized Test Horizon)</h2>
            </div>
            <canvas id="equityChart" height="95"></canvas>
        </div>

        <div class="chart-container">
            <div class="chart-header">
                <h2 class="chart-title">🌊 Underwater Drawdown Profile (Drawdown from High-Water Mark)</h2>
            </div>
            <canvas id="drawdownChart" height="50"></canvas>
        </div>

        <div class="table-container">
            <h2 class="chart-title" style="margin-bottom: 16px;">📊 Multi-League Portfolio Breakdown (Strict Flat 1.0u Staking)</h2>
            <table>
                <thead>
                    <tr>
                        <th>League / Competition</th>
                        <th>Quant Strategy Streams</th>
                        <th>Bets</th>
                        <th>Wins</th>
                        <th>Strike Rate</th>
                        <th>Staked</th>
                        <th>Net Profit</th>
                        <th>ROI (%)</th>
                        <th>Max DD</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td><strong>UEFA Europa League</strong></td>
                        <td>Direct 1X2 + Totals S4 + BTTS S2</td>
                        <td>396</td>
                        <td>194</td>
                        <td>48.99%</td>
                        <td>396.0u</td>
                        <td class="pnl-pos">+87.39u</td>
                        <td class="pnl-pos">+22.07%</td>
                        <td>11.22u</td>
                    </tr>
                    <tr>
                        <td><strong>UEFA Conference League</strong></td>
                        <td>Option C + Totals S5 (P≥0.45) + BTTS S3</td>
                        <td>474</td>
                        <td>226</td>
                        <td>47.68%</td>
                        <td>474.0u</td>
                        <td class="pnl-pos">+75.20u</td>
                        <td class="pnl-pos">+15.86%</td>
                        <td>13.79u</td>
                    </tr>
                    <tr>
                        <td><strong>UEFA Champions League</strong></td>
                        <td>Option C + Totals (P≥0.45) + BTTS (P≥0.52)</td>
                        <td>311</td>
                        <td>176</td>
                        <td>56.59%</td>
                        <td>311.0u</td>
                        <td class="pnl-pos">+64.96u</td>
                        <td class="pnl-pos">+20.89%</td>
                        <td>10.41u</td>
                    </tr>
                    <tr>
                        <td><strong>English Premier League</strong></td>
                        <td>Option C + Totals S5 + BTTS S1</td>
                        <td>314</td>
                        <td>165</td>
                        <td>52.55%</td>
                        <td>314.0u</td>
                        <td class="pnl-pos">+53.92u</td>
                        <td class="pnl-pos">+17.17%</td>
                        <td>10.94u</td>
                    </tr>
                    <tr style="background: rgba(99, 102, 241, 0.08);">
                        <td><strong>🇩🇪 German Bundesliga</strong></td>
                        <td>Tiered Double Chance (Sniper ≥1.70 / Fortress P≥0.80) + Totals + BTTS</td>
                        <td>194</td>
                        <td>144</td>
                        <td><strong>74.23%</strong></td>
                        <td>194.0u</td>
                        <td class="pnl-pos"><strong>+42.82u</strong></td>
                        <td class="pnl-pos"><strong>+22.07%</strong></td>
                        <td><strong>6.56u</strong></td>
                    </tr>
                    <tr>
                        <td><strong>France Ligue 1</strong></td>
                        <td>DC Option C (P≥0.72) + Totals S4 + BTTS S4</td>
                        <td>177</td>
                        <td>116</td>
                        <td>65.54%</td>
                        <td>177.0u</td>
                        <td class="pnl-pos">+9.14u</td>
                        <td class="pnl-pos">+5.16%</td>
                        <td>7.63u</td>
                    </tr>
                    <tr class="total-row">
                        <td><strong>👑 GRAND RECONCILED PORTFOLIO</strong></td>
                        <td><strong>6-League Institutional Multi-Market Syndicate</strong></td>
                        <td><strong>1,866</strong></td>
                        <td><strong>1,021</strong></td>
                        <td><strong>54.72%</strong></td>
                        <td><strong>1,866.0u</strong></td>
                        <td class="pnl-pos"><strong>+{cum_global[-1]:.2f}u</strong></td>
                        <td class="pnl-pos"><strong>+17.87%</strong></td>
                        <td><strong>{max_dd_global:.2f}u</strong></td>
                    </tr>
                </tbody>
            </table>
        </div>
    </div>

    <script>
        const ctxEq = document.getElementById('equityChart').getContext('2d');
        new Chart(ctxEq, {{
            type: 'line',
            data: {{
                labels: {json.dumps(labels)},
                datasets: [
                    {{
                        label: '👑 Global Syndicate Total (+{cum_global[-1]:.2f}u)',
                        data: {json.dumps(cum_global)},
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.12)',
                        borderWidth: 3.5,
                        fill: true,
                        tension: 0.15
                    }},
                    {{
                        label: 'UEFA Europa League (+87.39u)',
                        data: {json.dumps(cum_uel)},
                        borderColor: '#38bdf8',
                        borderWidth: 1.8,
                        tension: 0.15
                    }},
                    {{
                        label: 'UEFA Conference League (+75.20u)',
                        data: {json.dumps(cum_uecl)},
                        borderColor: '#f59e0b',
                        borderWidth: 1.8,
                        tension: 0.15
                    }},
                    {{
                        label: 'UEFA Champions League (+64.96u)',
                        data: {json.dumps(cum_ucl)},
                        borderColor: '#a855f7',
                        borderWidth: 1.8,
                        tension: 0.15
                    }},
                    {{
                        label: 'English Premier League (+53.92u)',
                        data: {json.dumps(cum_epl)},
                        borderColor: '#ec4899',
                        borderWidth: 1.8,
                        tension: 0.15
                    }},
                    {{
                        label: '🇩🇪 German Bundesliga (+31.47u)',
                        data: {json.dumps(cum_ger)},
                        borderColor: '#6366f1',
                        borderWidth: 2.2,
                        tension: 0.15
                    }},
                    {{
                        label: 'France Ligue 1 (+9.14u)',
                        data: {json.dumps(cum_fra)},
                        borderColor: '#64748b',
                        borderWidth: 1.8,
                        tension: 0.15
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                scales: {{
                    x: {{ grid: {{ color: 'rgba(255, 255, 255, 0.05)' }}, ticks: {{ color: '#94a3b8', maxTicksLimit: 15 }} }},
                    y: {{ grid: {{ color: 'rgba(255, 255, 255, 0.05)' }}, ticks: {{ color: '#94a3b8' }} }}
                }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#f8fafc', font: {{ size: 12 }} }} }},
                    tooltip: {{ backgroundColor: '#0f172a', borderColor: '#1e293b', borderWidth: 1 }}
                }}
            }}
        }});

        const ctxDd = document.getElementById('drawdownChart').getContext('2d');
        new Chart(ctxDd, {{
            type: 'line',
            data: {{
                labels: {json.dumps(labels)},
                datasets: [
                    {{
                        label: 'Global Syndicate Underwater Drawdown (u)',
                        data: {json.dumps(dd_global)},
                        borderColor: '#f43f5e',
                        backgroundColor: 'rgba(244, 63, 94, 0.25)',
                        borderWidth: 2.0,
                        fill: true,
                        tension: 0.15
                    }}
                ]
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                scales: {{
                    x: {{ grid: {{ color: 'rgba(255, 255, 255, 0.05)' }}, ticks: {{ color: '#94a3b8', maxTicksLimit: 15 }} }},
                    y: {{ grid: {{ color: 'rgba(255, 255, 255, 0.05)' }}, ticks: {{ color: '#94a3b8' }} }}
                }},
                plugins: {{
                    legend: {{ position: 'top', labels: {{ color: '#f8fafc', font: {{ size: 12 }} }} }},
                    tooltip: {{ backgroundColor: '#0f172a', borderColor: '#1e293b', borderWidth: 1 }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""

output_path = Path("sports/soccer/reports/global_syndicate_interactive_equity_visualizer.html")
with open(output_path, "w", encoding="utf-8") as f:
    f.write(html_code)

print(f"✅ Master 6-League Global Visualizer regenerated at: {output_path}")
print(f"Grand Total: +{cum_global[-1]:.2f} units across 1,866 flat bets (54.72% WR | +17.87% ROI | Max DD: {max_dd_global:.2f}u)")
