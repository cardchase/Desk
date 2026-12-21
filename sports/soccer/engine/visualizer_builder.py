"""
sports/soccer/engine/visualizer_builder.py
========================================================================================
Institutional Visualizer Builder:
Generates ultra-responsive, standalone Chart.js interactive HTML visualizers featuring:
1. Cumulative Equity Curve Trajectory
2. Underwater Drawdown Profile (Risk & Recovery Depth)
3. Summary KPI Cards
4. Audited Stream Performance Tables
========================================================================================
"""

import json
from pathlib import Path
import numpy as np

def build_interactive_visualizer_html(
    title: str,
    subtitle: str,
    badge_text: str,
    kpi_cards: list[dict],
    equity_datasets: list[dict],
    drawdown_datasets: list[dict],
    table_rows: list[dict],
    labels: list[str],
    policy_text: str,
    output_path: str | Path
) -> Path:
    """Generates and writes a standalone interactive HTML visualizer."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    cards_html = ""
    for c in kpi_cards:
        cards_html += f"""
        <div class="card" style="border-color: {c.get('color', '#38bdf8')};">
            <div class="card-title">{c['title']}</div>
            <div class="card-val" style="color: {c.get('color', '#38bdf8')};">{c['value']}</div>
            <div class="card-sub">{c.get('sub', '')}</div>
        </div>"""

    rows_html = ""
    for r in table_rows:
        style = f"background: {r.get('bg', 'transparent')};"
        if r.get("border_top"):
            style += f" border-top: 2px solid {r.get('border_top')};"
        if r.get("border_bottom"):
            style += f" border-bottom: 2px solid {r.get('border_bottom')};"
        
        name_style = f"color: {r.get('color', 'var(--text-primary)')}; font-weight: {r.get('weight', 'normal')};"
        rows_html += f"""
        <tr style="{style}">
            <td><strong style="{name_style}">{r['stream']}</strong></td>
            <td style="color: {r.get('strat_color', 'var(--text-secondary)')};">{r['engine']}</td>
            <td style="font-weight: {r.get('weight', 'normal')};">{r['bets']}</td>
            <td style="font-weight: {r.get('weight', 'normal')};">{r['wins']}</td>
            <td style="font-weight: {r.get('weight', 'normal')}; color: {r.get('sr_color', 'var(--emerald)')};">{r['sr']}</td>
            <td>{r['staked']}</td>
            <td style="font-weight: {r.get('weight', 'normal')}; color: {r.get('pnl_color', 'var(--emerald)')};">{r['pnl']}</td>
            <td style="font-weight: {r.get('weight', 'normal')}; color: {r.get('pnl_color', 'var(--emerald)')};">{r['roi']}</td>
            <td style="font-weight: {r.get('weight', 'normal')}; color: {r.get('dd_color', 'var(--text-secondary)')};">{r['dd']}</td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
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
            max-width: 1380px;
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
            grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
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
        .card:hover {{ transform: translateY(-2px); }}
        .card-title {{
            font-size: 11px;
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
            margin-bottom: 16px;
        }}
        .chart-header h3 {{
            margin: 0;
            font-size: 16px;
            color: #ffffff;
        }}
        .table-box {{
            background: var(--surface);
            border: 1px solid var(--surface-border);
            border-radius: 14px;
            padding: 24px;
            margin-bottom: 24px;
            overflow-x: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            text-align: left;
        }}
        th {{
            background: #1e293b;
            color: var(--text-secondary);
            font-weight: 600;
            padding: 10px 14px;
            border-bottom: 1px solid #334155;
            text-transform: uppercase;
            font-size: 11px;
            letter-spacing: 0.5px;
        }}
        td {{
            padding: 12px 14px;
            border-bottom: 1px solid #1e293b;
            color: var(--text-primary);
        }}
        tr:hover td {{ background: rgba(255, 255, 255, 0.02); }}
        .policy-callout {{
            background: rgba(56, 189, 248, 0.08);
            border: 1px solid rgba(56, 189, 248, 0.25);
            border-radius: 10px;
            padding: 14px 18px;
            font-size: 13px;
            color: #bae6fd;
            line-height: 1.5;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <div class="header-left">
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
            <div class="badge">{badge_text}</div>
        </div>

        <div class="grid">
            {cards_html}
        </div>

        <div class="chart-box">
            <div class="chart-header">
                <h3>📈 Cumulative Equity Curve (300 Matches Rolling Out-of-Sample)</h3>
                <span style="font-size: 12px; color: var(--text-secondary);">Click legend tags to toggle series</span>
            </div>
            <canvas id="equityChart" height="95"></canvas>
        </div>

        <div class="chart-box">
            <div class="chart-header">
                <h3>📉 Underwater Drawdown Profile (Units from Equity Peak)</h3>
                <span style="font-size: 12px; color: var(--text-secondary);">Dynamic Risk & Recovery Profiling</span>
            </div>
            <canvas id="drawdownChart" height="65"></canvas>
        </div>

        <div class="table-box">
            <h3 style="margin-top:0; margin-bottom: 16px; font-size: 16px;">⚖️ Performance Audit & Stream Breakdown</h3>
            <table>
                <thead>
                    <tr>
                        <th>Execution Stream</th>
                        <th>Quant Strategy Engine</th>
                        <th>Bets</th>
                        <th>Wins</th>
                        <th>Strike Rate</th>
                        <th>Staked</th>
                        <th>Net Profit</th>
                        <th>ROI %</th>
                        <th>Max Drawdown</th>
                    </tr>
                </thead>
                <tbody>
                    {rows_html}
                </tbody>
            </table>
        </div>

        <div class="policy-callout">
            {policy_text}
        </div>
    </div>

    <script>
        const labels = {json.dumps(labels)};
        
        // Equity Chart
        const ctxEq = document.getElementById('equityChart').getContext('2d');
        new Chart(ctxEq, {{
            type: 'line',
            data: {{
                labels: labels,
                datasets: {json.dumps(equity_datasets)}
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{
                        position: 'top',
                        labels: {{ color: '#cbd5e1', font: {{ size: 12, weight: 600 }}, padding: 14, usePointStyle: true }}
                    }},
                    tooltip: {{
                        backgroundColor: '#1e293b',
                        titleColor: '#f8fafc',
                        bodyColor: '#cbd5e1',
                        borderColor: '#334155',
                        borderWidth: 1,
                        padding: 10,
                        callbacks: {{
                            label: function(ctx) {{
                                return ctx.dataset.label + ': ' + (ctx.parsed.y >= 0 ? '+' : '') + ctx.parsed.y.toFixed(2) + 'u';
                            }}
                        }}
                    }}
                }},
                scales: {{
                    x: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', maxTicksLimit: 15 }} }},
                    y: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', callback: v => (v >= 0 ? '+' : '') + v + 'u' }} }}
                }}
            }}
        }});

        // Drawdown Chart
        const ctxDd = document.getElementById('drawdownChart').getContext('2d');
        new Chart(ctxDd, {{
            type: 'line',
            data: {{
                labels: labels,
                datasets: {json.dumps(drawdown_datasets)}
            }},
            options: {{
                responsive: true,
                interaction: {{ mode: 'index', intersect: false }},
                plugins: {{
                    legend: {{
                        position: 'top',
                        labels: {{ color: '#cbd5e1', font: {{ size: 12, weight: 600 }}, padding: 14, usePointStyle: true }}
                    }},
                    tooltip: {{
                        backgroundColor: '#1e293b',
                        titleColor: '#f8fafc',
                        bodyColor: '#cbd5e1',
                        borderColor: '#334155',
                        borderWidth: 1,
                        padding: 10,
                        callbacks: {{
                            label: function(ctx) {{
                                return ctx.dataset.label + ': ' + ctx.parsed.y.toFixed(2) + 'u';
                            }}
                        }}
                    }}
                }},
                scales: {{
                    x: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', maxTicksLimit: 15 }} }},
                    y: {{ grid: {{ color: '#1e293b' }}, ticks: {{ color: '#94a3b8', callback: v => v + 'u' }}, max: 0 }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html)
    return out_file
