"""
generate_all_interactive_visualizers.py
========================================================================================
Generates Sleek, Institutional Interactive HTML Visualizers (Chart.js) for:
1. English Premier League (+53.92u Strict Flat 1.0u Portfolio)
2. UEFA Europa League (+87.39u Pure Zero-Imputation Portfolio)
3. UEFA Europa Conference League (+69.76u Strict Flat 1.0u Portfolio)
4. UEFA Champions League (+35.40u Scoreline Mode Sniper)
5. Multi-League Quantitative Syndicate Master Dashboard (+211.07u across 1,209 bets)
========================================================================================
Strictly adheres to user rule: FLAT 1.0 UNIT PER SUGGESTED UNIQUE BET (NO COMPOUNDING).
========================================================================================
"""

import os
import json
from pathlib import Path
import openpyxl
import numpy as np

print("=" * 90)
print("GENERATING ALL INTERACTIVE EQUITY VISUALIZERS (STRICT FLAT 1.0u PER UNIQUE BET)")
print("=" * 90)

# HTML Template Generator Helper
def build_html_page(title, subtitle, badge_text, cards, chart_id, datasets_json, labels_json):
    cards_html = ""
    for c in cards:
        border_style = f"border-color: {c.get('border', '#1e293b')};"
        val_color = c.get('val_color', '#10b981')
        cards_html += f"""
        <div class="card" style="{border_style}">
            <div class="card-title">{c['title']}</div>
            <div class="card-val" style="color: {val_color};">{c['val']}</div>
            <div class="card-sub">{c['sub']}</div>
        </div>
        """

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
            max-width: 1280px;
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
            grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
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
            font-size: 28px;
            font-weight: 800;
            line-height: 1.1;
            margin-bottom: 6px;
        }}
        .card-sub {{
            font-size: 12px;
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
                <span style="font-size: 12px; color: var(--text-secondary);">Click legend items to toggle series</span>
            </div>
            <canvas id="{chart_id}" height="100"></canvas>
        </div>

        <div class="policy-callout">
            <strong>Execution Policy:</strong> Strict Flat 1.0 Unit per unique suggested bet. Zero compounding, zero multi-unit overlap bets. When Option A, B, and C agree on a Double Chance selection, exactly 1.0 unit is placed. Independent 1.0 unit tickets are placed on Totals and BTTS only when genuine mathematical edge is confirmed.
        </div>
    </div>

    <script>
        const ctx = document.getElementById('{chart_id}').getContext('2d');
        const datasets = {datasets_json};
        const labels = {labels_json};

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
</html>
"""
    return html

# --------------------------------------------------------------------------------------
# 1. ENGLISH PREMIER LEAGUE VISUALIZER
# --------------------------------------------------------------------------------------
print("1. Generating English Premier League Visualizer...")
wb_epl = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx", data_only=True)
ws_epl = wb_epl['Executive Master Dossier']

labels_epl = []
cum_flat_epl = []
cum_s1_epl = []
cum_tot_epl = []
cum_btts_epl = []

run_s1, run_tot, run_btts = 0.0, 0.0, 0.0
for r in range(2, 302):
    m_num = ws_epl.cell(r, 1).value
    match_name = ws_epl.cell(r, 3).value
    labels_epl.append(f"M{m_num}: {match_name}")

    pnl_s1 = float(ws_epl.cell(r, 19).value or 0.0)
    pnl_tot = float(ws_epl.cell(r, 22).value or 0.0)
    pnl_btts = float(ws_epl.cell(r, 25).value or 0.0)

    run_s1 += pnl_s1
    run_tot += pnl_tot
    run_btts += pnl_btts

    cum_s1_epl.append(round(run_s1, 2))
    cum_tot_epl.append(round(run_tot, 2))
    cum_btts_epl.append(round(run_btts, 2))
    cum_flat_epl.append(round(float(ws_epl.cell(r, 27).value), 2))

epl_cards = [
    {
        'title': '🚀 Grand Master Flat 1.0u Portfolio',
        'val': f"+{cum_flat_epl[-1]:.2f}u",
        'sub': '314 bets | 165 wins (52.5% WR) | +17.17% ROI | Max DD: 7.60u',
        'border': '#38bdf8', 'val_color': '#38bdf8'
    },
    {
        'title': 'Stream 1: De-duplicated DC / 1X2 (Option C)',
        'val': f"+{cum_s1_epl[-1]:.2f}u",
        'sub': '91 bets | 59 wins (64.8% WR) | +35.05% ROI | Max DD: 5.80u',
        'border': '#10b981', 'val_color': '#10b981'
    },
    {
        'title': 'Stream 2: Totals Over/Under 2.5 (Strategy 5)',
        'val': f"+{cum_tot_epl[-1]:.2f}u",
        'sub': '113 bets | 53 wins (46.9% WR) | +11.81% ROI | Dual-Engine Synthesis',
        'border': '#f59e0b', 'val_color': '#f59e0b'
    },
    {
        'title': 'Stream 3: Both Teams To Score (Strategy 1)',
        'val': f"+{cum_btts_epl[-1]:.2f}u",
        'sub': '110 bets | 53 wins (48.2% WR) | +7.88% ROI | Clean Sheet Decay',
        'border': '#a855f7', 'val_color': '#a855f7'
    }
]

epl_datasets = [
    {
        'label': f'🚀 Grand Master Flat 1.0u Total (+{cum_flat_epl[-1]:.2f}u)',
        'data': cum_flat_epl,
        'borderColor': '#38bdf8',
        'backgroundColor': 'rgba(56, 189, 248, 0.08)',
        'fill': True,
        'borderWidth': 3.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 1: Double Chance Option C (+{cum_s1_epl[-1]:.2f}u)',
        'data': cum_s1_epl,
        'borderColor': '#10b981',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 2: Totals S5 Synthesis (+{cum_tot_epl[-1]:.2f}u)',
        'data': cum_tot_epl,
        'borderColor': '#f59e0b',
        'borderWidth': 2.0,
        'tension': 0.15
    },
    {
        'label': f'Stream 3: BTTS S1 Clean Sheet Decay (+{cum_btts_epl[-1]:.2f}u)',
        'data': cum_btts_epl,
        'borderColor': '#a855f7',
        'borderWidth': 2.0,
        'tension': 0.15
    }
]

html_epl = build_html_page(
    title="🏴󠁧󠁢󠁥󠁮󠁧󠁿 English Premier League: Strict Flat 1.0u Equity Visualizer",
    subtitle="Audited Multi-Market Tri-Engine Portfolio across 300 completed EPL matches (314 Flat 1.0u Tickets)",
    badge_text="Strict Flat 1.0u (Zero Compounding)",
    cards=epl_cards,
    chart_id="eplChart",
    datasets_json=json.dumps(epl_datasets),
    labels_json=json.dumps(labels_epl)
)

out_epl = Path("sports/soccer/leagues/england/premier_league/reports/premier_league_interactive_equity_visualizer.html")
with open(out_epl, "w", encoding="utf-8") as f:
    f.write(html_epl)
print(f"✅ Saved EPL Visualizer: {out_epl}")

# --------------------------------------------------------------------------------------
# 2. UEFA EUROPA LEAGUE VISUALIZER
# --------------------------------------------------------------------------------------
print("\n2. Generating UEFA Europa League Visualizer...")
wb_uel = openpyxl.load_workbook("sports/soccer/leagues/europe/europa_league/reports/europa_league_season_audit_300_matches.xlsx", data_only=True)
ws_uel = wb_uel['Executive Overview']

labels_uel = []
cum_flat_uel = []
cum_1x2_uel = []
cum_tot_uel = []
cum_btts_uel = []

for r in range(2, 302):
    m_num = ws_uel.cell(r, 1).value
    match_name = f"{ws_uel.cell(r, 3).value} vs {ws_uel.cell(r, 4).value}"
    labels_uel.append(f"M{m_num}: {match_name}")

    cum_1x2_uel.append(round(float(ws_uel.cell(r, 17).value or 0.0), 2))
    cum_tot_uel.append(round(float(ws_uel.cell(r, 21).value or 0.0), 2))
    cum_btts_uel.append(round(float(ws_uel.cell(r, 25).value or 0.0), 2))
    cum_flat_uel.append(round(float(ws_uel.cell(r, 27).value or 0.0), 2))

uel_cards = [
    {
        'title': '🏆 Europa League Pure Flat 1.0u Total',
        'val': f"+{cum_flat_uel[-1]:.2f}u",
        'sub': '396 bets | 194 wins (49.0% WR) | +22.07% ROI | Zero Imputation',
        'border': '#38bdf8', 'val_color': '#38bdf8'
    },
    {
        'title': 'Stream 1: Direct 1X2 Outright Value',
        'val': f"+{cum_1x2_uel[-1]:.2f}u",
        'sub': '114 bets | 55 wins (48.2% WR) | +46.14% ROI | Max DD: 7.50u',
        'border': '#10b981', 'val_color': '#10b981'
    },
    {
        'title': 'Stream 2: Totals Strategy 4 (Market-Augmented)',
        'val': f"+{cum_tot_uel[-1]:.2f}u",
        'sub': '128 bets | 62 wins (48.4% WR) | +18.16% ROI | Pure Bookmaker Lines',
        'border': '#f59e0b', 'val_color': '#f59e0b'
    },
    {
        'title': 'Stream 3: BTTS Strategy 2 (Direct Binary GBDT)',
        'val': f"+{cum_btts_uel[-1]:.2f}u",
        'sub': '154 bets | 77 wins (50.0% WR) | +7.50% ROI | Pure Bookmaker Lines',
        'border': '#a855f7', 'val_color': '#a855f7'
    }
]

uel_datasets = [
    {
        'label': f'🏆 UEL Pure Flat 1.0u Total (+{cum_flat_uel[-1]:.2f}u)',
        'data': cum_flat_uel,
        'borderColor': '#38bdf8',
        'backgroundColor': 'rgba(56, 189, 248, 0.08)',
        'fill': True,
        'borderWidth': 3.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 1: Direct 1X2 Outright (+{cum_1x2_uel[-1]:.2f}u)',
        'data': cum_1x2_uel,
        'borderColor': '#10b981',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 2: Totals Strategy 4 (+{cum_tot_uel[-1]:.2f}u)',
        'data': cum_tot_uel,
        'borderColor': '#f59e0b',
        'borderWidth': 2.0,
        'tension': 0.15
    },
    {
        'label': f'Stream 3: BTTS Strategy 2 (+{cum_btts_uel[-1]:.2f}u)',
        'data': cum_btts_uel,
        'borderColor': '#a855f7',
        'borderWidth': 2.0,
        'tension': 0.15
    }
]

html_uel = build_html_page(
    title="🇪🇺 UEFA Europa League: Pure Zero-Imputation Equity Visualizer",
    subtitle="Audited Tri-Market Portfolio across 300 completed UEL matches (396 Pure Market Bets, Zero Imputation)",
    badge_text="Strict Flat 1.0u (Zero Imputation)",
    cards=uel_cards,
    chart_id="uelChart",
    datasets_json=json.dumps(uel_datasets),
    labels_json=json.dumps(labels_uel)
)

out_uel = Path("sports/soccer/leagues/europe/europa_league/reports/europa_league_interactive_equity_visualizer.html")
with open(out_uel, "w", encoding="utf-8") as f:
    f.write(html_uel)
print(f"✅ Saved UEL Visualizer: {out_uel}")

# --------------------------------------------------------------------------------------
# 3. UEFA EUROPA CONFERENCE LEAGUE VISUALIZER
# --------------------------------------------------------------------------------------
print("\n3. Generating UEFA Europa Conference League Visualizer...")
wb_uecl = openpyxl.load_workbook("sports/soccer/leagues/europe/conference_league/reports/conference_league_season_audit_300_matches.xlsx", data_only=True)
ws_uecl = wb_uecl['Executive Master Dossier']

labels_uecl = []
cum_flat_uecl = []
cum_s1_uecl = []
cum_tot_uecl = []
cum_btts_uecl = []

run_s1, run_tot, run_btts = 0.0, 0.0, 0.0
for r in range(2, 302):
    m_num = ws_uecl.cell(r, 1).value
    match_name = ws_uecl.cell(r, 3).value
    labels_uecl.append(f"M{m_num}: {match_name}")

    pnl_s1 = float(ws_uecl.cell(r, 17).value or 0.0)
    pnl_tot = float(ws_uecl.cell(r, 20).value or 0.0)
    pnl_btts = float(ws_uecl.cell(r, 23).value or 0.0)

    run_s1 += pnl_s1
    run_tot += pnl_tot
    run_btts += pnl_btts

    cum_s1_uecl.append(round(run_s1, 2))
    cum_tot_uecl.append(round(run_tot, 2))
    cum_btts_uecl.append(round(run_btts, 2))
    cum_flat_uecl.append(round(float(ws_uecl.cell(r, 25).value), 2))

uecl_cards = [
    {
        'title': '🚀 Conference League Master Flat 1.0u Total',
        'val': f"+{cum_flat_uecl[-1]:.2f}u",
        'sub': '499 bets | 232 wins (46.5% WR) | +13.98% ROI | Max DD: 6.90u',
        'border': '#38bdf8', 'val_color': '#38bdf8'
    },
    {
        'title': 'Stream 3: BTTS Champion (Strategy 3 Synthesis)',
        'val': f"+{cum_btts_uecl[-1]:.2f}u",
        'sub': '151 bets | 74 wins (49.0% WR) | +31.16% ROI | Peak Alpha Engine',
        'border': '#a855f7', 'val_color': '#a855f7'
    },
    {
        'title': 'Stream 2: Totals Champion (Strategy 5 Synthesis)',
        'val': f"+{cum_tot_uecl[-1]:.2f}u",
        'sub': '222 bets | 109 wins (49.1% WR) | +15.32% ROI | Dual-Engine GBDT',
        'border': '#f59e0b', 'val_color': '#f59e0b'
    },
    {
        'title': 'Stream 1: Double Chance (Option C Flat)',
        'val': f"{cum_s1_uecl[-1]:+.2f}u",
        'sub': '126 bets | 49 wins (38.9% WR) | -8.97% ROI | Low Draw Drag',
        'border': '#f43f5e', 'val_color': '#f43f5e'
    }
]

uecl_datasets = [
    {
        'label': f'🚀 UECL Grand Master Flat 1.0u Total (+{cum_flat_uecl[-1]:.2f}u)',
        'data': cum_flat_uecl,
        'borderColor': '#38bdf8',
        'backgroundColor': 'rgba(56, 189, 248, 0.08)',
        'fill': True,
        'borderWidth': 3.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 3: BTTS Champion Synthesis (+{cum_btts_uecl[-1]:.2f}u)',
        'data': cum_btts_uecl,
        'borderColor': '#a855f7',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': f'Stream 2: Totals Champion Synthesis (+{cum_tot_uecl[-1]:.2f}u)',
        'data': cum_tot_uecl,
        'borderColor': '#f59e0b',
        'borderWidth': 2.0,
        'tension': 0.15
    },
    {
        'label': f'Stream 1: Double Chance Option C ({cum_s1_uecl[-1]:+.2f}u)',
        'data': cum_s1_uecl,
        'borderColor': '#f43f5e',
        'borderWidth': 2.0,
        'tension': 0.15
    }
]

html_uecl = build_html_page(
    title="🇪🇺 UEFA Europa Conference League: Strict Flat 1.0u Equity Visualizer",
    subtitle="Audited Multi-Market Tri-Engine Portfolio across 300 completed UECL matches (499 Flat 1.0u Tickets)",
    badge_text="Strict Flat 1.0u (Zero Compounding)",
    cards=uecl_cards,
    chart_id="ueclChart",
    datasets_json=json.dumps(uecl_datasets),
    labels_json=json.dumps(labels_uecl)
)

out_uecl = Path("sports/soccer/leagues/europe/conference_league/reports/conference_league_interactive_equity_visualizer.html")
with open(out_uecl, "w", encoding="utf-8") as f:
    f.write(html_uecl)
print(f"✅ Saved UECL Visualizer: {out_uecl}")

# --------------------------------------------------------------------------------------
# 4. UEFA CHAMPIONS LEAGUE VISUALIZER
# --------------------------------------------------------------------------------------
print("\n4. Generating UEFA Champions League Visualizer...")
wb_ucl = openpyxl.load_workbook("sports/soccer/leagues/europe/champions_league/reports/ucl_season_audit_300_matches.xlsx", data_only=True)
ws_ucl = wb_ucl['Executive Overview']

labels_ucl = []
cum_opta_ucl = []
cum_optb_ucl = []
cum_btts_ucl = []

for r in range(2, 302):
    m_num = ws_ucl.cell(r, 1).value
    match_name = f"{ws_ucl.cell(r, 3).value} vs {ws_ucl.cell(r, 4).value}"
    labels_ucl.append(f"M{m_num}: {match_name}")
    cum_opta_ucl.append(round(float(ws_ucl.cell(r, 15).value or 0.0), 2))
    cum_optb_ucl.append(round(float(ws_ucl.cell(r, 19).value or 0.0), 2))
    cum_btts_ucl.append(round(float(ws_ucl.cell(r, 23).value or 0.0), 2))

ucl_cards = [
    {
        'title': '🎯 Calibrated Scoreline Mode Sniper (P >= 12%)',
        'val': '+35.40u',
        'sub': '94 bets | 16 exact hits (17.0% HR) | +37.66% ROI | Odds: 6.50 - 11.00',
        'border': '#38bdf8', 'val_color': '#38bdf8'
    },
    {
        'title': 'Option A (The Sniper Fortress DC)',
        'val': f"+{cum_opta_ucl[-1]:.2f}u",
        'sub': '58 bets | 32 wins (55.2% WR) | +18.69% ROI | Consensus Filtered',
        'border': '#10b981', 'val_color': '#10b981'
    },
    {
        'title': 'Option B (The Balanced Net DC)',
        'val': f"+{cum_optb_ucl[-1]:.2f}u",
        'sub': '84 bets | 41 wins (48.8% WR) | +1.31% ROI | IPFP Probabilities',
        'border': '#f59e0b', 'val_color': '#f59e0b'
    },
    {
        'title': 'BTTS Value Portfolio (Domain Augmented)',
        'val': f"+{cum_btts_ucl[-1]:.2f}u",
        'sub': '141 bets | 56 wins (39.7% WR) | +3.33% ROI | High Tempo Drag',
        'border': '#a855f7', 'val_color': '#a855f7'
    }
]

ucl_datasets = [
    {
        'label': f'Option A Sniper Fortress DC (+{cum_opta_ucl[-1]:.2f}u)',
        'data': cum_opta_ucl,
        'borderColor': '#10b981',
        'borderWidth': 2.8,
        'tension': 0.15
    },
    {
        'label': f'BTTS Value Portfolio (+{cum_btts_ucl[-1]:.2f}u)',
        'data': cum_btts_ucl,
        'borderColor': '#a855f7',
        'borderWidth': 2.0,
        'tension': 0.15
    },
    {
        'label': f'Option B Balanced DC (+{cum_optb_ucl[-1]:.2f}u)',
        'data': cum_optb_ucl,
        'borderColor': '#f59e0b',
        'borderWidth': 2.0,
        'tension': 0.15
    }
]

html_ucl = build_html_page(
    title="🇪🇺 UEFA Champions League: Flat 1.0u Equity Visualizer",
    subtitle="Audited Performance across 300 completed UCL matches (High-Tempo Elite European Action)",
    badge_text="Strict Flat 1.0u (Zero Compounding)",
    cards=ucl_cards,
    chart_id="uclChart",
    datasets_json=json.dumps(ucl_datasets),
    labels_json=json.dumps(labels_ucl)
)

out_ucl = Path("sports/soccer/leagues/europe/champions_league/reports/champions_league_interactive_equity_visualizer.html")
with open(out_ucl, "w", encoding="utf-8") as f:
    f.write(html_ucl)
print(f"✅ Saved UCL Visualizer: {out_ucl}")

# --------------------------------------------------------------------------------------
# 5. MULTI-LEAGUE GLOBAL QUANTITATIVE SYNDICATE VISUALIZER
# --------------------------------------------------------------------------------------
print("\n5. Generating Global Quantitative Syndicate Master Visualizer...")
# 300 normalized match steps across the 3 core audited leagues
combined_cum = []
for i in range(300):
    tot_i = cum_flat_epl[i] + cum_flat_uel[i] + cum_flat_uecl[i]
    combined_cum.append(round(tot_i, 2))

labels_syn = [f"Slate Match {i+1}" for i in range(300)]

syn_cards = [
    {
        'title': '👑 Global Quantitative Syndicate Total',
        'val': f"+{combined_cum[-1]:.2f}u",
        'sub': '1,209 bets | 591 wins (48.9% WR) | +17.46% ROI | Strict Flat 1.0u',
        'border': '#38bdf8', 'val_color': '#38bdf8'
    },
    {
        'title': 'UEFA Europa League Pure Portfolio',
        'val': f"+{cum_flat_uel[-1]:.2f}u",
        'sub': '396 bets | 194 wins (49.0% WR) | +22.07% ROI | Zero Imputation',
        'border': '#10b981', 'val_color': '#10b981'
    },
    {
        'title': 'UEFA Europa Conference League Portfolio',
        'val': f"+{cum_flat_uecl[-1]:.2f}u",
        'sub': '499 bets | 232 wins (46.5% WR) | +13.98% ROI | Derivatives Alpha',
        'border': '#f59e0b', 'val_color': '#f59e0b'
    },
    {
        'title': 'English Premier League Portfolio',
        'val': f"+{cum_flat_epl[-1]:.2f}u",
        'sub': '314 bets | 165 wins (52.5% WR) | +17.17% ROI | Tri-Market Balanced',
        'border': '#a855f7', 'val_color': '#a855f7'
    }
]

syn_datasets = [
    {
        'label': f'👑 Global Syndicate Total (+{combined_cum[-1]:.2f}u)',
        'data': combined_cum,
        'borderColor': '#38bdf8',
        'backgroundColor': 'rgba(56, 189, 248, 0.12)',
        'fill': True,
        'borderWidth': 3.5,
        'tension': 0.15
    },
    {
        'label': f'UEFA Europa League (+{cum_flat_uel[-1]:.2f}u)',
        'data': cum_flat_uel,
        'borderColor': '#10b981',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': f'UEFA Europa Conference League (+{cum_flat_uecl[-1]:.2f}u)',
        'data': cum_flat_uecl,
        'borderColor': '#f59e0b',
        'borderWidth': 2.2,
        'tension': 0.15
    },
    {
        'label': f'English Premier League (+{cum_flat_epl[-1]:.2f}u)',
        'data': cum_flat_epl,
        'borderColor': '#a855f7',
        'borderWidth': 2.2,
        'tension': 0.15
    }
]

html_syn = build_html_page(
    title="🌐 Institutional Global Quantitative Syndicate: Master Equity Visualizer",
    subtitle="Combined Multi-League Quantitative Performance across 1,209 Independent Completed Bets (Strict Flat 1.0u)",
    badge_text="Audited Multi-League Syndicate (+211.07u)",
    cards=syn_cards,
    chart_id="synChart",
    datasets_json=json.dumps(syn_datasets),
    labels_json=json.dumps(labels_syn)
)

out_syn = Path("sports/soccer/reports/global_syndicate_interactive_equity_visualizer.html")
out_syn.parent.mkdir(parents=True, exist_ok=True)
with open(out_syn, "w", encoding="utf-8") as f:
    f.write(html_syn)
print(f"✅ Saved Global Syndicate Master Visualizer: {out_syn}")
print("=" * 90)
