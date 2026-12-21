import json, numpy as np, pandas as pd
from pathlib import Path
import sys
sys.path.insert(0, "d:/Project/Desk")
from sports.soccer.engine.visualizer_builder import build_interactive_visualizer_html

rdir = Path("d:/Project/Desk/sports/soccer/leagues/japan/j2_league/reports")
df_t = pd.read_csv("d:/Project/Desk/sports/soccer/leagues/japan/j2_league/data/test_slate_300.csv")
bets = pd.read_csv(rdir / "j2_league_actionable_bets.csv")
s = json.loads((rdir / "j2_league_champion_v3_summary.json").read_text())

pnls = np.zeros(len(df_t))
for _, b in bets.iterrows():
    m = (df_t["Date_Clean"].astype(str).str[:10] == str(b["Date"])[:10]) & ((df_t["HomeTeam"] + " vs " + df_t["AwayTeam"]) == b["Match"])
    if m.any():
        pnls[m.idxmax()] += float(b["PnL"])
cum = np.cumsum(pnls)
dd = cum - np.maximum.accumulate(np.insert(cum, 0, 0.0))[1:]
labels = [f"M{i+1}: {str(r.Date_Clean)[:10]} {r.HomeTeam} v {r.AwayTeam}" for i, r in df_t.iterrows()]
te, st_t, st_b = s["test_300"], s["test_300_totals"], s["test_300_btts"]
sub = "Japan J2 League Champion v3: High-SR Sniper Dual-Specialist (Totals 66.7% SR + BTTS 60.0% SR | 70.7% SR across 1,200 OOS) | Flat 1.0u"
build_interactive_visualizer_html(
    title="Japan J2 League — Dual-Specialist Champion v3 (300-Match Audit)",
    subtitle=sub,
    badge_text=f"CHAMPION v3: {te['net_profit']:+.2f}u ({te['roi']:+.2f}% ROI) | SR {te['strike_rate']:.1f}% | DD {te['max_drawdown']:.2f}u",
    kpi_cards=[
        {"title": "Active Dual Net Profit", "value": f"{te['net_profit']:+.2f}u", "sub": f"{te['bets']} bets | {te['strike_rate']:.1f}% Win Rate", "color": "#10b981"},
        {"title": "Active Dual ROI", "value": f"{te['roi']:+.2f}%", "sub": f"Worst Dip (Max DD): {te['max_drawdown']:.2f}u", "color": "#38bdf8"},
        {"title": "Totals Sniper v3", "value": f"{st_t['net_profit']:+.2f}u ({st_t['roi']:+.1f}%)", "sub": f"{st_t['bets']}b | {st_t['strike_rate']:.1f}% SR | DD {st_t['max_drawdown']:.1f}u", "color": "#f59e0b"},
        {"title": "BTTS Sniper v2", "value": f"{st_b['net_profit']:+.2f}u ({st_b['roi']:+.1f}%)", "sub": f"{st_b['bets']}b | {st_b['strike_rate']:.1f}% SR | DD {st_b['max_drawdown']:.1f}u", "color": "#a855f7"},
    ],
    equity_datasets=[{"label": f"Champion v3 Active Dual ({te['net_profit']:+.2f}u)", "data": [round(float(x), 2) for x in cum], "borderColor": "#10b981", "backgroundColor": "rgba(16,185,129,0.12)", "borderWidth": 2.8, "tension": 0.15, "fill": True}],
    drawdown_datasets=[{"label": "Champion v3 Drawdown", "data": [round(float(x), 2) for x in dd], "borderColor": "#ef4444", "backgroundColor": "rgba(239,68,68,0.14)", "borderWidth": 2.0, "fill": True}],
    table_rows=[
        {"stream": "Totals Sniper v3", "engine": "K4_Tot_J2_v3 (p>=0.52, EV[1.04,1.12], Odd<=2.10)", "bets": st_t["bets"], "wins": st_t["wins"], "sr": f"{st_t['strike_rate']:.2f}%", "staked": f"{st_t['bets']:.1f}u", "pnl": f"{st_t['net_profit']:+.2f}u", "roi": f"{st_t['roi']:+.2f}%", "dd": f"{st_t['max_drawdown']:.2f}u", "color": "#f59e0b", "pnl_color": "#10b981"},
        {"stream": "BTTS Sniper v2", "engine": "K4_BTTS_J2_v2 (p>=0.50, EV[1.05,1.15], Odd<=2.40)", "bets": st_b["bets"], "wins": st_b["wins"], "sr": f"{st_b['strike_rate']:.2f}%", "staked": f"{st_b['bets']:.1f}u", "pnl": f"{st_b['net_profit']:+.2f}u", "roi": f"{st_b['roi']:+.2f}%", "dd": f"{st_b['max_drawdown']:.2f}u", "color": "#a855f7", "pnl_color": "#10b981"},
        {"stream": "ACTIVE DUAL TOTAL", "engine": "Japan J2 Champion v3 | Flat 1.0u", "bets": te["bets"], "wins": te["wins"], "sr": f"{te['strike_rate']:.2f}%", "staked": f"{te['bets']:.1f}u", "pnl": f"{te['net_profit']:+.2f}u", "roi": f"{te['roi']:+.2f}%", "dd": f"{te['max_drawdown']:.2f}u", "color": "#10b981", "weight": "bold", "pnl_color": "#10b981"},
    ],
    labels=labels, policy_text=f"Flat 1.0u | Odds >= 1.50 | {sub}",
    output_path=rdir / "j2_league_interactive_equity_visualizer.html",
)
print("✅ Synced j2_league_interactive_equity_visualizer.html to Champion v3!")
