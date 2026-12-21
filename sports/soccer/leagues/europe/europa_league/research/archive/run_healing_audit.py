"""
run_healing_audit.py
"""
import subprocess
import sys

cmd = [
    sys.executable,
    "sports/soccer/scripts/rescrape_missing_odds.py",
    "--audit",
    "--all",
    "--competition", "Europa League",
    "--csv", "sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv"
]
print("Running command:", " ".join(cmd))
res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
print("STDOUT:\n", res.stdout)
print("STDERR:\n", res.stderr)
