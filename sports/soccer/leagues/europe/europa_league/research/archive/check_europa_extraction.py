"""
check_europa_extraction.py
"""
import os
import time
from pathlib import Path

raw_p = Path("sports/soccer/leagues/europe/europa_league/data/europa_league_raw.csv")
clean_p = Path("sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv")

print("Raw file exists:", raw_p.exists())
if raw_p.exists():
    print("Raw mtime:", time.ctime(raw_p.stat().st_mtime))
    print("Raw size:", raw_p.stat().st_size)

print("Clean file exists:", clean_p.exists())
if clean_p.exists():
    print("Clean mtime:", time.ctime(clean_p.stat().st_mtime))
    print("Clean size:", clean_p.stat().st_size)
