"""
check_breakdown_cols.py
"""
import pandas as pd

df = pd.read_csv("sports/soccer/leagues/europe/europa_league/research/uel_quad_synthesis_breakdown.csv")
print("Columns:", list(df.columns))
