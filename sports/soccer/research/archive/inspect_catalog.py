"""
inspect_catalog.py
"""
import json
import pandas as pd
from pathlib import Path

cat_json = Path("sports/soccer/data/competitions_catalog.json")
cat_csv = Path("sports/soccer/data/competitions_catalog.csv")
comp_list_csv = Path("sports/soccer/data/competition list.csv")

print("--- COMPETITIONS_CATALOG.JSON ---")
with open(cat_json, 'r', encoding='utf-8') as f:
    cat_data = json.load(f)

print("Type:", type(cat_data))
if isinstance(cat_data, list):
    print("Length:", len(cat_data))
    print("First item keys/sample:", cat_data[0])
elif isinstance(cat_data, dict):
    print("Keys count:", len(cat_data.keys()))
    sample_key = list(cat_data.keys())[0]
    print(f"Sample key: {sample_key} -> {cat_data[sample_key]}")

print("\n--- COMPETITION LIST.CSV ---")
df_comp_list = pd.read_csv(comp_list_csv)
print(df_comp_list.head(10).to_string())
print(f"Total rows in competition list.csv: {len(df_comp_list)}")
print("Columns:", list(df_comp_list.columns))
