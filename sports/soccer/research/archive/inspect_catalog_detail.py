"""
inspect_catalog_detail.py
"""
import json
import pandas as pd

with open("sports/soccer/data/competitions_catalog.json", 'r', encoding='utf-8') as f:
    data = json.load(f)

df = pd.DataFrame(data)
print(f"Total entries: {len(df)}")
print(f"Unique countries: {df['country'].nunique()}")
print(f"Unique competitions: {df['competition'].nunique()}")
print("\nTop 20 countries by competition count:")
print(df['country'].value_counts().head(20).to_string())

print("\nSample competitions:")
print(df[['country', 'competition', 'competition_slug']].head(20).to_string())
