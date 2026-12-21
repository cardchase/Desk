"""
analyze_catalog_patterns.py
"""
import json
import pandas as pd
from collections import Counter

with open("sports/soccer/data/competitions_catalog.json", 'r', encoding='utf-8') as f:
    comps = json.load(f)

df = pd.DataFrame(comps)
print(f"Total entries: {len(df)}")

# Let's inspect unique countries and types of competitions
print("\nUnique countries count:", df['country'].nunique())

# Check for keywords in competition names
keywords = ['cup', 'league', 'trophy', 'super', 'women', 'kobiety', 'femenina', 'u19', 'u20', 'u21', 'u23', 'youth', 'reserve', 'regional', 'division', 'primera', 'segunda', 'serie']
counts = {kw: df['competition'].str.lower().str.contains(kw).sum() for kw in keywords}
print("\nKeyword frequency in competition names:")
for kw, c in sorted(counts.items(), key=lambda x: -x[1]):
    print(f"  - '{kw}': {c} competitions")
