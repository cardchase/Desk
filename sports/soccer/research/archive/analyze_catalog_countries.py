import json
from collections import Counter

with open('sports/soccer/data/competitions_catalog.json', 'r', encoding='utf-8') as f:
    comps = json.load(f)

print(f"Total competitions: {len(comps)}")
country_counts = Counter(c.get('country', '') for c in comps)
print("Top 20 countries by competition count:")
for c, cnt in country_counts.most_common(20):
    print(f"  {c:<20}: {cnt}")
