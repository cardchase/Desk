import json

with open('sports/soccer/data/competitions_catalog.json', 'r', encoding='utf-8') as f:
    comps = json.load(f)

# Using our exact logic
from test_canonical_classifier import CANONICAL_TIER1_LEAGUES, CANONICAL_TIER2_LEAGUES, CONTINENTAL_MARQUEE

tier1_found = []
tier2_found = []
cont_found = []

for c in comps:
    country = c.get('country', '').strip().lower()
    comp_name = c.get('competition', '').strip()
    comp_l = comp_name.lower()
    slug = c.get('competition_slug', '').lower()

    if country in ['europe', 'world', 'south america'] and any(m in comp_l for m in CONTINENTAL_MARQUEE):
        cont_found.append((c.get('country'), comp_name))
    elif country in CANONICAL_TIER1_LEAGUES and (comp_l in CANONICAL_TIER1_LEAGUES[country] or slug in CANONICAL_TIER1_LEAGUES[country]):
        tier1_found.append((c.get('country'), comp_name))
    elif country in CANONICAL_TIER2_LEAGUES and (comp_l in CANONICAL_TIER2_LEAGUES[country] or slug in CANONICAL_TIER2_LEAGUES[country]):
        tier2_found.append((c.get('country'), comp_name))

print(f"--- CONTINENTAL MARQUEE ({len(cont_found)}) ---")
for country, comp in cont_found:
    print(f"  {country:<15}: {comp}")

print(f"\n--- TIER 1 TOP-FLIGHT LEAGUES ({len(tier1_found)}) ---")
for country, comp in tier1_found:
    print(f"  {country:<15}: {comp}")

print(f"\n--- TIER 2 HIGH-INTEGRITY LEAGUES ({len(tier2_found)}) ---")
for country, comp in tier2_found:
    print(f"  {country:<15}: {comp}")
