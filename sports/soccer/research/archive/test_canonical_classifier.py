import json
import re

with open('sports/soccer/data/competitions_catalog.json', 'r', encoding='utf-8') as f:
    comps = json.load(f)

print(f"Total competitions: {len(comps)}")

# Canonical Top-Flight Marquee Leagues per country
# Country (lowercase) -> exact competition name(s) or exact slug(s) that are true Tier 1
CANONICAL_TIER1_LEAGUES = {
    'england': ['premier league'],
    'germany': ['bundesliga'],
    'spain': ['laliga', 'la liga', 'primera division'],
    'italy': ['serie a'],
    'france': ['ligue 1'],
    'netherlands': ['eredivisie'],
    'belgium': ['jupiler pro league', 'pro league'],
    'portugal': ['liga portugal', 'primeira liga'],
    'japan': ['j1 league', 'j league'],
    'usa': ['major league soccer', 'mls'],
    'australia': ['a league', 'a-league'],
    'sweden': ['allsvenskan'],
    'norway': ['eliteserien'],
    'denmark': ['superliga'],
    'scotland': ['premiership', 'scottish premiership'],
    'austria': ['bundesliga'],
    'switzerland': ['super league'],
    'south korea': ['k league 1'],
    'poland': ['ekstraklasa'],
    'czech republic': ['chance liga', '1. liga', 'first league'],
    'turkey': ['super lig'],
    'greece': ['super league'],
    'argentina': ['liga profesional', 'primera division'],
    'brazil': ['serie a', 'brasileirao'],
    'mexico': ['liga mx']
}

# Canonical Tier 2 Secondary Leagues per country
CANONICAL_TIER2_LEAGUES = {
    'england': ['championship'],
    'germany': ['2. bundesliga'],
    'spain': ['laliga 2', 'la liga 2', 'segunda division', 'hypermotion'],
    'italy': ['serie b'],
    'france': ['ligue 2'],
    'netherlands': ['eerste divisie'],
    'belgium': ['challenger pro league'],
    'portugal': ['liga portugal 2', 'segunda liga'],
    'japan': ['j2 league'],
    'usa': ['usl championship'],
    'sweden': ['superettan'],
    'norway': ['obos-ligaen', '1. divisjon'],
    'denmark': ['1. division'],
    'scotland': ['championship', 'scottish championship'],
    'south korea': ['k league 2'],
    'poland': ['i liga', '1. liga'],
    'brazil': ['serie b']
}

# Continental Marquee
CONTINENTAL_MARQUEE = {
    'champions league', 'europa league', 'conference league', 
    'copa libertadores', 'copa sudamericana', 'world cup', 'euro'
}

# Test classification on catalog
cat_counts = {}
for c in comps:
    country = c.get('country', '').strip().lower()
    comp_name = c.get('competition', '').strip()
    comp_l = comp_name.lower()
    slug = c.get('competition_slug', '').lower()

    # Determine classification
    # 1. Excluded
    if country in ['russia', 'belarus', 'iran', 'syria', 'north korea'] or 'russia' in comp_l:
        cat = "Excluded Region"
    # 2. Youth / Reserve
    elif any(k in comp_l for k in ['u16', 'u17', 'u18', 'u19', 'u20', 'u21', 'u22', 'u23', 'youth', 'reserve', 'reserves', 'primavera', 'torneo di viareggio', 'development league', 'premier league 2', 'y league', 'sub-20', 'sub 20', 'juniors']):
        cat = "Youth / Reserve"
    # 3. Women's
    elif any(k in comp_l for k in ['women', 'femminile', 'femenina', 'kobiety', 'frauen', 'damallsvenskan', 'wsl']):
        cat = "Women's Football"
    # 4. Continental Marquee
    elif country in ['europe', 'world', 'south america'] and any(m in comp_l for m in CONTINENTAL_MARQUEE):
        cat = "Continental / Global Marquee"
    # 5. Check Canonical Tier 1
    elif country in CANONICAL_TIER1_LEAGUES and (comp_l in CANONICAL_TIER1_LEAGUES[country] or slug in CANONICAL_TIER1_LEAGUES[country]):
        cat = "Tier 1 Top-Flight League"
    # 6. Check Canonical Tier 2
    elif country in CANONICAL_TIER2_LEAGUES and (comp_l in CANONICAL_TIER2_LEAGUES[country] or slug in CANONICAL_TIER2_LEAGUES[country]):
        cat = "Tier 2 High-Integrity League"
    # 7. Domestic Cups
    elif any(k in comp_l for k in ['cup', 'pokal', 'copa', 'coupe', 'coppa', 'puchar', 'beker', 'taça', 'taca', 'trophy', 'shield', 'super cup', 'supercup']):
        cat = "Domestic Cup"
    # 8. High Risk / Corruption Countries
    elif country in ['albania', 'north macedonia', 'bosnia and herzegovina', 'bulgaria', 'vietnam', 'indonesia', 'thailand', 'cambodia', 'myanmar', 'philippines', 'kenya', 'uganda', 'nigeria', 'ghana', 'georgia', 'armenia', 'azerbaijan', 'kosovo', 'montenegro', 'moldova', 'malta', 'cyprus']:
        cat = "High-Risk Regional League"
    # 9. Professional Lower League in Tier 1/2 Countries
    elif country in ['england', 'germany', 'spain', 'italy', 'france', 'scotland'] and any(k in comp_l for k in ['league one', 'league two', '3. liga', 'primera rfef', 'serie c', 'national']):
        cat = "Tier 3 Professional League"
    # 10. Semi-Pro / Regional / State
    else:
        cat = "Lower Semi-Pro / Regional / State"

    cat_counts[cat] = cat_counts.get(cat, 0) + 1

print("\nClassification breakdown:")
for cat, cnt in sorted(cat_counts.items(), key=lambda x: x[1], reverse=True):
    print(f"  {cat:<35}: {cnt}")
