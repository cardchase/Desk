"""
check_patch_merge.py
"""
import pandas as pd

patch_file = "sports/soccer/data/soccer_historical_healed_patches.csv"
clean_csv = "sports/soccer/leagues/europe/europa_league/data/europa_league_clean.csv"
test_csv = "sports/soccer/leagues/europe/europa_league/data/test_slate_300.csv"

df_p = pd.read_csv(patch_file, low_memory=False)
df_clean = pd.read_csv(clean_csv, low_memory=False)
df_test = pd.read_csv(test_csv, low_memory=False)

print(f"Patches total: {len(df_p)}")
print(f"Europa League patches in patch file: {len(df_p[df_p['Competition'].str.lower().str.contains('europa', na=False)])}")

# Check how many of these patches match URLs in europa_league_clean.csv
matched_urls = set(df_clean['URL']).intersection(set(df_p['URL']))
print(f"Matched patch URLs in clean dataset: {len(matched_urls)}")

# Check if any of the 9 missing OU or 4 missing BTTS in test slate are in patches!
test_urls = set(df_test['URL'])
matched_test = test_urls.intersection(set(df_p['URL']))
print(f"Matched patch URLs in test slate (300 matches): {len(matched_test)}")

# Inspect the 9 missing OU matches against the patches
missing_ou_urls = set(df_test[df_test['OU25_Over'].isnull()]['URL'])
print(f"Missing OU URLs in test slate that are in patch file: {len(missing_ou_urls.intersection(set(df_p['URL'])))}")

missing_btts_urls = set(df_test[df_test['BTTS_Yes'].isnull()]['URL'])
print(f"Missing BTTS URLs in test slate that are in patch file: {len(missing_btts_urls.intersection(set(df_p['URL'])))}")
