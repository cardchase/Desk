"""
check_if_patches_merged_in_master.py
"""
import polars as pl
import os

csv_path = "sports/soccer/data/soccer_historical.csv"
patches_path = "sports/soccer/data/soccer_historical_healed_patches.csv"

if os.path.exists(patches_path) and os.path.exists(csv_path):
    patch_df = pl.read_csv(patches_path, infer_schema_length=1000)
    print(f"Patches rows: {len(patch_df)}")
    
    # Check a few healed URLs in master
    healed_urls = patch_df.filter(pl.col("OU25_Over").is_not_null())["URL"].head(10).to_list()
    print("Checking 10 healed URLs in master soccer_historical.csv...")
    
    df_master = pl.read_csv(csv_path, infer_schema_length=1000)
    sub = df_master.filter(pl.col("URL").is_in(healed_urls))
    print(f"Matched in master: {len(sub)}")
    for r in sub.select(["URL", "FT_HomeOdds", "OU25_Over", "BTTS_Yes"]).iter_rows(named=True):
        print(r)
