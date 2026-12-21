"""
check_healing_state_file.py
"""
import os
import json

state_file = "sports/soccer/data/soccer_historical_healing_state.json"
if os.path.exists(state_file):
    with open(state_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print("Keys in healing state:", list(data.keys()))
    print("Checked URLs count:", len(data.get("checked_urls", [])))
    print("Healed URLs count:", len(data.get("healed_urls", [])))
    print("Unrecoverable URLs count:", len(data.get("unrecoverable_urls", [])))
    print("Last updated:", data.get("last_updated"))
else:
    print("Healing state file does not exist.")
