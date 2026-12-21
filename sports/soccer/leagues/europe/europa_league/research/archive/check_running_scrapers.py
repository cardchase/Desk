"""
check_running_scrapers.py
"""
import psutil

print("Checking for active python or scraper processes...")
found = []
for p in psutil.process_iter(['pid', 'name', 'cmdline']):
    try:
        cmd = " ".join(p.info['cmdline'] or [])
        if "soccer_historical" in cmd or "rescrape" in cmd:
            found.append((p.info['pid'], p.info['name'], cmd[:120]))
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if found:
    print(f"Found {len(found)} active scraper processes:")
    for pid, name, c in found:
        print(f"  PID {pid} ({name}): {c}")
else:
    print("No active soccer_historical or rescrape scraper processes currently running.")
