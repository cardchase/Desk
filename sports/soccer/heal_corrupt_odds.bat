@echo off
title Soccer Database Healing Control Center
cd /d d:\Project\Desk
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\heal_corrupt_odds.py --menu %*
pause
