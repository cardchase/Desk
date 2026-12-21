@echo off
title Football-Data.co.uk Match-Week Updater (38 Competitions)
cd /d d:\Project\Desk
d:\Project\Desk\.venv\Scripts\python.exe sports\soccer\scripts\ingest_football_data_uk.py --update
echo.
pause
