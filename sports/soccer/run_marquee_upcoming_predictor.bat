@echo off
title Marquee Upcoming Predictor Master
cd /d "%~dp0\..\.."
echo ===============================================================================
echo 🏆 RUNNING MARQUEE UPCOMING MATCHWEEK PREDICTOR (EPL, BUNDESLIGA, LIGUE 1)
echo ===============================================================================
".venv\Scripts\python.exe" "sports/soccer/scripts/predict_marquee_upcoming_master.py" %*
echo.
echo ===============================================================================
echo ✅ Execution Complete. Output dossier saved to sports\soccer\reports\
echo ===============================================================================
pause
