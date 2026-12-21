"""
check_audit_sheets.py
"""
import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/europe/europa_league/reports/europa_league_season_audit_300_matches.xlsx", read_only=True)
print("Audit workbook sheets:", wb.sheetnames)
