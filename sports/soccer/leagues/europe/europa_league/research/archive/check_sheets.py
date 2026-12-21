"""
check_sheets.py
"""
import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/europe/europa_league/reports/uel_totals_advanced_strategies_tournament.xlsx", read_only=True)
print("Totals sheets:", wb.sheetnames)

wb2 = openpyxl.load_workbook("sports/soccer/leagues/europe/europa_league/reports/uel_btts_advanced_strategies_tournament.xlsx", read_only=True)
print("BTTS sheets:", wb2.sheetnames)
