"""
inspect_quad_synthesis.py
"""
import openpyxl

xl_path = "sports/soccer/leagues/england/premier_league/reports/quad_synthesis_season_audit_300_matches.xlsx"
wb = openpyxl.load_workbook(xl_path, data_only=True)
print("Sheets in quad_synthesis_season_audit_300_matches.xlsx:")
print(wb.sheetnames)
