"""
verify_framework_workbook.py
"""
import openpyxl

wb = openpyxl.load_workbook("sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx", read_only=True)
print("Worksheet Names:", wb.sheetnames)

for name in wb.sheetnames:
    ws = wb[name]
    print(f"Sheet '{name}' -> Max Row: {ws.max_row}, Max Col: {ws.max_column}")
