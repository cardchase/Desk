import openpyxl

wb = openpyxl.load_workbook("sports/soccer/research/global_competitions_integrity_and_quant_viability_framework.xlsx", read_only=True)
print("Framework sheet names:", wb.sheetnames)
