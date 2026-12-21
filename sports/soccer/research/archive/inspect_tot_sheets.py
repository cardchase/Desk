import openpyxl

wb_t = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/epl_strategy3_dual_engine_direct_classifier.xlsx", data_only=True)
print("Totals sheets:", wb_t.sheetnames)
ws_t = wb_t.active
print("Active sheet title:", ws_t.title)
for i in range(1, 10):
    vals = [ws_t.cell(row=i, column=c).value for c in range(1, 15)]
    print(f"Row {i}:", [v for v in vals if v is not None][:6])

if len(wb_t.sheetnames) > 1:
    ws_t2 = wb_t[wb_t.sheetnames[1]]
    print("\nSheet 2 title:", ws_t2.title)
    for i in range(1, 5):
        vals = [ws_t2.cell(row=i, column=c).value for c in range(1, 15)]
        print(f"Sheet2 Row {i}:", [v for v in vals if v is not None][:6])
