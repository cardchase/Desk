import openpyxl

for fn, name in [
    ("sports/soccer/leagues/england/premier_league/reports/epl_strategy3_dual_engine_direct_classifier.xlsx", "Totals"),
    ("sports/soccer/leagues/england/premier_league/reports/epl_btts_strategy1_clean_sheet_decay.xlsx", "BTTS")
]:
    print(f"\n=== {name} ===")
    wb = openpyxl.load_workbook(fn, data_only=True)
    for s in wb.sheetnames:
        ws = wb[s]
        headers = [ws.cell(row=1, column=c).value for c in range(1, ws.max_column+1)]
        headers = [h for h in headers if h is not None]
        print(f"Sheet '{s}' ({ws.max_row} rows): {headers[:10]}")
