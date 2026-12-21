import openpyxl

wb = openpyxl.load_workbook("sports/soccer/leagues/england/premier_league/reports/premier_league_season_audit_300_matches.xlsx", data_only=True)
print("Sheet Names:", wb.sheetnames)

# Sheet 1 Check
ws1 = wb["Executive Master Dossier"]
print(f"\n--- Sheet 1: {ws1.title} ({ws1.max_row} rows, {ws1.max_column} cols) ---")
headers = [ws1.cell(row=1, column=c).value for c in range(1, ws1.max_column + 1)]
print("Headers:", headers)

print("\nRow 2 (Match 1):")
for h, c in zip(headers[:11], [ws1.cell(row=2, column=i).value for i in range(1, 12)]):
    print(f"  {h}: {c}")

print("\nOption Picks & PnL for Row 2:")
print(f"  OptA: {ws1.cell(row=2, column=11).value} | Res: {ws1.cell(row=2, column=12).value} | PnL: {ws1.cell(row=2, column=13).value} | Cum: {ws1.cell(row=2, column=14).value}")
print(f"  OptB: {ws1.cell(row=2, column=15).value} | Res: {ws1.cell(row=2, column=16).value} | PnL: {ws1.cell(row=2, column=17).value} | Cum: {ws1.cell(row=2, column=18).value}")
print(f"  OptC: {ws1.cell(row=2, column=19).value} | Res: {ws1.cell(row=2, column=20).value} | PnL: {ws1.cell(row=2, column=21).value} | Cum: {ws1.cell(row=2, column=22).value}")

last_r = ws1.max_row
print(f"\nLast Row ({last_r}) Cumulative Totals:")
print(f"  OptA Final Cum PnL: {ws1.cell(row=last_r, column=14).value}u")
print(f"  OptB Final Cum PnL: {ws1.cell(row=last_r, column=18).value}u")
print(f"  OptC Final Cum PnL: {ws1.cell(row=last_r, column=22).value}u")

# Sheet 2 Check
ws2 = wb["Dixon-Coles Heatmaps"]
print(f"\n--- Sheet 2: {ws2.title} ({ws2.max_row} rows, {ws2.max_column} cols) ---")
print("Row 1:", [ws2.cell(row=1, column=c).value for c in range(1, 5)])
print("Row 4 (0 Goals FT & HT):")
for c in range(1, 18):
    cell = ws2.cell(row=4, column=c)
    if cell.value is not None:
        fill_hex = cell.fill.start_color.rgb if cell.fill else None
        font_hex = cell.font.color.rgb if cell.font and cell.font.color else None
        print(f"  Col {c:2d} ({cell.value}): fill={fill_hex}, font={font_hex}")

# Sheet 4 Check
ws4 = wb["Executive Scorecard"]
print(f"\n--- Sheet 4: {ws4.title} ({ws4.max_row} rows, {ws4.max_column} cols) ---")
for r in range(1, ws4.max_row + 1):
    vals = [ws4.cell(row=r, column=c).value for c in range(1, ws4.max_column + 1)]
    vals_clean = [v for v in vals if v is not None]
    if vals_clean:
        print(f"Row {r:2d}: {vals_clean[:5]} ... PnL={vals[6] if len(vals) > 6 else ''}")
