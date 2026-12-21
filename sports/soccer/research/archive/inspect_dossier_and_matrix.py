"""
inspect_dossier_and_matrix.py
"""
import openpyxl
import pandas as pd
import numpy as np

dossier_xl = "sports/soccer/leagues/england/premier_league/reports/premier_league_full_300_matches_dossier.xlsx"
wb = openpyxl.load_workbook(dossier_xl, data_only=True)
print("Dossier sheets:", wb.sheetnames)

ws_dc = wb['Dixon-Coles Heatmaps']
print(f"Dixon-Coles Heatmaps Max Row: {ws_dc.max_row}, Max Col: {ws_dc.max_column}")
for r in list(ws_dc.iter_rows(values_only=True, max_row=25, max_col=12)):
    print([str(c)[:20] if c is not None else '' for c in r])

ws_ballot = wb['Model Ballot (HT & FT)']
print(f"\nModel Ballot Max Row: {ws_ballot.max_row}, Max Col: {ws_ballot.max_column}")
for r in list(ws_ballot.iter_rows(values_only=True, max_row=15, max_col=12)):
    print([str(c)[:20] if c is not None else '' for c in r])
