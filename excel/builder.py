import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import LineChart, Reference


# ── Colour constants ──────────────────────────────────────────────────────────
HDR_FILL  = PatternFill("solid", fgColor="1F4E79")
ALT_FILL  = PatternFill("solid", fgColor="D6E4F0")
HDR_FONT  = Font(bold=True, color="FFFFFF")
BOLD      = Font(bold=True)
CENTER    = Alignment(horizontal="center")


def build_excel(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    params: dict,
    sim_paths: np.ndarray,
    output_path: str,
) -> None:
    wb = Workbook()

    _build_params_sheet(wb, params, train_data, test_data)
    _build_data_sheet(wb, test_data, sim_paths)

    # Remove the default empty sheet created by openpyxl
    if "Sheet" in wb.sheetnames:
        del wb["Sheet"]

    wb.save(output_path)


# ── Sheet 1: Parameters ───────────────────────────────────────────────────────

def _build_params_sheet(wb, params, train_data, test_data):
    ws = wb.create_sheet("Parameters", 0)

    ws["A1"] = "Black-Scholes GBM Calibration  —  S&P 500"
    ws["A1"].font = Font(bold=True, size=14, color="1F4E79")
    ws.merge_cells("A1:C1")

    info_rows = [
        ("Training period",    f"{train_data.index[0].date()}  →  {train_data.index[-1].date()}"),
        ("Test period",        f"{test_data.index[0].date()}  →  {test_data.index[-1].date()}"),
        ("Training obs.",      f"{params['n_obs']:,} trading days"),
        ("Test obs.",          f"{len(test_data):,} trading days"),
    ]
    for r, (label, val) in enumerate(info_rows, start=3):
        ws.cell(r, 1, label).font = BOLD
        ws.cell(r, 2, val)

    ws["A8"] = "Calibrated Parameters"
    ws["A8"].font = Font(bold=True, size=12, color="2E75B6")

    param_rows = [
        ("Annualised Mu  (drift)",       f"{params['mu']:.4%}"),
        ("Annualised Sigma  (vol)",       f"{params['sigma']:.4%}"),
        ("Daily Mean Log-Return",         f"{params['daily_mean']:.6f}"),
        ("Daily Std Log-Return",          f"{params['daily_std']:.6f}"),
        ("Sharpe Ratio  (rf = 0)",        f"{params['sharpe']:.4f}"),
    ]
    for r, (label, val) in enumerate(param_rows, start=9):
        label_cell = ws.cell(r, 1, label)
        val_cell   = ws.cell(r, 2, val)
        if r % 2 == 0:
            label_cell.fill = ALT_FILL
            val_cell.fill   = ALT_FILL

    ws.column_dimensions["A"].width = 36
    ws.column_dimensions["B"].width = 32


# ── Sheet 2: Test vs Simulated ────────────────────────────────────────────────

def _build_data_sheet(wb, test_data: pd.DataFrame, sim_paths: np.ndarray):
    ws = wb.create_sheet("Test vs Simulated", 1)

    n      = len(test_data)
    sim    = sim_paths[:, :n]                                   # (n_paths, n)
    p5     = np.percentile(sim, 5,  axis=0)
    p50    = np.percentile(sim, 50, axis=0)
    p95    = np.percentile(sim, 95, axis=0)
    actual = test_data["Price"].values
    dates  = test_data.index.tolist()

    headers = ["Date", "Actual Price", "Sim P50 (Median)", "Sim P5", "Sim P95"]
    for col, h in enumerate(headers, 1):
        cell = ws.cell(1, col, h)
        cell.fill      = HDR_FILL
        cell.font      = HDR_FONT
        cell.alignment = CENTER

    for k in range(n):
        date_val = dates[k].date() if hasattr(dates[k], "date") else dates[k]
        ws.cell(k + 2, 1, date_val)
        ws.cell(k + 2, 2, round(float(actual[k]), 2))
        ws.cell(k + 2, 3, round(float(p50[k]),    2))
        ws.cell(k + 2, 4, round(float(p5[k]),     2))
        ws.cell(k + 2, 5, round(float(p95[k]),    2))
        if k % 2 == 1:
            for col in range(1, 6):
                ws.cell(k + 2, col).fill = ALT_FILL

    for col_letter, width in zip(["A","B","C","D","E"], [14, 16, 20, 14, 14]):
        ws.column_dimensions[col_letter].width = width

    # ── Embedded line chart ────────────────────────────────────────────────────
    chart = LineChart()
    chart.title  = "S&P 500: Actual vs GBM Simulated Paths (Test Period)"
    chart.style  = 10
    chart.y_axis.title = "Index Level"
    chart.x_axis.title = "Date"
    chart.width  = 28
    chart.height = 16

    data_end = n + 1   # header row + n data rows

    for col_idx, title in [(2, "Actual"), (3, "Sim P50"), (4, "Sim P5"), (5, "Sim P95")]:
        ref = Reference(ws, min_col=col_idx, min_row=1, max_row=data_end)
        chart.add_data(ref, titles_from_data=True)

    dates_ref = Reference(ws, min_col=1, min_row=2, max_row=data_end)
    chart.set_categories(dates_ref)

    # Series styling
    colours   = ["2E75B6", "ED7D31", "A9D18E", "A9D18E"]
    dashstyles = [None,    None,     "sysDot", "sysDot"]
    for i, (colour, dash) in enumerate(zip(colours, dashstyles)):
        s = chart.series[i]
        s.graphicalProperties.line.solidFill = colour
        s.graphicalProperties.line.width     = 18000
        if dash:
            s.graphicalProperties.line.dashDot = dash

    ws.add_chart(chart, "G2")
