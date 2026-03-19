"""
Black-Scholes GBM Monitoring Pack
==================================
Full pipeline:
  1. Fetch S&P 500 data (5 years)
  2. Train / test split  (70 / 30)
  3. Calibrate GBM parameters on training set
  4. Simulate 500 paths over the test period
  5. Export results to Excel  (data table + embedded chart)
  6. Export chart PNG
  7. Build PowerPoint monitoring pack

Output files land in ./output/
"""

from pathlib import Path

from data.sp500 import fetch_data, train_test_split, compute_log_returns
from model.black_scholes import calibrate, simulate_paths
from excel.builder import build_excel
from excel.chart_export import export_chart
from ppt.builder import build_ppt

OUTPUT_DIR  = Path("output")
EXCEL_PATH  = OUTPUT_DIR / "sp500_bs_model.xlsx"
CHART_PATH  = OUTPUT_DIR / "sp500_chart.png"
PPT_PATH    = OUTPUT_DIR / "sp500_monitoring_pack.pptx"


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    # 1. Data
    print("1/6  Fetching S&P 500 data (5 years)...")
    data = fetch_data(years=5)
    print(f"     {len(data)} trading days  |  "
          f"{data.index[0].date()} to {data.index[-1].date()}")

    # 2. Split
    train, test = train_test_split(data, train_ratio=0.7)
    print(f"     Train: {len(train)} days   Test: {len(test)} days")

    # 3. Calibrate
    print("\n2/6  Calibrating GBM on training set...")
    log_returns = compute_log_returns(train["Price"])
    params = calibrate(log_returns)
    print(f"     mu (drift) : {params['mu']:.2%}")
    print(f"     sigma (vol): {params['sigma']:.2%}")
    print(f"     Sharpe     : {params['sharpe']:.3f}")

    # 4. Simulate
    print("\n3/6  Simulating 500 GBM paths over test period...")
    S0 = float(test["Price"].iloc[0])
    sim_paths = simulate_paths(
        S0, params["mu"], params["sigma"],
        n_steps=len(test), n_paths=500,
    )
    print(f"     Starting level: {S0:,.0f}  |  Steps: {len(test)}")

    # 5. Excel
    print("\n4/6  Building Excel workbook...")
    build_excel(train, test, params, sim_paths, str(EXCEL_PATH))
    print(f"     {EXCEL_PATH}")

    # 6. Chart PNG
    print("\n5/6  Exporting chart PNG...")
    export_chart(test, sim_paths, str(CHART_PATH))
    print(f"     {CHART_PATH}")

    # 7. PowerPoint
    print("\n6/6  Building PowerPoint monitoring pack...")
    build_ppt(str(CHART_PATH), params, train, test, sim_paths, str(PPT_PATH))
    print(f"     {PPT_PATH}")

    print("\n=== Done ===")
    print(f"  Excel : {EXCEL_PATH.resolve()}")
    print(f"  PPT   : {PPT_PATH.resolve()}")


if __name__ == "__main__":
    main()
