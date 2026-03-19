import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN

# ── Palette ───────────────────────────────────────────────────────────────────
DARK_BLUE  = RGBColor(0x1F, 0x4E, 0x79)
MID_BLUE   = RGBColor(0x2E, 0x75, 0xB6)
LIGHT_BLUE = RGBColor(0xBD, 0xD7, 0xEE)
PALE_BLUE  = RGBColor(0xD6, 0xE4, 0xF0)
WHITE      = RGBColor(0xFF, 0xFF, 0xFF)
DARK_GREY  = RGBColor(0x40, 0x40, 0x40)
LIGHT_GREY = RGBColor(0xF2, 0xF2, 0xF2)
ORANGE     = RGBColor(0xED, 0x7D, 0x31)


def build_ppt(
    chart_image_path: str,
    params: dict,
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    sim_paths: np.ndarray,
    output_path: str,
) -> None:
    prs = Presentation()
    prs.slide_width  = Inches(13.33)
    prs.slide_height = Inches(7.5)

    _slide_title(prs, train_data, test_data)
    _slide_methodology(prs, params, train_data, test_data)
    _slide_chart(prs, chart_image_path)
    _slide_summary(prs, params, test_data, sim_paths)

    prs.save(output_path)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _blank_slide(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])  # fully blank layout


def _header_bar(slide, title: str):
    bar = slide.shapes.add_shape(1, Inches(0), Inches(0), Inches(13.33), Inches(1.15))
    bar.fill.solid()
    bar.fill.fore_color.rgb = DARK_BLUE
    bar.line.fill.background()
    _textbox(slide, title, 0.3, 0.12, 12.7, 0.92,
             font_size=20, bold=True, color=WHITE)


def _textbox(slide, text, left, top, width, height,
             font_size=11, bold=False, color=None, align=PP_ALIGN.LEFT):
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    p    = tf.paragraphs[0]
    p.alignment = align
    run  = p.add_run()
    run.text = text
    run.font.size  = Pt(font_size)
    run.font.bold  = bold
    if color:
        run.font.color.rgb = color
    return tb


# ── Slides ────────────────────────────────────────────────────────────────────

def _slide_title(prs, train_data, test_data):
    slide = _blank_slide(prs)
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = DARK_BLUE

    _textbox(slide, "S&P 500 Black-Scholes GBM Model",
             1, 2.2, 11.33, 1.3,
             font_size=34, bold=True, color=WHITE, align=PP_ALIGN.CENTER)

    _textbox(slide, "Model Calibration & Out-of-Sample Monitoring Pack",
             1, 3.65, 11.33, 0.8,
             font_size=18, color=LIGHT_BLUE, align=PP_ALIGN.CENTER)

    period = (f"Training: {train_data.index[0].date()} – {train_data.index[-1].date()}"
              f"     |     Test: {test_data.index[0].date()} – {test_data.index[-1].date()}")
    _textbox(slide, period,
             1, 4.65, 11.33, 0.5,
             font_size=11, color=RGBColor(0x9D, 0xC3, 0xE6), align=PP_ALIGN.CENTER)

    _textbox(slide, "Quantitative Risk  |  Treasury & Analytics",
             1, 5.5, 11.33, 0.5,
             font_size=11, color=RGBColor(0x9D, 0xC3, 0xE6), align=PP_ALIGN.CENTER)


def _slide_methodology(prs, params, train_data, test_data):
    slide = _blank_slide(prs)
    _header_bar(slide, "Methodology & Model Overview")

    body = (
        "Model\n"
        "Geometric Brownian Motion (GBM) — the continuous-time stochastic process "
        "underlying the Black-Scholes framework.  Price dynamics follow:\n"
        "    dS = \u03bc S dt + \u03c3 S dW\n\n"
        "Calibration\n"
        "Maximum Likelihood Estimation on daily log-returns over the training window:\n"
        f"   Training period : {train_data.index[0].date()} \u2192 {train_data.index[-1].date()}  "
        f"({params['n_obs']:,} trading days)\n"
        f"   Test period     : {test_data.index[0].date()} \u2192 {test_data.index[-1].date()}  "
        f"({len(test_data):,} trading days)\n\n"
        "Calibrated Parameters\n"
        f"   \u03bc  (annualised drift)       {params['mu']:.2%}\n"
        f"   \u03c3  (annualised volatility)  {params['sigma']:.2%}\n"
        f"   Sharpe Ratio  (rf = 0)      {params['sharpe']:.3f}\n\n"
        "Simulation\n"
        "500 GBM Monte Carlo paths are projected forward over the test period, "
        "all starting from the first observed test price.  "
        "Shaded bands show the P5\u2013P95 interval; the dashed line shows the median (P50) path."
    )
    _textbox(slide, body, 0.55, 1.3, 12.2, 5.9, font_size=11, color=DARK_GREY)


def _slide_chart(prs, chart_image_path):
    slide = _blank_slide(prs)
    _header_bar(slide, "Actual vs GBM Simulated Paths \u2014 Test Period")
    slide.shapes.add_picture(chart_image_path, Inches(0.4), Inches(1.25), Inches(12.5), Inches(6.0))


def _slide_summary(prs, params, test_data, sim_paths):
    slide = _blank_slide(prs)
    _header_bar(slide, "Out-of-Sample Performance Summary")

    n      = len(test_data)
    actual = test_data["Price"].values
    sim    = sim_paths[:, :n]

    actual_ret     = (actual[-1] / actual[0]) - 1
    actual_vol     = np.std(np.log(actual[1:] / actual[:-1])) * np.sqrt(252)
    sim_end        = sim[:, -1]
    sim_med_ret    = (np.median(sim_end) / actual[0]) - 1
    p5_end         = np.percentile(sim_end, 5)
    p95_end        = np.percentile(sim_end, 95)

    p5_band  = np.percentile(sim, 5,  axis=0)
    p95_band = np.percentile(sim, 95, axis=0)
    in_range = np.mean((actual >= p5_band) & (actual <= p95_band))

    rows = [
        ["Metric",                            "Actual",                    "GBM Model"],
        ["Total Return (test period)",         f"{actual_ret:.2%}",         f"{sim_med_ret:.2%}  (median)"],
        ["Realised Volatility (annualised)",   f"{actual_vol:.2%}",         f"{params['sigma']:.2%}  (calibrated)"],
        ["End Index Level",                    f"{actual[-1]:,.0f}",        f"{np.median(sim_end):,.0f}  (median)"],
        ["End Level P5\u2013P95 Band",         "\u2014",                    f"{p5_end:,.0f} \u2013 {p95_end:,.0f}"],
        ["% Days within P5\u2013P95 Band",    f"{in_range:.1%}",           "Expected ~90%"],
    ]

    n_rows, n_cols = len(rows), 3
    tbl = slide.shapes.add_table(
        n_rows, n_cols,
        Inches(0.5), Inches(1.45), Inches(12.3), Inches(4.8)
    ).table

    for i, w in enumerate([Inches(5.0), Inches(3.4), Inches(3.9)]):
        tbl.columns[i].width = w

    for r_i, row_data in enumerate(rows):
        for c_i, val in enumerate(row_data):
            cell = tbl.cell(r_i, c_i)
            cell.text = val
            tf = cell.text_frame
            for para in tf.paragraphs:
                para.alignment = PP_ALIGN.LEFT if c_i == 0 else PP_ALIGN.CENTER
                for run in para.runs:
                    run.font.size = Pt(11)
                    run.font.bold = (r_i == 0)
                    if r_i == 0:
                        run.font.color.rgb = WHITE
                    else:
                        run.font.color.rgb = DARK_GREY

            if r_i == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = MID_BLUE
            elif r_i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = PALE_BLUE

    # Brief interpretation note
    note = (
        f"Note:  {in_range:.1%} of actual daily closes fell within the model's P5\u2013P95 band "
        f"(expected ~90% under GBM).  "
        f"Realised volatility {'exceeded' if actual_vol > params['sigma'] else 'was below'} "
        f"the calibrated sigma by "
        f"{abs(actual_vol - params['sigma']):.2%}."
    )
    _textbox(slide, note, 0.5, 6.4, 12.3, 0.8, font_size=9,
             color=RGBColor(0x60, 0x60, 0x60))
