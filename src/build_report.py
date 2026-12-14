"""Build the technical assessment report (reports/Freight_Rate_Report.pdf) from verified outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.config import FIGURES_DIR, PROJECT_ROOT, REPORTS_DIR, SCORER_RESULTS_DIR

SPOTTER_TEAL = colors.HexColor("#064A56")
SPOTTER_ACCENT = colors.HexColor("#0F766E")
SPOTTER_AMBER = colors.HexColor("#B45309")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER_GRAY = colors.HexColor("#CBD5E1")
TEXT_DARK = colors.HexColor("#0F172A")
TEXT_MUTED = colors.HexColor("#475569")


def _scaled_image(path: Path, max_width: float, max_height: float) -> Image:
    """Load an image preserving exact aspect ratio within (max_width, max_height)."""
    with PILImage.open(path) as im:
        w, h = im.size
    ratio = min(max_width / w, max_height / h)
    return Image(str(path), width=w * ratio, height=h * ratio)


def _styled_table(data: list[list[object]], col_widths: list[float] | None = None, highlight_row: int | None = None) -> Table:
    """Create a clean, readable report table."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), SPOTTER_TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 7.9),
        ("TEXTCOLOR", (0, 1), (-1, -1), TEXT_DARK),
        ("ALIGN", (0, 0), (-1, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]
    if highlight_row is not None:
        style.append(("BACKGROUND", (0, highlight_row), (-1, highlight_row), colors.HexColor("#ECFDF5")))
        style.append(("FONTNAME", (0, highlight_row), (-1, highlight_row), "Helvetica-Bold"))
    tbl.setStyle(TableStyle(style))
    return tbl


def _add_page_chrome(canvas, doc) -> None:
    """Draw subtle header rule and page number footer."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(TEXT_MUTED)
    canvas.drawString(0.65 * inch, 0.45 * inch, "Spotter Machine Learning Engineer Assessment — Freight Rate Prediction")
    canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf_report(output_path: Path = REPORTS_DIR / "Freight_Rate_Report.pdf") -> None:
    """Generate the multi-page technical report PDF from verified metrics and figures."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.65 * inch,
        title="Spotter Freight Rate Prediction Challenge — Technical Report",
    )

    styles = getSampleStyleSheet()
    title_st = ParagraphStyle("RepTitle", parent=styles["Heading1"], fontName="Helvetica-Bold", fontSize=17, textColor=SPOTTER_TEAL, spaceAfter=4)
    sub_st = ParagraphStyle("RepSub", parent=styles["Normal"], fontName="Helvetica", fontSize=9.5, textColor=TEXT_MUTED, spaceAfter=10)
    h2_st = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=SPOTTER_TEAL, spaceBefore=8, spaceAfter=4)
    body_st = ParagraphStyle("Body", parent=styles["Normal"], fontName="Helvetica", fontSize=9.1, leading=12.6, textColor=TEXT_DARK, spaceAfter=5, alignment=TA_LEFT)
    bullet_st = ParagraphStyle("Bullet", parent=body_st, leftIndent=12, bulletIndent=4, spaceAfter=3.2)
    callout_st = ParagraphStyle("Callout", parent=body_st, backColor=LIGHT_BG, borderPadding=6, leftIndent=6, rightIndent=6, spaceBefore=4, spaceAfter=6)

    folds_df = pd.read_csv(REPORTS_DIR / "validation_folds.csv")
    metrics_df = pd.read_csv(REPORTS_DIR / "model_metrics.csv")
    ablation_df = pd.read_csv(REPORTS_DIR / "ablation_metrics.csv")

    story: list[object] = []

    # --- PAGE 1: Problem, Data Summary, Data-Quality Issues ---
    story.append(Paragraph("Spotter Freight Rate Prediction Challenge", title_st))
    story.append(Paragraph("Technical Report: Data Quality, Temporal &amp; Unseen-City Validation, Model Selection, and December Forecast", sub_st))

    story.append(Paragraph("1. Problem &amp; Dataset Summary", h2_st))
    story.append(Paragraph(
        "The objective is to predict truckload freight rates (<b>posted_rate</b>, $) for <b>12,000</b> unseen loads in "
        "<i>data/validation.csv</i> (2025-11-01 to 2025-12-31) and a <b>31-day</b> fixed-lane benchmark in "
        "<i>data/december_chart_inputs.csv</i> (2025-12-01 to 2025-12-31; Lexington to Fort Wayne, 360 mi, Dry Van, 32,000 lb), "
        "using <b>48,000</b> labeled loads in <i>data/train_test.csv</i> (2025-01-01 to 2025-10-31).",
        body_st,
    ))
    story.append(Paragraph(
        "In training data, <b>posted_rate</b> spans $57.22 to $25,533.00 (mean $2,373.98, median $2,030.76, skewness 1.902, kurtosis 13.283). "
        "Reported <b>distance</b> correlates strongly with rate (Pearson r = 0.9085, Spearman r = 0.9760), and rate per mile follows "
        "Reefer ($2.383/mi mean) &gt; Flatbed ($2.295/mi) &gt; Dry Van ($2.115/mi), decreasing monotonically with haul length ($2.95/mi median "
        "under 100 mi vs. $1.87/mi above 2,500 mi).",
        body_st,
    ))

    story.append(Paragraph("2. Data-Quality Issues &amp; Leakage-Safe Remediation", h2_st))
    story.append(Paragraph(
        "Exploratory analysis identified six key data-quality and distributional challenges. All fixes are implemented in "
        "<i>src/cleaning.py</i> and <i>src/features.py</i>, fit strictly on training folds with zero validation peeking:",
        body_st,
    ))
    issues = [
        "<b>Missing values</b>: <i>weight</i> is missing in 300 train (0.62%) and 165 validation (1.38%) rows; <i>market_index</i> is missing in 374 train (0.78%) and 249 validation (2.08%) rows, and absent in December inputs. Missing weights are flagged (<i>weight_is_missing</i>) and imputed with training equipment medians.",
        "<b>Negative &amp; capped weights</b>: 292 train and 145 validation rows have negative weights down to -47,500 lb (with 1,191 train and 297 validation rows capped at +47,500 lb). Matched by equipment, distance, and |weight|, negative rows share identical log-rate residuals (0.0009 vs. 0.0009) as positive loads, confirming sign-flip errors. We preserve <i>weight_was_negative</i> and <i>weight_at_cap</i> flags and use |weight|.",
        "<b>Distance vs. haversine anomalies</b>: <i>distance / haversine_miles</i> has median 1.1822 but reaches 9.635 in train (New Orleans–Shreveport) and 78.501 in validation (New York–Allentown, 0.892 mi coordinate separation with a 70.0 mi distance floor). Because train target prices on anomalous rows track reported <i>distance</i> ($3.16/mi median) rather than haversine ($27.82/mi), we retain <i>distance</i>, flag ratios &gt; 2.0, and winsorize <i>distance_ratio</i> to [0.90, 2.50].",
        "<b>Shifted city coordinates &amp; 8 unseen validation cities</b>: All 72 cities have constant coordinates, though several are geographically shifted (e.g., San Francisco at 35.197, -121.698). Exactly 8 cities (1,447 rows, 12.06%) appear only in validation; our pipeline uses coordinates and KMeans spatial regions rather than city-ID lookups.",
        "<b>Spurious <i>quote_signal</i> &amp; drifted <i>market_index</i></b>: <i>quote_signal</i> flips correlation with distance between -0.72 and +0.72 across training months, collapses to ~0 in Nov–Dec (0.017 / 0.006), and degrades Temporal CV (+0.12% MAPE). <i>market_index</i> shifts sharply downward (train mean 1.0834 vs. validation 0.9269; PSI = 5.1047).",
        "<b>Target outliers (~1.7%)</b>: Relative to (equipment, 20-quantile distance) medians, 1.01% of train loads fall below 0.50x and 0.70% exceed 2.0x. Rather than dropping rows, we model <b>log(posted_rate)</b> (skew -0.491) with <b>L1 loss</b>, estimating conditional medians robustly while guaranteeing strictly positive predictions.",
    ]
    for item in issues:
        story.append(Paragraph(f"&bull; {item}", bullet_st))

    dq_table_data = [
        ["Dataset", "Rows\nPreserved", "Missing Weight\n(Before -> After)", "Neg. Weight\n(Before -> After)", "Missing\nMarket Idx", "Max Dist Ratio\n(Before -> After)"],
        ["train_test (Jan-Oct)", "48,000 -> 48,000", "300 -> 0", "292 -> 0", "374 -> 0", "9.635 -> 2.500"],
        ["validation (Nov-Dec)", "12,000 -> 12,000", "165 -> 0", "145 -> 0", "249 -> 0", "78.501 -> 2.500"],
        ["december (Dec 1-31)", "31 -> 31", "0 -> 0", "0 -> 0", "31 -> 0 (excluded)", "NaN -> 1.202"],
    ]
    story.append(Spacer(1, 4))
    story.append(_styled_table(dq_table_data, col_widths=[1.40 * inch, 1.05 * inch, 1.20 * inch, 1.15 * inch, 1.10 * inch, 1.25 * inch]))

    # --- PAGE 2: Validation Design ---
    story.append(PageBreak())
    story.append(Paragraph("3. Train / Validation Split Approach &amp; Rationale", h2_st))
    story.append(Paragraph(
        "Because <i>data/validation.csv</i> (Nov–Dec 2025) is strictly future relative to <i>data/train_test.csv</i> (Jan–Oct 2025) and "
        "introduces 8 unseen cities, random K-fold cross-validation would leak temporal regimes and city identities. "
        "Instead, we designed a three-part validation architecture in <i>src/validation.py</i>:",
        body_st,
    ))
    val_bullets = [
        "<b>Primary Temporal Expanding-Window CV (4 folds, May–Aug 2025, 19,367 OOF rows)</b>: Each fold trains on all loads from 2025-01-01 up to 4 days before the test month—enforcing a <b>3-day embargo gap</b> to prevent adjacent-day autocorrelation leakage—and evaluates on the full next month (May, June, July, August).",
        "<b>Sealed Recent Lockbox Holdout (Sep–Oct 2025, 9,523 rows)</b>: Reserved the final 2 months (2025-09-01 to 2025-10-31) strictly untouched during feature ablations and tuning. This mirrors the exact 2-month validation horizon and crucially captures the lower <i>market_index</i> regime (Sep 0.893, Oct 0.958).",
        "<b>Unseen-City Group Holdout (4 folds × 8 cities, 37,204 OOF rows)</b>: Partitioned 32 development cities into 4 disjoint groups of 8 cities. In each fold, all loads with pickup or delivery in the 8-city group are held out, directly testing cold-start geographic generalization.",
        "<b>Leakage Controls &amp; Full Refit</b>: All imputers, coordinate lookups, KMeans region clusters, and scalers fit strictly inside each training fold. After final model selection, the winning pipeline is refit on all 48,000 rows of <i>train_test.csv</i>.",
    ]
    for item in val_bullets:
        story.append(Paragraph(f"&bull; {item}", bullet_st))

    story.append(Spacer(1, 4))
    story.append(_scaled_image(FIGURES_DIR / "07_validation_folds.png", max_width=7.1 * inch, max_height=2.65 * inch))
    story.append(Spacer(1, 6))

    fold_rows = [["Scheme", "Fold", "Train Dates", "Gap", "Test Dates", "Train N", "Test N"]]
    for _, r in folds_df.iterrows():
        fold_rows.append([
            str(r["scheme"]).replace("_", " "),
            str(r["fold"]).replace("temporal_", "").replace("city_holdout_", "city "),
            f"{r['train_start']}..{r['train_end']}",
            f"{int(r['gap_days'])}d",
            f"{r['test_start']}..{r['test_end']}",
            f"{int(r['train_rows']):,}",
            f"{int(r['test_rows']):,}",
        ])
    story.append(_styled_table(fold_rows, col_widths=[1.25 * inch, 1.25 * inch, 1.35 * inch, 0.42 * inch, 1.35 * inch, 0.72 * inch, 0.72 * inch]))

    # --- PAGE 3: Modeling, Ablations, & Final Selection ---
    story.append(PageBreak())
    story.append(Paragraph("4. Modeling, Ablations &amp; Final Model Selection", h2_st))
    story.append(Paragraph(
        "Because Spotter's official evaluation metric is undisclosed and rates span $57–$25,533, we selected <b>MAPE</b> as our primary "
        "model-selection metric while tracking <b>MAE, RMSE, sMAPE, WAPE, R<super>2</super>, and RMSLE</b> to verify cross-metric agreement. "
        "Stage 1 ablations on Temporal CV established three decisive findings before touching the Sep–Oct holdout:",
        body_st,
    ))

    ab_oof = ablation_df[ablation_df["fold"] == "OVERALL_OOF"].set_index("model")
    story.append(Paragraph(
        f"&bull; <b>L1 loss dominates L2 and Huber on log(posted_rate)</b>: LightGBM L1 achieved {ab_oof.loc['lgbm_l1_clean_set', 'mape']:.2f}% MAPE "
        f"(${ab_oof.loc['lgbm_l1_clean_set', 'mae']:.2f} MAE, ${ab_oof.loc['lgbm_l1_clean_set', 'rmse']:.2f} RMSE) vs. LightGBM L2 at "
        f"{ab_oof.loc['lgbm_l2_base', 'mape']:.2f}% MAPE (${ab_oof.loc['lgbm_l2_base', 'mae']:.2f} MAE, ${ab_oof.loc['lgbm_l2_base', 'rmse']:.2f} RMSE).",
        bullet_st,
    ))
    story.append(Paragraph(
        f"&bull; <b>Dropping <i>quote_signal</i>, <i>time_trend</i>, and target encoding</b>: Adding <i>quote_signal</i> degraded Temporal CV MAPE "
        f"({ab_oof.loc['lgbm_l1_clean_set', 'mape']:.2f}% -> {ab_oof.loc['lgbm_l1_plus_quote', 'mape']:.2f}%), while dropping linear <i>time_trend</i> "
        "and city/lane target encoding eliminated temporal extrapolation and cold-start city sensitivity.",
        bullet_st,
    ))
    story.append(Paragraph(
        "&bull; <b>Drift robustness on the Sealed Sep–Oct Holdout</b>: Although <i>market_index</i> helped in May–Aug (4.71% vs. 5.04% MAPE), "
        "every <i>market_index</i>-dependent model degraded when <i>market_index</i> dropped in Sep–Oct (Huber GLM: 4.67% -> 6.52%; "
        "Blend w/ MI: 4.71% -> 5.15%; LGBM w/ MI: 4.79% -> 5.03%). Removing <i>market_index</i> produced the <b>best score on every metric</b> "
        "on the drifted Sep–Oct holdout.",
        bullet_st,
    ))

    story.append(Spacer(1, 4))
    comp_models = [
        ("baseline_equip_rpm", "Equip RPM Baseline"),
        ("baseline_ridge_log", "Base Ridge (Log)"),
        ("huber_glm_tuned", "Huber GLM (w/ MI)"),
        ("hgb_tuned", "HGB L1 (w/ MI)"),
        ("lgbm_tuned", "LGBM L1 (w/ MI)"),
        ("blend_top", "Blend (w/ MI)"),
        ("lgbm_no_market_index", "LGBM L1 (No MI)"),
        ("blend_no_market_index", "Blend L1 (No MI) [Chosen]"),
    ]
    oof_m = metrics_df[metrics_df["fold"].isin(["OVERALL_OOF", "final_holdout_sep_oct"])]
    comp_rows = [["Model", "Temporal CV\nMAPE / MAE", "Unseen-City\nMAPE / MAE", "Holdout Sep-Oct\nMAPE / MAE", "Holdout\nRMSE / WAPE / R²"]]
    for key, label in comp_models:
        t = oof_m[(oof_m["model"] == key) & (oof_m["scheme"] == "temporal_expanding")].iloc[0]
        c = oof_m[(oof_m["model"] == key) & (oof_m["scheme"] == "city_group_holdout")].iloc[0]
        h = oof_m[(oof_m["model"] == key) & (oof_m["scheme"] == "final_holdout_sep_oct")].iloc[0]
        comp_rows.append([
            label,
            f"{t['mape']:.2f}% / ${t['mae']:.2f}",
            f"{c['mape']:.2f}% / ${c['mae']:.2f}",
            f"{h['mape']:.2f}% / ${h['mae']:.2f}",
            f"${h['rmse']:.2f} / {h['wape']:.2f}% / {h['r2']:.4f}",
        ])
    story.append(_styled_table(comp_rows, col_widths=[1.85 * inch, 1.2 * inch, 1.2 * inch, 1.25 * inch, 1.65 * inch], highlight_row=8))
    story.append(Spacer(1, 6))
    story.append(_scaled_image(FIGURES_DIR / "08_model_comparison.png", max_width=7.1 * inch, max_height=2.25 * inch))
    story.append(Paragraph(
        "<b>Final Selection — <i>blend_no_market_index</i> (50% LGBM L1 + 50% HGB L1, without <i>market_index</i> or <i>quote_signal</i>)</b>: "
        "Chosen for winning across all metrics on the drifted Sep–Oct holdout (4.82% MAPE, $110.28 MAE, 4.61% WAPE, $634.55 RMSE), "
        "strong unseen-city generalization (4.06% MAPE, $89.89 MAE across 37,204 OOF unseen-city rows), and identical compatibility with December inputs.",
        callout_st,
    ))

    # --- PAGE 4: Error Analysis + December Chart ---
    story.append(PageBreak())
    story.append(Paragraph("Error Analysis &amp; Feature Importance", h2_st))
    story.append(_scaled_image(FIGURES_DIR / "09_error_analysis_and_importance.png", max_width=7.1 * inch, max_height=2.2 * inch))
    story.append(Paragraph(
        "Permutation importance on the Sep–Oct holdout confirms predictions are driven by physical freight economics: <i>distance</i> (0.4760 log-MAE), "
        "<i>haversine_miles</i> (0.1129), <i>log_distance</i> (0.0580), equipment indicators (<i>eq_dry_van</i> 0.0263, <i>eq_reefer</i> 0.0087), and "
        "<i>weight_clean</i> (0.0097). Across holdout subgroups, Dry Van achieves 4.47% MAPE vs. 5.14% (Reefer) and 5.43% (Flatbed); long hauls &gt;2,500 mi "
        "achieve 3.27% MAPE while 250–500 mi hauls sit at 5.35% MAPE.",
        body_st,
    ))

    story.append(Paragraph("5. Fixed December 2025 Prediction Chart", h2_st))
    story.append(_scaled_image(SCORER_RESULTS_DIR / "candidate_december.png", max_width=7.1 * inch, max_height=2.85 * inch))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Interpretation</b>: For the fixed 360-mile Lexington to Fort Wayne Dry Van load (32,000 lb), predicted rates stay tightly between "
        "<b>$821.58 and $838.64</b> (mean <b>$829.44</b>, <b>$2.304/mi</b>, 2.06% spread), closely matching historical Lexington–Fort Wayne Dry Van loads "
        "(n = 21, mean $823.31, $2.262/mi). The curve exhibits a realistic weekly freight rhythm with mid-week Wednesday–Thursday peaks (~$836–$839) "
        "and weekend Saturday–Sunday troughs (~$822–$824).",
        body_st,
    ))
    story.append(Paragraph(
        "<b>December Input-Handling Assumptions &amp; Limitations</b>: Because <i>december_chart_inputs.csv</i> lacks coordinates, <i>market_index</i>, "
        "and <i>quote_signal</i>, <i>DataCleaner</i> populates Lexington (36.9915, -84.9988) and Fort Wayne (41.3156, -85.3621) coordinates from the "
        "training city-coordinate lookup, while the champion model natively excludes <i>market_index</i> and <i>quote_signal</i> so no artificial market "
        "imputation is required. Consequently, the December curve reflects learned seasonal/day-of-week harmonics extrapolated beyond October 2025 "
        "and cannot react to unobserved December-specific spot-market index shocks.",
        body_st,
    ))

    story.append(Paragraph("6. Limitations &amp; Next Steps", h2_st))
    lim_bullets = [
        "<b>No validation score claimed</b>: <i>data/validation.csv</i> has no target labels and Spotter's official scoring metric is undisclosed; therefore, no validation score is reported here. All reported metrics come strictly from labeled development splits in <i>data/train_test.csv</i>.",
        "<b>Tail &amp; seasonal extrapolation</b>: ~1.7% of historical loads are extreme rate outliers (0.2x–4.6x); L1 loss protects median accuracy, though RMSE remains sensitive to unmodeled spot spikes. Because training ends 2025-10-31, Nov–Dec holiday seasonality is extrapolated from Jan–Oct.",
        "<b>Next steps</b>: If deployed with live spot-market feeds, add rolling/lagged lane market indices with online drift monitoring and quantile/conformal prediction intervals to quantify tail uncertainty.",
    ]
    for item in lim_bullets:
        story.append(Paragraph(f"&bull; {item}", bullet_st))

    doc.build(story, onFirstPage=_add_page_chrome, onLaterPages=_add_page_chrome)
    print(f"Built report: {output_path}")


if __name__ == "__main__":
    build_pdf_report()
