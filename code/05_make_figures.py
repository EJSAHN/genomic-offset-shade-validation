#!/usr/bin/env python3
"""Generate five main figures and two supplementary figures (Figs. S1-S2)
as 300-DPI PNG and TrueType vector PDF files directly from results/*.csv outputs,
followed by automated PyMuPDF geometry and typography verification.

Figure map:
  Fig 1: Spatial replication (21 Ugandan cells / 7 forests / 5 blocks) and empirical microclimate baselines (1.0 m Bolivia loggers).
  Fig 2: New-region 5-block vs. 7-forest transferability, weighting sensitivity, cell-exchange tails, and null calibration.
  Fig 3: Decoupled 3x3 cross-scoring matrix, per-GCM rule disaggregation, fixed-judge shuffles, and split-locus vs. planted-target contrast.
  Fig 4: Historical baseline c0 (including lambda = 1), precipitation ablation and lambda reversal, 0-75% curves, and within-fold PC1 PC-RF.
  Fig 5: Seven-penalty reversal and microclimate operator sensitivity, 21-cell priority stability, climate-analogue matching, and LOO-GCM regret.
  Fig S1: 200-replicate paired stress test mapping bidirectional rank discordance across signal designs and climate displacements.
  Fig S2: Post hoc conditional infinite-locus limit (no structure PCs, BIO1 + BIO2, lambda = 0.05) across all 21 Ugandan climate cells.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
PROC = BASE / CFG["paths"]["processed_dir"]
RES = BASE / CFG["paths"]["results_dir"]
FIGS = BASE / CFG["paths"]["figures_dir"]
TMP = BASE / CFG["paths"]["tmp_cache"]
FIGS.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP)
os.environ["TMP"] = str(TMP)
os.environ["MPLCONFIGDIR"] = str(TMP / "mpl")

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "axes.labelsize": 7.1,
    "axes.titlesize": 7.4,
    "legend.fontsize": 6.1,
    "figure.dpi": 300,
})

# Colorblind-safe Okabe-Ito palette
COL_BLUE = "#0072B2"
COL_ORANGE = "#D55E00"
COL_GREEN = "#009E73"
COL_PURPLE = "#CC79A7"
COL_SKY = "#56B4E9"
COL_AMBER = "#E69F00"
COL_DARK = "#2B2D42"
COL_GRAY = "#6C757D"
BLOCK_COLS = [COL_BLUE, COL_ORANGE, COL_GREEN, COL_PURPLE, COL_AMBER]


def add_panel_label(ax, letter: str, x: float = -0.17, y: float = 1.15):
    ax.text(
        x, y, letter, transform=ax.transAxes,
        fontsize=14, fontweight="bold", va="top", ha="left", color="black",
    )


def clean_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle=":", linewidth=0.45, alpha=0.45, color="#999999")
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    pdf_p = FIGS / f"{stem}.pdf"
    png_p = FIGS / f"{stem}.png"
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    return pdf_p, png_p


# =============================================================================
# FIGURE 1: Spatial Replication & Microclimate Sensor Baselines
# =============================================================================

def make_fig1():
    meta = pd.read_csv(PROC / "uganda_canephora_metadata.csv")
    s1 = pd.read_csv(RES / "microclimate_sensor_summaries.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.55))
    plt.subplots_adjust(wspace=0.40, hspace=0.52)

    # Panel A: Uganda 21 true 5' climate cells
    ax = axes[0, 0]
    clean_ax(ax, grid_axis="both")
    cell_df = (
        meta.groupby(["cell_5m", "spatial_block"], as_index=False)
        .agg(lat=("lat", "mean"), lon=("lon", "mean"), n_trees=("sample_id", "size"),
             forests=("forest_id", lambda s: "/".join(sorted(set(s)))))
    )
    for b_idx, blk in enumerate(sorted(cell_df["spatial_block"].unique())):
        sub = cell_df[cell_df["spatial_block"] == blk]
        ax.scatter(
            sub["lon"], sub["lat"],
            s=18 + 3.2 * sub["n_trees"],
            color=BLOCK_COLS[b_idx % len(BLOCK_COLS)],
            edgecolors="black", linewidths=0.6, alpha=0.88,
            label=f"B{blk} ({len(sub)}c, $n$={int(sub['n_trees'].sum())})",
        )
    b5 = cell_df[cell_df["spatial_block"] == 5].iloc[0]
    ax.annotate(
        f"B5: 1 cell ({b5['forests']})\n$n$={int(b5['n_trees'])} trees",
        xy=(b5["lon"], b5["lat"]), xytext=(30.32, 2.38),
        fontsize=6.1, arrowprops=dict(arrowstyle="->", lw=0.7, color="black"),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#888888", lw=0.5),
    )
    ax.set_xlim(30.22, 33.42)
    ax.set_ylim(-1.25, 3.45)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title(r"Ugandan $C.\ canephora$: 21 true 5′ cells", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, handletextpad=0.25, borderpad=0.3, fontsize=6.0, markerscale=0.68)
    add_panel_label(ax, "A")

    # Panel B: Bolivia T. cacao (1.0 m loggers & gauges per Niether 2018a Sec 2.5-2.6)
    ax = axes[0, 1]
    clean_ax(ax)
    ni = s1[s1["archive"] == "Niether_2018_Bolivia_Cacao"]
    strata = ["AF_All", "SAFS_All", "BAR_All"]
    labels = ["Agroforest\n(AF)", "Successional\n(SAFS)", "Fallow\n(BAR)"]
    x = np.arange(len(strata))
    w = 0.26
    for idx_m, (metric, lbl, col) in enumerate([
        ("delta_tmax", r"$\Delta T_{\max}$", COL_BLUE),
        ("delta_tmean", r"$\Delta T_{\mathrm{mean}}$", COL_SKY),
        ("delta_tmin", r"$\Delta T_{\min}$", COL_ORANGE),
    ]):
        vals = [float(ni[(ni["stratum"] == st) & (ni["metric"] == metric)]["estimate"].iloc[0]) for st in strata]
        ax.bar(x + (idx_m - 1) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(-4.35, 1.55)
    ax.set_ylabel("Canopy − monoculture (°C)")
    ax.set_title(r"Bolivia $T.\ cacao$ (1.0 m; 137,064 h $T$)", pad=7)
    ax.legend(loc="lower left", frameon=False, ncol=1, fontsize=6.1)
    tf_rm = float(ni[(ni["stratum"] == "AF_SAFS_vs_MONO_Dry") & (ni["metric"] == "throughfall_rel_loss_record_mean")]["estimate"].iloc[0]) * 100
    tf_mm = float(ni[(ni["stratum"] == "AF_SAFS_vs_MONO_Dry") & (ni["metric"] == "throughfall_rel_loss_mm_weighted")]["estimate"].iloc[0]) * 100
    ax.text(0.03, 0.96, f"Dry throughfall loss (1.0 m; 120 combos):\n{tf_rm:.1f}% (rec) vs {tf_mm:.1f}% (mm)",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    add_panel_label(ax, "B")

    # Panel C: SW Ethiopia C. arabica canopy cooling slopes
    ax = axes[1, 0]
    clean_ax(ax)
    eth = s1[s1["archive"] == "Ayalew_2023_Ethiopia_Arabica"]
    specs = [
        ("Tmax_dry_n58_elev", "Dry\nelev\n($n$=58)", COL_BLUE),
        ("Tmax_dry_n58_elev_district", "Dry\n+dist\n($n$=58)", COL_SKY),
        ("Tmax_dry_n42_complete_elev_district", "Dry\n+dist\n($n$=42)", COL_GREEN),
        ("Tmax_wet_n58_elev_district", "Wet\n+dist\n($n$=58)", COL_AMBER),
        ("Tmax_wet_n42_complete_elev_district", "Wet\n+dist\n($n$=42)", COL_ORANGE),
    ]
    xs = np.arange(len(specs))
    ests, errs = [], []
    for st, _, _ in specs:
        row = eth[eth["stratum"] == st].iloc[0]
        est = float(row["estimate"])
        ci_half = 0.5 * (float(row["ci_hi"]) - float(row["ci_lo"]))
        ests.append(est)
        errs.append(ci_half)
    ax.bar(xs, ests, yerr=errs, capsize=2.5, width=0.56, color=[c for _, _, c in specs],
           edgecolor="black", linewidth=0.5, error_kw=dict(elinewidth=0.75, ecolor="black"))
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l, _ in specs], fontsize=6.0)
    ax.set_ylabel(r"$T_{\max}$ slope (°C per unit cover)")
    ax.set_title(r"SW Ethiopia $C.\ arabica$ canopy cooling", pad=7)
    add_panel_label(ax, "C")

    # Panel D: De Frenne (2019) Tropical Tmax slope vs open-sky Tmax (clearly labeled as regression slope, NOT alpha!)
    ax = axes[1, 1]
    clean_ax(ax)
    df_s = s1[(s1["archive"] == "DeFrenne_2019_Tropical") & (s1["metric"] == "open_sky_amplification_slope")]
    sub_order = [
        ("Tropical_Tmax_All55", "All 55\n(13 soil)", COL_ORANGE),
        ("Tropical_Tmax_OmitZhu", "Omit Zhu\n($n$=47)", COL_AMBER),
        ("Tropical_Tmax_gt0m", ">0 m\n($n$=35)", COL_SKY),
        ("Tropical_Tmax_ge0.5m", r"$\geq$0.5 m" + "\n($n$=28)", COL_BLUE),
        ("Tropical_Tmax_ge1m", r"$\geq$1.0 m" + "\n($n$=22)", COL_GREEN),
    ]
    ys = np.arange(len(sub_order))
    for i, (st, lbl, col) in enumerate(sub_order):
        r = df_s[df_s["stratum"] == st].iloc[0]
        est, lo, hi = float(r["estimate"]), float(r["ci_lo"]), float(r["ci_hi"])
        ax.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="o", color=col,
                    markersize=5.2, markeredgecolor="black", markeredgewidth=0.6,
                    ecolor="black", elinewidth=0.85, capsize=2.8)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=0.75)
    ax.set_yticks(ys)
    ax.set_yticklabels([l for _, l, _ in sub_order], fontsize=6.0)
    ax.invert_yaxis()
    ax.set_xlabel(r"Slope $d$(Buffering)/$dT_{\mathrm{open}}$ (°C °C$^{-1}$)")
    ax.set_title("Tropical buffering slope by height", pad=7)
    add_panel_label(ax, "D")

    return save_fig(fig, "Fig1_spatial_replication_and_microclimate")


# =============================================================================
# FIGURE 2: Spatial Transferability (5-Block vs 7-Forest) & Null Diagnostics
# =============================================================================

def make_fig2():
    cv_sum = pd.read_csv(RES / "nested_spatial_cv_summary.csv")
    nulls = pd.read_csv(RES / "cell_permutation_and_null_calibration.csv")
    cond_ab = pd.read_csv(RES / "conditional_climate_ablation.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.55))
    plt.subplots_adjust(wspace=0.40, hspace=0.55)

    # Panel A: Unconditional bounded cell-MSE across lambda (5-block 5' vs 7-forest 5' 3-PC)
    ax = axes[0, 0]
    clean_ax(ax)
    lams = [0.0001, 0.001, 0.01, 0.05, 0.1, 0.5, 1.0]
    l_strs = [f"{l:g}" for l in lams]
    for sp, pset, lbl, col, mk in [
        ("5_block_5m", "9_var", "5-blk 5′ (9-var)", COL_ORANGE, "o"),
        ("5_block_5m", "4_var_low_vif", "5-blk 5′ (4-var)", COL_BLUE, "s"),
        ("7_forest_5m", "train_pca_3", "7-for 5′ (3-PC)", COL_GREEN, "^"),
    ]:
        sub = cv_sum[(cv_sum["split"] == sp) & (cv_sum["predictor_set"] == pset) & (cv_sum["lambda_mode"].isin(l_strs))].copy()
        sub["lam_f"] = sub["lambda_mode"].astype(float)
        sub = sub.sort_values("lam_f")
        ax.plot(sub["lam_f"], sub["mse_geo_climate_bounded"], marker=mk, markersize=3.8,
                linewidth=1.35, color=col, label=lbl)
    b_ref = cv_sum[(cv_sum["split"] == "5_block_5m") & (cv_sum["predictor_set"] == "9_var") & (cv_sum["lambda_mode"] == "0.05")].iloc[0]
    ax.axhline(float(b_ref["mse_train_mean"]), color="black", linestyle="--", linewidth=0.95, label="5-blk Train Mean")
    ax.axhline(float(b_ref["mse_geo_bounded"]), color=COL_GRAY, linestyle=":", linewidth=0.95, label="5-blk Geo-Only")
    ax.set_xscale("log")
    ax.set_xlabel(r"Ridge penalty $\lambda$ (log scale)")
    ax.set_ylabel("Unconditional bounded cell MSE")
    ax.set_title("New-region MSE: 5-block vs 7-forest", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)
    add_panel_label(ax, "A")

    # Panel B: Bounded skill vs Geo-Only separating 5-block, 7-forest weighting, and local LOO
    ax = axes[0, 1]
    clean_ax(ax)
    r_5b = cv_sum[(cv_sum["split"] == "5_block_5m") & (cv_sum["predictor_set"] == "9_var") & (cv_sum["lambda_mode"] == "nested_inner_cv")].iloc[0]
    r_7f_3pc = cv_sum[(cv_sum["split"] == "7_forest_5m") & (cv_sum["predictor_set"] == "train_pca_3") & (cv_sum["lambda_mode"] == "1")].iloc[0]
    r_loo5 = cv_sum[(cv_sum["split"] == "loo_cell_5m") & (cv_sum["predictor_set"] == "9_var") & (cv_sum["lambda_mode"] == "nested_inner_cv")].iloc[0]
    r_loo30 = cv_sum[(cv_sum["split"] == "loo_cell_30s") & (cv_sum["predictor_set"] == "9_var") & (cv_sum["lambda_mode"] == "0.05")].iloc[0]
    bars_b = [
        ("5-blk\n9-var\n(nest)", 100.0 * float(r_5b["skill_vs_geo_bounded"]), COL_ORANGE),
        ("7-for\n3-PC\n(cell)", 100.0 * float(r_7f_3pc["skill_vs_geo_bounded"]), COL_GREEN),
        ("7-for\n3-PC\n(forest)", 100.0 * float(r_7f_3pc["fold_equal_skill_vs_geo_bounded"]), COL_AMBER),
        ("LOO 5′\n9-var\n(nest)", 100.0 * float(r_loo5["skill_vs_geo_bounded"]), COL_SKY),
        ("LOO 30″\n9-var\n(0.05)", 100.0 * float(r_loo30["skill_vs_geo_bounded"]), COL_BLUE),
    ]
    xs = np.arange(len(bars_b))
    vb = [v for _, v, _ in bars_b]
    ax.bar(xs, vb, width=0.56, color=[c for _, _, c in bars_b], edgecolor="black", linewidth=0.55)
    ax.axhline(0.0, color="black", linewidth=0.75)
    for i, v in enumerate(vb):
        va = "bottom" if v >= 0 else "top"
        off = 0.45 if v >= 0 else -0.55
        ax.text(i, v + off, f"{v:+.1f}%", ha="center", va=va, fontsize=6.0, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([l for l, _, _ in bars_b], fontsize=6.0)
    ax.set_ylabel("Bounded MSE skill vs Geo (%)")
    ax.set_title("Split, weighting & local interpolation", pad=7)
    ax.set_ylim(min(vb) - 2.6, max(vb) + 2.8)
    add_panel_label(ax, "B")

    # Panel C: Matched 9,999 cell-exchange tail proportions + constant-test-climate conditional r callout
    ax = axes[1, 0]
    clean_ax(ax)
    emp = nulls[nulls["analysis_type"] == "empirical_uganda_cell_exchange"]
    e_specs = [
        ("trees_204", "global_cell_exchange", 0.0001, "Trees\nGlob\n1e-4", COL_BLUE),
        ("trees_204", "within_block_cell_exchange", 0.0001, "Trees\nW-blk\n1e-4", COL_SKY),
        ("trees_204", "global_cell_exchange", 0.05, "Trees\nGlob\n0.05", COL_ORANGE),
        ("cell_means_21", "global_cell_exchange", 0.0001, "21c\nGlob\n1e-4", COL_GREEN),
        ("cell_means_21", "global_cell_exchange", 0.05, "21c\nGlob\n0.05", COL_AMBER),
    ]
    xs = np.arange(len(e_specs))
    tails = [float(emp[(emp["unit"] == u) & (emp["scheme"] == sc) & (emp["ridge_lambda"] == lm)].iloc[0]["tail_proportion"]) for u, sc, lm, _, _ in e_specs]
    ax.bar(xs, tails, width=0.56, color=[c for *_, c in e_specs], edgecolor="black", linewidth=0.55)
    ax.axhline(0.05, color="#C1121F", linestyle="--", linewidth=0.85, label="0.05 ref.")
    for i, t in enumerate(tails):
        ax.text(i, t + 0.025, f"{t:.3f}", ha="center", va="bottom", fontsize=6.0)
    c05 = cond_ab[(cond_ab["split"] == "5_block_5m") & (cond_ab["lambda_mode"] == "0.05")].iloc[0]
    ax.text(0.03, 0.96, f"Const. test clim. cond. $r$:\n{float(c05['cond_mean_r_constant_test_climate']):.3f} ({int(c05['cond_pos_r_const_folds'])}/5) vs {float(c05['cond_mean_r_rda1']):.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([l for *_, l, _ in e_specs], fontsize=6.0)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Cell-exchange tail proportion")
    ax.set_title("Exploratory cell exchange (9,999)", pad=7)
    add_panel_label(ax, "C")

    # Panel D: Synthetic null calibration (100 reps) + spatially correlated AF copula sensitivity
    ax = axes[1, 1]
    clean_ax(ax)
    cal = nulls[nulls["analysis_type"] == "synthetic_null_calibration"].set_index("scheme")
    cop = nulls[(nulls["analysis_type"] == "exploratory_spatial_af_copula_null") & (nulls["ridge_lambda"] == 0.0001)].set_index("scheme")
    c_labels = ["IID\n($F$=0)", "Drift\n($F$=.03)", "Spat. X\n(ind AF)", "Copula\nAF 0.5°"]
    x = np.arange(len(c_labels))
    w = 0.34
    v_left = [
        100.0 * float(cal.loc["synthetic_iid_F0.00", "fp_rate_at_005_v1_qr"]),
        100.0 * float(cal.loc["synthetic_drift_F0.03", "fp_rate_at_005_v1_qr"]),
        100.0 * float(cal.loc["synthetic_spatial_climate_F0.03", "fp_rate_at_005_v1_qr"]),
        100.0 * float(cop.loc["copula_clim1.5_af0.5_global", "fp_rate_at_005_matched_cell"]),
    ]
    v_right = [
        100.0 * float(cal.loc["synthetic_iid_F0.00", "fp_rate_at_005_matched_cell"]),
        100.0 * float(cal.loc["synthetic_drift_F0.03", "fp_rate_at_005_matched_cell"]),
        100.0 * float(cal.loc["synthetic_spatial_climate_F0.03", "fp_rate_at_005_matched_cell"]),
        100.0 * float(cop.loc["copula_clim1.5_af0.5_within_block", "fp_rate_at_005_matched_cell"]),
    ]
    ax.bar(x[:3] - w / 2, v_left[:3], width=w, color=COL_ORANGE, edgecolor="black", linewidth=0.55, label="Row-QR (mismatched)")
    ax.bar(x[:3] + w / 2, v_right[:3], width=w, color=COL_BLUE, edgecolor="black", linewidth=0.55, label="Matched cell (global)")
    ax.bar(x[3] - w / 2, v_left[3], width=w, color=COL_BLUE, edgecolor="black", linewidth=0.55, hatch="///")
    ax.bar(x[3] + w / 2, v_right[3], width=w, color=COL_GREEN, edgecolor="black", linewidth=0.55, label="Within-blk (copula)")
    ax.axhline(5.0, color="black", linestyle="--", linewidth=0.8)
    for i in range(4):
        y1 = v_left[i] + 3.0 if v_left[i] > 10 else v_left[i] + 6.5
        y2 = v_right[i] + 3.0 if v_right[i] > 10 else v_right[i] + 6.5
        ax.text(x[i] - w / 2, y1, f"{v_left[i]:.0f}%", ha="center", va="bottom", fontsize=6.0)
        ax.text(x[i] + w / 2, y2, f"{v_right[i]:.0f}%", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(x)
    ax.set_xticklabels(c_labels, fontsize=6.0)
    ax.set_ylim(0, 148)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Rejection rate at 0.05 (%)")
    ax.set_title("Null calibration & spatial-AF copula", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0)
    add_panel_label(ax, "D")

    return save_fig(fig, "Fig2_spatial_transferability_and_nulls")


# =============================================================================
# FIGURE 3: Decoupled Cross-Scoring, Per-GCM, Fixed-Judge & Known-Target Reversal
# =============================================================================

def make_fig3():
    cs = pd.read_csv(RES / "crossscore_holdout_summary.csv")
    by_g = pd.read_csv(RES / "chr_gcm_by_gcm_summary.csv")
    fj = pd.read_csv(RES / "fixed_judge_shuffle_summary.csv")
    neg = pd.read_csv(RES / "genomic_negative_controls_summary.csv")
    pwr = pd.read_csv(RES / "synthetic_positive_control_power.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.65))
    plt.subplots_adjust(wspace=0.42, hspace=0.54)

    # Panel A: 3x3 Decoupled Cross-Scoring Matrix (SSP5-8.5 late H1, equal-cell, Delta = Genomic - M0)
    ax = axes[0, 0]
    sub_cs = cs[(cs["aggregation"] == "equal_cell") & (cs["ssp"] == "ssp585") & (cs["horizon"] == "2061-2080") & (cs["hydro"] == "H1")]
    lams = [0.0001, 0.05, 1.0]
    mat = np.zeros((3, 3), dtype=float)
    for i, al in enumerate(lams):
        for j, jl in enumerate(lams):
            row = sub_cs[(np.isclose(sub_cs["action_lambda"], al)) & (np.isclose(sub_cs["judge_lambda"], jl))].iloc[0]
            mat[i, j] = float(row["genomic_minus_m0_pp"])
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-5.5, vmax=5.5, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = mat[i, j]
            txt_col = "white" if abs(v) > 3.2 else "black"
            wt = "bold" if i == j else "normal"
            ax.text(j, i, f"{v:+.2f}\npp", ha="center", va="center", fontsize=6.6, fontweight=wt, color=txt_col)
            if i == j:
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="black", linewidth=1.2))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0.0001", "0.05", "1"], fontsize=6.4)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["0.0001", "0.05", "1"], fontsize=6.4)
    ax.set_xlabel(r"Scoring (judge) $\lambda$")
    ax.set_ylabel(r"Selection (action) $\lambda$")
    ax.set_title(r"Decoupled $\Delta = G - M_0$ (SSP5-8.5 H1)", pad=7)
    add_panel_label(ax, "A")

    # Panel B: Per-GCM disaggregation (11-chr holdout, lam=0.0001, SSP5-8.5 late H1, equal-cell)
    ax = axes[0, 1]
    clean_ax(ax)
    gsub = by_g[(by_g["ridge_lambda"] == 0.0001) & (by_g["ssp"] == "ssp585") & (by_g["horizon"] == "2061-2080") & (by_g["hydro"] == "H1")]
    gcms = ["ACCESS-CM2", "MIROC6", "MPI-ESM1-2-HR"]
    g_labels = ["ACCESS\nCM2", "MIROC6", "MPI-ESM\n1-2-HR", "3-GCM\nMean"]
    rules_b = [("genomic", "Genomic", COL_BLUE), ("M0_climate_coords", r"$M_0$", COL_ORANGE), ("isotropic_with_PCs", r"$M_{\mathrm{iso}}$", COL_GREEN), ("fixed_30", "Fix 30%", COL_GRAY)]
    x = np.arange(len(g_labels))
    w = 0.19
    for ri, (rkey, rlbl, rcol) in enumerate(rules_b):
        vals = [float(gsub[(gsub["heldout_gcm"] == g) & (gsub["rule"] == rkey)]["mean_reduction_pct"].iloc[0]) for g in gcms]
        vals.append(float(np.mean(vals)))
        ax.bar(x + (ri - 1.5) * w, vals, width=w, color=rcol, edgecolor="black", linewidth=0.45, label=rlbl)
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(g_labels, fontsize=6.0)
    ax.set_ylim(0, 46)
    ax.set_ylabel("Held-out GO reduction (%)")
    ax.set_title(r"Per-GCM holdout ($\lambda=0.0001$, H1)", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, ncol=2, fontsize=6.0, columnspacing=0.5, handlelength=1.0)
    add_panel_label(ax, "B")

    # Panel C: Fixed-judge vs Self-scored 999-draw genotype shuffles (lam=0.0001)
    ax = axes[1, 0]
    clean_ax(ax)
    s_self_g = neg[(neg["control"] == "shuffle_trees") & (neg["ridge_lambda"] == 0.0001)].iloc[0]
    fj_g = fj[fj["scheme"] == "fixed_judge_shuffle_trees"].iloc[0]
    fj_w = fj[fj["scheme"] == "fixed_judge_shuffle_within_block"].iloc[0]
    bars_c = [
        ("Self-score\nshuffle", float(s_self_g["median_tree_gain_pct"]), float(s_self_g["q025_tree_gain_pct"]), float(s_self_g["q975_tree_gain_pct"]), COL_ORANGE),
        ("Fixed\nglobal", float(fj_g["shuffle_median_pct"]), float(fj_g["shuffle_q025_pct"]), float(fj_g["shuffle_q975_pct"]), COL_SKY),
        ("Fixed\nw/in-blk", float(fj_w["shuffle_median_pct"]), float(fj_w["shuffle_q025_pct"]), float(fj_w["shuffle_q975_pct"]), COL_GREEN),
        ("Obs.\nGenomic", float(fj_g["observed_genomic_pct"]), np.nan, np.nan, COL_BLUE),
        ("Fixed\n30%", float(fj_g["fixed_30_pct"]), np.nan, np.nan, COL_GRAY),
    ]
    xs = np.arange(len(bars_c))
    for i, (lbl, val, qlo, qhi, col) in enumerate(bars_c):
        ax.bar(i, val, width=0.58, color=col, edgecolor="black", linewidth=0.55)
        if np.isfinite(qlo):
            ax.errorbar(i, val, yerr=[[val - qlo], [qhi - val]], fmt="none", ecolor="black", elinewidth=0.9, capsize=2.6)
        ax.text(i, (qhi if np.isfinite(qhi) else val) + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    ax.text(0.97, 0.96, f"Diag. $\\geq$obs (not $P$):\nGlob {int(fj_g['diagnostic_n_ge_observed_not_pvalue'])}/999\nW-blk {int(fj_w['diagnostic_n_ge_observed_not_pvalue'])}/999",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars_c], fontsize=6.0)
    ax.set_ylim(0, 52)
    ax.set_ylabel("GO reduction (%)")
    ax.set_title("Self-scored vs fixed-judge shuffles", pad=7)
    add_panel_label(ax, "C")

    # Panel D: Split-locus agreement vs. planted-target recovery (baseline_thermal_bio5_bio1)
    ax = axes[1, 1]
    clean_ax(ax)
    pb = pwr[pwr["experiment"] == "baseline_thermal_bio5_bio1"]
    for lam, col, mk in [(0.0001, COL_BLUE, "o"), (0.05, COL_ORANGE, "s")]:
        sub = pb[pb["ridge_lambda"] == lam].sort_values("snr")
        ax.plot(sub["snr"], sub["genomic_minus_m0_on_split_pp"], marker=mk, markersize=4.0,
                linewidth=1.45, color=col, linestyle="-", label=rf"Split ($\lambda$={lam:g})")
        ax.plot(sub["snr"], sub["genomic_minus_m0_on_true_pp"], marker=mk, markersize=3.8,
                linewidth=1.45, color=col, linestyle="--", markerfacecolor="white", label=rf"Target ($\lambda$={lam:g})")
    # Mark Miso at SNR=2, lam=0.0001
    r2_lo = pb[(pb["ridge_lambda"] == 0.0001) & (pb["snr"] == 2.0)].iloc[0]
    r2_hi = pb[(pb["ridge_lambda"] == 0.05) & (pb["snr"] == 2.0)].iloc[0]
    ax.scatter([2.0], [float(r2_lo["miso_minus_m0_on_true_pp"])], marker="D", s=26, color=COL_GREEN, edgecolor="black", linewidth=0.5, zorder=6, label=r"$M_{\mathrm{iso}}$ true (1e-4)")
    ax.axhline(0.0, color="black", linewidth=0.75)
    ax.annotate("Split-locus wins: 20/20\nTarget wins: 0/20", xy=(2.0, float(r2_hi["genomic_minus_m0_on_true_pp"])),
                xytext=(2.18, -12.5), fontsize=6.0, fontweight="bold", color=COL_ORANGE,
                arrowprops=dict(arrowstyle="->", lw=0.75, color=COL_ORANGE))
    ax.set_ylim(-23.5, 39.5)
    ax.set_yticks([-20, -10, 0, 10, 20, 30])
    ax.set_xlabel("Planted signal-to-noise (SNR)")
    ax.set_ylabel(r"$\Delta = \mathrm{Genomic} - M_0$ (pp)")
    ax.set_title("Split-locus vs target wins", pad=7)
    ax.legend(loc="upper center", frameon=True, framealpha=0.95, fontsize=6.0, ncol=2, columnspacing=0.65, handlelength=1.25, borderpad=0.25)
    add_panel_label(ax, "D")

    return save_fig(fig, "Fig3_genomic_incremental_value")


# =============================================================================
# FIGURE 4: Baseline c0, Hydrology Ablation, 0-75% Curves & Within-Fold PC-RF
# =============================================================================

def make_fig4():
    base = pd.read_csv(RES / "baseline_canopy_sensitivity.csv")
    hyd = pd.read_csv(RES / "hydrology_ablation_and_operator_sensitivity.csv")
    curv = pd.read_csv(RES / "canopy_cover_curves_0_to_75.csv")
    pcrf = pd.read_csv(RES / "pcrf_vs_prda_extrapolation.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.55))
    plt.subplots_adjust(wspace=0.42, hspace=0.52)

    # Panel A: Historical baseline canopy c0 (cap 50%, refit W, SSP5-8.5 late H1, tree-weighted) + lam=1.0 point
    ax = axes[0, 0]
    clean_ax(ax)
    bsub = base[(base["ridge_lambda"] == 0.0001) & (base["ssp"] == "ssp585") & (base["horizon"] == "2061-2080") & (base["hydro"] == "H1") & (base["cap_pct"] == 50.0) & (base["mapping"] == "refit_W") & (base["weight"] == "tree")].sort_values("c0_pct")
    b1 = base[(base["ridge_lambda"] == 1.0) & (base["ssp"] == "ssp585") & (base["horizon"] == "2061-2080") & (base["hydro"] == "H1") & (base["cap_pct"] == 50.0) & (base["mapping"] == "refit_W") & (base["weight"] == "tree")].sort_values("c0_pct")
    c0s = bsub["c0_pct"].values
    ax.plot(c0s, bsub["best_vs_removal_pct"], marker="o", markersize=4.1, color=COL_BLUE, linewidth=1.4, label=r"vs removal ($c$=0)")
    ax.plot(c0s, bsub["best_vs_retention_forced_pct"], marker="s", markersize=4.1, color=COL_ORANGE, linewidth=1.4, label=r"vs retain (1e-4, cap)")
    ax.plot(c0s, bsub["best_vs_retention_allow_retain_pct"], marker="^", markersize=3.8, color=COL_GREEN, linestyle="--", linewidth=1.2, label=r"vs retain (allow $c_0$)")
    ax.plot(b1["c0_pct"].values, b1["best_vs_retention_forced_pct"].values, marker="D", markersize=3.5, color=COL_PURPLE, linestyle=":", linewidth=1.2, label=r"vs retain ($\lambda$=1)")
    ax.axhline(0.0, color="black", linewidth=0.75)
    ax.set_xticks(c0s)
    ax.set_xlabel(r"Historical baseline canopy $c_0$ (%)")
    ax.set_ylabel("Relative GO reduction (%)")
    ax.set_title(r"Baseline $c_0$ denominator effect (cap 50%)", pad=7)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=6.0)
    add_panel_label(ax, "A")

    # Panel B: Hydrological ablation & lambda reversal
    ax = axes[0, 1]
    clean_ax(ax)
    hsub = hyd[(hyd["analysis_group"] == "hydrology_ablation") & (hyd["ssp"] == "ssp585") & (hyd["horizon"] == "2061-2080") & (hyd["weight"] == "tree")]
    ab_list = [("actual", "Actual"), ("undo_dry_BIO14_17", "Undo dry\n(BIO14/17)"), ("undo_all_rain", "Undo all\nrain")]
    x = np.arange(len(ab_list))
    w = 0.25
    for idx_h, (hname, col) in enumerate([("H0", COL_BLUE), ("H1", COL_GREEN), ("H2", COL_ORANGE)]):
        vals = [float(hsub[(hsub["ridge_lambda"] == 0.0001) & (hsub["hydro"] == hname) & (hsub["ablation"] == ab)]["mean_gain_pct"].iloc[0]) for ab, _ in ab_list]
        ax.bar(x + (idx_h - 1) * w, vals, width=w, color=col, edgecolor="black", linewidth=0.5, label=f"{hname} ($\\lambda$=1e-4)")
    x_rev = len(ab_list)
    for idx_h, (hname, col) in enumerate([("H0", COL_BLUE), ("H1", COL_GREEN), ("H2", COL_ORANGE)]):
        v05 = float(hsub[(hsub["ridge_lambda"] == 0.05) & (hsub["hydro"] == hname) & (hsub["ablation"] == "actual")]["mean_gain_pct"].iloc[0])
        ax.bar(x_rev + (idx_h - 1) * w, v05, width=w, color=col, edgecolor="black", linewidth=0.5, hatch="///")
    ax.set_xticks(list(x) + [x_rev])
    ax.set_xticklabels([l for _, l in ab_list] + [r"Actual" + "\n($\\lambda$=0.05)"], fontsize=6.0)
    ax.set_ylabel("Mean GO reduction (%)")
    ax.set_title("Precipitation ablation & $\\lambda$ reversal", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.0)
    add_panel_label(ax, "B")

    # Panel C: Untruncated 0-75% canopy cover curves
    ax = axes[1, 0]
    clean_ax(ax)
    csub = curv[(curv["ssp"] == "ssp585") & (curv["horizon"] == "2061-2080")]
    for hname, col in [("H0", COL_BLUE), ("H1", COL_GREEN), ("H2", COL_ORANGE)]:
        s_1e4 = csub[(csub["ridge_lambda"] == 0.0001) & (csub["hydro"] == hname)].sort_values("cover_pct")
        s_005 = csub[(csub["ridge_lambda"] == 0.05) & (csub["hydro"] == hname)].sort_values("cover_pct")
        ax.plot(s_1e4["cover_pct"], s_1e4["mean_reduction_tree_pct"], color=col, linewidth=1.5, label=f"{hname} (1e-4)")
        ax.plot(s_005["cover_pct"], s_005["mean_reduction_tree_pct"], color=col, linewidth=1.1, linestyle="--", alpha=0.85)
    ax.axvline(30.0, color=COL_GRAY, linestyle=":", linewidth=0.85)
    ax.axvline(50.0, color="black", linestyle=":", linewidth=0.85)
    ax.axhline(0.0, color="black", linewidth=0.65)
    ax.set_xlim(0, 75)
    ax.set_ylim(-68, 42)
    ax.set_xlabel("Canopy cover (%) — untruncated 0–75%")
    ax.set_ylabel("Mean GO reduction (%)")
    ax.set_title(r"Untruncated response (solid 1e-4, dash 0.05)", pad=7)
    ax.legend(loc="lower left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=3, columnspacing=0.6, handlelength=1.2)
    add_panel_label(ax, "C")

    # Panel D: Same-grid (0-50%, 1%p) pRDA vs PC-RF w/ per-condition 5-seed [min, max] & within-fold PC1 OOB vs CV
    ax = axes[1, 1]
    clean_ax(ax)
    psub = pcrf[(pcrf["ssp"] == "ssp585") & (pcrf["horizon"] == "2061-2080") & (pcrf["hydro"] == "H1") & (pcrf["cover_grid"] == "dense51_1pp")].set_index("model")
    m_order = [
        ("pRDA_lam1e4_unconstrained", "pRDA\n(1e-4)", COL_BLUE),
        ("pRDA_lam1e4_clamped", "pRDA\nclamp", COL_SKY),
        ("pRDA_lam005_unconstrained", "pRDA\n(0.05)", COL_AMBER),
        ("PC_RF_clamped", "PC-RF\nclamp", COL_GREEN),
        ("PC_RF_linear_tail", "PC-RF\nlinear", COL_ORANGE),
    ]
    xs = np.arange(len(m_order))
    vg = [float(psub.loc[m, "mean_gain_tree_pct"]) for m, _, _ in m_order]
    ax.bar(xs, vg, width=0.56, color=[c for _, _, c in m_order], edgecolor="black", linewidth=0.55)
    for i, (m, _, _) in enumerate(m_order):
        v = vg[i]
        top_y = v
        if m.startswith("PC_RF"):
            smin = float(psub.loc[m, "pcrf_5seed_min_pct"])
            smax = float(psub.loc[m, "pcrf_5seed_max_pct"])
            ax.errorbar(i, v, yerr=[[max(0.0, v - smin)], [max(0.0, smax - v)]], fmt="none", ecolor="black", elinewidth=0.95, capsize=2.8)
            top_y = max(v, smax)
        ax.text(i, top_y + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    oob_v = float(psub.loc["PC_RF_clamped", "pcrf_foldclean_pc1_oob_r2"])
    sp_v = float(psub.loc["PC_RF_clamped", "pcrf_foldclean_pc1_spatial_cv_r2"])
    sp_str = f"{sp_v:+.2f}".replace("-", "−")
    ax.text(0.97, 0.96, f"Within-fold PC1 $R^2$:\nTrain OOB {oob_v:+.2f}\nSpatial CV {sp_str}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l, _ in m_order], fontsize=6.0)
    ax.set_ylim(0, max(vg) + 9.0)
    ax.set_ylabel("Self-scored GO reduction (%)")
    ax.set_title("Same-grid (0–50%) pRDA vs PC-RF", pad=7)
    add_panel_label(ax, "D")

    return save_fig(fig, "Fig4_baselines_hydrology_and_pcrf")


# =============================================================================
# FIGURE 5: 7-Lambda Reversal, Priority Exact Nulls, Analogue (-1.64%) & Regret
# =============================================================================

def make_fig5():
    be = pd.read_csv(RES / "breakeven_and_reversal_diagnostics.csv")
    pri = pd.read_csv(RES / "priority_cell_sensitivity.csv")
    mat = pd.read_csv(RES / "climate_analogue_matching.csv")
    reg = pd.read_csv(RES / "climate_analogue_gcm_regret.csv")

    fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.65))
    plt.subplots_adjust(wspace=0.42, hspace=0.54)

    # Panel A: 7-lambda universal reversal & fixed-30% worsening out of 756 + operator sensitivity callout
    ax = axes[0, 0]
    clean_ax(ax)
    ga = be[(be["record_type"] == "gcm_regime_audit") & (be["gcm"] != "ensemble_mean")]
    gsum = ga.groupby("ridge_lambda", as_index=False)[["universal_reversal_cells", "fixed30_worse_cells"]].sum().sort_values("ridge_lambda")
    ax.plot(gsum["ridge_lambda"], gsum["universal_reversal_cells"], marker="o", markersize=4.3, color=COL_ORANGE, linewidth=1.5, label="All $c>0$ worse / 756")
    ax.plot(gsum["ridge_lambda"], gsum["fixed30_worse_cells"], marker="s", markersize=4.1, color=COL_BLUE, linewidth=1.4, linestyle="--", label="Fixed 30% worse / 756")
    for _, r in gsum.iterrows():
        lam_v = float(r["ridge_lambda"])
        yv = float(r["universal_reversal_cells"])
        if lam_v == 0.0001:
            ax.annotate("0", xy=(lam_v, yv), xytext=(4, 4), textcoords="offset points", ha="left", va="bottom", fontsize=6.0, fontweight="bold", color=COL_ORANGE)
        elif lam_v == 0.05:
            ax.annotate(f"{int(yv)}", xy=(lam_v, yv), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=COL_ORANGE)
        elif lam_v == 1.0:
            ax.annotate(f"{int(yv)}", xy=(lam_v, yv), xytext=(-2, -13), textcoords="offset points", ha="right", va="top", fontsize=6.0, fontweight="bold", color=COL_ORANGE)
    sens = be[(be["record_type"] == "ssp245_mid_H2_operator_sensitivity") & (be["ridge_lambda"] == 0.0001)].set_index("param_set")
    ax.text(0.03, 0.96,
            f"SSP2-4.5 H2 (30%, 1e-4) trees:\nmm={int(sens.loc['consensus_mm_weighted','fixed30_worse_trees'])}, env={int(sens.loc['consensus_eth_envcover58','fixed30_worse_trees'])}, base={int(sens.loc['consensus_empirical','fixed30_worse_trees'])}, eth42={int(sens.loc['consensus_eth_dist42','fixed30_worse_trees'])}\n1.3m={int(sens.loc['consensus_closure_1_3m_rec','fixed30_worse_trees'])}, ≥1m $\\alpha$+$T_{{\\mathrm{{ref}}}}$={int(sens.loc['consensus_air_1m','fixed30_worse_trees'])}",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    ax.set_xscale("log")
    ax.set_ylim(-35, 920)
    ax.set_yticks([0, 200, 400, 600, 756])
    ax.set_xlabel(r"Ridge penalty $\lambda$ (log scale)")
    ax.set_ylabel("Worsened cell-GCM-regimes (/756)")
    ax.set_title(r"Reversal across $\lambda$ & operators", pad=7)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=True, framealpha=0.92, fontsize=6.0)
    add_panel_label(ax, "A")

    # Panel B: 21-cell priority stability with SEPARATE exact independent nulls (76.19% top-5, 71.43% top-6)
    ax = axes[0, 1]
    clean_ax(ax)
    p50 = pri[(pri["ridge_lambda"] == 0.0001) & (pri["ssp"] == "ssp585") & (pri["hydro"] == "H1") & (pri["cap_pct"] == 50.0)].iloc[0]
    p80 = pri[(pri["ridge_lambda"] == 0.0001) & (pri["ssp"] == "ssp585") & (pri["hydro"] == "H1") & (pri["cap_pct"] == 80.0)].iloc[0]
    bars = [
        ("Opt.\ntop-5c", float(p50["opt_top5_cell_dropout_pct"]), COL_BLUE),
        ("Opt.\ntop-6c", float(p50["opt_top6_cell_dropout_pct"]), COL_SKY),
        ("Het. c\n50%", float(p50["hetero_cell_top5_dropout_pct"]), COL_GREEN),
        ("Het. c\n80%", float(p80["hetero_cell_top5_dropout_pct"]), COL_AMBER),
        ("Het. t\n50%", float(p50["hetero_tree_indep_dropout_pct"]), COL_ORANGE),
    ]
    xs = np.arange(len(bars))
    ax.bar(xs, [v for _, v, _ in bars], width=0.56, color=[c for _, _, c in bars], edgecolor="black", linewidth=0.55)
    n5 = float(p50["independent_null_top5_dropout_pct"])
    n6 = float(p50["independent_null_top6_dropout_pct"])
    ax.axhline(n5, color="#C1121F", linestyle="--", linewidth=0.85, label=f"Top-5 null ({n5:.1f}%)")
    ax.axhline(n6, color=COL_PURPLE, linestyle=":", linewidth=0.95, label=f"Top-6 null ({n6:.1f}%)")
    for i, (_, v, _) in enumerate(bars):
        # Put label cleanly above bar without colliding with 71.4%/76.2% lines
        y_txt = v + 6.0 if 66.0 <= v <= 77.0 else v + 2.0
        ax.text(i, y_txt, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for l, _, _ in bars], fontsize=6.0)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Top-priority dropout (%)")
    ax.set_title("21-cell priority vs. random nulls", pad=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.0, ncol=1)
    add_panel_label(ax, "B")

    # Panel C: 21-cell climate-analogue source matching (equal-cell) — y_min lowered so -1.64% bar is visible!
    ax = axes[1, 0]
    clean_ax(ax)
    ms = mat[(mat["ridge_lambda"] == 0.0001) & (mat["ssp"] == "ssp585") & (mat["horizon"] == "2061-2080") & (mat["hydro"] == "H1") & (mat["weight"] == "cell")].set_index("pool")
    pools = [("all_21_cells", "All 21"), ("exclude_own_cell", "Excl.\ncell"), ("exclude_own_block", "Excl.\nblock"), ("dist_le_50km", r"$\leq$50" + "\nkm"), ("dist_le_100km", r"$\leq$100" + "\nkm")]
    x = np.arange(len(pools))
    w = 0.25
    v_mac = [float(ms.loc[k, "macro_source_only_pct"]) for k, _ in pools]
    v_seq = [float(ms.loc[k, "sequential_pct"]) for k, _ in pools]
    v_jnt = [float(ms.loc[k, "joint_pct"]) for k, _ in pools]
    ax.bar(x - w, v_mac, width=w, color=COL_GRAY, edgecolor="black", linewidth=0.5, label="Macro source")
    ax.bar(x, v_seq, width=w, color=COL_SKY, edgecolor="black", linewidth=0.5, label="Sequential")
    ax.bar(x + w, v_jnt, width=w, color=COL_BLUE, edgecolor="black", linewidth=0.5, label="Joint (src, $c^*$)")
    ax.axhline(0.0, color="black", linewidth=0.75)
    loc_sh = float(ms.loc["all_21_cells", "local_shade_pct"])
    ax.axhline(loc_sh, color=COL_ORANGE, linestyle="--", linewidth=0.95, label=f"Local ({loc_sh:.1f}%)")
    # Annotate the negative -1.64% excl-block macro bar explicitly so it is unmistakable
    neg_val = v_mac[2]
    ax.text(x[2] - w, neg_val - 1.2, f"{neg_val:.1f}%", ha="center", va="top", fontsize=6.0, color=COL_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in pools], fontsize=6.0)
    ax.set_ylim(-9.5, 64)
    ax.set_ylabel("Equal-cell GO reduction (%)")
    ax.set_title("21-cell analogue matching (cell-eq)", pad=7)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.45, handlelength=1.0)
    add_panel_label(ax, "C")

    # Panel D: Leave-one-GCM-out analogue stability with actual per-scope training-selected unanimity
    ax = axes[1, 1]
    clean_ax(ax)
    rs = reg[(reg["ridge_lambda"] == 0.0001) & (reg["ssp"] == "ssp585") & (reg["horizon"] == "2061-2080") & (reg["hydro"] == "H1") & (reg["scope"] == "leave_one_gcm_out")]
    caps = [("dist_le_0km", "0\n(local)"), ("dist_le_25km", "25"), ("dist_le_50km", "50"), ("dist_le_100km", "100"), ("unlimited_21cells", "All")]
    xs = np.arange(len(caps))
    for rname, lbl, col, mk in [
        ("joint_mean", "Joint mean", COL_BLUE, "o"),
        ("minimax_regret", "Minimax regret", COL_GREEN, "s"),
        ("sequential_mean", "Sequential", COL_ORANGE, "^"),
    ]:
        sub = rs[rs["rule"] == rname].set_index("pool")
        vals = [float(sub.loc[k, "mean_reduction_pct"]) for k, _ in caps]
        ax.plot(xs, vals, marker=mk, markersize=4.2, linewidth=1.45, color=col, label=lbl)
    sub_j = rs[rs["rule"] == "joint_mean"].set_index("pool")
    u_0 = int(sub_j.loc["dist_le_0km", "train_selection_unanimous_cells_of_21"])
    u_25 = int(sub_j.loc["dist_le_25km", "train_selection_unanimous_cells_of_21"])
    u_all = int(sub_j.loc["unlimited_21cells", "train_selection_unanimous_cells_of_21"])
    in_s = float(reg[(reg["ridge_lambda"] == 0.0001) & (reg["ssp"] == "ssp585") & (reg["horizon"] == "2061-2080") & (reg["hydro"] == "H1") & (reg["scope"] == "in_sample_3gcm") & (reg["pool"] == "unlimited_21cells") & (reg["rule"] == "joint_mean")]["mean_reduction_pct"].iloc[0])
    ax.scatter([xs[-1]], [in_s], marker="*", s=68, color="#C1121F", zorder=6, label=f"In-sample ({in_s:.1f}%)")
    ax.text(0.03, 0.96, f"LOO train unanimity:\n0km {u_0}/21, 25km {u_25}/21, All {u_all}/21",
            transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
            bbox=dict(boxstyle="round,pad=0.20", fc="#F8F9FA", ec="#CCCCCC", lw=0.5))
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in caps], fontsize=6.0)
    ax.set_ylim(22.5, 38.8)
    ax.set_xlabel("Maximum analogue transfer cap (km)")
    ax.set_ylabel("Held-out GCM reduction (%)")
    ax.set_title("Leave-one-GCM-out analogue stability", pad=7)
    ax.legend(loc="lower center", frameon=True, framealpha=0.94, fontsize=6.0, ncol=2, columnspacing=0.95, handlelength=1.1)
    add_panel_label(ax, "D")

    return save_fig(fig, "Fig5_breakeven_priority_and_analogue")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: 200-Rep Paired Stress Test Bidirectional Discordance
# =============================================================================

@plt.rc_context()
def make_figs1():
    from matplotlib import transforms
    from matplotlib.patches import Rectangle

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": "#60737b",
        "xtick.color": "#304853",
        "ytick.color": "#253745",
        "text.color": "#173444",
    })

    d = pd.read_csv(RES / "synthetic_fresh200_draws.csv.gz")
    names = ["thermal", "neutral_independent", "projected_005"]
    labels = ["Original axis", "Neutral PCs", "Projected axis"]
    fig = plt.figure(figsize=(6.35, 3.55))
    left, box, shift = 0.212, 0.222, 0.328
    colors = [COL_BLUE, COL_ORANGE]
    axes = [fig.add_axes([left + shift * i, 0.210, box, 0.595]) for i in range(2)]
    y = np.array([6.4, 5.4, 3.95, 2.95, 1.5, 0.5])

    for i, ax in enumerate(axes):
        ax.set_ylim(-0.15, 7.15)
        ax.set_xlim(-24.0, 24.5)
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.tick_params(length=0, pad=4, labelsize=7.0)
        ax.grid(axis="x", color="#dce5e8", lw=0.6, zorder=-1)
        ax.set_yticks([])
        ax.patch.set_alpha(0)
        ax.axvline(0, color="#829ba6", lw=0.85, zorder=0)
        ax.set_title(["Held-out loci", "Planted target"][i], pad=8, color=colors[i], weight="bold", fontsize=8.3)
        ax.text(-0.06, 1.035, "AB"[i], transform=ax.transAxes, fontsize=14, weight="bold", va="bottom", color="#111111")
        ax.text(1.035, 1.042, "G wins", transform=ax.transAxes, fontsize=7.0, ha="left", weight="bold")

    ay = transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    fig.text(0.015, 0.831, "Design", fontsize=7.0, weight="bold")
    fig.text(0.165, 0.831, "Shift", fontsize=7.0, weight="bold", ha="center")
    fig.text(0.932, 0.831, "Discordant", fontsize=7.0, weight="bold", ha="center")

    for h, design in enumerate(names):
        mid = y[2 * h] - 0.5
        if h == 1:
            fig.add_artist(Rectangle((0.005, mid - 1.17), 0.99, 2.34, transform=ay, color="#EFF5F7", zorder=-2, lw=0))
        fig.text(0.015, mid, labels[h], transform=ay, ha="left", va="center", fontsize=7.0, weight="bold")
        for j, fraction in enumerate([1.0, 0.1]):
            yy = y[2 * h + j]
            f = d.loc[(d["design"] == design) & np.isclose(d["fraction"], fraction)]
            assert len(f) == 200 and f["rep"].nunique() == 200
            sx = f["delta_split_pp"]
            tx = f["delta_true_pp"]
            is_disc = ((sx > 1e-6) & (tx < -1e-6)) | ((sx < -1e-6) & (tx > 1e-6))
            fig.text(0.165, yy, f"{100 * fraction:.0f}%", transform=ay, ha="center", va="center", fontsize=7.0)
            fig.text(0.932, yy, f"{int(is_disc.sum())}/200", transform=ay, ha="center", va="center", fontsize=7.1, weight="bold")
            for i, (ax, v) in enumerate(zip(axes, (sx, tx))):
                mu = float(v.mean())
                err = 1.96 * float(v.sem())
                ax.plot([0, mu], [yy, yy], lw=1.35, color=colors[i], zorder=1)
                ax.errorbar(mu, yy, xerr=err, fmt=["o", "D"][i], ms=4.2, capsize=2.5, markeredgewidth=0.6, lw=0.8, color=colors[i], zorder=2)
                lbl_val = f"{mu:+.2f}".replace("-", "−")
                bg = "white" if h != 1 else "#EFF5F7"
                if abs(mu) > 10.0:
                    ax.annotate(lbl_val, xy=(mu, yy), xytext=(0, 5.5), textcoords="offset points",
                                ha="center", va="bottom", color=colors[i], fontsize=6.5, weight="bold",
                                bbox=dict(facecolor=bg, edgecolor="none", pad=0.15))
                else:
                    ax.annotate(lbl_val, xy=(mu, yy), xytext=(5, 0), textcoords="offset points",
                                ha="left", va="center", color=colors[i], fontsize=6.5, weight="bold",
                                bbox=dict(facecolor=bg, edgecolor="none", pad=0.20))
                fig.text(left + shift * i + box * 1.125, yy, f"{int((v > 1e-6).sum())}/200", transform=ay, ha="center", va="center", fontsize=7.0)

    fig.text(0.49, 0.088, r"Difference in offset reduction, genomic rule (G) minus $\it{M}_0$ (percentage points)", ha="center", fontsize=8.0)
    fig.text(0.49, 0.020, "Discordant counts include both directions of rank disagreement. Error bars show 1.96 Monte Carlo standard errors on each side.", ha="center", fontsize=6.2, color="#354B55")
    return save_fig(fig, "FigS1_known_target_200rep_boundary")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Post Hoc Infinite-Locus Ridge Rotation Limit (No PCs)
# =============================================================================

@plt.rc_context()
def make_figs2():
    d = pd.read_csv(RES / "posthoc_nopc_limit_cells.csv")
    assert (d["split_delta_pp"] > 0).all() and (d["target_delta_pp"] < 0).all() and len(d) == 21

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.6,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#444444",
        "axes.linewidth": 0.75,
        "axes.axisbelow": True,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.35, 2.85))
    fig.subplots_adjust(left=0.095, right=0.975, top=0.835, bottom=0.295, wspace=0.34)
    x = d["cover_target"].values

    for ax, ttl, lab in zip((ax_a, ax_b), ("Chosen cover (%)", "Difference in reduction (pp)"), ("A", "B")):
        ax.set_title(ttl, pad=8, fontweight="bold", fontsize=8.4)
        ax.text(-0.175, 1.07, lab, fontsize=14, fontweight="bold", transform=ax.transAxes, color="#111111")
        ax.grid(lw=0.5, color="#E4EAEE")
        ax.tick_params(length=2.5, pad=3, labelsize=6.8)
        ax.set_xlabel("Target-optimal cover (%)", fontsize=7.4)
        ax.set_xlim(10, 40)
        ax.set_xticks([10, 15, 20, 25, 30, 35, 40])

    ax_a.plot([10, 40], [10, 40], color="#666666", ls="--", lw=1.0, label="Target optimum")
    ax_a.scatter(x, d["cover_M0"], c=COL_GREEN, marker="D", s=16, edgecolors="white", linewidth=0.45, label=r"$\it{M}_0$", zorder=4)
    ax_a.scatter(x, d["cover_limit"], c=COL_BLUE, marker="o", s=18, edgecolors="white", linewidth=0.45, label="Genomic limit", zorder=4)
    ax_a.set_ylim(0, 40)
    ax_a.set_yticks([0, 10, 20, 30, 40])

    ax_b.set_ylim(-80, 100)
    ax_b.set_yticks([-80, -40, 0, 40, 80])
    ax_b.axhline(0, color="#444444", lw=0.9)
    ax_b.scatter(x, d["split_delta_pp"], c=COL_BLUE, marker="o", s=18, edgecolors="white", linewidth=0.45, label="Held-out metric", zorder=4)
    ax_b.scatter(x, d["target_delta_pp"], c=COL_ORANGE, marker="s", s=17, edgecolors="white", linewidth=0.45, label="Planted target", zorder=4)

    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, -0.31), frameon=False, ncol=3, handlelength=1.2, columnspacing=0.75, handletextpad=0.30, fontsize=6.6)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, -0.31), frameon=False, ncol=2, handlelength=1.2, columnspacing=0.90, handletextpad=0.30, fontsize=6.6)
    return save_fig(fig, "FigS2_ridge_rotation_limit")


def audit_figures(pdf_paths):
    print("\n=== Quantitative PyMuPDF Figure Geometry Check ===", flush=True)
    all_pass = True
    report = []
    for p in pdf_paths:
        expected_panels = 2 if p.name.startswith("FigS") else 4
        doc = fitz.open(p)
        page = doc[0]
        w_in = page.rect.width / 72.0
        h_in = page.rect.height / 72.0
        fonts = page.get_fonts(full=True)
        type3 = sum(1 for f in fonts if "type3" in str(f[2]).lower())
        sizes = []
        panel_letters = 0
        sub_tokens = {"max", "min", "mean", "open", "iso", "ref", "0", "1", "2", "3", "4", "-1", "-2", "-3", "-4", "−1", "−2", "−3", "−4", "g", "u", "*"}
        for blk in page.get_text("dict")["blocks"]:
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                line_max = max((float(sp.get("size", 0.0)) for sp in line.get("spans", []) if sp.get("text", "").strip()), default=0.0)
                for span in line.get("spans", []):
                    txt = span.get("text", "").strip()
                    sz = float(span.get("size", 0.0))
                    if not txt:
                        continue
                    if txt in ("A", "B", "C", "D") and sz >= 13.0:
                        panel_letters += 1
                    elif txt in sub_tokens and sz < 0.80 * line_max:
                        continue
                    elif len(txt) > 1 or txt.isdigit():
                        sizes.append(sz)
        min_sz = min(sizes) if sizes else 0.0
        ok = (w_in <= 6.50) and (type3 == 0) and (panel_letters == expected_panels) and (min_sz >= 6.0)
        all_pass = all_pass and ok
        rec = {
            "figure": p.name, "width_in": round(w_in, 2), "height_in": round(h_in, 2),
            "type3_fonts": type3, "panel_14pt_count": panel_letters,
            "expected_panels": expected_panels,
            "min_base_pt": round(min_sz, 2), "status": "PASS" if ok else "FAIL",
        }
        report.append(rec)
        print(f"  {rec['figure']}: {rec['width_in']}x{rec['height_in']} in | Type3={type3} | 14pt panels={panel_letters}/{expected_panels} | min_pt={rec['min_base_pt']} -> {rec['status']}", flush=True)
        doc.close()
    (RES / "figure_geometry_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    if not all_pass:
        raise RuntimeError("One or more figures failed PyMuPDF geometry verification.")


def main():
    print("=== Generating 5 Main Figures + 2 Supplementary Figures (Figs. S1-S2) ===", flush=True)
    for old_f in FIGS.glob("Fig*"):
        old_f.unlink()
    pdfs = []
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_figs1, make_figs2):
        pdf_p, png_p = fn()
        pdfs.append(pdf_p)
        print(f"  Generated {pdf_p.name} & {png_p.name}", flush=True)
    audit_figures(pdfs)
    print("=== Figure Generation Complete ===", flush=True)


if __name__ == "__main__":
    main()
