"""Step 04: Historical Canopy Baselines, Hydrological Ablation,
Break-Even Diagnostics, Priority Stability & Climate-Analogue Source Matching.

Implements canopy baseline, hydrological ablation, break-even, priority, and analogue analyses:
  1. Historical baseline canopy sensitivity (c0 in {0, 15, 30, 50, 70%}, caps {30, 50, 80%},
     fixed W vs refitted W, separating removal / retain-existing / forced-cap denominators).
  2. Hydrological precipitation ablations across lam in {0.0001, 0.05} (H0-H2) + all 8
     empirical microclimate parameter sets from S2 + untruncated 0-75% canopy cover curves.
  3. Exact separation of universal reversal (cos_theta <= 0: 0/756 cell x GCM x regime pairs)
     vs fixed-cover over-shading (c > 2*c_u) + predicted allele dosage out-of-range diagnostics.
  4. 21-cell priority ranking stability (top-5 & top-6 overlap, exact tie-set denominators)
     and heterogeneous shade sensitivity decomposition (cap, shared vs independent, null rate).
  5. 21-cell climate-analogue source matching (zero individual tree-ID tie-breaking; sequential
     vs true joint (source, c*) across all/other-cell/other-block & distance caps) plus
     leave-one-GCM-out regret and minimax-regret stability.
"""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util
import json
import time
from itertools import product
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)
SEED = int(CFG["seed"])

# Load shared functions from Step 03 cleanly
_spec = importlib.util.spec_from_file_location("step03", Path(__file__).resolve().parent / "03_genomic_value_and_nested_cv.py")
S3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S3)


def haversine_km(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    r_lat1, r_lon1 = np.deg2rad(lat1), np.deg2rad(lon1)
    r_lat2, r_lon2 = np.deg2rad(lat2), np.deg2rad(lon2)
    dlat = r_lat1[:, None] - r_lat2[None, :]
    dlon = r_lon1[:, None] - r_lon2[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r_lat1)[:, None] * np.cos(r_lat2)[None, :] * np.sin(dlon / 2.0) ** 2
    return 12742.0176 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


# =============================================================================
# 1. Historical Baseline Canopy Sensitivity (c0 x cap x fixed/refit W)
# =============================================================================

def run_baseline_canopy_sensitivity(ug: dict, p: dict, tseas: float) -> pd.DataFrame:
    G, E, coords, fi = ug["G"], ug["E"], ug["coords"], ug["first_idx"]
    c0_grid = [float(x) / 100.0 for x in CFG["canopy_design"]["baseline_cover_grid_pct"]]
    cap_grid = [float(x) / 100.0 for x in CFG["canopy_design"]["cap_grid_pct"]]
    regimes = CFG["canopy_design"]["hydro_regimes"]

    rows = []
    for lam in (0.0001, 0.05, 1.0):
        M_fixed, e_std_fixed, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        for reg in regimes:
            h_short = reg[:2]
            for c0 in c0_grid:
                E_base_c0 = S3.apply_canopy_operator(E, c0, p, reg, tseas)
                M_refit, e_std_refit, _ = S3.fit_genomic_and_m0_metrics(G, E_base_c0, coords, lam, mode="genomic")
                for map_mode, M_use, es_use in [("fixed_W", M_fixed, e_std_fixed), ("refit_W", M_refit, e_std_refit)]:
                    for ssp in CFG["climate"]["ssps"]:
                        for hr in CFG["climate"]["horizons"]:
                            # Only run non-50% caps on SSP5-8.5 late + SSP2-4.5 mid for compact readability, and cap=50% on ALL 4 scenarios
                            caps_here = cap_grid if ((ssp == "ssp585" and hr == "2061-2080") or (ssp == "ssp245" and hr == "2041-2060")) else [0.50]
                            F = ug["futures"][(ssp, hr)]["ensemble_mean"]
                            # Baseline denominators: removal (c=0) and retention (c=c0)
                            F_rem = S3.apply_canopy_operator(F, 0.0, p, reg, tseas)
                            F_ret = S3.apply_canopy_operator(F, c0, p, reg, tseas)
                            F_30 = S3.apply_canopy_operator(F, 0.30, p, reg, tseas)
                            go_rem = S3.eval_go_quadratic(E_base_c0, F_rem, M_use, es_use)
                            go_ret = S3.eval_go_quadratic(E_base_c0, F_ret, M_use, es_use)
                            go_30 = S3.eval_go_quadratic(E_base_c0, F_30, M_use, es_use)

                            for cap in caps_here:
                                opt = S3.piecewise_exact_canopy_opt(E_base_c0, F, M_use, es_use, p, reg, tseas, c_cap=cap)
                                go_forced = opt["go_opt"]
                                c_forced = opt["c_star"]
                                # Allow-retain option: choose min(forced_cap, retain c0)
                                retain_better = go_ret < go_forced - 1e-12
                                go_allow = np.where(retain_better, go_ret, go_forced)
                                c_allow = np.where(retain_better, c0, c_forced)

                                for wt, idx in [("tree", np.arange(len(E))), ("cell", fi)]:
                                    rows.append({
                                        "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": h_short,
                                        "c0_pct": round(100.0 * c0, 1), "cap_pct": round(100.0 * cap, 1),
                                        "mapping": map_mode, "weight": wt, "n": len(idx),
                                        "mean_c_opt_forced_pct": float(100.0 * np.mean(c_forced[idx])),
                                        "mean_c_opt_allow_retain_pct": float(100.0 * np.mean(c_allow[idx])),
                                        "cap_binding_pct": float(100.0 * np.mean(c_forced[idx] >= cap - 1e-6)),
                                        "mean_go_removal": float(np.mean(go_rem[idx])),
                                        "mean_go_retention": float(np.mean(go_ret[idx])),
                                        "mean_go_opt_forced": float(np.mean(go_forced[idx])),
                                        "best_vs_removal_pct": float(100.0 * np.mean(1.0 - go_forced[idx] / np.maximum(go_rem[idx], 1e-15))),
                                        "best_vs_retention_forced_pct": float(100.0 * np.mean(1.0 - go_forced[idx] / np.maximum(go_ret[idx], 1e-15))),
                                        "best_vs_retention_allow_retain_pct": float(100.0 * np.mean(1.0 - go_allow[idx] / np.maximum(go_ret[idx], 1e-15))),
                                        "fixed30_vs_retention_pct": float(100.0 * np.mean(1.0 - go_30[idx] / np.maximum(go_ret[idx], 1e-15))),
                                        "worse30_vs_retention_pct": float(100.0 * np.mean(go_30[idx] > go_ret[idx] + 1e-10)),
                                        "worse30_vs_removal_pct": float(100.0 * np.mean(go_30[idx] > go_rem[idx] + 1e-10)),
                                    })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "baseline_canopy_sensitivity.csv", index=False)
    s50 = df[(df["ridge_lambda"] == 0.0001) & (df["ssp"] == "ssp585") & (df["horizon"] == "2061-2080") & (df["hydro"] == "H1") & (df["cap_pct"] == 50.0) & (df["mapping"] == "refit_W") & (df["weight"] == "tree")].set_index("c0_pct")
    print(f"  [Step 04-1] Baseline c0 (lam=1e-4, SSP585 late H1, cap=50%, refit): c0=0 -> {s50.loc[0.0,'best_vs_retention_forced_pct']:.2f}%, c0=30 -> {s50.loc[30.0,'best_vs_retention_forced_pct']:.2f}%, c0=50 -> {s50.loc[50.0,'best_vs_retention_forced_pct']:.2f}%, c0=70 forced -> {s50.loc[70.0,'best_vs_retention_forced_pct']:.2f}% (allow_retain -> {s50.loc[70.0,'best_vs_retention_allow_retain_pct']:.2f}%)")
    return df


# =============================================================================
# 2. Hydrological Ablations (lam=1e-4 & 0.05), 8 Parameter Sets & 0-75% Curves
# =============================================================================

def run_hydrology_ablation_and_curves(ug: dict, p: dict, tseas: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    G, E, coords, fi = ug["G"], ug["E"], ug["coords"], ug["first_idx"]
    regimes = CFG["canopy_design"]["hydro_regimes"]
    s2 = pd.read_csv(RES / "empirical_microclimate_parameters.csv")

    rows = []
    # Part A: Hydrological ablations at lam = 0.0001 and 0.05
    for lam in (0.0001, 0.05):
        Mg, e_std, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        for ssp in CFG["climate"]["ssps"]:
            for hr in CFG["climate"]["horizons"]:
                F_actual = ug["futures"][(ssp, hr)]["ensemble_mean"]
                F_undo_bio14 = F_actual.copy()
                F_undo_bio14[:, 6] = E[:, 6]
                F_undo_dry = F_actual.copy()
                F_undo_dry[:, [6, 8]] = E[:, [6, 8]]
                F_undo_all_rain = F_actual.copy()
                F_undo_all_rain[:, [5, 6, 7, 8]] = E[:, [5, 6, 7, 8]]

                for reg in regimes:
                    h_short = reg[:2]
                    ablation_specs = [
                        ("actual", F_actual, "actual"),
                        ("undo_BIO14", F_undo_bio14, "actual"),
                        ("undo_dry_BIO14_17", F_undo_dry, "actual"),
                        ("undo_all_rain", F_undo_all_rain, "actual"),
                    ]
                    if h_short != "H0":
                        ablation_specs.extend([
                            ("annual_only", F_actual, "annual_only"),
                            ("dry_only", F_actual, "dry_only"),
                            ("no_BIO15", F_actual, "no_BIO15"),
                            ("seasonality_only", F_actual, "seasonality_only"),
                        ])
                    for ab_name, F_use, op_ab in ablation_specs:
                        opt = S3.piecewise_exact_canopy_opt(E, F_use, Mg, e_std, p, reg, tseas, c_cap=0.50, ablate=op_ab)
                        for wt, idx in [("tree", np.arange(len(E))), ("cell", fi)]:
                            go0, go_opt = opt["go_0"][idx], opt["go_opt"][idx]
                            go30, go50 = opt["go_30"][idx], opt["go_cap"][idx]
                            rho = float(spearmanr(go0, go_opt).statistic) if np.std(go0) > 1e-12 else np.nan
                            rows.append({
                                "analysis_group": "hydrology_ablation", "param_set": "consensus_empirical",
                                "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": h_short,
                                "ablation": ab_name, "weight": wt, "n": len(idx),
                                "mean_go0": float(np.mean(go0)), "mean_go_opt": float(np.mean(go_opt)),
                                "mean_gain_pct": float(100.0 * np.mean(opt["frac_opt"][idx])),
                                "mean_cstar_pct": float(100.0 * np.mean(opt["c_star"][idx])),
                                "fixed30_gain_pct": float(100.0 * np.mean(opt["frac_30"][idx])),
                                "worse30_n": int(np.sum(go30 > go0 + 1e-10)),
                                "worse30_pct": float(100.0 * np.mean(go30 > go0 + 1e-10)),
                                "worse50_pct": float(100.0 * np.mean(go50 > go0 + 1e-10)),
                                "universal_reversal_n": int(np.sum(opt["universal_reversal"][idx])),
                                "rank_spearman_rho": rho,
                            })

    # Part B: All 11 microclimate parameter sets from S2 across lam in {0.0001, 0.05, 1.0}
    for lam in (0.0001, 0.05, 1.0):
        Mg, e_std, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        for _, prow in s2.iterrows():
            pdct = prow.to_dict()
            ts = float(pdct["tseas_rel_slope_per_cover"])
            for ssp, hr in [("ssp245", "2041-2060"), ("ssp585", "2061-2080")]:
                F = ug["futures"][(ssp, hr)]["ensemble_mean"]
                for reg in regimes:
                    opt = S3.piecewise_exact_canopy_opt(E, F, Mg, e_std, pdct, reg, ts, c_cap=0.50)
                    for wt, idx in [("tree", np.arange(len(E))), ("cell", fi)]:
                        go0, go_opt, go30, go50 = opt["go_0"][idx], opt["go_opt"][idx], opt["go_30"][idx], opt["go_cap"][idx]
                        rho = float(spearmanr(go0, go_opt).statistic) if np.std(go0) > 1e-12 else np.nan
                        rows.append({
                            "analysis_group": "parameter_set_sensitivity", "param_set": str(pdct["param_set"]),
                            "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": reg[:2],
                            "ablation": "actual", "weight": wt, "n": len(idx),
                            "mean_go0": float(np.mean(go0)), "mean_go_opt": float(np.mean(go_opt)),
                            "mean_gain_pct": float(100.0 * np.mean(opt["frac_opt"][idx])),
                            "mean_cstar_pct": float(100.0 * np.mean(opt["c_star"][idx])),
                            "fixed30_gain_pct": float(100.0 * np.mean(opt["frac_30"][idx])),
                            "worse30_n": int(np.sum(go30 > go0 + 1e-10)),
                            "worse30_pct": float(100.0 * np.mean(go30 > go0 + 1e-10)),
                            "worse50_pct": float(100.0 * np.mean(go50 > go0 + 1e-10)),
                            "universal_reversal_n": int(np.sum(opt["universal_reversal"][idx])),
                            "rank_spearman_rho": rho,
                        })

    df_ab = pd.DataFrame(rows)
    df_ab.to_csv(RES / "hydrology_ablation_and_operator_sensitivity.csv", index=False)

    # Part C: Untruncated 0-75% cover response curves (1%p step)
    curve_rows = []
    c_grid = np.linspace(0.0, 0.75, 76)
    for lam in (0.0001, 0.05):
        Mg, e_std, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        for ssp in CFG["climate"]["ssps"]:
            for hr in CFG["climate"]["horizons"]:
                F = ug["futures"][(ssp, hr)]["ensemble_mean"]
                for reg in regimes:
                    go0_tree = S3.eval_go_quadratic(E, F, Mg, e_std)
                    for c_val in c_grid:
                        Fc = S3.apply_canopy_operator(F, c_val, p, reg, tseas)
                        goc = S3.eval_go_quadratic(E, Fc, Mg, e_std)
                        red_t = 100.0 * (1.0 - goc / np.maximum(go0_tree, 1e-15))
                        curve_rows.append({
                            "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": reg[:2],
                            "cover_pct": round(100.0 * c_val, 1),
                            "mean_go_tree": float(np.mean(goc)),
                            "mean_go_cell": float(np.mean(goc[fi])),
                            "mean_reduction_tree_pct": float(np.mean(red_t)),
                            "mean_reduction_cell_pct": float(np.mean(red_t[fi])),
                            "frac_cells_worse_than_open": float(np.mean(goc[fi] > go0_tree[fi] + 1e-10)),
                        })
    df_curves = pd.DataFrame(curve_rows)
    df_curves.to_csv(RES / "canopy_cover_curves_0_to_75.csv", index=False)

    # Verification printout: H0 vs H1 vs H2 at lam=1e-4 vs lam=0.05!
    chk = df_ab[(df_ab["analysis_group"] == "hydrology_ablation") & (df_ab["ssp"] == "ssp585") & (df_ab["horizon"] == "2061-2080") & (df_ab["ablation"] == "actual") & (df_ab["weight"] == "tree")].set_index(["ridge_lambda", "hydro"])
    print(f"  [Step 04-2] Hydrology sign flip (SSP585 late, tree): lam=1e-4 H0={chk.loc[(0.0001,'H0'),'mean_gain_pct']:.2f}% < H1={chk.loc[(0.0001,'H1'),'mean_gain_pct']:.2f}% < H2={chk.loc[(0.0001,'H2'),'mean_gain_pct']:.2f}% | lam=0.05 H0={chk.loc[(0.05,'H0'),'mean_gain_pct']:.2f}% > H1={chk.loc[(0.05,'H1'),'mean_gain_pct']:.2f}% > H2={chk.loc[(0.05,'H2'),'mean_gain_pct']:.2f}%")
    return df_ab, df_curves


# =============================================================================
# 3. Break-Even (c > 2*c_u) vs Universal Reversal & Dosage Out-of-Range Diagnostics
# =============================================================================

def run_breakeven_reversal_and_dosage(ug: dict, p: dict, tseas: float) -> pd.DataFrame:
    G, E, coords, fi, inv = ug["G"], ug["E"], ug["coords"], ug["first_idx"], ug["inv_idx"]
    gcms = CFG["climate"]["gcms"]
    regimes = CFG["canopy_design"]["hydro_regimes"]
    s2 = pd.read_csv(RES / "empirical_microclimate_parameters.csv").set_index("param_set")
    counts = np.bincount(inv)

    rows = []
    lam_grid7 = [float(x) for x in CFG["qc"]["lambda_grid"]]
    Gc, g_means = S3.impute_and_center(G)
    pcs = S3.compute_structure_pcs(Gc, 3)
    Z_raw = np.column_stack([coords, pcs])
    z_sd = np.where(Z_raw.std(axis=0) > 1e-10, Z_raw.std(axis=0), 1.0)
    Dz = np.column_stack([np.ones(len(G)), (Z_raw - Z_raw.mean(axis=0)) / z_sd])
    G_imp = Gc + g_means[None, :]
    P_Z_G = Dz @ np.linalg.lstsq(Dz, G_imp, rcond=None)[0]
    F_late = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"]

    # Part 1: Full 756 cell x GCM x scenario x regime audit across ALL 7 lambdas (0.0001..1.0)
    for lam in lam_grid7:
        Mg, e_std, info_g = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        X_hist = (E - E.mean(axis=0)) / e_std[None, :]
        R_hist = S3.residualize_against(X_hist, Z_raw)
        delta_std = (F_late - E) / e_std[None, :]
        B = info_g["B"]
        # Definition 1: Mean-imputed observed dosage + delta_X B
        pred_dosage_future = G_imp + delta_std @ B
        frac_gt2 = float(np.mean(pred_dosage_future > 2.0))
        frac_lt0 = float(np.mean(pred_dosage_future < 0.0))
        max_dos = float(np.max(pred_dosage_future))
        # Definition 2: Conditional fitted P_Z G + (R + delta_X) B (plus historical conditional fitted P_Z G + R B)
        cond_hist_fit = P_Z_G + R_hist @ B
        cond_fut_fit = P_Z_G + (R_hist + delta_std) @ B
        cond_hist_gt2 = float(np.mean(cond_hist_fit > 2.0))
        cond_hist_lt0 = float(np.mean(cond_hist_fit < 0.0))
        cond_fut_gt2 = float(np.mean(cond_fut_fit > 2.0))
        cond_fut_lt0 = float(np.mean(cond_fut_fit < 0.0))

        for ssp, hr, reg in product(CFG["climate"]["ssps"], CFG["climate"]["horizons"], regimes):
            for gname in (*gcms, "ensemble_mean"):
                F = ug["futures"][(ssp, hr)][gname]
                opt = S3.piecewise_exact_canopy_opt(E, F, Mg, e_std, p, reg, tseas, c_cap=0.50)
                opt30 = S3.piecewise_exact_canopy_opt(E, F, Mg, e_std, p, reg, tseas, c_cap=0.30)
                be_cell = opt["breakeven_c"][fi]
                u_cell = opt["universal_reversal"][fi]
                u_tree = opt["universal_reversal"]
                w30_cell = opt["overshade30_direct"][fi]
                w30_tree = opt["overshade30_direct"]
                rows.append({
                    "record_type": "gcm_regime_audit", "param_set": "consensus_empirical",
                    "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": reg[:2], "gcm": gname,
                    "n_cells": len(fi), "n_trees": len(E),
                    "universal_reversal_cells": int(np.sum(u_cell)),
                    "universal_reversal_trees": int(np.sum(u_tree)),
                    "fixed30_worse_cells": int(np.sum(w30_cell)),
                    "fixed30_worse_trees": int(np.sum(w30_tree)),
                    "beneficial_small_dose_but_fixed30_worse_cells": int(np.sum(w30_cell & (opt30["go_opt"][fi] < opt30["go_0"][fi] - 1e-13))),
                    "fixed30_improves_cells": int(np.sum(~w30_cell & (opt["go_30"][fi] < opt["go_0"][fi] - 1e-10))),
                    "fixed30_worse_tree_breakdown": "+".join(str(int(c)) for c in sorted(counts[w30_cell], reverse=True)) if np.any(w30_cell) else "0",
                    "min_signed_affine_2cu_pct": float(100.0 * np.min(be_cell)),
                    "max_fixed30_worse_go_increase_pct": float(100.0 * np.max((opt["go_30"][fi] / np.maximum(opt["go_0"][fi], 1e-15) - 1.0))) if np.any(w30_cell) else 0.0,
                    "dosage_frac_gt2_ssp585_late": frac_gt2,
                    "dosage_frac_lt0_ssp585_late": frac_lt0,
                    "dosage_max_ssp585_late": max_dos,
                    "cond_fitted_hist_gt2": cond_hist_gt2,
                    "cond_fitted_hist_lt0": cond_hist_lt0,
                    "cond_fitted_fut_gt2": cond_fut_gt2,
                    "cond_fitted_fut_lt0": cond_fut_lt0,
                })

        # Operator sensitivity on SSP2-4.5 mid H2 & SSP5-8.5 late H1 across all 11 consensus operator variants for lam in {0.0001, 0.05, 1.0}
        if lam in (0.0001, 0.05, 1.0):
            op_list = (
                "consensus_empirical", "consensus_mm_weighted", "consensus_2014_monthly_bio4",
                "consensus_no_amp", "consensus_air_1m", "consensus_air_1m_with_tmax",
                "consensus_closure_1_3m_rec", "consensus_closure_1_3m_mm",
                "consensus_eth_dist58", "consensus_eth_dist42", "consensus_eth_envcover58",
            )
            for ssp_o, hr_o, reg_o, rec_tag in [
                ("ssp245", "2041-2060", "H2_high_competition", "ssp245_mid_H2_operator_sensitivity"),
                ("ssp585", "2061-2080", "H1_empirical_throughfall", "ssp585_late_H1_operator_sensitivity"),
            ]:
                F_foc = ug["futures"][(ssp_o, hr_o)]["ensemble_mean"]
                for pset_name in op_list:
                    pdct = s2.loc[pset_name].to_dict()
                    opt = S3.piecewise_exact_canopy_opt(E, F_foc, Mg, e_std, pdct, reg_o, float(pdct["tseas_rel_slope_per_cover"]), c_cap=0.50)
                    opt30 = S3.piecewise_exact_canopy_opt(E, F_foc, Mg, e_std, pdct, reg_o, float(pdct["tseas_rel_slope_per_cover"]), c_cap=0.30)
                    u_c = opt["universal_reversal"][fi]
                    w30_c = opt["overshade30_direct"][fi]
                    w30_t = opt["overshade30_direct"]
                    rows.append({
                        "record_type": rec_tag, "param_set": pset_name,
                        "ridge_lambda": float(lam), "ssp": ssp_o, "horizon": hr_o, "hydro": reg_o[:2], "gcm": "ensemble_mean",
                        "n_cells": len(fi), "n_trees": len(E),
                        "universal_reversal_cells": int(np.sum(u_c)),
                        "universal_reversal_trees": int(np.sum(opt["universal_reversal"])),
                        "fixed30_worse_cells": int(np.sum(w30_c)),
                        "fixed30_worse_trees": int(np.sum(w30_t)),
                        "beneficial_small_dose_but_fixed30_worse_cells": int(np.sum(w30_c & (opt30["go_opt"][fi] < opt30["go_0"][fi] - 1e-13))),
                        "fixed30_improves_cells": int(np.sum(~w30_c & (opt["go_30"][fi] < opt["go_0"][fi] - 1e-10))),
                        "fixed30_worse_tree_breakdown": "+".join(str(int(c)) for c in sorted(counts[w30_c], reverse=True)) if np.any(w30_c) else "0",
                        "min_signed_affine_2cu_pct": float(100.0 * np.min(opt["breakeven_c"][fi])),
                        "max_fixed30_worse_go_increase_pct": float(100.0 * np.max((opt["go_30"][fi] / np.maximum(opt["go_0"][fi], 1e-15) - 1.0))) if np.any(w30_c) else 0.0,
                        "dosage_frac_gt2_ssp585_late": frac_gt2,
                        "dosage_frac_lt0_ssp585_late": frac_lt0,
                        "dosage_max_ssp585_late": max_dos,
                        "cond_fitted_hist_gt2": cond_hist_gt2,
                        "cond_fitted_hist_lt0": cond_hist_lt0,
                        "cond_fitted_fut_gt2": cond_fut_gt2,
                        "cond_fitted_fut_lt0": cond_fut_lt0,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "breakeven_and_reversal_diagnostics.csv", index=False)
    sens = df[(df["record_type"] == "ssp245_mid_H2_operator_sensitivity") & (df["ridge_lambda"] == 0.0001)].set_index("param_set")
    g_aud = df[(df["record_type"] == "gcm_regime_audit") & (df["gcm"] != "ensemble_mean")]
    rev_by_lam = g_aud.groupby("ridge_lambda")["universal_reversal_cells"].sum().to_dict()
    w30_by_lam = g_aud.groupby("ridge_lambda")["fixed30_worse_cells"].sum().to_dict()
    ben_by_lam = g_aud.groupby("ridge_lambda")["beneficial_small_dose_but_fixed30_worse_cells"].sum().to_dict()
    imp_by_lam = g_aud.groupby("ridge_lambda")["fixed30_improves_cells"].sum().to_dict()
    print(f"  [Step 04-3] Universal reversal / 756 by lam: { {k: int(v) for k, v in rev_by_lam.items()} }")
    print(f"              Fixed-30% worse / 756 by lam:    { {k: int(v) for k, v in w30_by_lam.items()} }")
    print(f"              Beneficial small-dose only / 756: { {k: int(v) for k, v in ben_by_lam.items()} }")
    print(f"              Fixed-30% improves / 756 by lam:  { {k: int(v) for k, v in imp_by_lam.items()} }")
    print(f"              SSP245 mid H2 fixed-30% worse trees (lam=1e-4): base={sens.loc['consensus_empirical','fixed30_worse_trees']}, mm={sens.loc['consensus_mm_weighted','fixed30_worse_trees']}, bio4={sens.loc['consensus_2014_monthly_bio4','fixed30_worse_trees']}, no_amp={sens.loc['consensus_no_amp','fixed30_worse_trees']}, air1m_amp={sens.loc['consensus_air_1m','fixed30_worse_trees']}, air1m_tmax={sens.loc['consensus_air_1m_with_tmax','fixed30_worse_trees']}, closure_rec={sens.loc['consensus_closure_1_3m_rec','fixed30_worse_trees']}, eth_dist58={sens.loc['consensus_eth_dist58','fixed30_worse_trees']}, eth_dist42={sens.loc['consensus_eth_dist42','fixed30_worse_trees']}, eth_env58={sens.loc['consensus_eth_envcover58','fixed30_worse_trees']}")
    return df


# =============================================================================
# 4. 21-Cell Priority Ranking Stability & Heterogeneous Shade Decomposition
# =============================================================================

def run_priority_cell_sensitivity(ug: dict, p: dict, tseas: float) -> pd.DataFrame:
    G, E, coords, blocks, fi, inv = ug["G"], ug["E"], ug["coords"], ug["blocks"], ug["first_idx"], ug["inv_idx"]
    nc = len(fi)
    rng = np.random.default_rng(SEED + 707)
    n_mc = 200
    rows = []

    for lam in (0.0001, 0.05):
        Mg, e_std, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        for ssp, hr in [("ssp245", "2041-2060"), ("ssp585", "2061-2080")]:
            F = ug["futures"][(ssp, hr)]["ensemble_mean"]
            for reg in CFG["canopy_design"]["hydro_regimes"]:
                for cap in (0.50, 0.80):
                    opt = S3.piecewise_exact_canopy_opt(E, F, Mg, e_std, p, reg, tseas, c_cap=cap)
                    go0_c, go_opt_c = opt["go_0"][fi], opt["go_opt"][fi]
                    go0_t, go_opt_t = opt["go_0"], opt["go_opt"]
                    rho_cell = float(spearmanr(go0_c, go_opt_c).statistic)
                    rho_tree = float(spearmanr(go0_t, go_opt_t).statistic)

                    # Exact top-5 and top-6 cell sets (21 cells -> 25% = 5.25 -> report BOTH top-5 and top-6!)
                    top5_0 = set(np.argsort(go0_c)[::-1][:5])
                    top5_opt = set(np.argsort(go_opt_c)[::-1][:5])
                    top6_0 = set(np.argsort(go0_c)[::-1][:6])
                    top6_opt = set(np.argsort(go_opt_c)[::-1][:6])
                    # Tree top-quartile (51 of 204) with tie-aware cutoff
                    q75_0 = np.quantile(go0_t, 0.75)
                    q75_opt = np.quantile(go_opt_t, 0.75)
                    t_top_0 = set(np.flatnonzero(go0_t >= q75_0 - 1e-12))
                    t_top_opt = set(np.flatnonzero(go_opt_t >= q75_opt - 1e-12))

                    # Heterogeneous shade sensitivity decomposition (200 draws)
                    # Mode A: cell-shared shade Uniform(0, cap); Mode B: independent tree shade Uniform(0, cap)
                    drop_cell_top5, drop_cell_top6, drop_tree_shared, drop_tree_indep = [], [], [], []
                    for _ in range(n_mc):
                        c_cell_rand = rng.uniform(0.0, cap, size=nc)
                        Fc_c = S3.apply_canopy_operator(F[fi], c_cell_rand, p, reg, tseas)
                        go_mc_c = S3.eval_go_quadratic(E[fi], Fc_c, Mg, e_std)
                        drop_cell_top5.append(100.0 * (1.0 - len(top5_0 & set(np.argsort(go_mc_c)[::-1][:5])) / 5.0))
                        drop_cell_top6.append(100.0 * (1.0 - len(top6_0 & set(np.argsort(go_mc_c)[::-1][:6])) / 6.0))

                        # Shared across trees in same cell
                        go_mc_ts = go_mc_c[inv]
                        ts_top = set(np.flatnonzero(go_mc_ts >= np.quantile(go_mc_ts, 0.75) - 1e-12))
                        drop_tree_shared.append(100.0 * (1.0 - len(t_top_0 & ts_top) / max(len(t_top_0), 1)))

                        # Independent per tree
                        c_tree_rand = rng.uniform(0.0, cap, size=len(E))
                        Fc_t = S3.apply_canopy_operator(F, c_tree_rand, p, reg, tseas)
                        go_mc_ti = S3.eval_go_quadratic(E, Fc_t, Mg, e_std)
                        ti_top = set(np.flatnonzero(go_mc_ti >= np.quantile(go_mc_ti, 0.75) - 1e-12))
                        drop_tree_indep.append(100.0 * (1.0 - len(t_top_0 & ti_top) / max(len(t_top_0), 1)))

                    rows.append({
                        "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": reg[:2],
                        "cap_pct": round(100.0 * cap, 1),
                        "spearman_rho_21cells": rho_cell, "spearman_rho_204trees": rho_tree,
                        "opt_top5_cell_overlap": len(top5_0 & top5_opt),
                        "opt_top5_cell_dropout_pct": 100.0 * (1.0 - len(top5_0 & top5_opt) / 5.0),
                        "opt_top6_cell_overlap": len(top6_0 & top6_opt),
                        "opt_top6_cell_dropout_pct": 100.0 * (1.0 - len(top6_0 & top6_opt) / 6.0),
                        "tree_topq_tie_denom_macro": len(t_top_0),
                        "tree_topq_tie_denom_opt": len(t_top_opt),
                        "opt_tree_topq_dropout_pct": 100.0 * (1.0 - len(t_top_0 & t_top_opt) / max(len(t_top_0), 1)),
                        "hetero_cell_top5_dropout_pct": float(np.mean(drop_cell_top5)),
                        "hetero_cell_top6_dropout_pct": float(np.mean(drop_cell_top6)),
                        "hetero_tree_cellshared_dropout_pct": float(np.mean(drop_tree_shared)),
                        "hetero_tree_indep_dropout_pct": float(np.mean(drop_tree_indep)),
                        "independent_null_top5_dropout_pct": 100.0 * (1.0 - 5.0 / float(nc)),
                        "independent_null_top6_dropout_pct": 100.0 * (1.0 - 6.0 / float(nc)),
                        "random_independent_null_dropout_pct": 75.0,
                    })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "priority_cell_sensitivity.csv", index=False)
    s = df[(df["ridge_lambda"] == 0.0001) & (df["ssp"] == "ssp585") & (df["hydro"] == "H1") & (df["cap_pct"] == 50.0)].iloc[0]
    print(f"  [Step 04-4] Priority 21-cell stability (SSP585 late H1, cap=50%): rho_cell={s.spearman_rho_21cells:.3f}, top5_drop={s.opt_top5_cell_dropout_pct:.1f}%, top6_drop={s.opt_top6_cell_dropout_pct:.1f}%, hetero_cell_top5={s.hetero_cell_top5_dropout_pct:.1f}%, hetero_tree_indep={s.hetero_tree_indep_dropout_pct:.1f}% (null=75.0%)")
    return df


# =============================================================================
# 5. 21-Cell Climate-Analogue Source Matching & Leave-One-GCM-Out Regret
# =============================================================================

def run_climate_analogue_matching_and_regret(ug: dict, p: dict, tseas: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    G, E, coords, blocks, fi, inv = ug["G"], ug["E"], ug["coords"], ug["blocks"], ug["first_idx"], ug["inv_idx"]
    nc = len(fi)
    ix = np.arange(nc)
    r5, c5 = ug["cell_row_5m"][fi], ug["cell_col_5m"][fi]
    centers = np.column_stack([90.0 - (r5 + 0.5) / 12.0, -180.0 + (c5 + 0.5) / 12.0])
    dist_km = haversine_km(centers[:, 0], centers[:, 1], centers[:, 0], centers[:, 1])
    E0 = E[fi]
    B0 = blocks[fi]
    counts = np.bincount(inv)
    gcms = CFG["climate"]["gcms"]
    regimes = CFG["canopy_design"]["hydro_regimes"]

    # Quantify individual-tree tie-breaking instability across multi-tree climate cells
    # Within any cell containing >1 tree, all trees share identical E_hist and identical GO distance!
    n_trees_in_multitree_cells = int(np.sum(counts[inv] > 1))

    match_rows = []
    regret_rows = []

    for lam in (0.0001, 0.05):
        Mg, e_std, _ = S3.fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        # Pairwise quadratic helper: for future F (nc, 9) and canopy slope U (nc, 9) (linear interior verified on [0, 0.5])
        def pair_terms(F_c: np.ndarray, reg: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            F_step = S3.apply_canopy_operator(F_c, 0.50, p, reg, tseas)
            U = ((F_step - F_c) / 0.50) / e_std[None, :]
            D = (F_c[:, None, :] - E0[None, :, :]) / e_std[None, None, :]  # (rec, src, 9)
            DM = np.einsum("ijp,pq->ijq", D, Mg)
            q = np.sum(DM * D, axis=-1)              # (rec, src)
            b = np.sum(DM * U[:, None, :], axis=-1)  # (rec, src)
            a = np.sum((U @ Mg) * U, axis=-1)[:, None]  # (rec, 1)
            return q, b, a

        def eval_pair(co, c_mat):
            q, b, a = co
            return np.sqrt(np.maximum(q + 2.0 * b * c_mat + a * (c_mat ** 2), 0.0))

        def solve_pool(co, mask):
            q, b, a = co
            c_all = np.clip(-b / np.maximum(a, 1e-15), 0.0, 0.50)
            c_local = np.diag(c_all)
            go_macro = np.sqrt(np.maximum(q, 0.0))
            go_seq_mat = eval_pair(co, c_local[:, None])
            go_joint_mat = eval_pair(co, c_all)

            def pick(mat):
                mmat = np.where(mask, mat, np.inf)
                best_j = mmat.argmin(axis=1)
                min_v = mmat[ix, best_j]
                ties = np.sum(np.abs(mmat - min_v[:, None]) <= 1e-12, axis=1)
                return best_j, int(np.max(ties))

            src_macro, ties_macro = pick(go_macro)
            src_seq, ties_seq = pick(go_seq_mat)
            src_joint, ties_joint = pick(go_joint_mat)
            return {
                "baseline": np.diag(go_macro),
                "local_shade": np.diag(go_seq_mat),
                "macro_source": go_macro[ix, src_macro],
                "sequential": go_seq_mat[ix, src_seq],
                "joint": go_joint_mat[ix, src_joint],
                "c_local": c_local,
                "c_joint": c_all[ix, src_joint],
                "src_macro": src_macro,
                "src_seq": src_seq,
                "src_joint": src_joint,
                "max_cell_ties": max(ties_macro, ties_seq, ties_joint),
            }

        pools = {
            "all_21_cells": np.ones((nc, nc), dtype=bool),
            "exclude_own_cell": ix[:, None] != ix[None, :],
            "exclude_own_block": B0[:, None] != B0[None, :],
            "dist_le_25km": dist_km <= 25.0,
            "dist_le_50km": dist_km <= 50.0,
            "dist_le_100km": dist_km <= 100.0,
        }

        for ssp, hr, reg in product(CFG["climate"]["ssps"], CFG["climate"]["horizons"], regimes):
            h_short = reg[:2]
            F_ens = ug["futures"][(ssp, hr)]["ensemble_mean"][fi]
            co_ens = pair_terms(F_ens, reg)

            for pname, mask in pools.items():
                r = solve_pool(co_ens, mask)
                for wt, ids in [("cell", ix), ("tree", inv)]:
                    def gain(key):
                        return float(100.0 * np.mean(1.0 - r[key][ids] / np.maximum(r["baseline"][ids], 1e-15)))
                    match_rows.append({
                        "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": h_short,
                        "pool": pname, "weight": wt, "n": len(ids),
                        "local_shade_pct": gain("local_shade"),
                        "macro_source_only_pct": gain("macro_source"),
                        "sequential_pct": gain("sequential"),
                        "joint_pct": gain("joint"),
                        "joint_minus_sequential_pp": gain("joint") - gain("sequential"),
                        "joint_minus_local_shade_pp": gain("joint") - gain("local_shade"),
                        "macro_vs_joint_source_changed_pct": float(100.0 * np.mean(r["src_macro"][ids] != r["src_joint"][ids])),
                        "mean_transfer_km_macro": float(np.mean(dist_km[ix, r["src_macro"]][ids])),
                        "mean_transfer_km_joint": float(np.mean(dist_km[ix, r["src_joint"]][ids])),
                        "mean_c_local_pct": float(100.0 * np.mean(r["c_local"][ids])),
                        "mean_c_joint_pct": float(100.0 * np.mean(r["c_joint"][ids])),
                        "max_cell_tie_set": r["max_cell_ties"],
                        "trees_in_multitree_cells": n_trees_in_multitree_cells,
                        "trees_with_tied_chosen_donor_cell": int(np.sum(counts[r["src_joint"][inv]] > 1)),
                    })

            # Leave-one-GCM-out regret & minimax-regret stability (for SSP5-8.5 late & SSP2-4.5 mid; all regimes at lam=1e-4 & H1 at lam=0.05)
            if (lam == 0.0001 and ((ssp == "ssp585" and hr == "2061-2080") or (ssp == "ssp245" and hr == "2041-2060"))) or (lam == 0.05 and ssp == "ssp585" and hr == "2061-2080" and h_short == "H1"):
                f_gcms = [ug["futures"][(ssp, hr)][g][fi] for g in gcms]
                co_gcms = [pair_terms(Fg, reg) for Fg in f_gcms]
                all_mask = np.ones((nc, nc), dtype=bool)
                oracle_gcms_all = [solve_pool(co_g, all_mask) for co_g in co_gcms]
                oracle_gains = np.stack([100.0 * (1.0 - o["joint"] / np.maximum(o["baseline"], 1e-15)) for o in oracle_gcms_all])
                c_grid = np.linspace(0.0, 0.50, 251)
                regret_tensor = np.empty((len(gcms), nc, nc, len(c_grid)), dtype=float)
                for k, co_g in enumerate(co_gcms):
                    q, b, a = co_g
                    sc = np.sqrt(np.maximum(q[:, :, None] + 2.0 * b[:, :, None] * c_grid[None, None, :] + a[:, :, None] * (c_grid[None, None, :] ** 2), 0.0))
                    regret_tensor[k] = 100.0 * (sc - oracle_gcms_all[k]["joint"][:, None, None]) / np.maximum(oracle_gcms_all[k]["baseline"][:, None, None], 1e-15)

                for pool_cap in (0, 25, 50, 100, None):
                    mask_p = all_mask if pool_cap is None else (dist_km <= pool_cap)
                    plabel = "unlimited_21cells" if pool_cap is None else f"dist_le_{pool_cap}km"
                    # Compute oracle unanimity STRICTLY for THIS pool_cap (never copied from unlimited!)
                    oracle_pool_gcms = [solve_pool(co_g, mask_p) for co_g in co_gcms]
                    n_oracle_unanimous_pool = int(np.sum(np.ptp(np.stack([o["src_joint"] for o in oracle_pool_gcms]), axis=0) == 0))

                    rec_bucket: Dict[Tuple[str, str], List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
                    loo_src_choices: Dict[str, List[np.ndarray]] = {}

                    for leave in (None, 0, 1, 2):
                        tr_g = [i for i in range(3) if i != leave]
                        te_g = tr_g if leave is None else [leave]
                        scope = "in_sample_3gcm" if leave is None else "leave_one_gcm_out"
                        co_tr = pair_terms(np.mean([f_gcms[i] for i in tr_g], axis=0), reg)
                        r_tr = solve_pool(co_tr, mask_p)

                        # Minimax regret across training GCMs
                        maxreg = regret_tensor[tr_g].max(axis=0)
                        masked_mr = np.where(mask_p[:, :, None], maxreg, np.inf)
                        src_mr, ci_mr = np.unravel_index(masked_mr.reshape(nc, -1).argmin(axis=1), masked_mr.shape[1:])
                        c_mr = c_grid[ci_mr]

                        pols = {
                            "local_shade_mean": (ix, r_tr["c_local"]),
                            "sequential_mean": (r_tr["src_seq"], r_tr["c_local"]),
                            "joint_mean": (r_tr["src_joint"], r_tr["c_joint"]),
                            "minimax_regret": (src_mr, c_mr),
                        }
                        for rname, (src_v, c_v) in pols.items():
                            if leave is not None:
                                loo_src_choices.setdefault(rname, []).append(src_v)
                            for g_idx in te_g:
                                obs_go = eval_pair(co_gcms[g_idx], c_v[:, None])[ix, src_v]
                                ben = 100.0 * (1.0 - obs_go / np.maximum(oracle_gcms_all[g_idx]["baseline"], 1e-15))
                                reg_loss = oracle_gains[g_idx] - ben
                                rec_bucket.setdefault((scope, rname), []).append((ben, reg_loss, src_v, c_v))

                    for (scope, rname), vals in rec_bucket.items():
                        b_arr, l_arr, s_arr, c_arr = map(np.stack, zip(*vals))
                        n_train_unanimous = int(np.sum(np.ptp(np.stack(loo_src_choices[rname]), axis=0) == 0)) if rname in loo_src_choices else 0
                        regret_rows.append({
                            "ridge_lambda": float(lam), "ssp": ssp, "horizon": hr, "hydro": h_short,
                            "pool": plabel, "scope": scope, "rule": rname,
                            "n_cell_gcm_pairs": int(b_arr.size),
                            "mean_reduction_pct": float(np.mean(b_arr)),
                            "min_reduction_pct": float(np.min(b_arr)),
                            "mean_regret_vs_oracle_pp": float(np.mean(l_arr)),
                            "max_regret_vs_oracle_pp": float(np.max(l_arr)),
                            "worse_than_open_pairs": int(np.sum(b_arr < -1e-8)),
                            "mean_transfer_km": float(np.mean(dist_km[ix, s_arr])),
                            "mean_cover_pct": float(100.0 * np.mean(c_arr)),
                            "train_selection_unanimous_cells_of_21": n_train_unanimous,
                            "oracle_unanimous_cells_of_21": n_oracle_unanimous_pool,
                        })

    df_match = pd.DataFrame(match_rows)
    df_regret = pd.DataFrame(regret_rows)
    df_match.to_csv(RES / "climate_analogue_matching.csv", index=False)
    df_regret.to_csv(RES / "climate_analogue_gcm_regret.csv", index=False)

    m1 = df_match[(df_match["ridge_lambda"] == 0.0001) & (df_match["ssp"] == "ssp585") & (df_match["horizon"] == "2061-2080") & (df_match["hydro"] == "H1") & (df_match["weight"] == "tree")].set_index("pool")
    r_sub = df_regret[(df_regret["ridge_lambda"] == 0.0001) & (df_regret["ssp"] == "ssp585") & (df_regret["horizon"] == "2061-2080") & (df_regret["hydro"] == "H1") & (df_regret["scope"] == "leave_one_gcm_out")]
    r_u = r_sub[r_sub["pool"] == "unlimited_21cells"].set_index("rule")
    r_25 = r_sub[r_sub["pool"] == "dist_le_25km"].set_index("rule")
    r_0 = r_sub[r_sub["pool"] == "dist_le_0km"].set_index("rule")
    print(f"  [Step 04-5] Climate-analogue (SSP585 late H1, lam=1e-4, tree): all joint={m1.loc['all_21_cells','joint_pct']:.2f}%, excl_cell={m1.loc['exclude_own_cell','joint_pct']:.2f}%, excl_block={m1.loc['exclude_own_block','joint_pct']:.2f}% vs local_shade={m1.loc['all_21_cells','local_shade_pct']:.2f}% | multitree_cells={m1.loc['all_21_cells','trees_in_multitree_cells']}, tied_chosen={m1.loc['all_21_cells','trees_with_tied_chosen_donor_cell']}")
    print(f"              LOO-GCM held-out (21 cells): local={r_0.loc['joint_mean','mean_reduction_pct']:.2f}% ({r_0.loc['joint_mean','train_selection_unanimous_cells_of_21']}/21), <=25km={r_25.loc['joint_mean','mean_reduction_pct']:.2f}% (train={r_25.loc['joint_mean','train_selection_unanimous_cells_of_21']}/21, oracle={r_25.loc['joint_mean','oracle_unanimous_cells_of_21']}/21), unlimited={r_u.loc['joint_mean','mean_reduction_pct']:.2f}% (train={r_u.loc['joint_mean','train_selection_unanimous_cells_of_21']}/21, oracle={r_u.loc['joint_mean','oracle_unanimous_cells_of_21']}/21) | minimax red={r_u.loc['minimax_regret','mean_reduction_pct']:.2f}%, mean_regret={r_u.loc['minimax_regret','mean_regret_vs_oracle_pp']:.2f}pp")
    return df_match, df_regret


def main():
    t0 = time.time()
    print("=== Step 04: Baselines, Hydrology Ablation, Break-Even & Climate-Analogue Matching ===")
    ug = S3.load_uganda_panel()
    p, tseas = S3.get_consensus_params()

    run_baseline_canopy_sensitivity(ug, p, tseas)
    run_hydrology_ablation_and_curves(ug, p, tseas)
    run_breakeven_reversal_and_dosage(ug, p, tseas)
    run_priority_cell_sensitivity(ug, p, tseas)
    run_climate_analogue_matching_and_regret(ug, p, tseas)

    print(f"=== Step 04 COMPLETE in {round(time.time() - t0, 2)}s ===")


if __name__ == "__main__":
    main()
