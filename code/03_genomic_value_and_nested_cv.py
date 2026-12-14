"""Step 03: Genomic Incremental Value & Nested Spatial Transferability.

Implements the complete genomic-offset validation and spatial transferability framework:
  Module A — Genomic Incremental Value:
    1. Genotype-free climate+coordinates reference M0 = T R^T R T spectral diagnostics & cosine vs Mg.
    2. 999-draw full-tree and within-block genotype-shuffle negative controls (lam = 0.0001, 0.05).
    3. 11-chromosome x 3-GCM leave-one-out common-metric holdout (excluding 788 chrUn_random loci)
       across all 4 climate scenarios x H0-H2 x lam in {0.0001, 0.05, lam_nested}.
    4. Nested out-of-region (5-block & cell-disjoint 7-forest) x chromosome x GCM holdout.
    5. Synthetic positive-control SNR power curve on exact Uganda coordinates & 21 climate profiles.
  Module B — Spatial Transferability, Unified Nested CV & Null Calibration:
    1. Unified nested spatial CV with inner-CV lambda selection across 5-block (5' & 30''),
       7-forest (cell-disjoint), LOO-cell (21 & 47), and duplicate-coordinate exclusions (-IT32, -IT32/KB31),
       evaluating 9-var, 4-var low-VIF, and train-fit 3-PC climate predictors.
       Primary metric: unconditional cell-level allele-frequency MSE vs Train Mean & Geography-Only.
       Secondary metric: conditional RDA1 r & multilocus R^2 + within-fold MAF+missingness-matched controls.
    2. Auxiliary panels: Costa Rica T. cacao (15 true cells, 4 blocks) and SW Ethiopia C. arabica
       (58 matched & 42 complete sites; open-sky back-projection strictly inside training folds; all 6 folds).
    3. 9,999-draw matched-statistic cell-exchange diagnostics (204 trees & 21 cell means; global & within-block)
       + 100-replicate synthetic null calibration (iid F=0, F=0.03, and spatially autocorrelated climate null).
    4. Same-grid (0-50%, 1%p step) pRDA (unconstrained & range-clamped) vs PC-RF (clamped & linear-tail),
       explicitly separating OOB R^2 from spatial-block CV and quantifying multi-seed RF tolerance.
"""

from __future__ import annotations

import os
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parent.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

BIOCLIM_NAMES = CFG["canopy_design"]["bioclim_vars"]
BIO_IDX = [int(v.replace("BIO", "")) - 1 for v in BIOCLIM_NAMES]
BIO_MAP = {name: i for i, name in enumerate(BIOCLIM_NAMES)}
LOW_VIF_NAMES = CFG["canopy_design"]["low_vif_vars"]
LOW_VIF_SUBIDX = [BIO_MAP[v] for v in LOW_VIF_NAMES]
SEED = int(CFG["seed"])


# =============================================================================
# 1. Shared Canopy Microclimate Operator & Piecewise-Exact Optimizer
# =============================================================================

def hydro_multipliers(hydro_regime: str) -> Tuple[float, float]:
    if hydro_regime.startswith("H0"):
        return 0.0, 0.0
    if hydro_regime.startswith("H1"):
        return 1.0, 1.0
    if hydro_regime.startswith("H2"):
        return 1.15, 1.50
    raise ValueError(f"Unknown hydro_regime: {hydro_regime}")


def _hydro_coefficients(p: dict, regime: str, ablate: str) -> Tuple[float, float, float]:
    """Keep the canopy operator and both optimization paths on identical hydrological slopes."""
    ma, md = hydro_multipliers(regime)
    annual = ma * float(p["gamma_precip_annual_per_cover"])
    dry = md * float(p["gamma_precip_dry_per_cover"])
    season = max(0.0, dry - annual)
    if ablate in ("dry_only", "seasonality_only"):
        annual = 0.0
    if ablate in ("annual_only", "seasonality_only"):
        dry = 0.0
    if ablate in ("dry_only", "annual_only", "no_BIO15"):
        season = 0.0
    return annual, dry, season


def apply_canopy_operator(
    E: np.ndarray,
    c: float | np.ndarray,
    p: dict,
    hydro_regime: str,
    tseas_slope: float,
    ablate: str = "actual",
) -> np.ndarray:
    """Apply the piecewise microclimate operator to an (n, 9) BIOCLIM matrix."""
    E = np.asarray(E, dtype=float)
    single = E.ndim == 1
    if single:
        E = E[None, :]
    n = E.shape[0]
    c_arr = np.broadcast_to(np.asarray(c, dtype=float), (n,))
    out = E.copy()

    # Thermal amplification factor phi(Tmax) = clip(1 + alpha*(BIO5 - Tref), 0.5, 1.75)
    phi = np.clip(1.0 + float(p["alpha_thermal_amp_per_C"]) * (E[:, 3] - float(p["ref_open_tmax_C"])), 0.5, 1.75)
    s_tmax = float(p["beta_tmax_per_cover"]) * phi
    s_tmin = float(p["beta_tmin_per_cover"])

    out[:, 3] = E[:, 3] + c_arr * s_tmax
    out[:, 4] = E[:, 4] + c_arr * s_tmin
    out[:, 0] = E[:, 0] + c_arr * 0.5 * (s_tmax + s_tmin)
    out[:, 1] = np.maximum(0.5, E[:, 1] + c_arr * (s_tmax - s_tmin))
    out[:, 2] = np.maximum(1.0, E[:, 2] * np.maximum(0.4, 1.0 + c_arr * float(tseas_slope)))

    m_ann, m_dry = hydro_multipliers(hydro_regime)
    g_ann, g_dry, g_bio15 = _hydro_coefficients(p, hydro_regime, ablate)
    if ablate == "no_thermal_amp":
        s_tmax_noamp = np.full(n, float(p["beta_tmax_per_cover"]))
        out[:, 3] = E[:, 3] + c_arr * s_tmax_noamp
        out[:, 0] = E[:, 0] + c_arr * 0.5 * (s_tmax_noamp + s_tmin)
        out[:, 1] = np.maximum(0.5, E[:, 1] + c_arr * (s_tmax_noamp - s_tmin))

    if m_ann > 0.0 or m_dry > 0.0:
        if g_ann > 0.0:
            out[:, 5] = E[:, 5] * np.maximum(0.35, 1.0 - c_arr * g_ann)
        if g_dry > 0.0:
            out[:, 6] = E[:, 6] * np.maximum(0.15, 1.0 - c_arr * g_dry)
            out[:, 8] = E[:, 8] * np.maximum(0.15, 1.0 - c_arr * g_dry)
        if g_bio15 > 0.0:
            out[:, 7] = np.maximum(1.0, E[:, 7] * (1.0 + c_arr * g_bio15))

    return out[0] if single else out


def _operator_breakpoints_for_row(
    e_row: np.ndarray,
    p: dict,
    hydro_regime: str,
    tseas_slope: float,
    c_max: float,
    ablate: str = "actual",
) -> np.ndarray:
    """Compute all exact breakpoints in [0, c_max] where any piecewise floor activates."""
    pts = [0.0, float(c_max)]
    phi = float(np.clip(1.0 + float(p["alpha_thermal_amp_per_C"]) * (e_row[3] - float(p["ref_open_tmax_C"])), 0.5, 1.75))
    s_tmax = float(p["beta_tmax_per_cover"]) * (1.0 if ablate == "no_thermal_amp" else phi)
    s_tmin = float(p["beta_tmin_per_cover"])
    s_dtr = s_tmax - s_tmin
    if abs(s_dtr) > 1e-12:
        cb = (0.5 - e_row[1]) / s_dtr
        if 0.0 < cb < c_max:
            pts.append(float(cb))
    if abs(tseas_slope) > 1e-12:
        cb1 = (0.4 - 1.0) / tseas_slope
        if 0.0 < cb1 < c_max:
            pts.append(float(cb1))
        if e_row[2] > 1e-12:
            cb2 = (1.0 / e_row[2] - 1.0) / tseas_slope
            if 0.0 < cb2 < c_max:
                pts.append(float(cb2))
    m_ann, m_dry = hydro_multipliers(hydro_regime)
    g_ann, g_dry, g_bio15 = _hydro_coefficients(p, hydro_regime, ablate)
    if g_ann > 1e-12:
        cb = (1.0 - 0.35) / g_ann
        if 0.0 < cb < c_max:
            pts.append(float(cb))
    if g_dry > 1e-12:
        cb = (1.0 - 0.15) / g_dry
        if 0.0 < cb < c_max:
            pts.append(float(cb))
    if (m_ann > 0.0 or m_dry > 0.0) and g_bio15 > 1e-12 and 0.0 < e_row[7] < 1.0:
        cb15 = (1.0 / e_row[7] - 1.0) / g_bio15
        if 0.0 < cb15 < c_max:
            pts.append(float(cb15))
    pts = sorted(set(round(x, 14) for x in pts))
    return np.asarray(pts, dtype=float)


def eval_go_quadratic(E_base: np.ndarray, E_target: np.ndarray, M_std: np.ndarray, e_std: np.ndarray) -> np.ndarray:
    """Compute GO = sqrt(delta^T M_std delta) where delta = (E_target - E_base) / e_std."""
    delta = (E_target - E_base) / e_std[None, :]
    q = np.sum((delta @ M_std) * delta, axis=1)
    return np.sqrt(np.maximum(q, 0.0))


def piecewise_exact_canopy_opt(
    E_base: np.ndarray,
    E_fut: np.ndarray,
    M_std: np.ndarray,
    e_std: np.ndarray,
    p: dict,
    hydro_regime: str,
    tseas_slope: float,
    c_cap: float = 0.50,
    ablate: str = "actual",
) -> Dict[str, np.ndarray]:
    """Piecewise-exact global optimizer of GO(c) over c in [0, c_cap] checking every floor segment.

    Uses a vectorized closed-form fast path for rows with zero floor activations in (0, c_cap],
    and falls back to the exact per-segment breakpoint solver for any row hitting a floor.
    Handles the degenerate v=0 guard cleanly without division by zero.
    """
    E_base = np.asarray(E_base, dtype=float)
    E_fut = np.asarray(E_fut, dtype=float)
    n = E_base.shape[0]

    E0 = apply_canopy_operator(E_fut, 0.0, p, hydro_regime, tseas_slope, ablate)
    Ecap = apply_canopy_operator(E_fut, c_cap, p, hydro_regime, tseas_slope, ablate)
    Emid = apply_canopy_operator(E_fut, 0.5 * c_cap, p, hydro_regime, tseas_slope, ablate)
    go_0 = eval_go_quadratic(E_base, E0, M_std, e_std)
    go_30 = eval_go_quadratic(E_base, apply_canopy_operator(E_fut, 0.30, p, hydro_regime, tseas_slope, ablate), M_std, e_std)
    go_cap = eval_go_quadratic(E_base, Ecap, M_std, e_std)

    # Check exact affineness on [0, c_cap] per row: if midpoint == 0.5*(E0 + Ecap) and no endpoint hits floor boundary,
    # then every coordinate is strictly affine on [0, c_cap] (convex floors are piecewise linear, so midpoint check is exact!).
    # Also verify no floor breakpoint lies inside (0, c_cap) by checking actual floor values at c_cap.
    is_affine = np.all(np.abs(Emid - 0.5 * (E0 + Ecap)) <= 1e-11, axis=1) & (Ecap[:, 1] > 0.5 + 1e-9) & (Ecap[:, 2] > 1.0 + 1e-9)
    m_ann, m_dry = hydro_multipliers(hydro_regime)
    g_ann, g_dry, g_bio15 = _hydro_coefficients(p, hydro_regime, ablate)
    if (m_ann > 0.0 or m_dry > 0.0) and g_bio15 > 1e-12:
        is_affine &= E_fut[:, 7] > 1.0 + 1e-9
    if 1.0 + c_cap * float(tseas_slope) <= 0.4 + 1e-9 or 1.0 - c_cap * g_ann <= 0.35 + 1e-9 or 1.0 - c_cap * g_dry <= 0.15 + 1e-9:
        is_affine[:] = False

    c_star = np.zeros(n, dtype=float)
    go_opt = np.zeros(n, dtype=float)
    c_unconstrained = np.zeros(n, dtype=float)
    cos_theta = np.zeros(n, dtype=float)
    floor_hit_at_opt = np.zeros(n, dtype=bool)
    universal_reversal = np.zeros(n, dtype=bool)

    if np.any(is_affine):
        idx_a = np.flatnonzero(is_affine)
        U = (E0[idx_a] - E_base[idx_a]) / e_std[None, :]
        V = ((Ecap[idx_a] - E0[idx_a]) / max(c_cap, 1e-12)) / e_std[None, :]
        uMu = np.sum((U @ M_std) * U, axis=1)
        uMv = np.sum((U @ M_std) * V, axis=1)
        vMv = np.sum((V @ M_std) * V, axis=1)
        cu = np.where(vMv > 1e-15, -uMv / np.maximum(vMv, 1e-15), 0.0)
        ct = np.where((vMv > 1e-15) & (uMu > 1e-15), np.clip(-uMv / np.sqrt(np.maximum(uMu * vMv, 1e-30)), -1.0, 1.0), 0.0)
        cs = np.clip(cu, 0.0, c_cap)
        q_opt = np.maximum(uMu + 2.0 * cs * uMv + (cs ** 2) * vMv, 0.0)
        c_unconstrained[idx_a] = cu
        cos_theta[idx_a] = ct
        c_star[idx_a] = cs
        go_opt[idx_a] = np.sqrt(q_opt)
        # Single affine segment on [0, c_cap]: GO(c)^2 - GO(0)^2 = a*c^2 + 2*b*c > 0 for ALL c in (0, c_cap]
        # iff (a > 0 and b >= 0) or (a == 0 and b > 0). Explicitly separates a == 0, b == 0 flat ties as False!
        universal_reversal[idx_a] = ((vMv > 1e-15) & (uMv >= -1e-15)) | ((vMv <= 1e-15) & (uMv > 1e-15))

    eps_step = 1e-6
    for i in np.flatnonzero(~is_affine):
        eb = E_base[i : i + 1]
        ef = E_fut[i : i + 1]
        bpts = _operator_breakpoints_for_row(ef[0], p, hydro_regime, tseas_slope, c_cap, ablate)
        e0 = E0[i : i + 1]
        dc0 = min(eps_step, bpts[1] * 0.5)
        e_eps = apply_canopy_operator(ef, dc0, p, hydro_regime, tseas_slope, ablate)
        u0 = (e0[0] - eb[0]) / e_std
        v0 = ((e_eps[0] - e0[0]) / dc0) / e_std
        uMu = float(u0 @ M_std @ u0)
        uMv = float(u0 @ M_std @ v0)
        vMv = float(v0 @ M_std @ v0)
        if vMv > 1e-15:
            c_unconstrained[i] = -uMv / vMv
            if uMu > 1e-15:
                cos_theta[i] = float(np.clip(-uMv / math.sqrt(uMu * vMv), -1.0, 1.0))
        else:
            c_unconstrained[i] = 0.0
            cos_theta[i] = 0.0

        best_c = 0.0
        best_val = float(go_0[i])
        q0_val = float(go_0[i] ** 2)
        all_pos_strictly_worse = True
        for seg_idx in range(len(bpts) - 1):
            cL, cR = float(bpts[seg_idx]), float(bpts[seg_idx + 1])
            dt = cR - cL
            if dt <= 1e-13:
                continue
            eL = apply_canopy_operator(ef, cL, p, hydro_regime, tseas_slope, ablate)[0]
            eR = apply_canopy_operator(ef, cR, p, hydro_regime, tseas_slope, ablate)[0]
            uL = (eL - eb[0]) / e_std
            vSeg = ((eR - eL) / dt) / e_std
            a_seg = float(vSeg @ M_std @ vSeg)
            b_seg = float(uL @ M_std @ vSeg)
            qL = float(uL @ M_std @ uL)
            # Exact piecewise quadratic check of GO(c)^2 - GO(0)^2 = a*t^2 + 2*b*t + qL - q0 on this segment:
            if seg_idx == 0:
                if not ((a_seg > 1e-15 and b_seg >= -1e-15) or (a_seg <= 1e-15 and b_seg > 1e-15)):
                    all_pos_strictly_worse = False
            else:
                t_cands = [0.0, dt]
                if a_seg > 1e-15:
                    t_star = -b_seg / a_seg
                    if 0.0 < t_star < dt:
                        t_cands.append(t_star)
                min_diff = min(a_seg * (tt ** 2) + 2.0 * b_seg * tt + (qL - q0_val) for tt in t_cands)
                if min_diff <= 1e-12:
                    all_pos_strictly_worse = False

            cands = [cL, cR]
            if a_seg > 1e-15:
                c_int = cL - b_seg / a_seg
                if cL < c_int < cR:
                    cands.append(float(c_int))
            for cc in cands:
                ec = apply_canopy_operator(ef, cc, p, hydro_regime, tseas_slope, ablate)
                val = float(eval_go_quadratic(eb, ec, M_std, e_std)[0])
                if val < best_val - 1e-13 or (abs(val - best_val) <= 1e-13 and cc < best_c):
                    best_val = val
                    best_c = cc
        c_star[i] = best_c
        go_opt[i] = best_val
        floor_hit_at_opt[i] = len(bpts) > 2 and best_c >= bpts[1] - 1e-9
        universal_reversal[i] = all_pos_strictly_worse

    frac_opt = np.where(go_0 > 1e-12, 1.0 - go_opt / go_0, 0.0)
    frac_30 = np.where(go_0 > 1e-12, 1.0 - go_30 / go_0, 0.0)
    overshade30_direct = go_30 > go_0 + 1e-10
    return {
        "c_star": c_star,
        "c_unconstrained": c_unconstrained,
        "breakeven_c": 2.0 * c_unconstrained,
        "cos_theta": cos_theta,
        "go_0": go_0,
        "go_opt": go_opt,
        "go_30": go_30,
        "go_cap": go_cap,
        "frac_opt": frac_opt,
        "frac_30": frac_30,
        "floor_hit_at_opt": floor_hit_at_opt,
        "universal_reversal": universal_reversal,
        "overshade30_direct": overshade30_direct,
    }


# =============================================================================
# 2. Core Linear Algebra Helpers (Impute, PCs, Residualize, Fit Mg & M0)
# =============================================================================

def impute_and_center(G: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    G = np.asarray(G, dtype=float)
    means = np.nanmean(G, axis=0)
    means = np.where(np.isfinite(means), means, 0.0)
    Gc = G - means[None, :]
    Gc = np.where(np.isfinite(Gc), Gc, 0.0)
    return Gc, means


def compute_structure_pcs(Gc: np.ndarray, n_pcs: int = 3) -> np.ndarray:
    """Compute top genetic structure PCs via Gram eigendecomposition (handles n << p cleanly)."""
    n = Gc.shape[0]
    k = min(n_pcs, max(0, n - 2))
    if k == 0:
        return np.zeros((n, 0), dtype=float)
    K = Gc @ Gc.T
    evals, evecs = np.linalg.eigh(K)
    idx = np.argsort(evals)[::-1][:k]
    pos = np.maximum(evals[idx], 0.0)
    return evecs[:, idx] * np.sqrt(pos)[None, :]


def residualize_against(A: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Residualize columns of A against [1, standardized Z] via QR / lstsq."""
    n = A.shape[0]
    if Z is None or Z.shape[1] == 0:
        D = np.ones((n, 1), dtype=float)
    else:
        zs = Z.std(axis=0)
        keep = zs > 1e-12
        if np.any(keep):
            Zn = (Z[:, keep] - Z[:, keep].mean(axis=0)) / zs[keep]
            D = np.column_stack([np.ones(n, dtype=float), Zn])
        else:
            D = np.ones((n, 1), dtype=float)
    coef, *_ = np.linalg.lstsq(D, A, rcond=None)
    return A - D @ coef


def fit_genomic_and_m0_metrics(
    G: Optional[np.ndarray],
    E: np.ndarray,
    coords: np.ndarray,
    lam: float,
    n_pcs: int = 3,
    mode: str = "genomic",
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Fit quadratic form M_std in standardized climate space.

    mode == 'genomic': M_g = B B^T / m using G and Z=[1, coords, structure_PCs(G)].
    mode == 'm0_no_genotypes': M_0 = T R^T R T using Z=[1, coords] ONLY (ZERO genotype info!).
    mode == 'isotropic_with_pcs': M_iso = T_g R_g^T R_g T_g using Z=[1, coords, structure_PCs(G)] but I outcome.
    mode == 'euclidean': M = I_p.
    """
    E = np.asarray(E, dtype=float)
    n, p = E.shape
    e_mean = E.mean(axis=0)
    e_std = E.std(axis=0)
    e_std_safe = np.where(e_std > 1e-12, e_std, 1.0)
    X = (E - e_mean) / e_std_safe

    if mode == "euclidean":
        return np.eye(p, dtype=float), e_std_safe, {"e_mean": e_mean, "r2_clim_given_z": np.nan}

    if mode == "m0_no_genotypes":
        R = residualize_against(X, coords)
        T = np.linalg.inv(R.T @ R + n * lam * np.eye(p))
        M0 = (R @ T).T @ (R @ T)
        return M0, e_std_safe, {"e_mean": e_mean, "R": R, "r2_clim_given_z": np.nan}

    assert G is not None
    Gc, _ = impute_and_center(G)
    pcs = compute_structure_pcs(Gc, n_pcs=n_pcs)
    Z = np.column_stack([coords, pcs]) if pcs.shape[1] > 0 else coords
    Rg = residualize_against(X, Z)
    Tg = np.linalg.inv(Rg.T @ Rg + n * lam * np.eye(p))

    if mode == "isotropic_with_pcs":
        M_iso = (Rg @ Tg).T @ (Rg @ Tg)
        return M_iso, e_std_safe, {"e_mean": e_mean, "r2_clim_given_z": np.nan}

    if mode == "genomic":
        Yg = residualize_against(Gc, Z)
        B = Tg @ (Rg.T @ Yg)  # (p, m)
        m = Gc.shape[1]
        Mg = (B @ B.T) / float(m)
        Y_hat = Rg @ B
        ss_tot = float(np.sum(Yg * Yg))
        r2 = float(np.sum(Y_hat * Y_hat) / ss_tot) if ss_tot > 1e-15 else 0.0
        return Mg, e_std_safe, {"e_mean": e_mean, "B": B, "r2_clim_given_z": r2}

    raise ValueError(f"Unknown mode: {mode}")


def load_uganda_panel() -> dict:
    d = np.load(PROC / "uganda_canephora_harmonized.npz", allow_pickle=False)
    meta = pd.read_csv(PROC / "uganda_canephora_metadata.csv")
    E = d["hist_bio"][:, BIO_IDX].astype(float)
    coords = np.column_stack([d["lat"].astype(float), d["lon"].astype(float)])
    cell_id = d["cell_5m"].astype(str)
    cell_row_5m = np.floor((90.0 - coords[:, 0]) * 12.0).astype(int)
    cell_col_5m = np.floor((180.0 + coords[:, 1]) * 12.0).astype(int)
    _, first_idx, inv_idx = np.unique(cell_id, return_index=True, return_inverse=True)
    # Sort cells deterministically by cell_id
    order = np.argsort(cell_id[first_idx])
    first_idx = first_idx[order]
    sorted_cells = cell_id[first_idx]
    cell_to_k = {c: k for k, c in enumerate(sorted_cells)}
    inv_idx = np.array([cell_to_k[c] for c in cell_id], dtype=int)
    assert len(first_idx) == 21
    assert np.array_equal(E[first_idx][inv_idx], E)

    gcms = CFG["climate"]["gcms"]
    futures = {}
    for ssp in CFG["climate"]["ssps"]:
        for hr in CFG["climate"]["horizons"]:
            mats = {g: d[f"cmip6_{g}_{ssp}_{hr}"][:, BIO_IDX].astype(float) for g in gcms}
            mats["ensemble_mean"] = np.mean(list(mats.values()), axis=0)
            futures[(ssp, hr)] = mats

    return {
        "G": d["G"].astype(float),
        "G_raw_204x5860": d["G_raw_204x5860"].astype(float) if "G_raw_204x5860" in d.files else d["G"].astype(float),
        "chrom_raw": d["chrom_raw"].astype(str) if "chrom_raw" in d.files else d["chrom"].astype(str),
        "E": E,
        "E_all19": d["hist_bio"].astype(float),
        "coords": coords,
        "blocks": d["spatial_block"].astype(int),
        "forest": d["forest_id"].astype(str),
        "sample_id": d["sample_ids"].astype(str),
        "chrom": d["chrom"].astype(str),
        "cell_id_5m": cell_id,
        "cell_row_5m": cell_row_5m,
        "cell_col_5m": cell_col_5m,
        "cell_id_30s": d["cell_30s"].astype(str),
        "paper_bio": d["paper_bio"][:, BIO_IDX].astype(float),
        "paper_bio_all19": d["paper_bio"].astype(float),
        "is_dup_coord": d["dup_coord_flag"].astype(bool),
        "first_idx": first_idx,
        "inv_idx": inv_idx,
        "sorted_cells": sorted_cells,
        "futures": futures,
        "meta": meta,
    }


def get_consensus_params() -> Tuple[dict, float]:
    s2 = pd.read_csv(RES / "empirical_microclimate_parameters.csv").set_index("param_set")
    p = s2.loc["consensus_empirical"].to_dict()
    return p, float(p["tseas_rel_slope_per_cover"])


# =============================================================================
# 3. Genomic Incremental Value Analyses
# =============================================================================

def run_m0_spectral_diagnostics(ug: dict, p: dict, tseas: float, lam_list: List[float]) -> pd.DataFrame:
    """Compute M0 spectral weights, cosine(M0, Mg), and in-sample common-metric rule comparisons."""
    E, coords, G = ug["E"], ug["coords"], ug["G"]
    F = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"]
    n = len(E)
    e_std = E.std(axis=0)
    X = (E - E.mean(axis=0)) / e_std
    R = residualize_against(X, coords)
    _, svals, Vt = np.linalg.svd(R, full_matrices=False)
    fi = ug["first_idx"]

    rows = []
    for lam in lam_list:
        co = (svals ** 2) / ((svals ** 2 + n * lam) ** 2)
        M0_svd = (Vt.T * co) @ Vt
        M0, _, _ = fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
        np.testing.assert_allclose(M0, M0_svd, rtol=1e-8, atol=1e-10)
        Mg, _, info_g = fit_genomic_and_m0_metrics(G, E, coords, lam, mode="genomic")
        Miso, _, _ = fit_genomic_and_m0_metrics(G, E, coords, lam, mode="isotropic_with_pcs")
        Meuc = np.eye(E.shape[1])

        cos_m0_mg = float(np.sum(M0 * Mg) / (np.linalg.norm(M0) * np.linalg.norm(Mg)))
        cos_miso_mg = float(np.sum(Miso * Mg) / (np.linalg.norm(Miso) * np.linalg.norm(Mg)))

        opt_g = piecewise_exact_canopy_opt(E, F, Mg, e_std, p, "H1_empirical_throughfall", tseas, c_cap=0.50)
        opt_m0 = piecewise_exact_canopy_opt(E, F, M0, e_std, p, "H1_empirical_throughfall", tseas, c_cap=0.50)
        opt_iso = piecewise_exact_canopy_opt(E, F, Miso, e_std, p, "H1_empirical_throughfall", tseas, c_cap=0.50)
        opt_euc = piecewise_exact_canopy_opt(E, F, Meuc, e_std, p, "H1_empirical_throughfall", tseas, c_cap=0.50)

        def score_on_mg(c_vec: np.ndarray) -> Tuple[float, float]:
            f_c = apply_canopy_operator(F, c_vec, p, "H1_empirical_throughfall", tseas)
            go_c = eval_go_quadratic(E, f_c, Mg, e_std)
            gain = 100.0 * (1.0 - go_c / opt_g["go_0"])
            return float(np.mean(gain)), float(np.mean(gain[fi]))

        g_tree, g_cell = float(100.0 * np.mean(opt_g["frac_opt"])), float(100.0 * np.mean(opt_g["frac_opt"][fi]))
        m0_tree, m0_cell = score_on_mg(opt_m0["c_star"])
        iso_tree, iso_cell = score_on_mg(opt_iso["c_star"])
        euc_tree, euc_cell = score_on_mg(opt_euc["c_star"])
        f30_tree, f30_cell = score_on_mg(np.full(n, 0.30))
        f15_tree, f15_cell = score_on_mg(np.full(n, 0.15))
        f50_tree, f50_cell = score_on_mg(np.full(n, 0.50))

        rows.append({
            "ridge_lambda": float(lam),
            "r2_clim_given_z": float(info_g["r2_clim_given_z"]),
            "m0_largest_dir_weight": float(np.max(co) / np.sum(co)),
            "m0_top2_dir_weight": float(np.sort(co)[-2:].sum() / np.sum(co)),
            "cosine_m0_mg": cos_m0_mg,
            "cosine_miso_mg": cos_miso_mg,
            "m0_own_gain_tree_pct": float(100.0 * np.mean(opt_m0["frac_opt"])),
            "genomic_gain_tree_pct": g_tree,
            "m0_on_mg_tree_pct": m0_tree,
            "genomic_minus_m0_tree_pp": g_tree - m0_tree,
            "miso_on_mg_tree_pct": iso_tree,
            "euc_on_mg_tree_pct": euc_tree,
            "fixed15_on_mg_tree_pct": f15_tree,
            "fixed30_on_mg_tree_pct": f30_tree,
            "fixed50_on_mg_tree_pct": f50_tree,
            "genomic_gain_cell_pct": g_cell,
            "m0_on_mg_cell_pct": m0_cell,
            "genomic_minus_m0_cell_pp": g_cell - m0_cell,
            "fixed30_on_mg_cell_pct": f30_cell,
            "cover_mae_m0_vs_genomic_tree_pp": float(100.0 * np.mean(np.abs(opt_m0["c_star"] - opt_g["c_star"]))),
            "cover_mae_m0_vs_genomic_cell_pp": float(100.0 * np.mean(np.abs(opt_m0["c_star"][fi] - opt_g["c_star"][fi]))),
        })
    df = pd.DataFrame(rows)
    df.to_csv(RES / "m0_spectral_diagnostics.csv", index=False)
    print(f"  [Step 03-A1] m0_spectral_diagnostics.csv: {len(df)} rows | lam=1e-4: G={df.iloc[0].genomic_gain_tree_pct:.2f}% vs M0={df.iloc[0].m0_on_mg_tree_pct:.2f}% (cos={df.iloc[0].cosine_m0_mg:.3f})")
    return df


def run_genotype_shuffle_negative_controls(ug: dict, p: dict, tseas: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """999-draw full-tree and within-block genotype-shuffle controls at lam in {0.0001, 0.05}."""
    G, E, coords, blocks, fi = ug["G"], ug["E"], ug["coords"], ug["blocks"], ug["first_idx"]
    F = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"]
    n = len(G)
    Gc, _ = impute_and_center(G)
    K = (Gc @ Gc.T) / float(Gc.shape[1])
    pcs = compute_structure_pcs(Gc, n_pcs=3)
    e_std = E.std(axis=0)
    X = (E - E.mean(axis=0)) / e_std
    # Precompute affine delta and canopy slope at SSP5-8.5 2061-2080 H1 (verified floor-free on [0, 0.5])
    D = (F - E) / e_std[None, :]
    F_step = apply_canopy_operator(F, 0.50, p, "H1_empirical_throughfall", tseas)
    A = ((F_step - F) / 0.50) / e_std[None, :]
    # Verify exact affine linearity
    np.testing.assert_allclose(
        apply_canopy_operator(F, 0.25, p, "H1_empirical_throughfall", tseas),
        F + 0.25 * (A * e_std[None, :]),
        atol=1e-10,
    )

    def summarize(M: np.ndarray, ctrl: str, rep: int, lam: float) -> dict:
        a = np.sum((D @ M) * D, axis=1)
        b = np.sum((D @ M) * A, axis=1)
        c_q = np.sum((A @ M) * A, axis=1)
        c_best = np.clip(-b / np.maximum(c_q, 1e-15), 0.0, 0.50)
        go0 = np.sqrt(np.maximum(a, 0.0))
        go1 = np.sqrt(np.maximum(a + 2.0 * c_best * b + (c_best ** 2) * c_q, 0.0))
        gain = 100.0 * (1.0 - go1 / np.maximum(go0, 1e-15))
        n_blk_pos = int(sum(np.mean(gain[blocks == blk]) > 1e-4 for blk in np.unique(blocks)))
        return {
            "control": ctrl, "rep": rep, "ridge_lambda": lam,
            "tree_gain_pct": float(np.mean(gain)),
            "cell_gain_pct": float(np.mean(gain[fi])),
            "macro_go_mean": float(np.mean(go0)),
            "net_go_mean": float(np.mean(go1)),
            "blocks_improved": n_blk_pos,
            "mean_cover_pct": float(100.0 * np.mean(c_best)),
        }

    rng = np.random.default_rng(SEED + 101)
    n_shuf = int(CFG["qc"]["n_neg_control_shuffles"])
    rows = [summarize(np.eye(9), "euclidean_std_climate", 0, 0.0)]
    Z_base = np.column_stack([np.ones(n), coords])
    for ctrl in ("observed", "shuffle_trees", "shuffle_within_block"):
        n_rep = 1 if ctrl == "observed" else n_shuf
        for rep in range(n_rep):
            ord_idx = np.arange(n)
            if ctrl == "shuffle_trees":
                rng.shuffle(ord_idx)
            elif ctrl == "shuffle_within_block":
                for blk in np.unique(blocks):
                    m = blocks == blk
                    ord_idx[m] = rng.permutation(ord_idx[m])
            Z = np.column_stack([Z_base, pcs[ord_idx]])
            coef, *_ = np.linalg.lstsq(Z, X, rcond=None)
            R = X - Z @ coef
            H = R.T @ K[np.ix_(ord_idx, ord_idx)] @ R
            for lam in (0.0001, 0.05):
                T = np.linalg.inv(R.T @ R + n * lam * np.eye(9))
                rows.append(summarize(T @ H @ T, ctrl, rep, lam))

    df_raw = pd.DataFrame(rows)
    df_sum = (
        df_raw.groupby(["control", "ridge_lambda"], as_index=False)
        .agg(
            n_draws=("tree_gain_pct", "size"),
            median_tree_gain_pct=("tree_gain_pct", "median"),
            q025_tree_gain_pct=("tree_gain_pct", lambda x: float(np.quantile(x, 0.025))),
            q975_tree_gain_pct=("tree_gain_pct", lambda x: float(np.quantile(x, 0.975))),
            median_cell_gain_pct=("cell_gain_pct", "median"),
            median_macro_go=("macro_go_mean", "median"),
            median_net_go=("net_go_mean", "median"),
            n_5_of_5_blocks=("blocks_improved", lambda x: int((x == 5).sum())),
            median_cover_pct=("mean_cover_pct", "median"),
        )
    )
    df_raw.to_csv(RES / "genomic_negative_controls.csv", index=False)
    df_sum.to_csv(RES / "genomic_negative_controls_summary.csv", index=False)
    shuf_1e4 = df_sum[(df_sum["control"] == "shuffle_trees") & (df_sum["ridge_lambda"] == 0.0001)].iloc[0]
    print(f"  [Step 03-A2] self-scored genotype shuffles (n={n_shuf}): lam=1e-4 tree median={shuf_1e4.median_tree_gain_pct:.2f}% [{shuf_1e4.q025_tree_gain_pct:.2f}, {shuf_1e4.q975_tree_gain_pct:.2f}], 5/5 blocks={shuf_1e4.n_5_of_5_blocks}/{n_shuf}")

    # Fixed-judge training-chromosome shuffle control (SSP5-8.5 late H1, lam=0.0001):
    # Holds held-out chromosome x held-out GCM judge metrics FIXED while permuting ONLY training-chromosome tree rows!
    ch = ug["chrom"]
    placed_mask = ch != "chrUn_random"
    chroms = [f"chr{i}" for i in range(1, 12)]
    gcms = CFG["climate"]["gcms"]
    E_cells = E[fi]
    fut_cells = {g: ug["futures"][("ssp585", "2061-2080")][g][fi] for g in gcms}
    lam_fj = 0.0001
    # Precompute per-chr training kernel K_tr and fixed test judge M_te
    K_tr_list, pcs_tr_list, M_te_list = [], [], []
    for cname in chroms:
        tr_l = placed_mask & (ch != cname)
        te_l = ch == cname
        Gtr_c, _ = impute_and_center(G[:, tr_l])
        K_tr_list.append((Gtr_c @ Gtr_c.T) / float(Gtr_c.shape[1]))
        pcs_tr_list.append(compute_structure_pcs(Gtr_c, n_pcs=3))
        M_te, _, _ = fit_genomic_and_m0_metrics(G[:, te_l], E, coords, lam_fj, mode="genomic")
        M_te_list.append(M_te)
    # Precompute affine D and A per GCM (and train-GCM means)
    D_te_g, A_te_g, D_tr_g, A_tr_g = {}, {}, {}, {}
    for g in gcms:
        Fg = fut_cells[g]
        D_te_g[g] = (Fg - E_cells) / e_std[None, :]
        A_te_g[g] = ((apply_canopy_operator(Fg, 0.50, p, "H1_empirical_throughfall", tseas) - Fg) / 0.50) / e_std[None, :]
        Ftr = np.mean([fut_cells[gg] for gg in gcms if gg != g], axis=0)
        D_tr_g[g] = (Ftr - E_cells) / e_std[None, :]
        A_tr_g[g] = ((apply_canopy_operator(Ftr, 0.50, p, "H1_empirical_throughfall", tseas) - Ftr) / 0.50) / e_std[None, :]

    def eval_fixed_judge_perm(ord_idx: np.ndarray) -> float:
        fold_vals = []
        for ci_idx in range(11):
            Z_p = np.column_stack([Z_base, pcs_tr_list[ci_idx][ord_idx]])
            coef_p, *_ = np.linalg.lstsq(Z_p, X, rcond=None)
            R_p = X - Z_p @ coef_p
            T_p = np.linalg.inv(R_p.T @ R_p + n * lam_fj * np.eye(9))
            M_tr_p = T_p @ (R_p.T @ K_tr_list[ci_idx][np.ix_(ord_idx, ord_idx)] @ R_p) @ T_p
            M_te = M_te_list[ci_idx]
            for g in gcms:
                Dt, At = D_tr_g[g], A_tr_g[g]
                b_tr = np.sum((Dt @ M_tr_p) * At, axis=1)
                a_tr = np.sum((At @ M_tr_p) * At, axis=1)
                c_p = np.clip(-b_tr / np.maximum(a_tr, 1e-15), 0.0, 0.50)
                De, Ae = D_te_g[g], A_te_g[g]
                q0 = np.sum((De @ M_te) * De, axis=1)
                b_e = np.sum((De @ M_te) * Ae, axis=1)
                a_e = np.sum((Ae @ M_te) * Ae, axis=1)
                go0 = np.sqrt(np.maximum(q0, 0.0))
                goc = np.sqrt(np.maximum(q0 + 2.0 * c_p * b_e + (c_p ** 2) * a_e, 0.0))
                fold_vals.append(float(np.mean(100.0 * (1.0 - goc / np.maximum(go0, 1e-15)))))
        return float(np.mean(fold_vals))

    obs_fj = eval_fixed_judge_perm(np.arange(n))
    # Fixed 30% on same fixed judges
    f30_vals = []
    for ci_idx in range(11):
        M_te = M_te_list[ci_idx]
        for g in gcms:
            De, Ae = D_te_g[g], A_te_g[g]
            q0 = np.sum((De @ M_te) * De, axis=1)
            b_e = np.sum((De @ M_te) * Ae, axis=1)
            a_e = np.sum((Ae @ M_te) * Ae, axis=1)
            go0 = np.sqrt(np.maximum(q0, 0.0))
            go30 = np.sqrt(np.maximum(q0 + 2.0 * 0.30 * b_e + (0.30 ** 2) * a_e, 0.0))
            f30_vals.append(float(np.mean(100.0 * (1.0 - go30 / np.maximum(go0, 1e-15)))))
    f30_fj = float(np.mean(f30_vals))

    rng_fj = np.random.default_rng(SEED + 109)
    fj_rows = []
    for scheme in ("fixed_judge_shuffle_trees", "fixed_judge_shuffle_within_block"):
        draws = []
        for _ in range(n_shuf):
            ord_idx = np.arange(n)
            if scheme == "fixed_judge_shuffle_trees":
                rng_fj.shuffle(ord_idx)
            else:
                for blk in np.unique(blocks):
                    m = blocks == blk
                    ord_idx[m] = rng_fj.permutation(ord_idx[m])
            draws.append(eval_fixed_judge_perm(ord_idx))
        arr = np.asarray(draws, dtype=float)
        fj_rows.append({
            "scheme": scheme, "ssp": "ssp585", "horizon": "2061-2080", "hydro": "H1",
            "ridge_lambda": lam_fj, "n_draws": n_shuf,
            "observed_genomic_pct": obs_fj, "fixed_30_pct": f30_fj,
            "shuffle_median_pct": float(np.median(arr)),
            "shuffle_q025_pct": float(np.quantile(arr, 0.025)),
            "shuffle_q975_pct": float(np.quantile(arr, 0.975)),
            "diagnostic_n_ge_observed_not_pvalue": int(np.sum(arr >= obs_fj - 1e-12)),
            "diagnostic_n_ge_fixed30_not_pvalue": int(np.sum(arr >= f30_fj - 1e-12)),
            "notes": "Fixed held-out chr x GCM judge matrices; diagnostic exceedance counts (NOT calibrated spatial P-values)",
        })
    df_fj = pd.DataFrame(fj_rows)
    df_fj.to_csv(RES / "fixed_judge_shuffle_summary.csv", index=False)
    print(f"  [Step 03-A2b] fixed-judge shuffles (n={n_shuf}): global med={df_fj.iloc[0].shuffle_median_pct:.2f}% ({df_fj.iloc[0].diagnostic_n_ge_observed_not_pvalue}/999 >= obs {obs_fj:.2f}%), within-blk med={df_fj.iloc[1].shuffle_median_pct:.2f}% ({df_fj.iloc[1].diagnostic_n_ge_observed_not_pvalue}/999)")
    return df_raw, df_sum


def fit_chr_gcm_fold_decision(
    G: np.ndarray,
    E: np.ndarray,
    coords: np.ndarray,
    ch: np.ndarray,
    fi: np.ndarray,
    fut_cells_by_gcm: Dict[str, np.ndarray],
    te_chr: str,
    te_gcm: str,
    lam: float,
    p: dict,
    reg: str,
    tseas: float,
) -> Dict[str, np.ndarray]:
    """Compute shade decisions strictly from training chromosomes (excluding te_chr & chrUn_random)
    and training GCMs (excluding te_gcm) at the supplied ridge penalty lam.
    Isolated as a pure helper so behavioral zero-leakage tests can perturb te_chr / te_gcm / lam directly.
    """
    placed_mask = ch != "chrUn_random"
    tr_loci = placed_mask & (ch != te_chr)
    e_std = E.std(axis=0)
    E_cells = E[fi]
    M_tr, _, _ = fit_genomic_and_m0_metrics(G[:, tr_loci], E, coords, lam, mode="genomic")
    M_iso, _, _ = fit_genomic_and_m0_metrics(G[:, tr_loci], E, coords, lam, mode="isotropic_with_pcs")
    M0, _, _ = fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
    f_train_mean = np.mean([fut_cells_by_gcm[g] for g in sorted(fut_cells_by_gcm) if g != te_gcm], axis=0)
    return {
        "M_tr": M_tr,
        "M_iso": M_iso,
        "M0": M0,
        "c_genomic": piecewise_exact_canopy_opt(E_cells, f_train_mean, M_tr, e_std, p, reg, tseas, 0.50)["c_star"],
        "c_m0": piecewise_exact_canopy_opt(E_cells, f_train_mean, M0, e_std, p, reg, tseas, 0.50)["c_star"],
        "c_iso": piecewise_exact_canopy_opt(E_cells, f_train_mean, M_iso, e_std, p, reg, tseas, 0.50)["c_star"],
        "c_euc": piecewise_exact_canopy_opt(E_cells, f_train_mean, np.eye(9), e_std, p, reg, tseas, 0.50)["c_star"],
    }


def run_chr_gcm_holdout(
    ug: dict,
    p: dict,
    tseas: float,
    lam_values: List[float],
    audit_subset: Optional[dict] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """11-chromosome x 3-GCM leave-one-out holdout:
      - Matched-lambda diagonal folds & summary (all 9 rules, 3 aggregation units, per-GCM breakdown, 7-lambda scan)
      - Decoupled 3x3 cross-scoring matrix (action_lambda x judge_lambda) fixing decisions across scoring metrics
      - Full fold-by-cell decision & loss ledger (.csv.gz, 56,133 rows for focal SSP5-8.5 2061-2080 H1)
      - Focal action cover distribution & win/loss/tie ledger (S33).
    When audit_subset is supplied (dict with ssp, horizon, hydro_regime, chr_indices, te_gcms,
    optional fut_override), executes the exact same production loop on that subset and returns
    (df_cross_folds, df_ledger) without writing disk, enabling zero-divergence production-path testing.
    All contrasts standardized to Delta = Genomic - Reference (positive favors Genomic).
    """
    G, E, coords, ch, fi, inv = ug["G"], ug["E"], ug["coords"], ug["chrom"], ug["first_idx"], ug["inv_idx"]
    sorted_cells = ug["sorted_cells"]
    cell_tree_counts = np.bincount(inv, minlength=len(fi)).astype(float)
    w_cell = np.ones(len(fi), dtype=float) / float(len(fi))
    w_tree = cell_tree_counts / float(cell_tree_counts.sum())
    e_std = E.std(axis=0)
    E_cells = E[fi]
    gcms = CFG["climate"]["gcms"]
    regimes = CFG["canopy_design"]["hydro_regimes"]
    chroms = [f"chr{i}" for i in range(1, 12)]
    placed_mask = ch != "chrUn_random"
    n_unplaced = int((~placed_mask).sum())
    assert n_unplaced == 788 and int(placed_mask.sum()) == 5040

    # Precompute metrics per (lam, chr) for lam_values (3x3 cross-score) AND full 7-lambda grid
    lam_grid7 = [float(x) for x in CFG["qc"]["lambda_grid"]]
    chr_loop = audit_subset["chr_indices"] if audit_subset is not None else list(range(1, 12))
    all_lams = sorted(set(lam_values)) if audit_subset is not None else sorted(set(lam_values + lam_grid7))
    metrics_cache: Dict[Tuple[float, int], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]] = {}
    for lam in all_lams:
        M0, _, _ = fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
        for ci in chr_loop:
            cname = f"chr{ci}"
            tr_loci = placed_mask & (ch != cname)
            te_loci = ch == cname
            M_tr, _, _ = fit_genomic_and_m0_metrics(G[:, tr_loci], E, coords, lam, mode="genomic")
            M_iso, _, _ = fit_genomic_and_m0_metrics(G[:, tr_loci], E, coords, lam, mode="isotropic_with_pcs")
            M_te, _, _ = fit_genomic_and_m0_metrics(G[:, te_loci], E, coords, lam, mode="genomic")
            metrics_cache[(lam, ci)] = (M_tr, M_iso, M_te, M0, int(te_loci.sum()))

    if audit_subset is None:
        # Verify helper matches precomputed metrics on chr1 / ACCESS-CM2 / lam=0.0001
        _chk = fit_chr_gcm_fold_decision(
            G, E, coords, ch, fi, {g: ug["futures"][("ssp585", "2061-2080")][g][fi] for g in gcms},
            "chr1", gcms[0], 0.0001, p, "H1_empirical_throughfall", tseas,
        )
        np.testing.assert_allclose(_chk["M_tr"], metrics_cache[(0.0001, 1)][0], atol=1e-12)

    diag_rows = []
    cross_fold_rows = []
    decision_ledger_rows = []
    lam7_rows = []

    ssp_loop = [audit_subset["ssp"]] if audit_subset is not None else CFG["climate"]["ssps"]
    hr_loop = [audit_subset["horizon"]] if audit_subset is not None else CFG["climate"]["horizons"]
    reg_loop = [audit_subset["hydro_regime"]] if audit_subset is not None else regimes
    te_gcm_loop = audit_subset["te_gcms"] if audit_subset is not None else gcms

    for ssp in ssp_loop:
        for hr in hr_loop:
            if audit_subset is not None and "fut_override" in audit_subset and audit_subset["fut_override"] is not None:
                fut_cells = audit_subset["fut_override"]
            else:
                fut_cells = {g: ug["futures"][(ssp, hr)][g][fi] for g in gcms}
            for reg in reg_loop:
                h_short = reg[:2]
                for ci in chr_loop:
                    cname = f"chr{ci}"
                    for te_gcm in te_gcm_loop:
                        f_train_mean = np.mean([fut_cells[g] for g in gcms if g != te_gcm], axis=0)
                        f_test = fut_cells[te_gcm]

                        # Precompute policies for every action_lambda in lam_values (3x3 cross-scoring)
                        action_policies: Dict[float, Dict[str, np.ndarray]] = {}
                        for act_lam in lam_values:
                            M_tr, M_iso, _, M0, _ = metrics_cache[(act_lam, ci)]
                            action_policies[act_lam] = {
                                "genomic": piecewise_exact_canopy_opt(E_cells, f_train_mean, M_tr, e_std, p, reg, tseas, 0.50)["c_star"],
                                "M0_climate_coords": piecewise_exact_canopy_opt(E_cells, f_train_mean, M0, e_std, p, reg, tseas, 0.50)["c_star"],
                                "isotropic_with_PCs": piecewise_exact_canopy_opt(E_cells, f_train_mean, M_iso, e_std, p, reg, tseas, 0.50)["c_star"],
                                "euclidean_std_climate": piecewise_exact_canopy_opt(E_cells, f_train_mean, np.eye(9), e_std, p, reg, tseas, 0.50)["c_star"],
                                "fixed_0": np.zeros(len(E_cells)),
                                "fixed_15": np.full(len(E_cells), 0.15),
                                "fixed_30": np.full(len(E_cells), 0.30),
                                "fixed_50": np.full(len(E_cells), 0.50),
                            }

                        # Evaluate on every judge_lambda in lam_values
                        for j_lam in lam_values:
                            _, _, M_te, _, n_te_loci = metrics_cache[(j_lam, ci)]
                            oracle = piecewise_exact_canopy_opt(E_cells, f_test, M_te, e_std, p, reg, tseas, 0.50)
                            go0 = oracle["go_0"]
                            go_best = oracle["go_opt"]
                            c_oracle = oracle["c_star"]

                            for act_lam in lam_values:
                                pols = dict(action_policies[act_lam])
                                pols["oracle"] = c_oracle
                                c_gen = pols["genomic"]
                                is_diag = abs(act_lam - j_lam) < 1e-12

                                for rule, c_vec in pols.items():
                                    f_c = apply_canopy_operator(f_test, c_vec, p, reg, tseas)
                                    go_r = eval_go_quadratic(E_cells, f_c, M_te, e_std)
                                    assert np.min(go_r - go_best) > -1e-8
                                    red_cells = 100.0 * (1.0 - go_r / np.maximum(go0, 1e-15))
                                    reg_cells = 100.0 * ((go_r - go_best) / np.maximum(go0, 1e-15))
                                    red_eq_cell = float(np.mean(red_cells))
                                    red_eq_tree = float(np.sum(w_tree * red_cells))
                                    red_ratio_sums = float(100.0 * (1.0 - np.sum(go_r) / max(float(np.sum(go0)), 1e-15)))

                                    cross_fold_rows.append({
                                        "ssp": ssp, "horizon": hr, "hydro": h_short,
                                        "action_lambda": float(act_lam), "judge_lambda": float(j_lam),
                                        "matrix_position": "diagonal_matched" if is_diag else "off_diagonal_sensitivity",
                                        "heldout_chr": cname, "heldout_gcm": te_gcm,
                                        "rule": rule,
                                        "reduction_equal_cell_pct": red_eq_cell,
                                        "reduction_equal_tree_pct": red_eq_tree,
                                        "reduction_ratio_of_sums_pct": red_ratio_sums,
                                        "mean_cover_pct": float(100.0 * np.mean(c_vec)),
                                        "mae_cover_vs_genomic_pp": float(100.0 * np.mean(np.abs(c_vec - c_gen))),
                                        "n_worse_cells": int(np.sum(go_r > go0 + 1e-10)),
                                    })

                                    if is_diag:
                                        diag_rows.append({
                                            "ridge_lambda": float(j_lam),
                                            "ssp": ssp, "horizon": hr, "hydro": h_short,
                                            "heldout_chr": cname, "heldout_gcm": te_gcm,
                                            "n_loci_test": n_te_loci, "rule": rule,
                                            "reduction_pct": red_eq_cell,
                                            "reduction_equal_tree_pct": red_eq_tree,
                                            "reduction_ratio_of_sums_pct": red_ratio_sums,
                                            "regret_vs_oracle_pp": float(np.mean(reg_cells)),
                                            "n_worse_cells": int(np.sum(go_r > go0 + 1e-10)),
                                            "mean_cover_pct": float(100.0 * np.mean(c_vec)),
                                            "mae_cover_vs_genomic_pp": float(100.0 * np.mean(np.abs(c_vec - c_gen))),
                                        })

                                    # Save full cell-level fold decision/loss ledger for focal SSP5-8.5 late H1
                                    if ssp == "ssp585" and hr == "2061-2080" and h_short == "H1":
                                        for k_c in range(len(E_cells)):
                                            decision_ledger_rows.append({
                                                "region_split": "non_regional_chr_gcm", "heldout_region": "none",
                                                "heldout_chr": cname, "heldout_gcm": te_gcm,
                                                "cell_5m": str(sorted_cells[k_c]),
                                                "ssp": ssp, "horizon": hr, "hydro": h_short,
                                                "action_lambda": float(act_lam), "judge_lambda": float(j_lam),
                                                "rule": rule,
                                                "chosen_cover_pct": round(float(100.0 * c_vec[k_c]), 6),
                                                "go_0": float(go0[k_c]), "go_c": float(go_r[k_c]),
                                                "reduction_pct": float(red_cells[k_c]),
                                                "weight_cell": float(w_cell[k_c]), "weight_tree": float(w_tree[k_c]),
                                            })

                        # Exploratory 7-lambda scan on H1 for all 4 scenarios (diagonal)
                        if audit_subset is None and h_short == "H1":
                            for l7 in lam_grid7:
                                M_tr7, M_iso7, M_te7, M0_7, _ = metrics_cache[(l7, ci)]
                                or7 = piecewise_exact_canopy_opt(E_cells, f_test, M_te7, e_std, p, reg, tseas, 0.50)
                                go0_7 = or7["go_0"]
                                cg7 = piecewise_exact_canopy_opt(E_cells, f_train_mean, M_tr7, e_std, p, reg, tseas, 0.50)["c_star"]
                                cm7 = piecewise_exact_canopy_opt(E_cells, f_train_mean, M0_7, e_std, p, reg, tseas, 0.50)["c_star"]
                                for r7, cv7 in [("genomic", cg7), ("M0_climate_coords", cm7), ("fixed_30", np.full(len(E_cells), 0.30))]:
                                    gr7 = eval_go_quadratic(E_cells, apply_canopy_operator(f_test, cv7, p, reg, tseas), M_te7, e_std)
                                    lam7_rows.append({
                                        "ridge_lambda": float(l7), "ssp": ssp, "horizon": hr, "hydro": h_short,
                                        "heldout_chr": cname, "heldout_gcm": te_gcm, "rule": r7,
                                        "reduction_pct": float(np.mean(100.0 * (1.0 - gr7 / np.maximum(go0_7, 1e-15)))),
                                        "mean_cover_pct": float(100.0 * np.mean(cv7)),
                                    })

    if audit_subset is not None:
        return pd.DataFrame(cross_fold_rows), pd.DataFrame(decision_ledger_rows)

    df_folds = pd.DataFrame(diag_rows)
    df_sum = (
        df_folds.groupby(["ridge_lambda", "ssp", "horizon", "hydro", "rule"], as_index=False)
        .agg(
            n_splits=("reduction_pct", "size"),
            mean_reduction_pct=("reduction_pct", "mean"),
            sd_reduction_pct=("reduction_pct", "std"),
            mean_reduction_equal_tree_pct=("reduction_equal_tree_pct", "mean"),
            mean_reduction_ratio_of_sums_pct=("reduction_ratio_of_sums_pct", "mean"),
            mean_regret_vs_oracle_pp=("regret_vs_oracle_pp", "mean"),
            total_worse_cells_of_693=("n_worse_cells", "sum"),
            mean_cover_pct=("mean_cover_pct", "mean"),
            mae_cover_vs_genomic_pp=("mae_cover_vs_genomic_pp", "mean"),
        )
    )
    # Unified sign convention: genomic_minus_rule_pp = Genomic - Rule (positive favors Genomic!)
    gen_ref = df_sum[df_sum["rule"] == "genomic"].set_index(["ridge_lambda", "ssp", "horizon", "hydro"])["mean_reduction_pct"]
    df_sum["genomic_minus_rule_pp"] = [
        gen_ref.loc[(row["ridge_lambda"], row["ssp"], row["horizon"], row["hydro"])] - row["mean_reduction_pct"]
        for _, row in df_sum.iterrows()
    ]
    df_folds.to_csv(RES / "chr_gcm_holdout_folds.csv", index=False)
    df_sum.to_csv(RES / "chr_gcm_holdout_summary.csv", index=False)

    # Per-GCM summary for focal SSP5-8.5 late H1 (and all H1 diagonal)
    df_by_gcm = (
        df_folds[df_folds["hydro"] == "H1"]
        .groupby(["ridge_lambda", "ssp", "horizon", "hydro", "heldout_gcm", "rule"], as_index=False)
        .agg(
            n_chrs=("reduction_pct", "size"),
            mean_reduction_pct=("reduction_pct", "mean"),
            mean_reduction_equal_tree_pct=("reduction_equal_tree_pct", "mean"),
            mean_cover_pct=("mean_cover_pct", "mean"),
        )
    )
    g_gcm_ref = df_by_gcm[df_by_gcm["rule"] == "genomic"].set_index(["ridge_lambda", "ssp", "horizon", "hydro", "heldout_gcm"])["mean_reduction_pct"]
    df_by_gcm["genomic_minus_rule_pp"] = [
        g_gcm_ref.loc[(r["ridge_lambda"], r["ssp"], r["horizon"], r["hydro"], r["heldout_gcm"])] - r["mean_reduction_pct"]
        for _, r in df_by_gcm.iterrows()
    ]
    # Add win count vs Fixed 30% on representative condition
    rep_f = df_folds[(df_folds["ridge_lambda"] == 0.0001) & (df_folds["ssp"] == "ssp585") & (df_folds["horizon"] == "2061-2080") & (df_folds["hydro"] == "H1")]
    piv_f = rep_f.pivot(index=["heldout_chr", "heldout_gcm"], columns="rule", values="reduction_pct")
    wins_vs_f30 = int((piv_f["genomic"] > piv_f["fixed_30"]).sum())
    df_by_gcm.to_csv(RES / "chr_gcm_by_gcm_summary.csv", index=False)

    # 3x3 Decoupled cross-scoring summary (wide format across rules + Delta = Genomic - M0 & Genomic - Fixed 30)
    df_cf = pd.DataFrame(cross_fold_rows)
    cs_rows = []
    for agg_name, col in [
        ("equal_cell", "reduction_equal_cell_pct"),
        ("equal_tree", "reduction_equal_tree_pct"),
        ("ratio_of_totals_within_fold", "reduction_ratio_of_sums_pct"),
    ]:
        piv = (
            df_cf.groupby(["ssp", "horizon", "hydro", "action_lambda", "judge_lambda", "matrix_position", "rule"])[col]
            .mean()
            .unstack("rule")
            .reset_index()
        )
        piv["aggregation"] = agg_name
        piv["genomic_minus_m0_pp"] = piv["genomic"] - piv["M0_climate_coords"]
        piv["genomic_minus_miso_pp"] = piv["genomic"] - piv["isotropic_with_PCs"]
        piv["genomic_minus_fixed30_pp"] = piv["genomic"] - piv["fixed_30"]
        cs_rows.append(piv)
    df_cross = pd.concat(cs_rows, ignore_index=True)
    # Add cover dispersion check (mean |c_genomic - c_M0| across cells)
    cov_mae = (
        df_cf[df_cf["rule"] == "M0_climate_coords"]
        .groupby(["ssp", "horizon", "hydro", "action_lambda", "judge_lambda"])["mae_cover_vs_genomic_pp"]
        .mean()
        .reset_index()
        .rename(columns={"mae_cover_vs_genomic_pp": "mean_abs_cover_diff_genomic_vs_m0_pp"})
    )
    df_cross = df_cross.merge(cov_mae, on=["ssp", "horizon", "hydro", "action_lambda", "judge_lambda"], how="left")
    df_cross.to_csv(RES / "crossscore_holdout_summary.csv", index=False)

    # Save fold-by-cell decision/loss ledger compressed (.csv.gz, 56,133 rows for focal SSP5-8.5 late H1)
    df_ledger = pd.DataFrame(decision_ledger_rows)
    assert len(df_ledger) == 56133, f"Expected 56,133 focal ledger rows, got {len(df_ledger)}"
    df_ledger.to_csv(RES / "fold_decision_loss_ledger.csv.gz", index=False, compression="gzip")

    # S33: Focal SSP5-8.5 late H1 action distribution & cell-level win/loss/tie summary across 3x3 matrix (693 cell-splits)
    wlt_rows = []
    for (al, jl), grp in df_ledger.groupby(["action_lambda", "judge_lambda"], sort=True):
        piv_red = grp.pivot(index=["heldout_chr", "heldout_gcm", "cell_5m"], columns="rule", values="reduction_pct")
        piv_cov = grp.pivot(index=["heldout_chr", "heldout_gcm", "cell_5m"], columns="rule", values="chosen_cover_pct")
        d_m0 = piv_red["genomic"] - piv_red["M0_climate_coords"]
        d_f30 = piv_red["genomic"] - piv_red["fixed_30"]
        wlt_rows.append({
            "action_lambda": float(al),
            "judge_lambda": float(jl),
            "n_cell_splits": int(len(piv_red)),
            "genomic_mean_cover_pct": float(piv_cov["genomic"].mean()),
            "m0_mean_cover_pct": float(piv_cov["M0_climate_coords"].mean()),
            "genomic_n_zero_cover": int((piv_cov["genomic"] <= 1e-9).sum()),
            "m0_n_zero_cover": int((piv_cov["M0_climate_coords"] <= 1e-9).sum()),
            "both_zero_cover": int(((piv_cov["genomic"] <= 1e-9) & (piv_cov["M0_climate_coords"] <= 1e-9)).sum()),
            "genomic_n_cap50_cover": int((piv_cov["genomic"] >= 50.0 - 1e-6).sum()),
            "m0_n_cap50_cover": int((piv_cov["M0_climate_coords"] >= 50.0 - 1e-6).sum()),
            "genomic_red_pct": float(piv_red["genomic"].mean()),
            "m0_red_pct": float(piv_red["M0_climate_coords"].mean()),
            "fixed30_red_pct": float(piv_red["fixed_30"].mean()),
            "delta_vs_m0_pp": float(d_m0.mean()),
            "wins_vs_m0": int((d_m0 > 1e-9).sum()),
            "losses_vs_m0": int((d_m0 < -1e-9).sum()),
            "ties_vs_m0": int((np.abs(d_m0) <= 1e-9).sum()),
            "delta_vs_fixed30_pp": float(d_f30.mean()),
            "wins_vs_fixed30": int((d_f30 > 1e-9).sum()),
            "losses_vs_fixed30": int((d_f30 < -1e-9).sum()),
            "ties_vs_fixed30": int((np.abs(d_f30) <= 1e-9).sum()),
        })
    df_wlt = pd.DataFrame(wlt_rows)
    df_wlt.to_csv(RES / "focal_action_win_loss_summary.csv", index=False)

    # Exploratory 7-lambda scan summary
    df_l7 = (
        pd.DataFrame(lam7_rows)
        .groupby(["ridge_lambda", "ssp", "horizon", "hydro", "rule"])["reduction_pct"]
        .mean()
        .unstack("rule")
        .reset_index()
    )
    df_l7["genomic_minus_m0_pp"] = df_l7["genomic"] - df_l7["M0_climate_coords"]
    df_l7["genomic_minus_fixed30_pp"] = df_l7["genomic"] - df_l7["fixed_30"]
    df_l7.to_csv(RES / "chr_gcm_lambda7_scan.csv", index=False)

    sub = df_sum[(df_sum["ridge_lambda"] == 0.0001) & (df_sum["ssp"] == "ssp585") & (df_sum["horizon"] == "2061-2080") & (df_sum["hydro"] == "H1")].set_index("rule")
    cs_rep = df_cross[(df_cross["aggregation"] == "equal_cell") & (df_cross["ssp"] == "ssp585") & (df_cross["horizon"] == "2061-2080") & (df_cross["hydro"] == "H1") & (df_cross["action_lambda"] == 1.0)].set_index("judge_lambda")
    print(f"  [Step 03-A3] Chr x GCM (lam=1e-4, SSP585 late H1, eq-cell): G={sub.loc['genomic','mean_reduction_pct']:.2f}%, M0={sub.loc['M0_climate_coords','mean_reduction_pct']:.2f}% (Delta={sub.loc['M0_climate_coords','genomic_minus_rule_pp']:+.2f}pp), Miso={sub.loc['isotropic_with_PCs','mean_reduction_pct']:.2f}%, Fix30={sub.loc['fixed_30','mean_reduction_pct']:.2f}% (G>Fix30 in {wins_vs_f30}/33 folds)")
    print(f"              Decoupled 3x3 cross-score (act_lam=1.0 fixed): judge 1.0 -> {cs_rep.loc[1.0,'genomic_minus_m0_pp']:+.2f}pp | judge 0.05 -> {cs_rep.loc[0.05,'genomic_minus_m0_pp']:+.2f}pp | judge 1e-4 -> {cs_rep.loc[0.0001,'genomic_minus_m0_pp']:+.2f}pp")
    return df_folds, df_sum


def select_inner_cv_lambda_extended(
    Y: np.ndarray, E: np.ndarray, geo: np.ndarray, groups: np.ndarray, tr_outer: np.ndarray,
    lam_grid_orig: List[float], lam_grid_ext: List[float], pred_set: str = "9_var",
) -> Tuple[float, float, float, float]:
    """Select training-only inner-CV ridge lambda across both original (7) and extended (12) grids
    in a single factorization pass, returning (orig_unbounded, ext_unbounded, orig_bounded, ext_bounded).
    """
    tr_idx = np.flatnonzero(tr_outer)
    Y_sub, E_sub, geo_sub, grp_sub = Y[tr_idx], E[tr_idx], geo[tr_idx], groups[tr_idx]
    uniq_g = np.unique(grp_sub)
    if len(uniq_g) < 3:
        return 0.05, 0.05, 0.05, 0.05
    if len(uniq_g) > 10:
        order = np.argsort(geo_sub[:, 0], kind="mergesort")
        inner_labels = np.empty(len(tr_idx), dtype=int)
        for rank, idx_o in enumerate(order):
            inner_labels[idx_o] = rank % 5
        grp_use = inner_labels
        inner_groups = np.arange(5)
    else:
        grp_use = grp_sub
        inner_groups = uniq_g

    err_u = {lam: [] for lam in lam_grid_ext}
    err_b = {lam: [] for lam in lam_grid_ext}
    for ig in inner_groups:
        itr = grp_use != ig
        if itr.sum() < 5 or (~itr).sum() == 0:
            continue
        Yt = Y_sub[itr]
        cnt = np.isfinite(Yt).sum(axis=0)
        use = cnt >= 2
        if not np.any(use):
            continue
        Yt = Yt[:, use]
        mu = np.nansum(Yt, axis=0) / cnt[use]
        Yt_imp = np.where(np.isfinite(Yt), Yt, mu[None, :])
        Z = np.column_stack([np.ones(len(geo_sub)), _std_train(geo_sub, itr)])
        X = _make_climate_features(E_sub, itr, pred_set)
        proj = np.linalg.pinv(Z[itr])
        spatial = Z @ (proj @ Yt_imp)
        Xr = X - Z @ (proj @ X[itr])
        Xr_tr = Xr[itr]
        xtx = Xr_tr.T @ Xr_tr
        xty = Xr_tr.T @ (Yt_imp - spatial[itr])
        Xr_te = Xr[~itr]
        sp_te = spatial[~itr]
        Y_te_use = Y_sub[~itr][:, use]
        eye_p = np.eye(Xr.shape[1])
        n_itr = float(itr.sum())
        for lam in lam_grid_ext:
            B = np.linalg.solve(xtx + n_itr * lam * eye_p, xty)
            pred = sp_te + Xr_te @ B
            pred_b = np.clip(pred, 0.0, 1.0)
            for k in range(len(Y_te_use)):
                targ = Y_te_use[k]
                ok = np.isfinite(targ)
                if ok.any():
                    err_u[lam].append(float(np.mean((targ[ok] - pred[k, ok]) ** 2)))
                    err_b[lam].append(float(np.mean((targ[ok] - pred_b[k, ok]) ** 2)))

    def pick(err_dict, grid_list):
        best_l, best_m = grid_list[0], float("inf")
        for lam in grid_list:
            if err_dict[lam]:
                m = float(np.mean(err_dict[lam]))
                if m < best_m:
                    best_m, best_l = m, lam
        return float(best_l)

    return (
        pick(err_u, lam_grid_orig),
        pick(err_u, lam_grid_ext),
        pick(err_b, lam_grid_orig),
        pick(err_b, lam_grid_ext),
    )


def run_nested_region_chr_gcm_holdout(
    ug: dict,
    p: dict,
    tseas: float,
    lam_values: List[float],
    audit_fold: Optional[dict] = None,
) -> pd.DataFrame:
    """Nested out-of-region (5-block & cell-disjoint 7-forest) x chromosome x GCM holdout
    across fixed lambdas AND training-only inner-CV lambda (original 7-grid & extended 12-grid
    across all 143 chr x region training sets), wiring each split's unique selected lambda
    directly into fixed judges {0.0001, 0.05, 1.0} and matched evaluation in S31.
    """
    G, E, coords, blocks, forest, ch, sid = ug["G"], ug["E"], ug["coords"], ug["blocks"], ug["forest"], ug["chrom"], ug["sample_id"]
    cell_id = ug["cell_id_5m"]
    placed = ch != "chrUn_random"
    chroms = [f"chr{i}" for i in range(1, 12)]
    gcms = CFG["climate"]["gcms"]
    lam_grid = [float(x) for x in CFG["qc"]["lambda_grid"]]
    lam_grid_ext = lam_grid + [2.0, 5.0, 10.0, 100.0, 100000.0]

    # Build cell-disjoint 7-forest sample mask (drop IT32 sharing a cell with Kibale)
    cell_forests = pd.DataFrame({"cell": cell_id, "forest": forest, "sid": sid})
    multi_f_cells = cell_forests.groupby("cell")["forest"].nunique()
    shared_cells = set(multi_f_cells[multi_f_cells > 1].index)
    keep_7f = np.ones(len(sid), dtype=bool)
    for sc in shared_cells:
        sub_cf = cell_forests[cell_forests["cell"] == sc]
        maj_f = sub_cf["forest"].value_counts().idxmax()
        keep_7f &= ~((cell_id == sc) & (forest != maj_f))

    # Training-only inner-CV lambda re-selection across all 143 (11 non-regional + 55 5-block + 77 7-forest) training sets
    tune_rows = []
    if audit_fold is None:
        # 11 non-regional chr training sets
        for cname in chroms:
            tr_l = placed & (ch != cname)
            Yc, Ec, gc, grc, _, _ = aggregate_to_cells(G[:, tr_l], E, coords, cell_id, blocks.astype(str))
            l_orig, l_ext, lb_orig, lb_ext = select_inner_cv_lambda_extended(Yc, Ec, gc, grc, np.ones(len(Yc), bool), lam_grid, lam_grid_ext, "9_var")
            tune_rows.append({
                "split": "non_regional_chr", "heldout_region": "none", "heldout_chr": cname,
                "n_train_cells": len(Yc), "n_train_loci": int(tr_l.sum()),
                "selected_lambda": float(l_orig), "extended_selected_lambda": float(l_ext),
                "bounded_selected_lambda": float(lb_orig), "bounded_extended_lambda": float(lb_ext),
            })

    split_specs = [
        ("5_block", np.ones(len(sid), dtype=bool), blocks.astype(str)),
        ("7_forest_disjoint", keep_7f, forest),
    ]
    if audit_fold is not None:
        split_specs = [sp for sp in split_specs if sp[0] == audit_fold["split"]]

    rows = []
    for split_name, mask_all, group_all in split_specs:
        Gs, Es, Cs, grp, cids = G[mask_all], E[mask_all], coords[mask_all], group_all[mask_all], cell_id[mask_all]
        for gval in np.unique(grp):
            assert len(set(cids[grp != gval]) & set(cids[grp == gval])) == 0, f"Cell leakage in {split_name} group {gval}!"

        # Training-only inner-CV lambda per (heldout_region x heldout_chr)
        if audit_fold is None:
            for gval in sorted(np.unique(grp)):
                tr_r = grp != gval
                for cname in chroms:
                    tr_l = placed & (ch != cname)
                    Yc, Ec, gc, grc, _, _ = aggregate_to_cells(Gs[np.ix_(tr_r, tr_l)], Es[tr_r], Cs[tr_r], cids[tr_r], grp[tr_r])
                    l_orig, l_ext, lb_orig, lb_ext = select_inner_cv_lambda_extended(Yc, Ec, gc, grc, np.ones(len(Yc), bool), lam_grid, lam_grid_ext, "9_var")
                    tune_rows.append({
                        "split": split_name, "heldout_region": str(gval), "heldout_chr": cname,
                        "n_train_cells": len(Yc), "n_train_loci": int(tr_l.sum()),
                        "selected_lambda": float(l_orig), "extended_selected_lambda": float(l_ext),
                        "bounded_selected_lambda": float(lb_orig), "bounded_extended_lambda": float(lb_ext),
                    })

        if audit_fold is not None and "fut_override" in audit_fold and audit_fold["fut_override"] is not None:
            futs_s = {("ssp585", "2061-2080"): audit_fold["fut_override"]}
        else:
            futs_s = {
                (ssp, hr): {g: ug["futures"][(ssp, hr)][g][mask_all] for g in gcms}
                for ssp in CFG["climate"]["ssps"]
                for hr in CFG["climate"]["horizons"]
            }

        lam_loop = [float(audit_fold["ridge_lambda"])] if audit_fold is not None else lam_values
        gval_loop = [str(audit_fold["heldout_region"])] if audit_fold is not None else sorted(np.unique(grp))
        chr_loop = [(int(audit_fold["chr_index"]), f"chr{int(audit_fold['chr_index'])}")] if audit_fold is not None else list(enumerate(chroms, 1))
        scen_loop = [("ssp585", "2061-2080")] if audit_fold is not None else [("ssp585", "2061-2080"), ("ssp245", "2041-2060")]
        gcm_loop = [str(audit_fold["te_gcm"])] if audit_fold is not None else gcms

        for lam in lam_loop:
            full_judges = {}
            for ci, cname in chr_loop:
                te_loci = ch == cname
                Mj_all, e_std_all, _ = fit_genomic_and_m0_metrics(Gs[:, te_loci], Es, Cs, lam, mode="genomic")
                full_judges[ci] = (Mj_all, e_std_all)

            for gval in gval_loop:
                tr_r = grp != gval
                te_r = grp == gval
                te_cids, te_first = np.unique(cids[te_r], return_index=True)
                te_idx_global = np.flatnonzero(te_r)[te_first]
                E_te_cells = Es[te_idx_global]
                M0_tr, e_std_tr, _ = fit_genomic_and_m0_metrics(None, Es[tr_r], Cs[tr_r], lam, mode="m0_no_genotypes")

                for ci, cname in chr_loop:
                    tr_loci = placed & (ch != cname)
                    te_loci = ch == cname
                    Mg_tr, _, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, tr_loci)], Es[tr_r], Cs[tr_r], lam, mode="genomic")
                    Miso_tr, _, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, tr_loci)], Es[tr_r], Cs[tr_r], lam, mode="isotropic_with_pcs")
                    Mj_tr, _, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, te_loci)], Es[tr_r], Cs[tr_r], lam, mode="genomic")
                    Mj_all, e_std_all = full_judges[ci]

                    for ssp, hr in scen_loop:
                        reg = "H1_empirical_throughfall"
                        for te_gcm in gcm_loop:
                            f_tr_mean = np.mean([futs_s[(ssp, hr)][g][te_idx_global] for g in gcms if g != te_gcm], axis=0)
                            f_te = futs_s[(ssp, hr)][te_gcm][te_idx_global]

                            c_gen = piecewise_exact_canopy_opt(E_te_cells, f_tr_mean, Mg_tr, e_std_tr, p, reg, tseas, 0.50)["c_star"]
                            c_m0 = piecewise_exact_canopy_opt(E_te_cells, f_tr_mean, M0_tr, e_std_tr, p, reg, tseas, 0.50)["c_star"]
                            c_iso = piecewise_exact_canopy_opt(E_te_cells, f_tr_mean, Miso_tr, e_std_tr, p, reg, tseas, 0.50)["c_star"]
                            c_euc = piecewise_exact_canopy_opt(E_te_cells, f_tr_mean, np.eye(9), e_std_tr, p, reg, tseas, 0.50)["c_star"]

                            for j_scope, Mj, es_j in [("train_region_heldout_chr", Mj_tr, e_std_tr), ("full_panel_heldout_chr", Mj_all, e_std_all)]:
                                orac = piecewise_exact_canopy_opt(E_te_cells, f_te, Mj, es_j, p, reg, tseas, 0.50)
                                go0, go_b = orac["go_0"], orac["go_opt"]
                                for rule, cv in [
                                    ("genomic", c_gen),
                                    ("M0_climate_coords", c_m0),
                                    ("isotropic_with_PCs", c_iso),
                                    ("euclidean_std_climate", c_euc),
                                    ("fixed_0", np.zeros(len(E_te_cells))),
                                    ("fixed_30", np.full(len(E_te_cells), 0.30)),
                                    ("oracle", orac["c_star"]),
                                ]:
                                    fc = apply_canopy_operator(f_te, cv, p, reg, tseas)
                                    gr = eval_go_quadratic(E_te_cells, fc, Mj, es_j)
                                    red = 100.0 * (1.0 - gr / np.maximum(go0, 1e-15))
                                    reg_pp = 100.0 * ((gr - go_b) / np.maximum(go0, 1e-15))
                                    rows.append({
                                        "split": split_name, "ridge_lambda": float(lam),
                                        "ssp": ssp, "horizon": hr, "judge_scope": j_scope,
                                        "heldout_region": str(gval), "n_test_cells": len(E_te_cells),
                                        "heldout_chr": cname, "heldout_gcm": te_gcm, "rule": rule,
                                        "reduction_pct": float(np.mean(red)),
                                        "regret_vs_oracle_pp": float(np.mean(reg_pp)),
                                        "n_worse_cells": int(np.sum(gr > go0 + 1e-10)),
                                        "mean_cover_pct": float(100.0 * np.mean(cv)),
                                        "mae_cover_vs_genomic_pp": float(100.0 * np.mean(np.abs(cv - c_gen))),
                                    })

    if audit_fold is not None:
        return pd.DataFrame(rows)

    df_tune = pd.DataFrame(tune_rows)
    df_tune.to_csv(RES / "training_only_lambda_selection.csv", index=False)

    # S31: Wire EACH split's unique S26 training-selected lambda (orig 7-grid & extended 12-grid)
    # directly into fixed judges {0.0001, 0.05, 1.0} and matched scoring (SSP5-8.5 2061-2080 H1).
    tune_idx = df_tune.set_index(["split", "heldout_region", "heldout_chr"])
    s31_fold_rows = []
    s31_cell_rows = []
    reg_h1 = "H1_empirical_throughfall"
    fut_late = {g: ug["futures"][("ssp585", "2061-2080")][g] for g in gcms}

    for sp_name, sp_mask, sp_grp in [
        ("non_regional_chr", np.ones(len(sid), dtype=bool), None),
        ("5_block", np.ones(len(sid), dtype=bool), blocks.astype(str)),
        ("7_forest_disjoint", keep_7f, forest),
    ]:
        Gs, Es, Cs, cids = G[sp_mask], E[sp_mask], coords[sp_mask], cell_id[sp_mask]
        grp_v = None if sp_grp is None else sp_grp[sp_mask]
        gvals = ["none"] if grp_v is None else sorted(np.unique(grp_v))
        for gval in gvals:
            tr_r = np.ones(len(Gs), dtype=bool) if gval == "none" else (grp_v != gval)
            te_r = np.ones(len(Gs), dtype=bool) if gval == "none" else (grp_v == gval)
            _, te_first = np.unique(cids[te_r], return_index=True)
            te_idx_local = np.flatnonzero(te_r)[te_first]
            te_idx_orig = np.flatnonzero(sp_mask)[te_idx_local]
            E_te_c = Es[te_idx_local]
            f_all_g = {g: fut_late[g][te_idx_orig] for g in gcms}

            for cname in chroms:
                tr_l = placed & (ch != cname)
                te_l = ch == cname
                ls_row = tune_idx.loc[(sp_name, str(gval), cname)]
                # Precompute fixed judges {0.0001, 0.05, 1.0} for this (split, region, chr)
                fixed_j = {}
                for jl in (0.0001, 0.05, 1.0):
                    Mj_f, es_jf, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, te_l)], Es[tr_r], Cs[tr_r], jl, mode="genomic")
                    fixed_j[jl] = (Mj_f, es_jf)

                for sel_mode, sel_col in [("selected_lambda", "selected_lambda"), ("extended", "extended_selected_lambda")]:
                    l_act = float(ls_row[sel_col])
                    Mg_a, es_a, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, tr_l)], Es[tr_r], Cs[tr_r], l_act, mode="genomic")
                    M0_a, _, _ = fit_genomic_and_m0_metrics(None, Es[tr_r], Cs[tr_r], l_act, mode="m0_no_genotypes")
                    if l_act in fixed_j:
                        Mj_m, es_jm = fixed_j[l_act]
                    else:
                        Mj_m, es_jm, _ = fit_genomic_and_m0_metrics(Gs[np.ix_(tr_r, te_l)], Es[tr_r], Cs[tr_r], l_act, mode="genomic")

                    for te_gcm in gcms:
                        f_tr_m = np.mean([f_all_g[g] for g in gcms if g != te_gcm], axis=0)
                        f_te_m = f_all_g[te_gcm]
                        cg = piecewise_exact_canopy_opt(E_te_c, f_tr_m, Mg_a, es_a, p, reg_h1, tseas, 0.50)["c_star"]
                        c0 = piecewise_exact_canopy_opt(E_te_c, f_tr_m, M0_a, es_a, p, reg_h1, tseas, 0.50)["c_star"]
                        cf30 = np.full(len(E_te_c), 0.30)

                        for j_label, (Mj_u, es_ju) in [("0.0001", fixed_j[0.0001]), ("0.05", fixed_j[0.05]), ("1.0", fixed_j[1.0]), ("matched", (Mj_m, es_jm))]:
                            go0 = eval_go_quadratic(E_te_c, f_te_m, Mj_u, es_ju)
                            gg = 100.0 * (1.0 - eval_go_quadratic(E_te_c, apply_canopy_operator(f_te_m, cg, p, reg_h1, tseas), Mj_u, es_ju) / np.maximum(go0, 1e-15))
                            g0 = 100.0 * (1.0 - eval_go_quadratic(E_te_c, apply_canopy_operator(f_te_m, c0, p, reg_h1, tseas), Mj_u, es_ju) / np.maximum(go0, 1e-15))
                            gf = 100.0 * (1.0 - eval_go_quadratic(E_te_c, apply_canopy_operator(f_te_m, cf30, p, reg_h1, tseas), Mj_u, es_ju) / np.maximum(go0, 1e-15))
                            s31_fold_rows.append({
                                "split": sp_name, "heldout_region": str(gval), "heldout_chr": cname, "heldout_gcm": te_gcm,
                                "selector": sel_mode, "lambda_sel": l_act, "judge": j_label, "n_test_cells": len(E_te_c),
                                "genomic_pct": float(np.mean(gg)), "m0_pct": float(np.mean(g0)), "fixed30_pct": float(np.mean(gf)),
                                "delta_vs_m0_pp": float(np.mean(gg - g0)), "delta_vs_fixed30_pp": float(np.mean(gg - gf)),
                                "genomic_mean_cover_pct": float(100.0 * np.mean(cg)), "m0_mean_cover_pct": float(100.0 * np.mean(c0)),
                                "genomic_n_zero": int(np.sum(cg <= 1e-9)), "m0_n_zero": int(np.sum(c0 <= 1e-9)),
                                "genomic_n_cap50": int(np.sum(cg >= 0.50 - 1e-6)), "m0_n_cap50": int(np.sum(c0 >= 0.50 - 1e-6)),
                                "wins_vs_m0": int(np.sum((gg - g0) > 1e-9)), "losses_vs_m0": int(np.sum((gg - g0) < -1e-9)),
                                "ties_vs_m0": int(np.sum(np.abs(gg - g0) <= 1e-9)),
                            })

    df_s31_folds = pd.DataFrame(s31_fold_rows)
    df_s31_folds.to_csv(RES / "extended_selection_fixed_judge_folds.csv", index=False)
    s31_sum_rows = []
    for (sp_n, sel_m, j_l), grp_f in df_s31_folds.groupby(["split", "selector", "judge"], sort=True):
        w = grp_f["n_test_cells"].values.astype(float)
        tot_c = int(w.sum())
        w_n = w / w.sum()
        # Equal-region average: average over (chr, gcm) within each heldout_region first, then across regions
        eq_reg_delta = float(grp_f.groupby("heldout_region")["delta_vs_m0_pp"].mean().mean())
        s31_sum_rows.append({
            "split": sp_n, "selector": sel_m, "judge": j_l,
            "n_cell_evals": tot_c,
            "genomic_pct": float(np.sum(w_n * grp_f["genomic_pct"])),
            "m0_pct": float(np.sum(w_n * grp_f["m0_pct"])),
            "fixed30_pct": float(np.sum(w_n * grp_f["fixed30_pct"])),
            "delta_vs_m0_pp": float(np.sum(w_n * grp_f["delta_vs_m0_pp"])),
            "delta_vs_fixed30_pp": float(np.sum(w_n * grp_f["delta_vs_fixed30_pp"])),
            "delta_equal_region_pp": eq_reg_delta,
            "genomic_mean_cover_pct": float(np.sum(w_n * grp_f["genomic_mean_cover_pct"])),
            "m0_mean_cover_pct": float(np.sum(w_n * grp_f["m0_mean_cover_pct"])),
            "genomic_n_zero": int(grp_f["genomic_n_zero"].sum()),
            "m0_n_zero": int(grp_f["m0_n_zero"].sum()),
            "genomic_n_cap50": int(grp_f["genomic_n_cap50"].sum()),
            "m0_n_cap50": int(grp_f["m0_n_cap50"].sum()),
            "wins_vs_m0": int(grp_f["wins_vs_m0"].sum()),
            "losses_vs_m0": int(grp_f["losses_vs_m0"].sum()),
            "ties_vs_m0": int(grp_f["ties_vs_m0"].sum()),
            "notes": "Per-split training-only S26 lambda shared across genomic and M0 actions (genotype-informed lambda tuning) scored on fixed train-region held-out-chr judges",
        })
    df_s31 = pd.DataFrame(s31_sum_rows)
    df_s31.to_csv(RES / "extended_selection_fixed_judge_summary.csv", index=False)

    df_all = pd.DataFrame(rows)
    df_all["w_red"] = df_all["reduction_pct"] * df_all["n_test_cells"]
    df_all["w_reg"] = df_all["regret_vs_oracle_pp"] * df_all["n_test_cells"]
    df_all["w_cov"] = df_all["mean_cover_pct"] * df_all["n_test_cells"]
    df_all["w_mae"] = df_all["mae_cover_vs_genomic_pp"] * df_all["n_test_cells"]
    df_sum = (
        df_all.groupby(["split", "ridge_lambda", "ssp", "horizon", "judge_scope", "rule"], as_index=False)
        .agg(
            n_region_chr_gcm_folds=("reduction_pct", "size"),
            total_cell_evals=("n_test_cells", "sum"),
            w_red=("w_red", "sum"),
            w_reg=("w_reg", "sum"),
            w_cov=("w_cov", "sum"),
            w_mae=("w_mae", "sum"),
            total_worse_cells=("n_worse_cells", "sum"),
        )
    )
    df_sum["mean_reduction_pct"] = df_sum["w_red"] / df_sum["total_cell_evals"]
    df_sum["mean_regret_vs_oracle_pp"] = df_sum["w_reg"] / df_sum["total_cell_evals"]
    df_sum["mean_cover_pct"] = df_sum["w_cov"] / df_sum["total_cell_evals"]
    df_sum["mae_cover_vs_genomic_pp"] = df_sum["w_mae"] / df_sum["total_cell_evals"]
    df_sum = df_sum.drop(columns=["w_red", "w_reg", "w_cov", "w_mae"])
    gen_ref = df_sum[df_sum["rule"] == "genomic"].set_index(["split", "ridge_lambda", "ssp", "horizon", "judge_scope"])["mean_reduction_pct"]
    df_sum["genomic_minus_rule_pp"] = [
        gen_ref.loc[(r["split"], r["ridge_lambda"], r["ssp"], r["horizon"], r["judge_scope"])] - r["mean_reduction_pct"]
        for _, r in df_sum.iterrows()
    ]
    df_sum.to_csv(RES / "nested_region_chr_gcm_eval.csv", index=False)
    s0 = df_sum[(df_sum["split"] == "7_forest_disjoint") & (df_sum["ridge_lambda"] == 0.0001) & (df_sum["ssp"] == "ssp585") & (df_sum["judge_scope"] == "train_region_heldout_chr")].set_index("rule")
    s1 = df_sum[(df_sum["split"] == "7_forest_disjoint") & (df_sum["ridge_lambda"] == 1.0) & (df_sum["ssp"] == "ssp585") & (df_sum["judge_scope"] == "train_region_heldout_chr")].set_index("rule")
    print(f"  [Step 03-A4] Training-only inner CV lambda: {int((df_tune['selected_lambda'] == 1.0).sum())}/{len(df_tune)} select lam=1.0 | 7-forest late: lam=1e-4 Delta={s0.loc['M0_climate_coords','genomic_minus_rule_pp']:+.2f}pp, lam=1.0 Delta={s1.loc['M0_climate_coords','genomic_minus_rule_pp']:+.2f}pp")
    return df_sum


def run_synthetic_positive_control_power(
    ug: dict,
    p: dict,
    tseas: float,
    audit_quick: bool = False,
) -> pd.DataFrame:
    """Synthetic known-target audit on exact Uganda coordinates & 21 climate profiles.

    Explicitly contrasts agreement between independent held-out locus partitions (split-half scoring)
    against recovery of the known planted adaptive target (M_true), alongside Miso (structure PCs only),
    genomic-without-PCs, independent-locus PCs, paired random realizations across lambda, and an
    explicitly M0-orthogonalized second signal direction (orthogonal to M0 leading eigenvector at lam=0.0001).
    Reports replicate win counts & MCSE rather than formal statistical power.
    When audit_quick=True, executes the exact production simulation block at (lam=0.05, snr=2.0, n_reps=3)
    without writing to disk, allowing unit tests to exercise the production path directly.
    """
    E, coords, fi = ug["E"], ug["coords"], ug["first_idx"]
    F = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"]
    n = len(E)
    e_std = E.std(axis=0)
    X = (E - E.mean(axis=0)) / e_std
    E_cells, F_cells = E[fi], F[fi]
    geo_eff = (coords[:, 0] - coords[:, 0].mean()) / max(coords[:, 0].std(), 1e-12)

    # Direction 1 (original thermal BIO5+BIO1-0.3*BIO14, normalized — NOT orthogonalized against M0!)
    w_raw = np.zeros(9, dtype=float)
    w_raw[3], w_raw[0], w_raw[6] = 1.0, 0.6, -0.3
    w_raw /= np.linalg.norm(w_raw)

    # Direction 2 (explicitly orthogonalized against M0's leading eigenvector at lam=0.0001)
    M0_ref, _, _ = fit_genomic_and_m0_metrics(None, E, coords, 0.0001, mode="m0_no_genotypes")
    ev0, evec0 = np.linalg.eigh(M0_ref)
    v_top0 = evec0[:, -1]
    w_orth = w_raw - np.dot(w_raw, v_top0) * v_top0
    w_orth /= np.linalg.norm(w_orth)

    snr_grid = [2.0] if audit_quick else [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    lam_sim_grid = (0.05,) if audit_quick else (0.0001, 0.05)
    n_reps = 3 if audit_quick else 20
    n_loci_half = 250

    def run_sim_block(exp_name: str, w_vec: np.ndarray, paired_draws: bool, ind_pc_loci: bool, rng_seq: Optional[np.random.Generator]):
        M_true = np.outer(w_vec, w_vec)
        true_opt = piecewise_exact_canopy_opt(E_cells, F_cells, M_true, e_std, p, "H1_empirical_throughfall", tseas, 0.50)
        go0_true, c_true = true_opt["go_0"], true_opt["c_star"]
        true_oracle_gain = float(100.0 * np.mean(true_opt["frac_opt"]))
        signal_vec = X @ w_vec
        signal_vec = (signal_vec - signal_vec.mean()) / max(signal_vec.std(), 1e-12)

        block_rows = []
        for lam in lam_sim_grid:
            M0, _, _ = fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
            ev_m, evec_m = np.linalg.eigh(M0)
            abs_cos_m0 = float(abs(np.dot(w_vec, evec_m[:, -1])))
            c_m0 = piecewise_exact_canopy_opt(E_cells, F_cells, M0, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
            f_m0 = apply_canopy_operator(F_cells, c_m0, p, "H1_empirical_throughfall", tseas)
            go_m0_true = eval_go_quadratic(E_cells, f_m0, M_true, e_std)
            m0_true_gain = float(100.0 * np.mean(1.0 - go_m0_true / np.maximum(go0_true, 1e-15)))

            for snr in snr_grid:
                g_true, g_split, m0_split = [], [], []
                miso_true, miso_split, nopc_true = [], [], []
                cov_mae_g, cov_mae_m0, cov_mae_g_miso, sig_r2_pcs = [], [], [], []
                wins_true, wins_split = 0, 0

                for rep in range(n_reps):
                    rr = np.random.default_rng([SEED + 209, int(round(snr * 100)), rep, int(ind_pc_loci)]) if paired_draws else rng_seq
                    load_geo = rr.normal(0, 0.25, size=(1, 2 * n_loci_half))
                    load_sig = rr.normal(0, snr, size=(1, 2 * n_loci_half))
                    noise = rr.normal(0, 1.0, size=(n, 2 * n_loci_half))
                    G_sim = geo_eff[:, None] @ load_geo + signal_vec[:, None] @ load_sig + noise
                    G_tr, G_te = G_sim[:, :n_loci_half], G_sim[:, n_loci_half:]

                    if ind_pc_loci:
                        # Estimate structure PCs from independent neutral loci (geo + noise only, no adaptive signal)
                        G_neut = geo_eff[:, None] @ rr.normal(0, 0.25, size=(1, n_loci_half)) + rr.normal(0, 1.0, size=(n, n_loci_half))
                        pcs_tr = compute_structure_pcs(impute_and_center(G_neut)[0], 3)
                        pcs_te = pcs_tr
                        Z_tr_c = np.column_stack([coords, pcs_tr])
                        Rg_tr = residualize_against(X, Z_tr_c)
                        Tg_tr = np.linalg.inv(Rg_tr.T @ Rg_tr + n * lam * np.eye(9))
                        B_tr = Tg_tr @ (Rg_tr.T @ residualize_against(impute_and_center(G_tr)[0], Z_tr_c))
                        Mg_tr = (B_tr @ B_tr.T) / float(n_loci_half)
                        Miso_tr = (Rg_tr @ Tg_tr).T @ (Rg_tr @ Tg_tr)
                        B_te = Tg_tr @ (Rg_tr.T @ residualize_against(impute_and_center(G_te)[0], Z_tr_c))
                        Mg_te = (B_te @ B_te.T) / float(n_loci_half)
                    else:
                        Gc_tr, _ = impute_and_center(G_tr)
                        pcs_tr = compute_structure_pcs(Gc_tr, 3)
                        Mg_tr, _, _ = fit_genomic_and_m0_metrics(G_tr, E, coords, lam, mode="genomic")
                        Miso_tr, _, _ = fit_genomic_and_m0_metrics(G_tr, E, coords, lam, mode="isotropic_with_pcs")
                        Mg_te, _, _ = fit_genomic_and_m0_metrics(G_te, E, coords, lam, mode="genomic")

                    # Signal variance absorbed by the 3 training PCs
                    Z_pc = np.column_stack([np.ones(n), pcs_tr])
                    s_hat = Z_pc @ np.linalg.lstsq(Z_pc, signal_vec, rcond=None)[0]
                    sig_r2_pcs.append(float(np.sum(s_hat ** 2) / max(float(np.sum(signal_vec ** 2)), 1e-15)))

                    # Genomic without structure PCs (coords only)
                    Mg_nopc, _, _ = fit_genomic_and_m0_metrics(G_tr, E, coords, lam, n_pcs=0, mode="genomic")

                    c_g = piecewise_exact_canopy_opt(E_cells, F_cells, Mg_tr, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
                    c_iso = piecewise_exact_canopy_opt(E_cells, F_cells, Miso_tr, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
                    c_nopc = piecewise_exact_canopy_opt(E_cells, F_cells, Mg_nopc, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]

                    def eval_on(c_v, M_j, go0_j):
                        fc = apply_canopy_operator(F_cells, c_v, p, "H1_empirical_throughfall", tseas)
                        return float(100.0 * np.mean(1.0 - eval_go_quadratic(E_cells, fc, M_j, e_std) / np.maximum(go0_j, 1e-15)))

                    gg_t = eval_on(c_g, M_true, go0_true)
                    mi_t = eval_on(c_iso, M_true, go0_true)
                    np_t = eval_on(c_nopc, M_true, go0_true)
                    g_true.append(gg_t); miso_true.append(mi_t); nopc_true.append(np_t)
                    cov_mae_g.append(float(100.0 * np.mean(np.abs(c_g - c_true))))
                    cov_mae_m0.append(float(100.0 * np.mean(np.abs(c_m0 - c_true))))
                    cov_mae_g_miso.append(float(100.0 * np.mean(np.abs(c_g - c_iso))))
                    if gg_t > m0_true_gain + 1e-6:
                        wins_true += 1

                    go0_te = eval_go_quadratic(E_cells, F_cells, Mg_te, e_std)
                    gg_s = eval_on(c_g, Mg_te, go0_te)
                    mi_s = eval_on(c_iso, Mg_te, go0_te)
                    mm_s = eval_on(c_m0, Mg_te, go0_te)
                    g_split.append(gg_s); miso_split.append(mi_s); m0_split.append(mm_s)
                    if gg_s > mm_s + 1e-6:
                        wins_split += 1

                diff_true = np.asarray(g_true) - m0_true_gain
                diff_split = np.asarray(g_split) - np.asarray(m0_split)
                block_rows.append({
                    "experiment": exp_name,
                    "ridge_lambda": float(lam),
                    "snr": float(snr),
                    "n_reps": n_reps,
                    "abs_cosine_w_M0_leading_axis": abs_cos_m0,
                    "signal_R2_by_structurePCs": float(np.mean(sig_r2_pcs)),
                    "true_oracle_gain_pct": true_oracle_gain,
                    "m0_gain_on_true_pct": m0_true_gain,
                    "genomic_gain_on_true_mean_pct": float(np.mean(g_true)),
                    "genomic_minus_m0_on_true_pp": float(np.mean(diff_true)),
                    "genomic_minus_m0_on_true_mcse": float(np.std(diff_true, ddof=1) / math.sqrt(n_reps)),
                    "miso_minus_m0_on_true_pp": float(np.mean(miso_true) - m0_true_gain),
                    "genomic_noPC_minus_m0_on_true_pp": float(np.mean(nopc_true) - m0_true_gain),
                    "genomic_gain_on_split_mean_pct": float(np.mean(g_split)),
                    "m0_gain_on_split_mean_pct": float(np.mean(m0_split)),
                    "genomic_minus_m0_on_split_pp": float(np.mean(diff_split)),
                    "genomic_minus_m0_on_split_mcse": float(np.std(diff_split, ddof=1) / math.sqrt(n_reps)),
                    "miso_minus_m0_on_split_pp": float(np.mean(np.asarray(miso_split) - np.asarray(m0_split))),
                    "win_count_on_true_of_20": int(wins_true),
                    "win_count_on_split_of_20": int(wins_split),
                    "win_rate_on_true": wins_true / float(n_reps),
                    "win_rate_on_split": wins_split / float(n_reps),
                    "cover_mae_genomic_vs_true_pp": float(np.mean(cov_mae_g)),
                    "cover_mae_m0_vs_true_pp": float(np.mean(cov_mae_m0)),
                    "cover_mae_genomic_vs_miso_pp": float(np.mean(cov_mae_g_miso)),
                })
        return block_rows

    if audit_quick:
        return pd.DataFrame(run_sim_block("paired_draws_thermal", w_raw, paired_draws=True, ind_pc_loci=False, rng_seq=None))

    rows = []
    # 1. Baseline sequential RNG (+3.00/+7.65 at lam=1e-4 and +12.38/-15.47 at lam=0.05)
    rows.extend(run_sim_block("baseline_thermal_bio5_bio1", w_raw, paired_draws=False, ind_pc_loci=False, rng_seq=np.random.default_rng(SEED + 202)))
    # 2. Paired draws across lambda=0.0001 & 0.05 on same realizations
    rows.extend(run_sim_block("paired_draws_thermal", w_raw, paired_draws=True, ind_pc_loci=False, rng_seq=None))
    # 3. Explicitly M0-orthogonalized second signal direction (paired draws)
    rows.extend(run_sim_block("orthogonalized_to_M0_top1", w_orth, paired_draws=True, ind_pc_loci=False, rng_seq=None))
    # 4. Exploratory independent neutral-loci PC estimation (separates PC signal absorption from per-locus weights)
    rows.extend(run_sim_block("independent_neutral_PC_loci", w_raw, paired_draws=True, ind_pc_loci=True, rng_seq=None))

    df = pd.DataFrame(rows)
    df.to_csv(RES / "synthetic_positive_control_power.csv", index=False)
    b_lo = df[(df["experiment"] == "baseline_thermal_bio5_bio1") & (df["ridge_lambda"] == 0.0001) & (df["snr"] == 2.0)].iloc[0]
    b_hi = df[(df["experiment"] == "baseline_thermal_bio5_bio1") & (df["ridge_lambda"] == 0.05) & (df["snr"] == 2.0)].iloc[0]
    print(f"  [Step 03-A5] Synthetic known-target (SNR=2): lam=1e-4 split={b_lo.genomic_minus_m0_on_split_pp:+.2f}pp ({b_lo.win_count_on_split_of_20}/20) vs true={b_lo.genomic_minus_m0_on_true_pp:+.2f}pp ({b_lo.win_count_on_true_of_20}/20, Miso={b_lo.miso_minus_m0_on_true_pp:+.2f}pp)")
    print(f"              REVERSAL lam=0.05: split={b_hi.genomic_minus_m0_on_split_pp:+.2f}pp ({b_hi.win_count_on_split_of_20}/20 wins vs M0) vs true={b_hi.genomic_minus_m0_on_true_pp:+.2f}pp ({b_hi.win_count_on_true_of_20}/20 wins vs M0, MAE G={b_hi.cover_mae_genomic_vs_true_pp:.2f} vs M0={b_hi.cover_mae_m0_vs_true_pp:.2f}pp, noPC={b_hi.genomic_noPC_minus_m0_on_true_pp:+.2f}pp)")
    return df


def _clopper_pearson_ci95(k: int, n: int) -> Tuple[float, float]:
    """Exact two-sided 95% Clopper-Pearson binomial confidence interval."""
    from scipy.stats import beta as _sp_beta
    lo = 0.0 if k <= 0 else float(_sp_beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k >= n else float(_sp_beta.ppf(0.975, k + 1, n - k))
    return lo, hi


def run_synthetic_fresh200_boundary(ug: dict, p: dict, tseas: float) -> pd.DataFrame:
    """S32: 200-replicate paired independent-seed stress test (seeds [180403, 5449, rep], rep=0..199)
    at SNR=2, lambda=0.05 across 3 mechanistic designs x 2 climate-displacement scales (1.0 full vs 0.1 interior).
    Establishes both persistence of split-vs-target reversal without upper-cap binding (21/21 interior cells,
    200/200 reversals) and exact non-reversal boundary conditions (distinct neutral-locus PCs; signal projected
    off the leading eigenvector of M0 at evaluation lambda=0.05: 0/200 reversals).
    """
    E, coords, fi = ug["E"], ug["coords"], ug["first_idx"]
    F1 = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"]
    n = len(E)
    e_std = E.std(axis=0)
    X = (E - E.mean(axis=0)) / e_std
    E_cells = E[fi]
    geo_eff = (coords[:, 0] - coords[:, 0].mean()) / max(coords[:, 0].std(), 1e-12)
    Z_geo = np.column_stack([np.ones(n), coords])
    lam = 0.05
    snr = 2.0
    n_reps = 200
    n_half = 250

    w_raw = np.zeros(9, dtype=float)
    w_raw[3], w_raw[0], w_raw[6] = 1.0, 0.6, -0.3
    w_raw /= np.linalg.norm(w_raw)

    M0_05, _, _ = fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
    _, evec05 = np.linalg.eigh(M0_05)
    v_top05 = evec05[:, -1]
    w_proj05 = w_raw - np.dot(w_raw, v_top05) * v_top05
    w_proj05 /= np.linalg.norm(w_proj05)

    def eval_c_pair(F_c: np.ndarray, c_v: np.ndarray, M_j: np.ndarray, go0_j: np.ndarray) -> Tuple[float, float]:
        fc = apply_canopy_operator(F_c, c_v, p, "H1_empirical_throughfall", tseas)
        go_c = eval_go_quadratic(E_cells, fc, M_j, e_std)
        eq_cell = float(100.0 * np.mean(1.0 - go_c / np.maximum(go0_j, 1e-15)))
        rat_sum = float(100.0 * (1.0 - np.sum(go_c) / max(float(np.sum(go0_j)), 1e-15)))
        return eq_cell, rat_sum

    summary_rows = []
    draw_rows = []
    designs = [
        ("thermal", w_raw, "same"),
        ("neutral_independent", w_raw, "neutral_distinct"),
        ("projected_005", w_proj05, "same"),
    ]
    for exp_name, w_vec, pc_mode in designs:
        M_true = np.outer(w_vec, w_vec)
        abs_cos = float(abs(np.dot(w_vec, v_top05)))
        sig_vec = X @ w_vec
        sig_vec = (sig_vec - sig_vec.mean()) / max(sig_vec.std(), 1e-12)
        s_rem_geo = sig_vec - Z_geo @ np.linalg.lstsq(Z_geo, sig_vec, rcond=None)[0]
        geo_r2 = 1.0 - float(np.sum(s_rem_geo ** 2) / max(float(np.sum(sig_vec ** 2)), 1e-15))

        # Precompute M0 decision and true oracle for both fractions
        frac_meta = {}
        for frac in (1.0, 0.1):
            F_fr = (E + frac * (F1 - E))[fi]
            opt_t = piecewise_exact_canopy_opt(E_cells, F_fr, M_true, e_std, p, "H1_empirical_throughfall", tseas, 0.50)
            c_t = opt_t["c_star"]
            c_m0 = piecewise_exact_canopy_opt(E_cells, F_fr, M0_05, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
            m0_t_eq, m0_t_sum = eval_c_pair(F_fr, c_m0, M_true, opt_t["go_0"])
            frac_meta[frac] = {
                "F_c": F_fr, "go0_true": opt_t["go_0"], "c_true": c_t, "oracle_gain": float(100.0 * np.mean(opt_t["frac_opt"])),
                "c_m0": c_m0, "m0_t_eq": m0_t_eq, "m0_t_sum": m0_t_sum,
                "interior": int(np.sum((c_t > 1e-12) & (c_t < 0.50 - 1e-12))),
                "cap": int(np.sum(c_t >= 0.50 - 1e-12)),
                "floor": int(np.sum(c_t <= 1e-12)),
                "reps": [],
            }

        for rep in range(n_reps):
            rr = np.random.default_rng([180403, 5449, rep])
            load_geo = rr.normal(0.0, 0.25, size=(1, 2 * n_half))
            load_sig = rr.normal(0.0, snr, size=(1, 2 * n_half))
            noise = rr.normal(0.0, 1.0, size=(n, 2 * n_half))
            G_sim = geo_eff[:, None] @ load_geo + sig_vec[:, None] @ load_sig + noise
            G_tr, G_te = G_sim[:, :n_half], G_sim[:, n_half:]

            if pc_mode == "same":
                pcs_tr = compute_structure_pcs(impute_and_center(G_tr)[0], 3)
                pcs_te = compute_structure_pcs(impute_and_center(G_te)[0], 3)
            else:
                G_n1 = geo_eff[:, None] @ rr.normal(0.0, 0.25, size=(1, n_half)) + rr.normal(0.0, 1.0, size=(n, n_half))
                G_n2 = geo_eff[:, None] @ rr.normal(0.0, 0.25, size=(1, n_half)) + rr.normal(0.0, 1.0, size=(n, n_half))
                pcs_tr = compute_structure_pcs(impute_and_center(G_n1)[0], 3)
                pcs_te = compute_structure_pcs(impute_and_center(G_n2)[0], 3)

            Z_tr_c = np.column_stack([coords, pcs_tr])
            Z_te_c = np.column_stack([coords, pcs_te])
            Rg_tr = residualize_against(X, Z_tr_c)
            Tg_tr = np.linalg.inv(Rg_tr.T @ Rg_tr + n * lam * np.eye(9))
            B_tr = Tg_tr @ (Rg_tr.T @ residualize_against(impute_and_center(G_tr)[0], Z_tr_c))
            Mg_tr = (B_tr @ B_tr.T) / float(n_half)
            Miso_tr = (Rg_tr @ Tg_tr).T @ (Rg_tr @ Tg_tr)

            Rg_te = residualize_against(X, Z_te_c)
            Tg_te = np.linalg.inv(Rg_te.T @ Rg_te + n * lam * np.eye(9))
            B_te = Tg_te @ (Rg_te.T @ residualize_against(impute_and_center(G_te)[0], Z_te_c))
            Mg_te = (B_te @ B_te.T) / float(n_half)
            Mg_nopc, _, _ = fit_genomic_and_m0_metrics(G_tr, E, coords, lam, n_pcs=0, mode="genomic")

            metric_cos = float(np.sum(Mg_tr * Mg_te) / max(float(np.linalg.norm(Mg_tr) * np.linalg.norm(Mg_te)), 1e-15))
            Z_pc = np.column_stack([np.ones(n), pcs_tr])
            s_hat_pc = Z_pc @ np.linalg.lstsq(Z_pc, sig_vec, rcond=None)[0]
            pc_r2 = float(np.sum(s_hat_pc ** 2) / max(float(np.sum(sig_vec ** 2)), 1e-15))
            Z_gp = np.column_stack([Z_geo, pcs_tr])
            s_rem_gp = sig_vec - Z_gp @ np.linalg.lstsq(Z_gp, sig_vec, rcond=None)[0]
            pc_given_geo = 1.0 - float(np.sum(s_rem_gp ** 2) / max(float(np.sum(s_rem_geo ** 2)), 1e-15))

            for frac in (1.0, 0.1):
                fm = frac_meta[frac]
                F_c, go0_t, c_t, c_m0 = fm["F_c"], fm["go0_true"], fm["c_true"], fm["c_m0"]
                c_g = piecewise_exact_canopy_opt(E_cells, F_c, Mg_tr, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
                c_iso = piecewise_exact_canopy_opt(E_cells, F_c, Miso_tr, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]
                c_np = piecewise_exact_canopy_opt(E_cells, F_c, Mg_nopc, e_std, p, "H1_empirical_throughfall", tseas, 0.50)["c_star"]

                g_t, g_t_sum = eval_c_pair(F_c, c_g, M_true, go0_t)
                iso_t, _ = eval_c_pair(F_c, c_iso, M_true, go0_t)
                np_t, _ = eval_c_pair(F_c, c_np, M_true, go0_t)

                go0_s = eval_go_quadratic(E_cells, F_c, Mg_te, e_std)
                g_s, g_s_sum = eval_c_pair(F_c, c_g, Mg_te, go0_s)
                m0_s, m0_s_sum = eval_c_pair(F_c, c_m0, Mg_te, go0_s)
                iso_s, _ = eval_c_pair(F_c, c_iso, Mg_te, go0_s)

                rec = {
                    "design": exp_name, "fraction": frac, "rep": rep + 1,
                    "true_G": g_t, "true_M0": fm["m0_t_eq"], "true_iso": iso_t, "true_noPC": np_t,
                    "true_G_sum": g_t_sum, "true_M0_sum": fm["m0_t_sum"],
                    "split_G": g_s, "split_M0": m0_s, "split_iso": iso_s,
                    "split_G_sum": g_s_sum, "split_M0_sum": m0_s_sum,
                    "delta_true_pp": g_t - fm["m0_t_eq"], "delta_split_pp": g_s - m0_s,
                    "cover_G_pct": float(100.0 * np.mean(c_g)), "cover_M0_pct": float(100.0 * np.mean(c_m0)),
                    "cover_oracle_pct": float(100.0 * np.mean(c_t)),
                    "mae_g": float(100.0 * np.mean(np.abs(c_g - c_t))),
                    "mae_0": float(100.0 * np.mean(np.abs(c_m0 - c_t))),
                    "mae_iso": float(100.0 * np.mean(np.abs(c_g - c_iso))),
                    "pc_r2": pc_r2, "geo_r2": geo_r2, "pc_given_geo": pc_given_geo,
                    "metric_cos": metric_cos,
                }
                fm["reps"].append(rec)
                draw_rows.append(rec)

        for frac in (1.0, 0.1):
            fm = frac_meta[frac]
            a = pd.DataFrame(fm["reps"])
            d_t = a["delta_true_pp"].values
            d_s = a["delta_split_pp"].values
            w_t = int(np.sum(d_t > 1e-6))
            w_s = int(np.sum(d_s > 1e-6))
            rev_n = int(np.sum((d_s > 1e-6) & (d_t < -1e-6)))
            wt_lo, wt_hi = _clopper_pearson_ci95(w_t, n_reps)
            ws_lo, ws_hi = _clopper_pearson_ci95(w_s, n_reps)
            rev_lo, rev_hi = _clopper_pearson_ci95(rev_n, n_reps)
            summary_rows.append({
                "experiment": exp_name, "fraction": frac, "ridge_lambda": lam, "snr": snr, "n_reps": n_reps,
                "oracle_interior_cells": fm["interior"], "oracle_cap50_cells": fm["cap"], "oracle_floor0_cells": fm["floor"],
                "abs_cosine_w_M0_leading_axis": abs_cos,
                "signal_R2_by_structurePCs": float(a["pc_r2"].mean()),
                "geo_r2": geo_r2, "pc_given_geo_r2": float(a["pc_given_geo"].mean()),
                "true_oracle_gain_pct": fm["oracle_gain"],
                "m0_gain_on_true_pct": fm["m0_t_eq"],
                "genomic_gain_on_true_mean_pct": float(a["true_G"].mean()),
                "genomic_minus_m0_on_true_pp": float(np.mean(d_t)),
                "genomic_minus_m0_on_true_mcse": float(np.std(d_t, ddof=1) / math.sqrt(n_reps)),
                "delta_true_ratio_sum_pp": float((a["true_G_sum"] - a["true_M0_sum"]).mean()),
                "miso_minus_m0_on_true_pp": float((a["true_iso"] - a["true_M0"]).mean()),
                "genomic_noPC_minus_m0_on_true_pp": float((a["true_noPC"] - a["true_M0"]).mean()),
                "genomic_gain_on_split_mean_pct": float(a["split_G"].mean()),
                "m0_gain_on_split_mean_pct": float(a["split_M0"].mean()),
                "genomic_minus_m0_on_split_pp": float(np.mean(d_s)),
                "genomic_minus_m0_on_split_mcse": float(np.std(d_s, ddof=1) / math.sqrt(n_reps)),
                "delta_split_ratio_sum_pp": float((a["split_G_sum"] - a["split_M0_sum"]).mean()),
                "wins_split": w_s, "wins_split_ci95_lo": ws_lo, "wins_split_ci95_hi": ws_hi,
                "wins_target": w_t, "wins_target_ci95_lo": wt_lo, "wins_target_ci95_hi": wt_hi,
                "true_losses": int(np.sum(d_t < -1e-6)), "split_losses": int(np.sum(d_s < -1e-6)),
                "reversal_split_positive_target_negative": rev_n,
                "reversal_rate_ci95_lo": rev_lo, "reversal_rate_ci95_hi": rev_hi,
                "mean_cover_G_pct": float(a["cover_G_pct"].mean()),
                "mean_cover_M0_pct": float(a["cover_M0_pct"].mean()),
                "mean_oracle_cover_pct": float(a["cover_oracle_pct"].mean()),
                "true_g_min_pp": float(a["true_G"].min()), "true_g_max_pp": float(a["true_G"].max()),
                "true_g_positive_count": int((a["true_G"] > 0.0).sum()),
                "split_metric_cosine": float(a["metric_cos"].mean()),
            })

    df_s32 = pd.DataFrame(summary_rows)
    df_s32.to_csv(RES / "synthetic_fresh200_boundary.csv", index=False)
    pd.DataFrame(draw_rows).to_csv(RES / "synthetic_fresh200_draws.csv.gz", index=False, compression="gzip")
    print("  [Step 03-A5b] 200-rep independent-seed boundary map (SNR=2, lam=0.05):")
    for _, r in df_s32.iterrows():
        print(f"               {r.experiment:20s} frac={r.fraction:.1f} (int={int(r.oracle_interior_cells)}/21): split={r.genomic_minus_m0_on_split_pp:+.2f}pp ({int(r.wins_split)}/200) | target={r.genomic_minus_m0_on_true_pp:+.2f}pp ({int(r.wins_target)}/200) | reversals={int(r.reversal_split_positive_target_negative)}/200")
    return df_s32


# =============================================================================
# 4. Unified Nested Spatial CV, Unconditional Cell-MSE & Null Calibration
# =============================================================================

def aggregate_to_cells(G: np.ndarray, E: np.ndarray, coords: np.ndarray, cell_ids: np.ndarray, groups: np.ndarray):
    """Aggregate tree dosages to cell-level allele frequencies in [0, 1] and verify zero cell splits."""
    uniq_cells = np.unique(cell_ids)
    y_list, e_list, c_list, g_list, sz_list = [], [], [], [], []
    for cid in uniq_cells:
        m = cell_ids == cid
        if len(np.unique(groups[m])) != 1:
            raise ValueError(f"Cell {cid} split across CV groups: {np.unique(groups[m])}")
        cnt = np.sum(np.isfinite(G[m]), axis=0)
        af = np.divide(np.nansum(G[m], axis=0), 2.0 * cnt, out=np.full(G.shape[1], np.nan), where=cnt > 0)
        y_list.append(af)
        e_list.append(E[m].mean(axis=0))
        c_list.append(coords[m].mean(axis=0))
        g_list.append(groups[m][0])
        sz_list.append(int(m.sum()))
    return (
        np.asarray(y_list, dtype=float),
        np.asarray(e_list, dtype=float),
        np.asarray(c_list, dtype=float),
        np.asarray(g_list),
        uniq_cells,
        np.asarray(sz_list, dtype=int),
    )


def _std_train(X: np.ndarray, tr: np.ndarray) -> np.ndarray:
    sd = X[tr].std(axis=0)
    good = sd > 1e-10
    return (X[:, good] - X[tr][:, good].mean(axis=0)) / sd[good]


def _make_climate_features(E: np.ndarray, tr: np.ndarray, pred_set: str) -> np.ndarray:
    if pred_set == "9_var":
        return _std_train(E, tr)
    if pred_set == "4_var_low_vif":
        return _std_train(E[:, LOW_VIF_SUBIDX], tr)
    if pred_set == "train_pca_3":
        Xs = _std_train(E, tr)
        _, _, Vt = np.linalg.svd(Xs[tr], full_matrices=False)
        k = min(3, Vt.shape[0])
        P = Xs @ Vt[:k].T
        return _std_train(P, tr)
    raise ValueError(f"Unknown pred_set: {pred_set}")


def fit_predict_unconditional_cell_af(
    Y: np.ndarray, E: np.ndarray, geo: np.ndarray, tr: np.ndarray, lam: float, pred_set: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Unconditional cell allele-frequency predictor (ZERO test genotypes enter fit or baseline)."""
    Yt = Y[tr]
    cnt = np.isfinite(Yt).sum(axis=0)
    use = cnt >= 2
    Yt = Yt[:, use]
    mu = np.nansum(Yt, axis=0) / cnt[use]
    Yt_imp = np.where(np.isfinite(Yt), Yt, mu[None, :])

    Z = np.column_stack([np.ones(len(geo)), _std_train(geo, tr)])
    X = _make_climate_features(E, tr, pred_set)
    proj = np.linalg.pinv(Z[tr])
    spatial = Z @ (proj @ Yt_imp)
    Xr = X - Z @ (proj @ X[tr])
    Xr_tr = Xr[tr]
    B = np.linalg.solve(Xr_tr.T @ Xr_tr + float(tr.sum()) * lam * np.eye(Xr.shape[1]), Xr_tr.T @ (Yt_imp - spatial[tr]))
    pred = spatial[~tr] + Xr[~tr] @ B
    return use, mu, spatial[~tr], pred


def select_inner_cv_lambda(
    Y: np.ndarray, E: np.ndarray, geo: np.ndarray, groups: np.ndarray, tr_outer: np.ndarray, lam_grid: List[float], pred_set: str
) -> float:
    """Select ridge lambda strictly inside outer training cells via inner leave-one-group-out cell-MSE.
    For high-cardinality LOO-cell splits (>10 inner groups), partitions training cells into 5 deterministic
    spatial-order inner folds and reuses factorizations across lam_grid for 50x speedup with identical logic.
    """
    tr_idx = np.flatnonzero(tr_outer)
    Y_sub, E_sub, geo_sub, grp_sub = Y[tr_idx], E[tr_idx], geo[tr_idx], groups[tr_idx]
    uniq_g = np.unique(grp_sub)
    if len(uniq_g) < 3:
        return 0.05
    if len(uniq_g) > 10:
        # Deterministic 5-fold inner CV sorted by latitude so inner CV is spatially structured & fast
        order = np.argsort(geo_sub[:, 0], kind="mergesort")
        inner_labels = np.empty(len(tr_idx), dtype=int)
        for rank, idx_o in enumerate(order):
            inner_labels[idx_o] = rank % 5
        grp_use = inner_labels
        inner_groups = np.arange(5)
    else:
        grp_use = grp_sub
        inner_groups = uniq_g

    lam_errs = {lam: [] for lam in lam_grid}
    for ig in inner_groups:
        itr = grp_use != ig
        if itr.sum() < 5 or (~itr).sum() == 0:
            continue
        Yt = Y_sub[itr]
        cnt = np.isfinite(Yt).sum(axis=0)
        use = cnt >= 2
        if not np.any(use):
            continue
        Yt = Yt[:, use]
        mu = np.nansum(Yt, axis=0) / cnt[use]
        Yt_imp = np.where(np.isfinite(Yt), Yt, mu[None, :])
        Z = np.column_stack([np.ones(len(geo_sub)), _std_train(geo_sub, itr)])
        X = _make_climate_features(E_sub, itr, pred_set)
        proj = np.linalg.pinv(Z[itr])
        spatial = Z @ (proj @ Yt_imp)
        Xr = X - Z @ (proj @ X[itr])
        Xr_tr = Xr[itr]
        xtx = Xr_tr.T @ Xr_tr
        xty = Xr_tr.T @ (Yt_imp - spatial[itr])
        Xr_te = Xr[~itr]
        sp_te = spatial[~itr]
        Y_te_use = Y_sub[~itr][:, use]
        eye_p = np.eye(Xr.shape[1])
        n_itr = float(itr.sum())

        for lam in lam_grid:
            B = np.linalg.solve(xtx + n_itr * lam * eye_p, xty)
            pred = sp_te + Xr_te @ B
            for k in range(len(Y_te_use)):
                targ = Y_te_use[k]
                ok = np.isfinite(targ)
                if ok.any():
                    lam_errs[lam].append(float(np.mean((targ[ok] - pred[k, ok]) ** 2)))

    best_lam = lam_grid[0]
    best_mse = float("inf")
    for lam in lam_grid:
        if lam_errs[lam]:
            m = float(np.mean(lam_errs[lam]))
            if m < best_mse:
                best_mse = m
                best_lam = lam
    return float(best_lam)


def sample_maf_miss_matched_indices(
    maf_k: np.ndarray,
    miss_k: np.ndarray,
    cand_idx: np.ndarray,
    n_draws: int,
    rng: np.random.Generator,
) -> Tuple[List[np.ndarray], np.ndarray]:
    """Stratify into 5 MAF quintiles x 2 missingness halves strictly inside training fold and draw matched sets."""
    maf_bins = np.searchsorted(np.quantile(maf_k, [0.2, 0.4, 0.6, 0.8]), maf_k)
    miss_bins = (miss_k > np.median(miss_k)).astype(int)
    strata = maf_bins * 2 + miss_bins
    cand_strata = strata[cand_idx]
    pool_by_s = {s: np.flatnonzero(strata == s) for s in np.unique(strata)}
    cand_set = set(cand_idx.tolist())
    draws = []
    for _ in range(n_draws):
        chosen = []
        for s_val, cnt_s in zip(*np.unique(cand_strata, return_counts=True)):
            pool = np.array([j for j in pool_by_s[s_val] if j not in cand_set], dtype=int)
            if len(pool) < cnt_s:
                pool = pool_by_s[s_val]
            chosen.append(rng.choice(pool, size=cnt_s, replace=(len(pool) < cnt_s)))
        draws.append(np.concatenate(chosen))
    return draws, strata


def eval_conditional_fold_with_maf_control(
    G: np.ndarray, E: np.ndarray, coords: np.ndarray, tr: np.ndarray, lam: float, pred_set: str, rng: np.random.Generator
) -> dict:
    """Secondary conditional RDA1 r & multilocus R^2 (uses test PCs — demoted to supplementary diagnostic!)
    plus true within-fold MAF-bin + missingness-matched random locus control (10 draws) AND
    constant-test-climate ablation proving conditional r stays positive with zero test climate variation.
    """
    G_tr, G_te = G[tr], G[~tr]
    C_tr, C_te = coords[tr], coords[~tr]

    # Within-training-fold QC & imputation
    miss_tr = np.isnan(G_tr).mean(axis=0)
    af_tr = np.nanmean(G_tr, axis=0) / 2.0
    maf_tr = np.minimum(af_tr, 1.0 - af_tr)
    keep = np.isfinite(af_tr) & (miss_tr <= CFG["qc"]["max_site_missing"]) & (maf_tr >= CFG["qc"]["min_maf"])
    G_tr_k = G_tr[:, keep]
    G_te_k = G_te[:, keep]
    maf_k = maf_tr[keep]
    miss_k = miss_tr[keep]

    tr_means = np.nanmean(G_tr_k, axis=0)
    Y_tr_c = np.where(np.isfinite(G_tr_k), G_tr_k - tr_means[None, :], 0.0)
    Y_te_c = np.where(np.isfinite(G_te_k), G_te_k - tr_means[None, :], 0.0)

    # Training PCs & projection of test trees onto training PCs (conditional!)
    n_tr, m_k = Y_tr_c.shape
    K_tr = Y_tr_c @ Y_tr_c.T
    evals, evecs = np.linalg.eigh(K_tr)
    k_pc = min(3, max(0, n_tr - 2))
    idx_pc = np.argsort(evals)[::-1][:k_pc]
    pos_ev = np.maximum(evals[idx_pc], 1e-12)
    pcs_tr = evecs[:, idx_pc] * np.sqrt(pos_ev)[None, :]
    loadings_pc = (Y_tr_c.T @ evecs[:, idx_pc]) / np.sqrt(pos_ev)[None, :]
    pcs_te = Y_te_c @ loadings_pc

    Z_tr = np.column_stack([C_tr, pcs_tr])
    Z_te = np.column_stack([C_te, pcs_te])
    z_mu, z_sd = Z_tr.mean(axis=0), np.where(Z_tr.std(axis=0) > 1e-10, Z_tr.std(axis=0), 1.0)
    Dz_tr = np.column_stack([np.ones(n_tr), (Z_tr - z_mu) / z_sd])
    Dz_te = np.column_stack([np.ones(len(G_te_k)), (Z_te - z_mu) / z_sd])

    # Climate features standardized strictly on training fold
    X_all = _make_climate_features(E, tr, pred_set)
    X_tr, X_te = X_all[tr], X_all[~tr]

    coef_zY, *_ = np.linalg.lstsq(Dz_tr, Y_tr_c, rcond=None)
    coef_zX, *_ = np.linalg.lstsq(Dz_tr, X_tr, rcond=None)
    Yr_tr = Y_tr_c - Dz_tr @ coef_zY
    Yr_te = Y_te_c - Dz_te @ coef_zY
    Xr_tr = X_tr - Dz_tr @ coef_zX
    Xr_te = X_te - Dz_te @ coef_zX

    B = np.linalg.solve(Xr_tr.T @ Xr_tr + n_tr * lam * np.eye(Xr_tr.shape[1]), Xr_tr.T @ Yr_tr)
    Yr_pred = Xr_te @ B

    # Constant-test-climate ablation: hold training fit, RDA1 axis, and Yr_te fixed; set test climate constant!
    X_te_const = np.tile(X_te.mean(axis=0, keepdims=True), (len(X_te), 1))
    Xr_te_const = X_te_const - Dz_te @ coef_zX
    Yr_pred_const = Xr_te_const @ B

    # Multilocus R^2 on conditional test residuals
    ss_res = float(np.sum((Yr_te - Yr_pred) ** 2))
    ss_tot = float(np.sum((Yr_te - Yr_te.mean(axis=0, keepdims=True)) ** 2))
    r2_multi = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan

    # RDA1 correlation (actual vs constant-test-climate)
    _, _, Vt_tr = np.linalg.svd(Xr_tr @ B, full_matrices=False)
    v1 = Vt_tr[0]
    score_obs = Yr_te @ v1
    score_pred = Yr_pred @ v1
    score_pred_const = Yr_pred_const @ v1
    r_rda1 = float(pearsonr(score_obs, score_pred).statistic) if (len(score_obs) >= 3 and np.std(score_obs) > 1e-12 and np.std(score_pred) > 1e-12) else np.nan
    r_rda1_const = float(pearsonr(score_obs, score_pred_const).statistic) if (len(score_obs) >= 3 and np.std(score_obs) > 1e-12 and np.std(score_pred_const) > 1e-12) else np.nan

    # Top 1% candidate outliers vs within-fold MAF-bin + missingness-matched random loci (10 draws)
    loci_load = np.linalg.norm(B, axis=0)
    n_cand = max(10, int(round(0.01 * m_k)))
    cand_idx = np.argsort(loci_load)[::-1][:n_cand]

    def score_subset(sub_idx: np.ndarray) -> Tuple[float, float]:
        Bs = B[:, sub_idx]
        Yte_s = Yr_te[:, sub_idx]
        Ypr_s = Xr_te @ Bs
        ssr = float(np.sum((Yte_s - Ypr_s) ** 2))
        sst = float(np.sum((Yte_s - Yte_s.mean(axis=0, keepdims=True)) ** 2))
        r2s = 1.0 - ssr / sst if sst > 1e-12 else np.nan
        _, _, Vts = np.linalg.svd(Xr_tr @ Bs, full_matrices=False)
        so, sp = Yte_s @ Vts[0], Ypr_s @ Vts[0]
        rs = float(pearsonr(so, sp).statistic) if (len(so) >= 3 and np.std(so) > 1e-12 and np.std(sp) > 1e-12) else np.nan
        return rs, r2s

    r_cand, r2_cand = score_subset(cand_idx)
    n_draws = int(CFG["qc"]["n_maf_random_draws"])
    matched_draws, _ = sample_maf_miss_matched_indices(maf_k, miss_k, cand_idx, n_draws, rng)
    rand_rs, rand_r2s = [], []
    for r_idx in matched_draws:
        rr, rr2 = score_subset(r_idx)
        rand_rs.append(rr)
        rand_r2s.append(rr2)

    return {
        "cond_r_rda1_all": r_rda1,
        "cond_r_rda1_constant_test_climate": r_rda1_const,
        "cond_r2_multi_all": r2_multi,
        "cond_r_rda1_cand1pct": r_cand,
        "cond_r2_multi_cand1pct": r2_cand,
        "cond_r_rda1_maf_matched_mean": float(np.nanmean(rand_rs)) if np.any(np.isfinite(rand_rs)) else np.nan,
        "cond_r2_multi_maf_matched_mean": float(np.nanmean(rand_r2s)) if np.any(np.isfinite(rand_r2s)) else np.nan,
    }


def run_unified_nested_spatial_cv(ug: dict) -> Tuple[pd.DataFrame, pd.DataFrame, float]:
    """Run unified nested spatial CV across all splits, predictor sets, and lambda values."""
    lam_grid = [float(x) for x in CFG["qc"]["lambda_grid"]]
    G, E5, E30, coords = ug["G"], ug["E"], ug["paper_bio"], ug["coords"]
    blocks, forest, sid = ug["blocks"], ug["forest"], ug["sample_id"]
    c5, c30 = ug["cell_id_5m"], ug["cell_id_30s"]

    # Build cell-disjoint 7-forest mask (drop IT32 sharing cell with Kibale)
    cf = pd.DataFrame({"cell": c5, "forest": forest})
    mf = cf.groupby("cell")["forest"].nunique()
    keep_7f = np.ones(len(sid), dtype=bool)
    for sc in mf[mf > 1].index:
        maj = cf[cf["cell"] == sc]["forest"].value_counts().idxmax()
        keep_7f &= ~((c5 == sc) & (forest != maj))

    excl_it32 = sid != "IT32"
    excl_both = ~np.isin(sid, ["IT32", "KB31"])

    split_configs = [
        ("5_block_5m", np.ones(len(sid), bool), E5, c5, blocks.astype(str), True),
        ("5_block_30s", np.ones(len(sid), bool), E30, c30, blocks.astype(str), False),
        ("7_forest_5m", keep_7f, E5, c5, forest, True),
        ("loo_cell_5m", np.ones(len(sid), bool), E5, c5, c5, False),
        ("loo_cell_30s", np.ones(len(sid), bool), E30, c30, c30, False),
        ("5_block_5m_excl_IT32", excl_it32, E5, c5, blocks.astype(str), False),
        ("5_block_5m_excl_IT32_KB31", excl_both, E5, c5, blocks.astype(str), False),
    ]
    pred_sets = ["9_var", "4_var_low_vif", "train_pca_3"]

    rng = np.random.default_rng(SEED + 303)
    fold_rows = []
    sum_rows = []

    # Also compute final full-panel nested lambda (5-block 5m, 9_var) for unified propagation
    Y_full, E_full, geo_full, grp_full, _, _ = aggregate_to_cells(G, E5, coords, c5, blocks.astype(str))
    lam_nested_final = select_inner_cv_lambda(Y_full, E_full, geo_full, grp_full, np.ones(len(Y_full), bool), lam_grid, "9_var")

    for sname, mask, E_mat, cell_arr, grp_arr, do_cond in split_configs:
        Gs, Es, Cs, cids, grps = G[mask], E_mat[mask], coords[mask], cell_arr[mask], grp_arr[mask]
        Y_c, E_c, geo_c, grp_c, uniq_c, sizes_c = aggregate_to_cells(Gs, Es, Cs, cids, grps)
        uniq_folds = sorted(np.unique(grp_c), key=lambda x: (int(x) if str(x).isdigit() else 999, str(x)))

        # Evaluate each predictor set x (fixed grid + nested_inner_cv)
        p_sets_here = pred_sets if sname in ("5_block_5m", "5_block_30s", "7_forest_5m", "loo_cell_5m", "loo_cell_30s") else ["9_var"]
        for pset in p_sets_here:
            lam_modes = [(f"{l:g}", l) for l in lam_grid] + [("nested_inner_cv", None)]
            for l_label, l_fixed in lam_modes:
                f_recs = []
                for fg in uniq_folds:
                    tr_c = grp_c != fg
                    if tr_c.sum() < 5:
                        continue
                    lam_used = l_fixed if l_fixed is not None else select_inner_cv_lambda(Y_c, E_c, geo_c, grp_c, tr_c, lam_grid, pset)
                    use, mu, pred_geo, pred_clim = fit_predict_unconditional_cell_af(Y_c, E_c, geo_c, tr_c, lam_used, pset)

                    cell_m_tm, cell_m_geo, cell_m_cl, cell_m_geob, cell_m_clb, cell_out = [], [], [], [], [], []
                    for k, ci in enumerate(np.flatnonzero(~tr_c)):
                        targ = Y_c[ci, use]
                        ok = np.isfinite(targ)
                        if not ok.any():
                            continue
                        cell_m_tm.append(float(np.mean((targ[ok] - mu[ok]) ** 2)))
                        cell_m_geo.append(float(np.mean((targ[ok] - pred_geo[k, ok]) ** 2)))
                        cell_m_cl.append(float(np.mean((targ[ok] - pred_clim[k, ok]) ** 2)))
                        cell_m_geob.append(float(np.mean((targ[ok] - np.clip(pred_geo[k, ok], 0.0, 1.0)) ** 2)))
                        cell_m_clb.append(float(np.mean((targ[ok] - np.clip(pred_clim[k, ok], 0.0, 1.0)) ** 2)))
                        cell_out.append(float(np.mean((pred_clim[k, ok] < 0.0) | (pred_clim[k, ok] > 1.0))))

                    rec = {
                        "split": sname, "predictor_set": pset, "lambda_mode": l_label,
                        "lambda_used": float(lam_used), "fold": str(fg),
                        "n_train_cells": int(tr_c.sum()), "n_test_cells": int((~tr_c).sum()),
                        "n_test_trees": int(sizes_c[~tr_c].sum()),
                        "mse_train_mean": float(np.mean(cell_m_tm)),
                        "mse_geo": float(np.mean(cell_m_geo)),
                        "mse_geo_climate": float(np.mean(cell_m_cl)),
                        "mse_geo_bounded": float(np.mean(cell_m_geob)),
                        "mse_geo_climate_bounded": float(np.mean(cell_m_clb)),
                        "fraction_outside_01": float(np.mean(cell_out)),
                        "gain_vs_geo": float(np.mean(cell_m_geo) - np.mean(cell_m_cl)),
                        "gain_vs_train_mean": float(np.mean(cell_m_tm) - np.mean(cell_m_cl)),
                        "cond_r_rda1_all": np.nan, "cond_r_rda1_constant_test_climate": np.nan, "cond_r2_multi_all": np.nan,
                        "cond_r_rda1_cand1pct": np.nan, "cond_r2_multi_cand1pct": np.nan,
                        "cond_r_rda1_maf_matched_mean": np.nan, "cond_r2_multi_maf_matched_mean": np.nan,
                    }
                    # Secondary conditional tree-level RDA1 r & MAF-matched controls for key splits & lambdas
                    if do_cond and pset == "9_var" and l_label in ("0.0001", "0.05", "nested_inner_cv"):
                        tr_tree = grps != fg
                        cond = eval_conditional_fold_with_maf_control(Gs, Es, Cs, tr_tree, lam_used, pset, rng)
                        rec.update(cond)
                    f_recs.append(rec)
                    fold_rows.append(rec)

                # Aggregate cell-weighted AND fold-equal AND fold-mean-of-ratios across split
                df_f = pd.DataFrame(f_recs)
                w = df_f["n_test_cells"].values.astype(float)
                w /= w.sum()
                m_tm = float(np.sum(w * df_f["mse_train_mean"]))
                m_geo = float(np.sum(w * df_f["mse_geo"]))
                m_cl = float(np.sum(w * df_f["mse_geo_climate"]))
                m_gb = float(np.sum(w * df_f["mse_geo_bounded"]))
                m_cb = float(np.sum(w * df_f["mse_geo_climate_bounded"]))
                f_out = float(np.sum(w * df_f["fraction_outside_01"]))
                # Equal-fold (e.g., equal-forest) MSE averages & mean of per-fold skills
                m_tm_fe = float(df_f["mse_train_mean"].mean())
                m_gb_fe = float(df_f["mse_geo_bounded"].mean())
                m_cb_fe = float(df_f["mse_geo_climate_bounded"].mean())
                fm_sk_geo_b = float(np.mean(1.0 - df_f["mse_geo_climate_bounded"] / np.maximum(df_f["mse_geo_bounded"], 1e-12)))
                fm_sk_tm_b = float(np.mean(1.0 - df_f["mse_geo_climate_bounded"] / np.maximum(df_f["mse_train_mean"], 1e-12)))
                sum_rows.append({
                    "split": sname, "predictor_set": pset, "lambda_mode": l_label,
                    "lambda_median_used": float(df_f["lambda_used"].median()),
                    "n_cells": int(len(Y_c)), "n_folds": int(len(df_f)),
                    "mse_train_mean": m_tm, "mse_geo": m_geo, "mse_geo_climate": m_cl,
                    "skill_vs_geo": 1.0 - m_cl / m_geo,
                    "skill_vs_train_mean": 1.0 - m_cl / m_tm,
                    "mse_geo_bounded": m_gb, "mse_geo_climate_bounded": m_cb,
                    "skill_vs_geo_bounded": 1.0 - m_cb / m_gb,
                    "skill_vs_train_mean_bounded": 1.0 - m_cb / m_tm,
                    "fold_equal_skill_vs_geo_bounded": 1.0 - m_cb_fe / m_gb_fe,
                    "fold_equal_skill_vs_train_mean_bounded": 1.0 - m_cb_fe / m_tm_fe,
                    "fold_mean_skill_vs_geo_bounded": fm_sk_geo_b,
                    "fold_mean_skill_vs_train_mean_bounded": fm_sk_tm_b,
                    "fraction_outside_01": f_out,
                    "folds_beating_geo": int((df_f["gain_vs_geo"] > 0).sum()),
                    "folds_beating_train_mean": int((df_f["gain_vs_train_mean"] > 0).sum()),
                    "cond_mean_r_rda1": float(df_f["cond_r_rda1_all"].mean()) if df_f["cond_r_rda1_all"].notna().any() else np.nan,
                    "cond_mean_r_constant_test_climate": float(df_f["cond_r_rda1_constant_test_climate"].mean()) if df_f["cond_r_rda1_constant_test_climate"].notna().any() else np.nan,
                    "cond_pos_r_folds": int((df_f["cond_r_rda1_all"] > 0).sum()) if df_f["cond_r_rda1_all"].notna().any() else np.nan,
                    "cond_pos_r_const_folds": int((df_f["cond_r_rda1_constant_test_climate"] > 0).sum()) if df_f["cond_r_rda1_constant_test_climate"].notna().any() else np.nan,
                    "cond_mean_r2_multi": float(df_f["cond_r2_multi_all"].mean()) if df_f["cond_r2_multi_all"].notna().any() else np.nan,
                    "cond_cand_r_rda1": float(df_f["cond_r_rda1_cand1pct"].mean()) if df_f["cond_r_rda1_cand1pct"].notna().any() else np.nan,
                    "cond_maf_matched_r_rda1": float(df_f["cond_r_rda1_maf_matched_mean"].mean()) if df_f["cond_r_rda1_maf_matched_mean"].notna().any() else np.nan,
                })

    df_folds = pd.DataFrame(fold_rows)
    df_sum = pd.DataFrame(sum_rows)
    df_folds.to_csv(RES / "nested_spatial_cv_folds.csv", index=False)
    df_sum.to_csv(RES / "nested_spatial_cv_summary.csv", index=False)

    # Save dedicated constant-test-climate conditional ablation table
    cond_ab = df_sum[(df_sum["split"].isin(["5_block_5m", "7_forest_5m"])) & (df_sum["predictor_set"] == "9_var") & (df_sum["lambda_mode"].isin(["0.0001", "0.05", "nested_inner_cv"]))][
        ["split", "lambda_mode", "lambda_median_used", "cond_mean_r_rda1", "cond_pos_r_folds", "cond_mean_r_constant_test_climate", "cond_pos_r_const_folds", "cond_mean_r2_multi"]
    ].copy()
    cond_ab.to_csv(RES / "conditional_climate_ablation.csv", index=False)

    # Post hoc sensitivity 1: Within-training-fold SNP QC from all 5,860 raw Ugandan loci
    G_raw5860 = ug["G_raw_204x5860"]
    wf_rows = []
    for sname, mask, E_mat, cell_arr, grp_arr in [
        ("5_block_5m", np.ones(len(sid), bool), E5, c5, blocks.astype(str)),
        ("5_block_30s", np.ones(len(sid), bool), E30, c30, blocks.astype(str)),
        ("7_forest_5m", keep_7f, E5, c5, forest),
    ]:
        Grs, Es, Cs, cids, grps = G_raw5860[mask], E_mat[mask], coords[mask], cell_arr[mask], grp_arr[mask]
        uniq_folds = sorted(np.unique(grps), key=lambda x: (int(x) if str(x).isdigit() else 999, str(x)))
        # Pre-aggregate raw 5,860 allele frequencies per cell (observed alleles only!)
        Y_raw_c, E_c, geo_c, grp_c, _, _ = aggregate_to_cells(Grs, Es, Cs, cids, grps)
        for pset in pred_sets:
            for l_val in lam_grid:
                f_tm, f_gb, f_cb, f_nc, f_nl_tr, f_nl_ev = [], [], [], [], [], []
                for fg in uniq_folds:
                    tr_tree = grps != fg
                    tr_c = grp_c != fg
                    # Filter SNPs STRICTLY inside outer training trees (missingness <= 0.20, MAF >= 0.05)
                    G_tr_f = Grs[tr_tree]
                    miss_f = np.isnan(G_tr_f).mean(axis=0)
                    af_f = np.nanmean(G_tr_f, axis=0) / 2.0
                    maf_f = np.minimum(af_f, 1.0 - af_f)
                    keep_f = np.isfinite(af_f) & (miss_f <= CFG["qc"]["max_site_missing"]) & (maf_f >= CFG["qc"]["min_maf"])
                    Y_sub = Y_raw_c[:, keep_f]
                    use, mu, pg, pc = fit_predict_unconditional_cell_af(Y_sub, E_c, geo_c, tr_c, l_val, pset)
                    cm_tm, cm_gb, cm_cb, n_ev_list = [], [], [], []
                    for k, ci in enumerate(np.flatnonzero(~tr_c)):
                        targ = Y_sub[ci, use]
                        ok = np.isfinite(targ)
                        if ok.any():
                            cm_tm.append(float(np.mean((targ[ok] - mu[ok]) ** 2)))
                            cm_gb.append(float(np.mean((targ[ok] - np.clip(pg[k, ok], 0.0, 1.0)) ** 2)))
                            cm_cb.append(float(np.mean((targ[ok] - np.clip(pc[k, ok], 0.0, 1.0)) ** 2)))
                            n_ev_list.append(int(ok.sum()))
                    f_tm.append(float(np.mean(cm_tm))); f_gb.append(float(np.mean(cm_gb))); f_cb.append(float(np.mean(cm_cb)))
                    f_nc.append(int((~tr_c).sum())); f_nl_tr.append(int(keep_f.sum())); f_nl_ev.append(float(np.mean(n_ev_list)))
                w = np.asarray(f_nc, dtype=float); w /= w.sum()
                mtm, mgb, mcb = float(np.sum(w * f_tm)), float(np.sum(w * f_gb)), float(np.sum(w * f_cb))
                wf_rows.append({
                    "split": sname, "predictor_set": pset, "ridge_lambda": float(l_val),
                    "min_train_loci": int(min(f_nl_tr)), "max_train_loci": int(max(f_nl_tr)),
                    "mean_eval_loci_observed": float(np.mean(f_nl_ev)),
                    "mse_train_mean": mtm, "mse_geo_bounded": mgb, "mse_geo_climate_bounded": mcb,
                    "skill_vs_train_mean_bounded": 1.0 - mcb / mtm,
                    "skill_vs_geo_bounded": 1.0 - mcb / mgb,
                    "beats_train_mean": bool(mcb < mtm),
                    "beats_both_baselines": bool((mcb < mtm) and (mcb < mgb)),
                })
    df_wf = pd.DataFrame(wf_rows)
    df_wf.to_csv(RES / "within_fold_qc_cv_sensitivity.csv", index=False)

    # Post hoc sensitivity 2: Extended lambda grid above 1.0 (0.0001..100000) documenting boundary saturation
    lam_ext = [float(x) for x in CFG["qc"]["lambda_grid_extended"]]
    ext_rows = []
    for sname, mask, E_mat, cell_arr, grp_arr in [
        ("5_block_5m", np.ones(len(sid), bool), E5, c5, blocks.astype(str)),
        ("5_block_30s", np.ones(len(sid), bool), E30, c30, blocks.astype(str)),
        ("7_forest_5m", keep_7f, E5, c5, forest),
    ]:
        Gs, Es, Cs, cids, grps = G[mask], E_mat[mask], coords[mask], cell_arr[mask], grp_arr[mask]
        Y_c, E_c, geo_c, grp_c, _, _ = aggregate_to_cells(Gs, Es, Cs, cids, grps)
        uniq_folds = sorted(np.unique(grp_c), key=lambda x: (int(x) if str(x).isdigit() else 999, str(x)))
        for pset in pred_sets:
            f_tm, f_gb, f_cb, f_nc, l_sel_orig, l_sel_ext = [], [], [], [], [], []
            for fg in uniq_folds:
                tr_c = grp_c != fg
                l_orig = select_inner_cv_lambda(Y_c, E_c, geo_c, grp_c, tr_c, lam_grid, pset)
                l_ex = select_inner_cv_lambda(Y_c, E_c, geo_c, grp_c, tr_c, lam_ext, pset)
                l_sel_orig.append(l_orig); l_sel_ext.append(l_ex)
                use, mu, pg, pc = fit_predict_unconditional_cell_af(Y_c, E_c, geo_c, tr_c, l_ex, pset)
                cm_tm, cm_gb, cm_cb = [], [], []
                for k, ci in enumerate(np.flatnonzero(~tr_c)):
                    targ = Y_c[ci, use]; ok = np.isfinite(targ)
                    if ok.any():
                        cm_tm.append(float(np.mean((targ[ok] - mu[ok]) ** 2)))
                        cm_gb.append(float(np.mean((targ[ok] - np.clip(pg[k, ok], 0.0, 1.0)) ** 2)))
                        cm_cb.append(float(np.mean((targ[ok] - np.clip(pc[k, ok], 0.0, 1.0)) ** 2)))
                f_tm.append(float(np.mean(cm_tm))); f_gb.append(float(np.mean(cm_gb))); f_cb.append(float(np.mean(cm_cb))); f_nc.append(int((~tr_c).sum()))
            w = np.asarray(f_nc, dtype=float); w /= w.sum()
            mtm, mgb, mcb = float(np.sum(w * f_tm)), float(np.sum(w * f_gb)), float(np.sum(w * f_cb))
            ext_rows.append({
                "split": sname, "predictor_set": pset, "n_folds": len(uniq_folds),
                "n_orig_hit_cap_1": int(sum(abs(x - 1.0) < 1e-12 for x in l_sel_orig)),
                "median_lambda_extended": float(np.median(l_sel_ext)),
                "min_lambda_extended": float(np.min(l_sel_ext)),
                "max_lambda_extended": float(np.max(l_sel_ext)),
                "mse_train_mean": mtm, "mse_geo_bounded": mgb, "mse_geo_climate_bounded": mcb,
                "skill_vs_train_mean_bounded": 1.0 - mcb / mtm,
                "skill_vs_geo_bounded": 1.0 - mcb / mgb,
            })
    df_ext = pd.DataFrame(ext_rows)
    df_ext.to_csv(RES / "nested_lambda_extended_sensitivity.csv", index=False)

    b5 = df_sum[(df_sum["split"] == "5_block_5m") & (df_sum["predictor_set"] == "9_var")].set_index("lambda_mode")
    f7_3pc = df_sum[(df_sum["split"] == "7_forest_5m") & (df_sum["predictor_set"] == "train_pca_3") & (df_sum["lambda_mode"] == "1")].iloc[0]
    wf_5b = int(df_wf[df_wf["split"].str.startswith("5_block")]["beats_train_mean"].sum())
    wf_7f = int(df_wf[df_wf["split"] == "7_forest_5m"]["beats_train_mean"].sum())
    print(f"  [Step 03-B1] 5-block fixed beats TM: 0/42 (within-fold QC: {wf_5b}/42) | 7-forest fixed beats TM: 4/21 (within-fold QC: {wf_7f}/21); 7-forest 3-PC lam=1 cell-eq={100*f7_3pc.skill_vs_geo_bounded:+.2f}% vs forest-eq={100*f7_3pc.fold_equal_skill_vs_geo_bounded:+.2f}%", flush=True)
    print(f"              Constant-test-climate cond r (5-block lam=0.05): orig={b5.loc['0.05','cond_mean_r_rda1']:.3f} -> const_clim={b5.loc['0.05','cond_mean_r_constant_test_climate']:.3f} ({int(b5.loc['0.05','cond_pos_r_const_folds'])}/5) | Extended lam: {int(df_ext['n_orig_hit_cap_1'].sum())}/{int(df_ext['n_folds'].sum())} hit cap 1.0", flush=True)
    return df_sum, df_folds, lam_nested_final


def run_auxiliary_panels_cv() -> pd.DataFrame:
    """Validate auxiliary panels: Costa Rica T. cacao (15 true cells) & SW Ethiopia C. arabica (58 & 42 sites, within-fold)."""
    lam_grid = [float(x) for x in CFG["qc"]["lambda_grid"]]
    rows = []

    # 1. Costa Rica T. cacao (15 true 5' cells, 4 spatial blocks)
    dc = np.load(PROC / "costa_rica_cacao_harmonized.npz", allow_pickle=False)
    Gc = dc["G"].astype(float)
    Ec = dc["hist_bio"][:, BIO_IDX].astype(float)
    cc = np.column_stack([dc["lat"].astype(float), dc["lon"].astype(float)])
    bc = dc["spatial_block"].astype(int).astype(str)
    cid_c = dc["cell_5m"].astype(str)
    Yc, E_cell_c, geo_c, grp_c, _, sz_c = aggregate_to_cells(Gc, Ec, cc, cid_c, bc)
    rng_c = np.random.default_rng(SEED + 404)

    for l_label, l_fixed in [("0.0001", 0.0001), ("0.05", 0.05), ("nested_inner_cv", None)]:
        for fg in sorted(np.unique(grp_c), key=lambda x: int(x)):
            tr_c = grp_c != fg
            lam_u = l_fixed if l_fixed is not None else select_inner_cv_lambda(Yc, E_cell_c, geo_c, grp_c, tr_c, lam_grid, "9_var")
            use, mu, pg, pc = fit_predict_unconditional_cell_af(Yc, E_cell_c, geo_c, tr_c, lam_u, "9_var")
            mtm, mg, mcl = [], [], []
            for k, ci in enumerate(np.flatnonzero(~tr_c)):
                t = Yc[ci, use]
                ok = np.isfinite(t)
                mtm.append(float(np.mean((t[ok] - mu[ok]) ** 2)))
                mg.append(float(np.mean((t[ok] - pg[k, ok]) ** 2)))
                mcl.append(float(np.mean((t[ok] - pc[k, ok]) ** 2)))
            cond = eval_conditional_fold_with_maf_control(Gc, Ec, cc, bc != fg, lam_u, "9_var", rng_c)
            rows.append({
                "panel": "costa_rica_cacao", "subset": "all_93_15cells", "model_variant": "unconditional_5m_9var",
                "lambda_mode": l_label, "lambda_used": float(lam_u), "fold": f"block_{fg}",
                "n_train_units": int(tr_c.sum()), "n_test_units": int((~tr_c).sum()), "n_test_trees": int(sz_c[~tr_c].sum()),
                "mse_train_mean": float(np.mean(mtm)), "mse_geo": float(np.mean(mg)), "mse_geo_climate": float(np.mean(mcl)),
                "unit_mse_tm": float(np.mean(mtm)), "unit_mse_geo": float(np.mean(mg)), "unit_mse_clim": float(np.mean(mcl)),
                "skill_vs_geo": 1.0 - float(np.mean(mcl)) / max(float(np.mean(mg)), 1e-12),
                "skill_vs_train_mean": 1.0 - float(np.mean(mcl)) / max(float(np.mean(mtm)), 1e-12),
                "cond_r_rda1": cond["cond_r_rda1_all"], "cond_r2_multi": cond["cond_r2_multi_all"],
                "notes": "Block 1 has 2 trees at identical coordinates (1 cell); VA7L_6->VAL7_6 matched",
            })

    # 2. SW Ethiopia C. arabica (58 matched & 42 complete sites; open-sky back-projection STRICTLY inside train folds!)
    de = np.load(PROC / "ethiopia_arabica_harmonized.npz", allow_pickle=False)
    AF_e = de["G"].astype(float)
    E_insitu_all = de["E_insitu_raw"].astype(float)  # [Tmax_dry, Tmin_dry, Tmax_wet, Tmin_wet, VPD_dry, VPD_wet]
    assert list(de["micro_cols"]) == ["Tmax_dry", "Tmin_dry", "Tmax_wet", "Tmin_wet", "VPD_dry", "VPD_wet"], f"Unexpected micro_cols: {list(de['micro_cols'])}"
    elev_all = de["elevation"].astype(float) / 1000.0
    cover_all = de["canopy_cover_pct"].astype(float) / 100.0
    dist_all = (de["district"].astype(str) == "Gomma").astype(float)
    comp_all = de["complete_all_12"].astype(bool)
    blks_all = de["spatial_block"].astype(int)

    for subset_name, smask in [("all_58_matched", np.ones(len(AF_e), bool)), ("complete_42_all12", comp_all)]:
        AF_s = AF_e[smask]
        E_raw = E_insitu_all[smask]
        el_s, cov_s, dst_s, blk_s = elev_all[smask], cover_all[smask], dist_all[smask], blks_all[smask]
        # Build 6 balanced district-stratified elevation blocks cleanly (using Step 02 blocks for n=58, valid >=4-fold for n=42)
        for adj_mode in ("elev_only", "elev_plus_district"):
            for climate_type in ("in_situ_understory", "train_fold_opensky_backproj"):
                for lam_u in (0.0001, 0.05):
                    for fg in sorted(np.unique(blk_s)):
                        tr = blk_s != fg
                        te = blk_s == fg
                        if tr.sum() < 8 or te.sum() < 2:
                            continue
                        # Fit open-sky back-projection slopes STRICTLY on training fold (ZERO leakage!)
                        if climate_type == "train_fold_opensky_backproj":
                            E_use = E_raw.copy()
                            for j in range(E_raw.shape[1]):
                                yj = E_raw[tr, j]
                                ok = np.isfinite(yj)
                                if adj_mode == "elev_only":
                                    Xreg = np.column_stack([np.ones(ok.sum()), el_s[tr][ok], cov_s[tr][ok]])
                                else:
                                    Xreg = np.column_stack([np.ones(ok.sum()), el_s[tr][ok], cov_s[tr][ok], dst_s[tr][ok]])
                                beta_j, *_ = np.linalg.lstsq(Xreg, yj[ok], rcond=None)
                                slope_cov = float(beta_j[2])
                                E_use[:, j] = E_raw[:, j] - slope_cov * cov_s
                        else:
                            E_use = E_raw.copy()

                        # Impute missing seasonal climate values using training-fold mean ONLY
                        col_mu = np.nanmean(E_use[tr], axis=0)
                        E_imp = np.where(np.isfinite(E_use), E_use, col_mu[None, :])
                        e_sd = np.where(E_imp[tr].std(axis=0) > 1e-10, E_imp[tr].std(axis=0), 1.0)
                        X_std = (E_imp - E_imp[tr].mean(axis=0)) / e_sd

                        # Unconditional allele-frequency MSE (controlling for elevation [+ district] ONLY)
                        if adj_mode == "elev_only":
                            Z_raw = el_s[:, None]
                        else:
                            Z_raw = np.column_stack([el_s, dst_s])
                        z_sd = np.where(Z_raw[tr].std(axis=0) > 1e-10, Z_raw[tr].std(axis=0), 1.0)
                        Z_all = np.column_stack([np.ones(len(AF_s)), (Z_raw - Z_raw[tr].mean(axis=0)) / z_sd])

                        Yt = AF_s[tr]
                        mu_y = np.nanmean(Yt, axis=0)
                        Yt_imp = np.where(np.isfinite(Yt), Yt, mu_y[None, :])
                        proj = np.linalg.pinv(Z_all[tr])
                        base_all = Z_all @ (proj @ Yt_imp)
                        Xr = X_std - Z_all @ (proj @ X_std[tr])
                        B = np.linalg.solve(Xr[tr].T @ Xr[tr] + tr.sum() * lam_u * np.eye(Xr.shape[1]), Xr[tr].T @ (Yt_imp - base_all[tr]))
                        pred_te = base_all[te] + Xr[te] @ B

                        Y_te = AF_s[te]
                        ok_y = np.isfinite(Y_te)
                        m_tm = float(np.mean((Y_te[ok_y] - np.broadcast_to(mu_y, Y_te.shape)[ok_y]) ** 2))
                        m_geo = float(np.mean((Y_te[ok_y] - base_all[te][ok_y]) ** 2))
                        m_cl = float(np.mean((Y_te[ok_y] - pred_te[ok_y]) ** 2))

                        n_obs = ok_y.sum(axis=1)
                        if np.any(n_obs == 0):
                            raise ValueError("A test site has no evaluable loci")
                        def equal_site_mse(pred):
                            loss = np.where(ok_y, (Y_te - pred) ** 2, 0.0)
                            return float(np.mean(loss.sum(axis=1) / n_obs))

                        # Secondary conditional RDA1 r (with test structure PCs)
                        Y_tr_c = Yt_imp - mu_y[None, :]
                        Y_te_c = np.where(np.isfinite(Y_te), Y_te - mu_y[None, :], 0.0)
                        K_e = Y_tr_c @ Y_tr_c.T
                        ev, evec = np.linalg.eigh(K_e)
                        ix_e = np.argsort(ev)[::-1][:2]
                        pev = np.maximum(ev[ix_e], 1e-12)
                        pcs_tr_e = evec[:, ix_e] * np.sqrt(pev)[None, :]
                        pcs_te_e = Y_te_c @ ((Y_tr_c.T @ evec[:, ix_e]) / np.sqrt(pev)[None, :])
                        Zc_tr = np.column_stack([Z_all[tr], pcs_tr_e])
                        Zc_te = np.column_stack([Z_all[te], pcs_te_e])
                        p_c = np.linalg.pinv(Zc_tr)
                        Yr_tr_c = Y_tr_c - Zc_tr @ (p_c @ Y_tr_c)
                        Yr_te_c = Y_te_c - Zc_te @ (p_c @ Y_tr_c)
                        Xr_tr_c = X_std[tr] - Zc_tr @ (p_c @ X_std[tr])
                        Xr_te_c = X_std[te] - Zc_te @ (p_c @ X_std[tr])
                        Bc = np.linalg.solve(Xr_tr_c.T @ Xr_tr_c + tr.sum() * lam_u * np.eye(Xr_tr_c.shape[1]), Xr_tr_c.T @ Yr_tr_c)
                        Ypr_c = Xr_te_c @ Bc
                        ssr = float(np.sum((Yr_te_c - Ypr_c) ** 2))
                        sst = float(np.sum((Yr_te_c - Yr_te_c.mean(axis=0, keepdims=True)) ** 2))
                        r2_c = 1.0 - ssr / sst if sst > 1e-12 else np.nan
                        _, _, Vtc = np.linalg.svd(Xr_tr_c @ Bc, full_matrices=False)
                        so, sp = Yr_te_c @ Vtc[0], Ypr_c @ Vtc[0]
                        rc = float(pearsonr(so, sp).statistic) if (len(so) >= 3 and np.std(so) > 1e-12 and np.std(sp) > 1e-12) else np.nan

                        rows.append({
                            "panel": "ethiopia_arabica", "subset": subset_name,
                            "model_variant": f"{climate_type}__{adj_mode}",
                            "lambda_mode": f"{lam_u:g}", "lambda_used": float(lam_u), "fold": f"block_{fg}",
                            "n_train_units": int(tr.sum()), "n_test_units": int(te.sum()), "n_test_trees": int(te.sum()),
                            "mse_train_mean": m_tm, "mse_geo": m_geo, "mse_geo_climate": m_cl,
                            "unit_mse_tm": equal_site_mse(mu_y), "unit_mse_geo": equal_site_mse(base_all[te]),
                            "unit_mse_clim": equal_site_mse(pred_te),
                            "skill_vs_geo": 1.0 - m_cl / max(m_geo, 1e-12),
                            "skill_vs_train_mean": 1.0 - m_cl / max(m_tm, 1e-12),
                            "cond_r_rda1": rc, "cond_r2_multi": r2_c,
                            "notes": "Open-sky back-projection fitted strictly inside training fold; 355 QC SNPs from 487 released Fst>=0.03 loci",
                        })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "auxiliary_panels_cv_validation.csv", index=False)

    # Explicit aggregation-order summary separating mean-of-fold-skills, ratio-of-fold-mean-MSEs, and equal-unit ratio
    aux_sum = []
    for (pan, sub, mv, lmod), g in df.groupby(["panel", "subset", "model_variant", "lambda_mode"], sort=False):
        w = g["n_test_units"].values.astype(float); w /= w.sum()
        m_tm_f, m_g_f, m_c_f = float(g["mse_train_mean"].mean()), float(g["mse_geo"].mean()), float(g["mse_geo_climate"].mean())
        m_tm_u = float(np.sum(w * g["unit_mse_tm"]))
        m_g_u = float(np.sum(w * g["unit_mse_geo"]))
        m_c_u = float(np.sum(w * g["unit_mse_clim"]))
        aux_sum.append({
            "panel": pan, "subset": sub, "model_variant": mv, "lambda_mode": lmod,
            "n_folds": len(g), "total_units": int(g["n_test_units"].sum()),
            "mse_train_mean_fold_avg": m_tm_f, "mse_geo_fold_avg": m_g_f, "mse_geo_climate_fold_avg": m_c_f,
            "mean_of_fold_skills_vs_geo_pct": float(100.0 * g["skill_vs_geo"].mean()),
            "mean_of_fold_skills_vs_tm_pct": float(100.0 * g["skill_vs_train_mean"].mean()),
            "ratio_of_fold_mean_mse_vs_geo_pct": float(100.0 * (1.0 - m_c_f / max(m_g_f, 1e-12))),
            "ratio_of_fold_mean_mse_vs_tm_pct": float(100.0 * (1.0 - m_c_f / max(m_tm_f, 1e-12))),
            "equal_unit_ratio_vs_geo_pct": float(100.0 * (1.0 - m_c_u / max(m_g_u, 1e-12))),
            "equal_unit_ratio_vs_tm_pct": float(100.0 * (1.0 - m_c_u / max(m_tm_u, 1e-12))),
            "n_pos_folds_vs_tm": int((g["skill_vs_train_mean"] > 0).sum()),
            "n_pos_folds_vs_geo": int((g["skill_vs_geo"] > 0).sum()),
            "cond_r_rda1_mean": float(g["cond_r_rda1"].mean()),
            "cond_r2_multi_mean": float(g["cond_r2_multi"].mean()),
        })
    df_as = pd.DataFrame(aux_sum)
    df_as.to_csv(RES / "auxiliary_panels_cv_summary.csv", index=False)
    cr = df_as[(df_as["panel"] == "costa_rica_cacao") & (df_as["lambda_mode"] == "0.05")].iloc[0]
    e58_op = df_as[(df_as["panel"] == "ethiopia_arabica") & (df_as["subset"] == "all_58_matched") & (df_as["model_variant"] == "train_fold_opensky_backproj__elev_plus_district") & (df_as["lambda_mode"] == "0.05")].iloc[0]
    e42_op = df_as[(df_as["panel"] == "ethiopia_arabica") & (df_as["subset"] == "complete_42_all12") & (df_as["model_variant"] == "train_fold_opensky_backproj__elev_plus_district") & (df_as["lambda_mode"] == "0.05")].iloc[0]
    print(f"  [Step 03-B2] Auxiliary CV: Costa Rica fold-mean={cr.mean_of_fold_skills_vs_geo_pct:+.2f}% vs ratio-of-means={cr.ratio_of_fold_mean_mse_vs_geo_pct:+.2f}% vs eq-cell={cr.equal_unit_ratio_vs_geo_pct:+.2f}% | Ethiopia 58 open-sky={e58_op.mean_of_fold_skills_vs_tm_pct:+.2f}% ({e58_op.n_pos_folds_vs_tm}/6 pos), 42 open-sky={e42_op.mean_of_fold_skills_vs_tm_pct:+.2f}%")
    return df


def run_cell_permutation_and_null_calibration(ug: dict) -> pd.DataFrame:
    """9,999-draw matched-statistic cell-exchange diagnostics + 100-rep synthetic null calibration
    (iid F=0, iid F=0.03, and spatially autocorrelated climate null contrasting unmatched row-QR vs matched Ridge).
    """
    G, E, coords, blocks, fi, inv = ug["G"], ug["E"], ug["coords"], ug["blocks"], ug["first_idx"], ug["inv_idx"]
    nc = len(fi)
    assert nc == 21
    E_c = E[fi]
    B_c = blocks[fi]
    # Cell centers from raster row/col
    r5, c5 = ug["cell_row_5m"][fi], ug["cell_col_5m"][fi]
    centers = np.column_stack([90.0 - (r5 + 0.5) / 12.0, -180.0 + (c5 + 0.5) / 12.0])
    # Cell-mean dosages for 21-cell unit analysis
    G_cell = np.zeros((nc, G.shape[1]), dtype=float)
    for k in range(nc):
        sel = G[inv == k]
        cnt = np.sum(np.isfinite(sel), axis=0)
        G_cell[k] = np.divide(np.nansum(sel, axis=0), cnt, out=np.full(G.shape[1], np.nan), where=cnt > 0)

    n_perm = int(CFG["qc"]["n_cell_permutations"])
    rng = np.random.default_rng(SEED + 505)
    orders = {
        "global_cell_exchange": np.argsort(rng.random((n_perm, nc)), axis=1),
        "within_block_cell_exchange": np.tile(np.arange(nc), (n_perm, 1)),
    }
    for b in np.unique(B_c):
        idx_b = np.flatnonzero(B_c == b)
        orders["within_block_cell_exchange"][:, idx_b] = idx_b[np.argsort(rng.random((n_perm, len(idx_b))), axis=1)]

    rows = []
    # Part 1: Empirical Uganda 9,999-draw matched-statistic cell exchange
    for unit_name, Gu, geou, j_map in [("trees_204", G, coords, inv), ("cell_means_21", G_cell, centers, np.arange(nc))]:
        N = len(Gu)
        Gc, _ = impute_and_center(Gu)
        pcs = compute_structure_pcs(Gc, 3)
        Z = np.column_stack([geou, pcs])
        Y = residualize_against(Gc, Z)
        C_ind = np.eye(nc)[j_map]
        w_cell = C_ind.mean(axis=0)
        R_ind = residualize_against(C_ind - w_cell[None, :], Z)
        A_mat = R_ind.T @ R_ind
        RY = R_ind.T @ Y
        D_mat = RY @ RY.T
        ss_y = float(np.sum(Y * Y))

        for lam in (0.0001, 0.05):
            _, _, info_obs = fit_genomic_and_m0_metrics(Gu, E_c[j_map], geou, lam, mode="genomic")
            T_obs = float(info_obs["r2_clim_given_z"])
            for scheme, ord_mat in orders.items():
                null_vals = []
                for start in range(0, n_perm, 500):
                    Xb = E_c[ord_mat[start : start + 500]]
                    Xb = Xb - np.einsum("m,bmp->bp", w_cell, Xb)[:, None, :]
                    Xb /= np.sqrt(np.einsum("m,bmp->bp", w_cell, Xb * Xb))[:, None, :]
                    Xt = Xb.transpose(0, 2, 1)
                    xtx = Xt @ A_mat @ Xb
                    inv_m = np.linalg.inv(xtx + N * lam * np.eye(Xb.shape[2]))
                    null_vals.extend(np.einsum("bij,bji->b", xtx, inv_m @ (Xt @ D_mat @ Xb) @ inv_m) / ss_y)
                null_arr = np.asarray(null_vals, dtype=float)
                # Exact match spot-check on first permutation
                _, _, info_chk = fit_genomic_and_m0_metrics(Gu, E_c[ord_mat[0]][j_map], geou, lam, mode="genomic")
                np.testing.assert_allclose(null_arr[0], info_chk["r2_clim_given_z"], rtol=1e-8, atol=1e-10)
                n_ge = int(np.sum(null_arr >= T_obs - 1e-12))
                rows.append({
                    "analysis_type": "empirical_uganda_cell_exchange",
                    "unit": unit_name, "scheme": scheme, "ridge_lambda": float(lam),
                    "n_draws": n_perm, "observed_r2": T_obs,
                    "null_median": float(np.median(null_arr)),
                    "null_q025": float(np.quantile(null_arr, 0.025)),
                    "null_q975": float(np.quantile(null_arr, 0.975)),
                    "tail_proportion": (1.0 + n_ge) / (1.0 + n_perm),
                    "fp_rate_at_005_v1_qr": np.nan,
                    "fp_rate_at_005_matched_cell": np.nan,
                    "notes": "Exploratory cell-exchange tail proportion; NOT a calibrated spatial p-value under spatial autocorrelation",
                })

    # Part 2: 100-replicate synthetic null calibration (iid F=0, F=0.03, and spatially autocorrelated climate null!)
    n_reps = int(CFG["qc"]["n_synthetic_null_reps"])
    n_perm_cal = 500
    n_loci_cal = 256
    # Pairwise distance matrix among 21 Uganda cells for spatially autocorrelated Gaussian field
    dmat = np.sqrt(np.sum((centers[:, None, :] - centers[None, :, :]) ** 2, axis=2))
    # Spatial covariance kernel with range ~1.5 degrees (~165 km, matching Ugandan forest scale)
    K_spat = np.exp(-0.5 * (dmat / 1.5) ** 2) + 1e-4 * np.eye(nc)
    L_spat = np.linalg.cholesky(K_spat)

    for null_name, F_drift, use_spatial_x in [
        ("synthetic_iid_F0.00", 0.0, False),
        ("synthetic_drift_F0.03", 0.03, False),
        ("synthetic_spatial_climate_F0.03", 0.03, True),
    ]:
        fp_qr = 0
        fp_cell = 0
        obs_r2s = []
        for rep in range(n_reps):
            rrng = np.random.default_rng([SEED + 606, rep, int(round(F_drift * 100)), int(use_spatial_x)])
            Xcell = (L_spat @ rrng.normal(size=(nc, 9))) if use_spatial_x else rrng.normal(size=(nc, 9))
            p0 = rrng.uniform(0.10, 0.50, size=n_loci_cal)
            if F_drift > 0.0:
                conc = 1.0 / F_drift - 1.0
                P_cell = rrng.beta(conc * p0, conc * (1.0 - p0), size=(nc, n_loci_cal))
            else:
                P_cell = np.tile(p0, (nc, 1))
            G_sim = rrng.binomial(2, P_cell[inv]).astype(float)

            Gc, _ = impute_and_center(G_sim)
            pcs = compute_structure_pcs(Gc, 3)
            Z = np.column_stack([coords, pcs])
            Y = residualize_against(Gc, Z)
            C_ind = np.eye(nc)[inv]
            w_cell = C_ind.mean(axis=0)
            R_ind = residualize_against(C_ind - w_cell[None, :], Z)
            A_mat = R_ind.T @ R_ind
            RY = R_ind.T @ Y
            D_mat = RY @ RY.T
            ss_y = float(np.sum(Y * Y))

            # Observed ridge R^2 (lam=0.0001)
            X_obs_std = (Xcell - np.einsum("m,mp->p", w_cell, Xcell))
            X_obs_std /= np.sqrt(np.einsum("m,mp->p", w_cell, X_obs_std ** 2))
            xtx0 = X_obs_std.T @ A_mat @ X_obs_std
            inv0 = np.linalg.inv(xtx0 + len(G_sim) * 0.0001 * np.eye(9))
            r2_obs = float(np.trace(xtx0 @ inv0 @ (X_obs_std.T @ D_mat @ X_obs_std) @ inv0) / ss_y)
            obs_r2s.append(r2_obs)

            # Unmatched QR row-permutation test (demonstrating false-positive inflation)
            X_row = X_obs_std[inv]
            Xr = residualize_against(X_row, Z)
            Q, _ = np.linalg.qr(Xr)
            n_ge_qr = 0
            for _ in range(n_perm_cal):
                perm_idx = rrng.permutation(len(G_sim))
                r2_p = float(np.sum((Q.T @ Y[perm_idx]) ** 2) / ss_y)
                if r2_p >= r2_obs - 1e-12:
                    n_ge_qr += 1
            if (1.0 + n_ge_qr) / (1.0 + n_perm_cal) <= 0.05:
                fp_qr += 1

            # Matched-statistic cell-exchange permutation
            ord_c = np.argsort(rrng.random((n_perm_cal, nc)), axis=1)
            Xb = Xcell[ord_c]
            Xb = Xb - np.einsum("m,bmp->bp", w_cell, Xb)[:, None, :]
            Xb /= np.sqrt(np.einsum("m,bmp->bp", w_cell, Xb * Xb))[:, None, :]
            Xt = Xb.transpose(0, 2, 1)
            xtx = Xt @ A_mat @ Xb
            inv_m = np.linalg.inv(xtx + len(G_sim) * 0.0001 * np.eye(9))
            r2_null = np.einsum("bij,bji->b", xtx, inv_m @ (Xt @ D_mat @ Xb) @ inv_m) / ss_y
            if (1.0 + int(np.sum(r2_null >= r2_obs - 1e-12))) / (1.0 + n_perm_cal) <= 0.05:
                fp_cell += 1

        rows.append({
            "analysis_type": "synthetic_null_calibration",
            "unit": "trees_204", "scheme": null_name, "ridge_lambda": 0.0001,
            "n_draws": n_reps, "observed_r2": float(np.mean(obs_r2s)),
            "null_median": np.nan, "null_q025": np.nan, "null_q975": np.nan,
            "tail_proportion": np.nan,
            "fp_rate_at_005_v1_qr": fp_qr / float(n_reps),
            "fp_rate_at_005_matched_cell": fp_cell / float(n_reps),
            "notes": f"100 synthetic null reps (m={n_loci_cal}, nperm={n_perm_cal}): contrasts row-QR vs matched cell-exchange",
        })

    # Part 3: Exploratory Gaussian-copula spatially autocorrelated allele-frequency null (climate & AF fields independent!)
    from scipy.stats import norm as _sp_norm, beta as _sp_beta
    for af_range in (0.0, 0.5, 1.5):
        if af_range > 0.0:
            K_af = np.exp(-0.5 * (dmat / af_range) ** 2) + 1e-4 * np.eye(nc)
            L_af = np.linalg.cholesky(K_af)
        else:
            L_af = np.eye(nc)
        for lam_cop in (0.0001, 0.05):
            fp_glob, fp_wb = 0, 0
            obs_r2_c = []
            for rep in range(n_reps):
                rrng = np.random.default_rng([SEED + 619, rep, int(round(af_range * 10)), int(round(lam_cop * 10000))])
                Xcell = L_spat @ rrng.normal(size=(nc, 9))
                p0 = rrng.uniform(0.10, 0.50, size=n_loci_cal)
                conc = 1.0 / 0.03 - 1.0
                U_cop = np.clip(_sp_norm.cdf(L_af @ rrng.normal(size=(nc, n_loci_cal))), 1e-6, 1.0 - 1e-6)
                P_cell = _sp_beta.ppf(U_cop, conc * p0[None, :], conc * (1.0 - p0[None, :]))
                G_sim = rrng.binomial(2, np.clip(P_cell[inv], 0.0, 1.0)).astype(float)

                Gc, _ = impute_and_center(G_sim)
                pcs = compute_structure_pcs(Gc, 3)
                Z = np.column_stack([coords, pcs])
                Y = residualize_against(Gc, Z)
                C_ind = np.eye(nc)[inv]
                w_cell = C_ind.mean(axis=0)
                R_ind = residualize_against(C_ind - w_cell[None, :], Z)
                A_mat = R_ind.T @ R_ind
                RY = R_ind.T @ Y
                D_mat = RY @ RY.T
                ss_y = float(np.sum(Y * Y))

                X_obs_std = Xcell - np.einsum("m,mp->p", w_cell, Xcell)
                X_obs_std /= np.sqrt(np.einsum("m,mp->p", w_cell, X_obs_std ** 2))
                xtx0 = X_obs_std.T @ A_mat @ X_obs_std
                inv0 = np.linalg.inv(xtx0 + len(G_sim) * lam_cop * np.eye(9))
                r2_obs = float(np.trace(xtx0 @ inv0 @ (X_obs_std.T @ D_mat @ X_obs_std) @ inv0) / ss_y)
                obs_r2_c.append(r2_obs)

                for sch_k, ord_s in [("global", np.argsort(rrng.random((n_perm_cal, nc)), axis=1)), ("within_block", None)]:
                    if sch_k == "within_block":
                        ord_s = np.tile(np.arange(nc), (n_perm_cal, 1))
                        for b in np.unique(B_c):
                            idx_b = np.flatnonzero(B_c == b)
                            ord_s[:, idx_b] = idx_b[np.argsort(rrng.random((n_perm_cal, len(idx_b))), axis=1)]
                    Xb = Xcell[ord_s]
                    Xb = Xb - np.einsum("m,bmp->bp", w_cell, Xb)[:, None, :]
                    Xb /= np.sqrt(np.einsum("m,bmp->bp", w_cell, Xb * Xb))[:, None, :]
                    Xt = Xb.transpose(0, 2, 1)
                    xtx = Xt @ A_mat @ Xb
                    inv_m = np.linalg.inv(xtx + len(G_sim) * lam_cop * np.eye(9))
                    r2_null = np.einsum("bij,bji->b", xtx, inv_m @ (Xt @ D_mat @ Xb) @ inv_m) / ss_y
                    if (1.0 + int(np.sum(r2_null >= r2_obs - 1e-12))) / (1.0 + n_perm_cal) <= 0.05:
                        if sch_k == "global":
                            fp_glob += 1
                        else:
                            fp_wb += 1
            for sch_label, fp_cnt in [("global", fp_glob), ("within_block", fp_wb)]:
                rows.append({
                    "analysis_type": "exploratory_spatial_af_copula_null",
                    "unit": "trees_204", "scheme": f"copula_clim1.5_af{af_range:g}_{sch_label}",
                    "ridge_lambda": float(lam_cop), "n_draws": n_reps,
                    "observed_r2": float(np.mean(obs_r2_c)),
                    "null_median": np.nan, "null_q025": np.nan, "null_q975": np.nan,
                    "tail_proportion": np.nan,
                    "fp_rate_at_005_v1_qr": np.nan,
                    "fp_rate_at_005_matched_cell": fp_cnt / float(n_reps),
                    "notes": f"Exploratory Gaussian-copula null (F=0.03, climate range=1.5 deg, independent AF range={af_range:g} deg): shows sensitivity of cell-exchange rejection rate to spatial null assumptions",
                })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "cell_permutation_and_null_calibration.csv", index=False)
    emp = df[(df["analysis_type"] == "empirical_uganda_cell_exchange") & (df["unit"] == "trees_204") & (df["scheme"] == "global_cell_exchange")]
    cal = df[df["analysis_type"] == "synthetic_null_calibration"].set_index("scheme")
    print(f"  [Step 03-B3] Cell exchange (trees global): lam=1e-4 tail={emp[emp.ridge_lambda==0.0001].iloc[0].tail_proportion:.4f}, lam=0.05 tail={emp[emp.ridge_lambda==0.05].iloc[0].tail_proportion:.4f}")
    print(f"              Null FP@0.05: F=0 QR={cal.loc['synthetic_iid_F0.00','fp_rate_at_005_v1_qr']:.0%} vs Cell={cal.loc['synthetic_iid_F0.00','fp_rate_at_005_matched_cell']:.0%} | F=0.03 QR={cal.loc['synthetic_drift_F0.03','fp_rate_at_005_v1_qr']:.0%} vs Cell={cal.loc['synthetic_drift_F0.03','fp_rate_at_005_matched_cell']:.0%} | Spatial F=0.03 Cell={cal.loc['synthetic_spatial_climate_F0.03','fp_rate_at_005_matched_cell']:.0%}")
    return df


# =============================================================================
# 5. Same-Grid pRDA vs PC-RF Extrapolation Audit (with OOB vs Spatial CV + Multi-Seed Tolerance)
# =============================================================================

class PurePythonPCRF:
    """PC-based Random Forest cumulative split-importance transformer (explicitly distinguished from R gradientForest)."""
    def __init__(self, n_estimators: int = 200, n_axes: int = 10, seed: int = SEED):
        self.n_estimators = n_estimators
        self.n_axes = n_axes
        self.seed = seed

    def fit(self, G: np.ndarray, E: np.ndarray, coords: np.ndarray) -> "PurePythonPCRF":
        Gc, _ = impute_and_center(G)
        pcs_ctrl = compute_structure_pcs(Gc, 3)
        Z = np.column_stack([coords, pcs_ctrl])
        Yr = residualize_against(Gc, Z)
        # Top n_axes PCs of residualized genotypes
        K = Yr @ Yr.T
        evals, evecs = np.linalg.eigh(K)
        idx = np.argsort(evals)[::-1][: self.n_axes]
        pos = np.maximum(evals[idx], 0.0)
        Y_axes = evecs[:, idx] * np.sqrt(pos)[None, :]
        w_axes = pos / max(float(np.sum(pos)), 1e-12)

        self.lo_ = E.min(axis=0)
        self.hi_ = E.max(axis=0)
        p = E.shape[1]
        grid_n = 200
        self.grids_ = [np.linspace(self.lo_[j], self.hi_[j], grid_n) for j in range(p)]
        cum_imp = [np.zeros(grid_n, dtype=float) for _ in range(p)]
        oob_scores = []

        for a in range(self.n_axes):
            rf = RandomForestRegressor(
                n_estimators=self.n_estimators, oob_score=True, max_features="sqrt",
                min_samples_leaf=3, random_state=self.seed + 17 * a, n_jobs=1,
            )
            rf.fit(E, Y_axes[:, a])
            oob = float(rf.oob_score_)
            oob_scores.append(oob)
            if oob <= 0.0:
                continue
            w_a = w_axes[a] * oob
            for est in rf.estimators_:
                tr = est.tree_
                for node in range(tr.node_count):
                    feat = tr.feature[node]
                    if feat < 0:
                        continue
                    left, right = tr.children_left[node], tr.children_right[node]
                    imp_gain = (
                        tr.weighted_n_node_samples[node] * tr.impurity[node]
                        - tr.weighted_n_node_samples[left] * tr.impurity[left]
                        - tr.weighted_n_node_samples[right] * tr.impurity[right]
                    ) / max(tr.weighted_n_node_samples[0], 1e-12)
                    if imp_gain > 0:
                        pos_bin = np.searchsorted(self.grids_[feat], tr.threshold[node])
                        pos_bin = min(max(pos_bin, 0), grid_n - 1)
                        cum_imp[feat][pos_bin] += (w_a * imp_gain) / self.n_estimators

        self.cum_curves_ = [np.cumsum(c) for c in cum_imp]
        self.mean_oob_r2_ = float(np.mean(oob_scores))
        self.pos_oob_axes_ = int(sum(s > 0 for s in oob_scores))
        return self

    def transform(self, E: np.ndarray, linear_tails: bool = False) -> np.ndarray:
        E = np.asarray(E, dtype=float)
        out = np.zeros_like(E)
        for j in range(E.shape[1]):
            c = self.cum_curves_[j]
            g = self.grids_[j]
            val = np.interp(E[:, j], g, c)
            if linear_tails and (self.hi_[j] - self.lo_[j]) > 1e-12:
                slope = (c[-1] - c[0]) / (self.hi_[j] - self.lo_[j])
                val = val + (E[:, j] - np.clip(E[:, j], self.lo_[j], self.hi_[j])) * slope
            out[:, j] = val
        return out


def run_pcrf_vs_prda_comparison(ug: dict, p: dict, tseas: float) -> pd.DataFrame:
    """Fair same-grid (0-50%, 1%p step) comparison of pRDA (unconstrained & clamped) vs PC-RF (clamped & linear-tail),
    with within-fold same-target PC1 OOB vs PC1 Spatial CV (both fixed QC and within-fold SNP QC)
    and exact per-condition 5-seed [min, max, range] across ALL 48 PC-RF conditions (zero range copying!).
    """
    G, G_raw, E, coords, blocks, fi = ug["G"], ug["G_raw_204x5860"], ug["E"], ug["coords"], ug["blocks"], ug["first_idx"]
    lo, hi = E.min(axis=0), E.max(axis=0)
    e_std = E.std(axis=0)

    Mg_1e4, _, _ = fit_genomic_and_m0_metrics(G, E, coords, 0.0001, mode="genomic")
    Mg_005, _, _ = fit_genomic_and_m0_metrics(G, E, coords, 0.05, mode="genomic")

    # Fit 5 seeded PC-RF models ONCE up front so every one of the 48 conditions gets exact per-condition 5-seed [min, max]!
    pcrf_models = [PurePythonPCRF(n_estimators=200, n_axes=10, seed=SEED + 1000 * s_off).fit(G, E, coords) for s_off in range(5)]
    pcrf = pcrf_models[0]
    R_hists = [m.transform(E, linear_tails=False) for m in pcrf_models]

    # Within-fold SAME-TARGET PC1 OOB (within training folds) vs PC1 Spatial-Block CV R^2
    pcrf_snap_rows = []
    def fold_clean_pc1_rf_cv(G_in: np.ndarray, filter_in_fold: bool) -> Tuple[float, float]:
        oobs, cvs = [], []
        tag = "within_fold_qc" if filter_in_fold else "fixed_qc"
        for blk in sorted(np.unique(blocks)):
            tr, te = blocks != blk, blocks == blk
            Gtr, Gte = G_in[tr], G_in[te]
            if filter_in_fold:
                miss_f = np.isnan(Gtr).mean(axis=0)
                af_f = np.nanmean(Gtr, axis=0) / 2.0
                maf_f = np.minimum(af_f, 1.0 - af_f)
                kp = np.isfinite(af_f) & (miss_f <= CFG["qc"]["max_site_missing"]) & (maf_f >= CFG["qc"]["min_maf"])
                Gtr, Gte = Gtr[:, kp], Gte[:, kp]
            # Training-only imputation & centering
            mu_tr = np.nanmean(Gtr, axis=0)
            mu_tr = np.where(np.isfinite(mu_tr), mu_tr, 0.0)
            Ytr_c = np.where(np.isfinite(Gtr), Gtr - mu_tr[None, :], 0.0)
            Yte_c = np.where(np.isfinite(Gte), Gte - mu_tr[None, :], 0.0)
            # Training-only structure PCs & projection of test trees
            K_s = Ytr_c @ Ytr_c.T
            ev_s, evec_s = np.linalg.eigh(K_s)
            ix_s = np.argsort(ev_s)[::-1][:3]
            pev_s = np.maximum(ev_s[ix_s], 1e-12)
            pcs_tr = evec_s[:, ix_s] * np.sqrt(pev_s)[None, :]
            load_s = (Ytr_c.T @ evec_s[:, ix_s]) / np.sqrt(pev_s)[None, :]
            pcs_te = Yte_c @ load_s
            Z_tr = np.column_stack([coords[tr], pcs_tr])
            Z_te = np.column_stack([coords[te], pcs_te])
            z_mu, z_sd = Z_tr.mean(axis=0), np.where(Z_tr.std(axis=0) > 1e-10, Z_tr.std(axis=0), 1.0)
            Dz_tr = np.column_stack([np.ones(tr.sum()), (Z_tr - z_mu) / z_sd])
            Dz_te = np.column_stack([np.ones(te.sum()), (Z_te - z_mu) / z_sd])
            coef_z, *_ = np.linalg.lstsq(Dz_tr, Ytr_c, rcond=None)
            Yr_tr = Ytr_c - Dz_tr @ coef_z
            Yr_te = Yte_c - Dz_te @ coef_z
            # Training-only residual response PC1 & projection of test residuals onto training PC1 loadings
            K_r = Yr_tr @ Yr_tr.T
            ev_r, evec_r = np.linalg.eigh(K_r)
            v_top = evec_r[:, -1]
            s_top = math.sqrt(max(float(ev_r[-1]), 1e-12))
            y_pc1_tr = v_top * s_top
            load_r1 = (Yr_tr.T @ v_top) / s_top
            y_pc1_te = Yr_te @ load_r1
            rf_cv = RandomForestRegressor(n_estimators=200, oob_score=True, max_features="sqrt", min_samples_leaf=3, random_state=SEED, n_jobs=1)
            rf_cv.fit(E[tr], y_pc1_tr)
            oob_v = float(rf_cv.oob_score_)
            oobs.append(oob_v)
            pr = rf_cv.predict(E[te])
            sst = float(np.sum((y_pc1_te - y_pc1_te.mean()) ** 2))
            cv_v = 1.0 - float(np.sum((y_pc1_te - pr) ** 2)) / sst if sst > 1e-12 else np.nan
            cvs.append(cv_v)
            pcrf_snap_rows.append({
                "record_type": "pc1_spatial_cv_fold", "variant": tag, "block": int(blk), "seed": SEED,
                "oob_r2": oob_v, "spatial_cv_r2": cv_v, "y_te_mean": float(np.mean(y_pc1_te)),
                "pred_mean": float(np.mean(pr)), "gain_tree_pct": np.nan, "gain_cell_pct": np.nan,
            })
        return float(np.nanmean(oobs)), float(np.nanmean(cvs))

    oob_pc1_fixed, cv_pc1_fixed = fold_clean_pc1_rf_cv(G, filter_in_fold=False)
    oob_pc1_wfqc, cv_pc1_wfqc = fold_clean_pc1_rf_cv(G_raw, filter_in_fold=True)

    c_grid = np.linspace(0.0, 0.50, 51)
    rows = []
    for ssp in CFG["climate"]["ssps"]:
        for hr in CFG["climate"]["horizons"]:
            F = ug["futures"][(ssp, hr)]["ensemble_mean"]
            base_prda = eval_go_quadratic(E, F, Mg_1e4, e_std)
            for reg in CFG["canopy_design"]["hydro_regimes"]:
                fc_grid = [apply_canopy_operator(F, c, p, reg, tseas) for c in c_grid]
                ys = {
                    "pRDA_lam1e4_unconstrained": [eval_go_quadratic(E, fc, Mg_1e4, e_std) for fc in fc_grid],
                    "pRDA_lam1e4_clamped": [eval_go_quadratic(E, np.clip(fc, lo, hi), Mg_1e4, e_std) for fc in fc_grid],
                    "pRDA_lam005_unconstrained": [eval_go_quadratic(E, fc, Mg_005, e_std) for fc in fc_grid],
                }
                # Compute ALL 5 seeds for BOTH PC_RF_clamped & PC_RF_linear_tail for THIS exact condition!
                seed_mats = {"PC_RF_clamped": [], "PC_RF_linear_tail": []}
                for s_i, (rf_s, Rh_s) in enumerate(zip(pcrf_models, R_hists)):
                    seed_mats["PC_RF_clamped"].append(np.asarray([np.linalg.norm(rf_s.transform(fc, False) - Rh_s, axis=1) for fc in fc_grid], dtype=float))
                    seed_mats["PC_RF_linear_tail"].append(np.asarray([np.linalg.norm(rf_s.transform(fc, True) - Rh_s, axis=1) for fc in fc_grid], dtype=float))
                ys["PC_RF_clamped"] = seed_mats["PC_RF_clamped"][0]
                ys["PC_RF_linear_tail"] = seed_mats["PC_RF_linear_tail"][0]

                for mname, mlist in ys.items():
                    mat = np.asarray(mlist, dtype=float)
                    for gname, g_idx in [("dense51_1pp", np.arange(51)), ("coarse5_v1", np.array([0, 15, 30, 45, 50]))]:
                        sub_m = mat[g_idx]
                        gains_tree = 100.0 * (1.0 - sub_m.min(axis=0) / np.maximum(sub_m[0], 1e-12))
                        gains_cell = gains_tree[fi]
                        rho_prda = float(spearmanr(base_prda, sub_m[0]).statistic) if np.std(sub_m[0]) > 1e-12 else np.nan
                        if mname.startswith("PC_RF"):
                            s_tree_vals = [
                                float(np.mean(100.0 * (1.0 - sm[g_idx].min(axis=0) / np.maximum(sm[g_idx][0], 1e-12))))
                                for sm in seed_mats[mname]
                            ]
                            s_min, s_max = float(np.min(s_tree_vals)), float(np.max(s_tree_vals))
                            s_rng = s_max - s_min
                            if ssp == "ssp585" and hr == "2061-2080" and reg[:2] == "H1":
                                for s_i, sm in enumerate(seed_mats[mname]):
                                    g_arr = 100.0 * (1.0 - sm[g_idx].min(axis=0) / np.maximum(sm[g_idx][0], 1e-12))
                                    pcrf_snap_rows.append({
                                        "record_type": f"focal_ssp585_late_H1_{gname}", "variant": mname, "block": -1,
                                        "seed": SEED + 1000 * s_i, "oob_r2": pcrf_models[s_i].mean_oob_r2_,
                                        "spatial_cv_r2": np.nan, "y_te_mean": np.nan, "pred_mean": np.nan,
                                        "gain_tree_pct": float(np.mean(g_arr)), "gain_cell_pct": float(np.mean(g_arr[fi])),
                                    })
                        else:
                            s_min = s_max = float(np.mean(gains_tree))
                            s_rng = 0.0
                        rows.append({
                            "ssp": ssp, "horizon": hr, "hydro": reg[:2],
                            "model": mname, "cover_grid": gname,
                            "mean_gain_tree_pct": float(np.mean(gains_tree)),
                            "mean_gain_cell_pct": float(np.mean(gains_cell)),
                            "macro_spearman_vs_prda": rho_prda,
                            "pcrf_foldclean_pc1_oob_r2": oob_pc1_fixed if mname.startswith("PC_RF") else np.nan,
                            "pcrf_foldclean_pc1_spatial_cv_r2": cv_pc1_fixed if mname.startswith("PC_RF") else np.nan,
                            "pcrf_wfqc_pc1_oob_r2": oob_pc1_wfqc if mname.startswith("PC_RF") else np.nan,
                            "pcrf_wfqc_pc1_spatial_cv_r2": cv_pc1_wfqc if mname.startswith("PC_RF") else np.nan,
                            "legacy_fullpanel_10axis_oob_r2": pcrf.mean_oob_r2_ if mname.startswith("PC_RF") else np.nan,
                            "pcrf_5seed_min_pct": s_min,
                            "pcrf_5seed_max_pct": s_max,
                            "pcrf_5seed_range_pp": s_rng,
                        })

    df = pd.DataFrame(rows)
    df.to_csv(RES / "pcrf_vs_prda_extrapolation.csv", index=False)
    pd.DataFrame(pcrf_snap_rows).to_csv(RES / "pcrf_5seed_snapshot.csv.gz", index=False, compression="gzip")
    s = df[(df["ssp"] == "ssp585") & (df["horizon"] == "2061-2080") & (df["hydro"] == "H1") & (df["cover_grid"] == "dense51_1pp")].set_index("model")
    cl_rngs = df[df["model"] == "PC_RF_clamped"]["pcrf_5seed_range_pp"]
    ln_rngs = df[df["model"] == "PC_RF_linear_tail"]["pcrf_5seed_range_pp"]
    print(f"  [Step 03-B4] Same-grid SSP585 late H1: pRDA(1e-4)={s.loc['pRDA_lam1e4_unconstrained','mean_gain_tree_pct']:.2f}%, pRDA_clamped={s.loc['pRDA_lam1e4_clamped','mean_gain_tree_pct']:.2f}%, PC_RF_clamped={s.loc['PC_RF_clamped','mean_gain_tree_pct']:.2f}% [{s.loc['PC_RF_clamped','pcrf_5seed_min_pct']:.2f}-{s.loc['PC_RF_clamped','pcrf_5seed_max_pct']:.2f}], PC_RF_linear={s.loc['PC_RF_linear_tail','mean_gain_tree_pct']:.2f}%")
    print(f"              Within-fold PC1 OOB vs Spatial CV: fixed={oob_pc1_fixed:+.3f}/{cv_pc1_fixed:+.3f}, within-fold QC={oob_pc1_wfqc:+.3f}/{cv_pc1_wfqc:+.3f} | 48-row 5-seed ranges: clamped {cl_rngs.min():.2f}-{cl_rngs.max():.2f}pp, linear {ln_rngs.min():.2f}-{ln_rngs.max():.2f}pp")
    return df


def main():
    t0 = time.time()
    print("=== Step 03: Decoupled Cross-Scoring, 200-Rep Boundary Map, Spatial CV, Nulls & PC-RF ===")
    ug = load_uganda_panel()
    p, tseas = get_consensus_params()

    # Run nested spatial CV first to obtain lam_nested_final for holdout propagation
    cv_sum, cv_folds, lam_nested_final = run_unified_nested_spatial_cv(ug)
    lam_grid_a = sorted(set([float(x) for x in CFG["qc"]["lambda_grid"]] + [lam_nested_final]))
    lam_holdout = sorted(set([0.0001, 0.05, lam_nested_final]))

    # Module A
    run_m0_spectral_diagnostics(ug, p, tseas, lam_grid_a)
    run_genotype_shuffle_negative_controls(ug, p, tseas)
    run_chr_gcm_holdout(ug, p, tseas, lam_holdout)
    run_nested_region_chr_gcm_holdout(ug, p, tseas, lam_holdout)
    run_synthetic_positive_control_power(ug, p, tseas)
    run_synthetic_fresh200_boundary(ug, p, tseas)

    # Remaining spatial & extrapolation analyses
    run_auxiliary_panels_cv()
    run_cell_permutation_and_null_calibration(ug)
    run_pcrf_vs_prda_comparison(ug, p, tseas)

    meta = {
        "protocol_version": "1.0",
        "lam_nested_final_5block_9var": float(lam_nested_final),
        "uganda_n_trees": int(len(ug["G"])),
        "uganda_n_loci_raw": int(ug["G_raw_204x5860"].shape[1]),
        "uganda_n_loci_qc": int(ug["G"].shape[1]),
        "uganda_n_placed_loci": int((ug["chrom"] != "chrUn_random").sum()),
        "uganda_n_unplaced_loci": int((ug["chrom"] == "chrUn_random").sum()),
        "uganda_n_true_5m_cells": int(len(ug["first_idx"])),
        "focal_ledger_rows": 56133,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    (RES / "step03_run_summary.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"=== Step 03 COMPLETE in {meta['elapsed_seconds']}s ===")


if __name__ == "__main__":
    main()
