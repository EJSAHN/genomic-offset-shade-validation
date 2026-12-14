#!/usr/bin/env python3
"""Post hoc analytical and simulation analysis of shared ridge rotation without structure PCs.

Screens all 72 equal-weight sums and differences of pairs of standardized bioclimatic
variables under the fixed 204-tree, 21-cell Ugandan Coffea canephora climate design
(SSP5-8.5 ensemble mean, 2061-2080, H1 empirical throughfall, 0-50% cover cap, SNR = 2,
ridge penalty lambda = 0.05, n_pcs = 0), verifies the selected BIO1 + BIO2 direction on
200 fresh independent-seed draws via production functions, and computes the exact
conditional infinite-locus limit M_inf = M_0 + 4 u u^T along with the direction-aligned
mechanism check.

Outputs written to results/:
  - posthoc_nopc_72dir_screen.csv
  - posthoc_nopc_bio1_bio2_draws.csv.gz
  - posthoc_nopc_bio1_bio2_summary.csv
  - posthoc_nopc_conditional_limit.csv
  - posthoc_nopc_limit_cells.csv
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
PROC = BASE / CFG["paths"]["processed_dir"]
RES = BASE / CFG["paths"]["results_dir"]
RES.mkdir(parents=True, exist_ok=True)


def _load_step03():
    spec = importlib.util.spec_from_file_location("step03_mod", BASE / "code" / "03_genomic_value_and_nested_cv.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _std(v: np.ndarray) -> np.ndarray:
    return (v - v.mean(axis=0)) / v.std(axis=0)


def run_72dir_screen_and_fresh_draws(S3) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Screen 72 equal-weight pairwise directions without structure PCs and verify BIO1 + BIO2."""
    cal = pd.read_csv(RES / "empirical_microclimate_parameters.csv").set_index("param_set").loc["consensus_empirical"]
    with np.load(PROC / "uganda_canephora_harmonized.npz") as d:
        cols = np.array([1, 2, 4, 5, 6, 12, 14, 15, 17])
        first_idx = np.unique(d["cell_5m"], return_index=True)[1]
        hist = d["hist_bio"][:, cols - 1].astype(float)
        sd = hist.std(axis=0)
        E_std = (hist - hist.mean(axis=0)) / sd
        fut_keys = [k for k in d.files if k.endswith("ssp585_2061-2080")]
        assert len(fut_keys) == 3 and len(first_idx) == 21 and len(hist) == 204
        F_cells = np.mean([d[k][:, cols - 1] for k in fut_keys], axis=0)[first_idx]
        lat = _std(d["lat"].astype(float))
        lon = _std(d["lon"].astype(float))

    # Linearized H1 shift on 21 cells; verify no floor constraint activates over [0, 0.50].
    xx = (F_cells - hist[first_idx]) / sd
    mx = float(cal["beta_tmax_per_cover"]) * np.clip(
        1.0 + float(cal["alpha_thermal_amp_per_C"]) * (F_cells[:, 3] - float(cal["ref_open_tmax_C"])),
        0.5,
        1.75,
    )
    mn = np.full_like(mx, float(cal["beta_tmin_per_cover"]))
    a = float(cal["gamma_precip_annual_per_cover"])
    b = float(cal["gamma_precip_dry_per_cover"])
    t_slope = float(cal["tseas_rel_slope_per_cover"])
    V = np.column_stack([
        0.5 * (mx + mn),
        mx - mn,
        F_cells[:, 2] * t_slope,
        mx,
        mn,
        -a * F_cells[:, 5],
        -b * F_cells[:, 6],
        max(0.0, b - a) * F_cells[:, 7],
        -b * F_cells[:, 8],
    ])
    assert a > 0 and b > 0 and 1.0 - 0.5 * a > 0.35 and 1.0 - 0.5 * b > 0.15 and 1.0 + 0.5 * t_slope > 0.4
    assert np.all(np.minimum(F_cells, F_cells + 0.5 * V)[:, [1, 2, 7]] > np.array([0.5, 1.0, 1.0]))
    vv = V / sd

    n = len(hist)
    Z = np.column_stack([np.ones(n), lat, lon])
    R = E_std - Z @ np.linalg.lstsq(Z, E_std, rcond=None)[0]
    L = np.linalg.solve(R.T @ R + 0.05 * n * np.eye(len(cols)), R.T)
    M0 = L @ L.T

    def choose(M: np.ndarray) -> np.ndarray:
        return np.clip(-((xx @ M) * vv).sum(axis=1) / ((vv @ M) * vv).sum(axis=1), 0.0, 0.5)

    def loss(c: np.ndarray, M: np.ndarray) -> np.ndarray:
        z = xx + vv * c[:, None]
        return np.sqrt(np.maximum(0.0, ((z @ M) * z).sum(axis=1)))

    def gain(c: np.ndarray, M: np.ndarray) -> np.ndarray:
        base = loss(np.zeros(len(c)), M)
        assert np.all(base > 1e-10)
        rel = loss(c, M)
        return np.array([1.0 - (rel / base).mean(), 1.0 - rel.sum() / base.sum()]) * 100.0

    c_m0 = choose(M0)
    w_th = np.array([0.6, 0.0, 0.0, 1.0, 0.0, 0.0, -0.3, 0.0, 0.0])
    w_th /= np.linalg.norm(w_th)
    e_top = np.linalg.eigh(M0)[1][:, -1]
    w_proj = w_th - (e_top @ w_th) * e_top
    w_proj /= np.linalg.norm(w_proj)

    designs: dict[str, np.ndarray] = {"thermal": w_th, "projected_005": w_proj}
    for i, k in enumerate(cols):
        for j in range(i + 1, len(cols)):
            for sign in (1, -1):
                name = f"BIO{k}{'+' if sign > 0 else '-'}BIO{cols[j]}"
                designs[name] = (np.eye(len(cols))[i] + sign * np.eye(len(cols))[j]) / np.sqrt(2.0)

    screen_rows = []
    for rep in range(200):
        rng = np.random.default_rng([180403, 5449, rep])
        ge = rng.normal(0.0, 0.25, size=500)
        effects = rng.normal(0.0, 2.0, size=500)
        noise = rng.normal(size=(n, 500))
        for name, direction in designs.items():
            y = lat[:, None] * ge + _std(E_std @ direction)[:, None] * effects + noise
            B = L @ y
            tr, te = np.hsplit(B, 2)
            ct = choose(tr @ tr.T)
            judge = te @ te.T
            oracle = np.outer(direction, direction)
            G_t = gain(ct, oracle)
            C_t = gain(c_m0, oracle)
            S_d = gain(ct, judge) - gain(c_m0, judge)
            T_d = G_t - C_t
            screen_rows.append([
                name, rep + 1, S_d[0], T_d[0], S_d[1], T_d[1],
                G_t[0], C_t[0], float(np.min(np.abs(xx @ direction))),
                float(S_d[0] > 1e-6 and T_d[0] < -1e-6),
            ])

    df_draws = pd.DataFrame(
        screen_rows,
        columns=[
            "design", "rep", "split", "target", "split_ratio", "target_ratio",
            "true_noPC", "true_M0", "min0", "reversal",
        ],
    )

    # Cross-check reference control rows against existing synthetic_fresh200_draws.csv.gz.
    base_draws_path = RES / "synthetic_fresh200_draws.csv.gz"
    if base_draws_path.exists():
        b_draws = pd.read_csv(base_draws_path).query('fraction == 1 and design != "neutral_independent"')
        merged = df_draws.merge(b_draws, on=["design", "rep"], validate="one_to_one")
        assert len(merged) == 400
        for key in ("true_noPC", "true_M0"):
            gap = float(np.max(np.abs(merged[f"{key}_x"] - merged[f"{key}_y"])))
            assert gap < 1e-8, f"Screen vs base draws discrepancy on {key}: {gap}"

    df_screen = df_draws.groupby("design", sort=False).mean(numeric_only=True).drop(columns=["rep"]).reset_index()
    rev_counts = df_draws.groupby("design")["reversal"].sum().astype(int)
    df_screen["reversal_count"] = df_screen["design"].map(rev_counts)
    df_screen["is_pairwise_candidate"] = ~df_screen["design"].isin(["thermal", "projected_005"])
    cand = df_screen[df_screen["is_pairwise_candidate"]]
    assert len(cand) == 72
    n_both_rev = int(((cand["split"] > 0) & (cand["target"] < 0) & (cand["split_ratio"] > 0) & (cand["target_ratio"] < 0)).sum())
    assert n_both_rev == 12, f"Expected 12 reversing pairwise directions, got {n_both_rev}"
    df_screen.to_csv(RES / "posthoc_nopc_72dir_screen.csv", index=False)

    # Dedicated production-path check on BIO1 + BIO2 across screening (180403) and fresh (180404) seed sequences.
    ug = S3.load_uganda_panel()
    p_cons, tseas = S3.get_consensus_params()
    E_raw = ug["E"]
    coords = ug["coords"]
    ind = ug["first_idx"]
    h_raw = E_raw[ind]
    F_raw = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"][ind]
    M0_prod, sd_prod, _ = S3.fit_genomic_and_m0_metrics(None, E_raw, coords, 0.05, mode="m0_no_genotypes")
    axis = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]) / np.sqrt(2.0)
    target_mat = np.outer(axis, axis)
    sig_s = _std(_std(E_raw) @ axis)

    def opt_prod(M_mat: np.ndarray) -> np.ndarray:
        return S3.piecewise_exact_canopy_opt(h_raw, F_raw, M_mat, sd_prod, p_cons, "H1_empirical_throughfall", tseas, 0.50)["c_star"]

    def gain_prod(M_mat: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
        x_c = S3.apply_canopy_operator(F_raw, c_vec, p_cons, "H1_empirical_throughfall", tseas)
        y_c = S3.eval_go_quadratic(h_raw, x_c, M_mat, sd_prod)
        b_c = S3.eval_go_quadratic(h_raw, F_raw, M_mat, sd_prod)
        return 100.0 * np.array([1.0 - float(np.mean(y_c / b_c)), 1.0 - float(np.sum(y_c) / np.sum(b_c))])

    cm_prod = opt_prod(M0_prod)
    ct_prod = opt_prod(target_mat)
    assert int(np.sum((ct_prod > 0.0) & (ct_prod < 0.5))) == 21

    prod_rows = []
    for seq_label, seq_id in [("screening_draws", 180403), ("additional_draws", 180404)]:
        for rep in range(200):
            rng = np.random.default_rng([seq_id, 5449, rep])
            Y = _std(coords[:, [0]]) @ rng.normal(0.0, 0.25, (1, 500)) + sig_s[:, None] @ rng.normal(0.0, 2.0, (1, 500)) + rng.normal(0.0, 1.0, (len(E_raw), 500))
            M_tr, M_te = (S3.fit_genomic_and_m0_metrics(g_half, E_raw, coords, 0.05, n_pcs=0)[0] for g_half in np.hsplit(Y, 2))
            c_g = opt_prod(M_tr)
            S_g = gain_prod(M_te, c_g) - gain_prod(M_te, cm_prod)
            A_g = gain_prod(target_mat, c_g)
            B_g = gain_prod(target_mat, cm_prod)
            T_g = A_g - B_g
            prod_rows.append([
                seq_label, seq_id, rep + 1,
                S_g[0], T_g[0], S_g[1], T_g[1], A_g[0], B_g[0],
                int((S_g[0] > 1e-6) and (T_g[0] < -1e-6)),
                int((S_g[1] > 1e-6) and (T_g[1] < -1e-6)),
            ])

    df_pair = pd.DataFrame(
        prod_rows,
        columns=[
            "draw_set", "seed_seq", "rep",
            "split_delta_pp", "target_delta_pp", "split_ratio_delta_pp", "target_ratio_delta_pp",
            "target_genomic_pct", "target_m0_pct", "reversal_equal_cell", "reversal_ratio_sum",
        ],
    )
    ref_b12 = df_draws[df_draws["design"] == "BIO1+BIO2"]
    gap_b12 = float(np.max(np.abs(
        df_pair[df_pair["seed_seq"] == 180403][["split_delta_pp", "target_delta_pp", "split_ratio_delta_pp", "target_ratio_delta_pp", "target_genomic_pct", "target_m0_pct"]].values
        - ref_b12[["split", "target", "split_ratio", "target_ratio", "true_noPC", "true_M0"]].values
    )))
    assert gap_b12 < 1e-8, f"BIO1+BIO2 production vs direct screen discrepancy: {gap_b12}"
    df_pair.to_csv(RES / "posthoc_nopc_bio1_bio2_draws.csv.gz", index=False, compression="gzip")

    sum_rows = []
    for draw_set, sub in df_pair.groupby("draw_set", sort=False):
        sum_rows.append({
            "draw_set": draw_set,
            "seed_seq": int(sub["seed_seq"].iloc[0]),
            "n_draws": int(len(sub)),
            "target_opt_min_pct": float(100.0 * ct_prod.min()),
            "target_opt_max_pct": float(100.0 * ct_prod.max()),
            "target_opt_mean_pct": float(100.0 * ct_prod.mean()),
            "split_delta_mean_pp": float(sub["split_delta_pp"].mean()),
            "split_delta_mcse_pp": float(sub["split_delta_pp"].sem()),
            "target_delta_mean_pp": float(sub["target_delta_pp"].mean()),
            "target_delta_mcse_pp": float(sub["target_delta_pp"].sem()),
            "split_ratio_delta_mean_pp": float(sub["split_ratio_delta_pp"].mean()),
            "target_ratio_delta_mean_pp": float(sub["target_ratio_delta_pp"].mean()),
            "target_genomic_mean_pct": float(sub["target_genomic_pct"].mean()),
            "target_m0_mean_pct": float(sub["target_m0_pct"].mean()),
            "reversal_equal_cell_count": int(sub["reversal_equal_cell"].sum()),
            "reversal_ratio_sum_count": int(sub["reversal_ratio_sum"].sum()),
        })
    df_pair_sum = pd.DataFrame(sum_rows)
    df_pair_sum.to_csv(RES / "posthoc_nopc_bio1_bio2_summary.csv", index=False)
    return df_screen, df_pair, df_pair_sum


def run_conditional_infinite_locus_limit(S3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact conditional limit M_inf = M_0 + 4 u u^T and cross-check via SVD and production factorization."""
    cal = pd.read_csv(RES / "empirical_microclimate_parameters.csv").set_index("param_set").loc["consensus_empirical"]
    par = lambda k: float(cal[k])

    idx = np.array([1, 2, 4, 5, 6, 12, 14, 15, 17]) - 1
    with np.load(PROC / "uganda_canephora_harmonized.npz") as d:
        first_idx = np.unique(d["cell_5m"], return_index=True)[1]
        H = d["hist_bio"][:, idx].astype(float)
        Z = np.column_stack([np.ones(len(H)), _std(d["lat"].astype(float)), _std(d["lon"].astype(float))])
        fs = [d[k][:, idx] for k in d.files if k.endswith("ssp585_2061-2080")]
        assert len(fs) == 3 and len(first_idx) == 21 and len(H) == 204
        F = np.mean(fs, axis=0)[first_idx]

    hi = par("beta_tmax_per_cover") * np.clip(
        1.0 + par("alpha_thermal_amp_per_C") * (F[:, 3] - par("ref_open_tmax_C")), 0.5, 1.75
    )
    lo = np.full_like(hi, par("beta_tmin_per_cover"))
    a, b, t_s = par("gamma_precip_annual_per_cover"), par("gamma_precip_dry_per_cover"), par("tseas_rel_slope_per_cover")
    V = np.column_stack([0.5 * (hi + lo), hi - lo, t_s * F[:, 2], hi, lo, -a * F[:, 5], -b * F[:, 6], max(0.0, b - a) * F[:, 7], -b * F[:, 8]])
    assert a > 0 and b > 0 and 1.0 - 0.5 * a > 0.35 and 1.0 - 0.5 * b > 0.15 and 1.0 + 0.5 * t_s > 0.4
    assert np.all(np.minimum(F, F + 0.5 * V)[:, [1, 2, 7]] > np.array([0.5, 1.0, 1.0]))

    x = (F - H[first_idx]) / H.std(axis=0)
    v = V / H.std(axis=0)
    X = _std(H)
    n, k = X.shape
    w = np.eye(k)[:2].sum(axis=0) / np.sqrt(2.0)
    s = _std(X @ w)
    T_mat = np.outer(w, w)
    R = X - Z @ np.linalg.lstsq(Z, X, rcond=None)[0]
    assert np.linalg.matrix_rank(R) == k == 9
    U_svd, d_svd, Vt_svd = np.linalg.svd(R, full_matrices=False)

    def angle_deg(u_vec: np.ndarray) -> float:
        return float(np.degrees(np.arctan2(np.linalg.norm(u_vec - w * (w @ u_vec)), w @ u_vec)))

    def choose(A_mat: np.ndarray) -> np.ndarray:
        denom = np.sum((v @ A_mat) * v, axis=1)
        assert np.all(denom > 0)
        return np.clip(-np.sum((x @ A_mat) * v, axis=1) / denom, 0.0, 0.5)

    def loss(A_mat: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
        delta = x + v * c_vec[:, None]
        if A_mat is T_mat:
            return np.abs(delta @ w)
        return np.sqrt(np.sum((delta @ A_mat) * delta, axis=1))

    def reductions(A_mat: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
        base = loss(A_mat, np.zeros(len(first_idx)))
        assert np.all(base > 1e-10)
        y_val = loss(A_mat, c_vec)
        return 100.0 * np.array([1.0 - float(np.mean(y_val / base)), 1.0 - float(np.sum(y_val) / np.sum(base))])

    def n_interior(c_vec: np.ndarray) -> int:
        return int(np.sum((c_vec > 0.0) & (c_vec < 0.5)))

    ct = choose(T_mat)
    assert n_interior(ct) == 21

    lim_rows = []
    for lam in (0.05, 0.005, 0.0001, 0.0):
        L = np.linalg.solve(R.T @ R + n * lam * np.eye(k), R.T)
        assert float(np.max(np.abs(L @ Z))) < 1e-9
        u = L @ s
        if lam == 0.0:
            np.testing.assert_allclose(u, w / np.std(X @ w), atol=1e-10)
        M0 = L @ L.T
        M_inf = M0 + 4.0 * np.outer(u, u)

        # Independent SVD + conditional covariance cross-check.
        L_svd = (Vt_svd.T * (d_svd / (d_svd * d_svd + n * lam))) @ U_svd.T
        cov_y = np.eye(n) + 4.0 * np.outer(s, s) + (0.25 ** 2) * np.outer(Z[:, 1], Z[:, 1])
        M_check = L_svd @ cov_y @ L_svd.T
        np.testing.assert_allclose(M_inf, M_check, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(choose(M_inf), choose(M_check), atol=1e-10, rtol=1e-10)

        cm = choose(M0)
        cases = [("limit", u)]
        if lam == 0.05:
            cases.append(("oracle_direction_only", np.linalg.norm(u) * w))
        for case, q_vec in cases:
            judge = M0 + 4.0 * np.outer(q_vec, q_vec)
            cg = choose(judge)
            a1, a0 = reductions(judge, cg), reductions(judge, cm)
            b1, b0 = reductions(T_mat, cg), reductions(T_mat, cm)
            wins = int(np.sum(loss(judge, cg) < loss(judge, cm) - 1e-10))
            losses = int(np.sum(loss(T_mat, cg) > loss(T_mat, cm) + 1e-10))
            assert wins == 21
            if case == "oracle_direction_only" or lam == 0.0:
                assert losses == 0
            if case == "limit" and lam == 0.05:
                assert losses == n_interior(cg) == n_interior(cm) == 21
                assert np.all(cg < cm)
            lim_rows.append({
                "case": case,
                "lambda_value": float(lam),
                "angle_deg": angle_deg(q_vec),
                "signal_norm": float(np.linalg.norm(q_vec)),
                "c_genomic_pct": float(100.0 * cg.mean()),
                "c_M0_pct": float(100.0 * cm.mean()),
                "c_target_pct": float(100.0 * ct.mean()),
                "n_interior_genomic": n_interior(cg),
                "n_interior_M0": n_interior(cm),
                "n_interior_target": n_interior(ct),
                "split_genomic_pct": float(a1[0]),
                "split_M0_pct": float(a0[0]),
                "split_delta_pp": float(a1[0] - a0[0]),
                "target_genomic_pct": float(b1[0]),
                "target_M0_pct": float(b0[0]),
                "target_delta_pp": float(b1[0] - b0[0]),
                "split_delta_ratio_pp": float(a1[1] - a0[1]),
                "target_delta_ratio_pp": float(b1[1] - b0[1]),
                "n_split_win": wins,
                "n_target_loss": losses,
            })

    df_lim = pd.DataFrame(lim_rows)
    df_lim.to_csv(RES / "posthoc_nopc_conditional_limit.csv", index=False)

    # Cross-check against production piecewise optimizer & square-root covariance factorization.
    ug = S3.load_uganda_panel()
    p_cons, tseas = S3.get_consensus_params()
    E_raw, coords, ii = ug["E"], ug["coords"], ug["first_idx"]
    h_raw = E_raw[ii]
    F_raw = ug["futures"][("ssp585", "2061-2080")]["ensemble_mean"][ii]
    M0_p, sd_p, _ = S3.fit_genomic_and_m0_metrics(None, E_raw, coords, 0.05, mode="m0_no_genotypes")
    B_fac = np.column_stack([np.eye(n), 2.0 * s, 0.25 * _std(coords[:, 0])])
    M_p = S3.fit_genomic_and_m0_metrics(B_fac, E_raw, coords, 0.05, n_pcs=0)[0] * B_fac.shape[1]
    Q_res = M_p - M0_p
    evals, evecs = np.linalg.eigh(Q_res)
    assert float(np.max(np.abs(evals[:-1]))) < 1e-10 and float(evals[-1]) > 0.0
    ang_p = float(np.rad2deg(np.arccos(abs(float(evecs[:, -1] @ w)))))
    Ma_p = M0_p + float(evals[-1]) * T_mat

    opt_fn = lambda G_m: S3.piecewise_exact_canopy_opt(h_raw, F_raw, G_m, sd_p, p_cons, "H1_empirical_throughfall", tseas, 0.50)["c_star"]

    def gain_cells(G_m: np.ndarray, c_v: np.ndarray) -> np.ndarray:
        xc = S3.apply_canopy_operator(F_raw, c_v, p_cons, "H1_empirical_throughfall", tseas)
        yc = S3.eval_go_quadratic(h_raw, xc, G_m, sd_p)
        bc = S3.eval_go_quadratic(h_raw, F_raw, G_m, sd_p)
        return 100.0 * (1.0 - yc / bc)

    ca, cb, cc, cd = map(opt_fn, [M_p, M0_p, T_mat, Ma_p])
    df_cells = pd.DataFrame({
        "input_order": np.arange(1, 22),
        "cover_limit": ca * 100.0,
        "cover_M0": cb * 100.0,
        "cover_target": cc * 100.0,
        "cover_aligned": cd * 100.0,
        "split_delta_pp": gain_cells(M_p, ca) - gain_cells(M_p, cb),
        "target_delta_pp": gain_cells(T_mat, ca) - gain_cells(T_mat, cb),
        "aligned_split_delta_pp": gain_cells(Ma_p, cd) - gain_cells(Ma_p, cb),
        "aligned_target_delta_pp": gain_cells(T_mat, cd) - gain_cells(T_mat, cb),
    }).sort_values("cover_target", ignore_index=True)

    assert (df_cells["split_delta_pp"] > 0).all() and (df_cells["target_delta_pp"] < 0).all()
    assert (df_cells["aligned_target_delta_pp"] >= -1e-9).all()
    assert (df_cells.filter(regex="^cover_").min() > 0).all() and (df_cells.filter(regex="^cover_").max() < 50).all()
    means = df_cells.mean(numeric_only=True)
    for row_idx, pref in enumerate(["", "aligned_"]):
        for fld in ("split_delta_pp", "target_delta_pp"):
            np.testing.assert_allclose(means[pref + fld], df_lim.iloc[row_idx][fld], atol=1e-8, rtol=0)
    np.testing.assert_allclose(ang_p, df_lim.iloc[0]["angle_deg"], atol=1e-9, rtol=0)
    df_cells.to_csv(RES / "posthoc_nopc_limit_cells.csv", index=False)
    return df_lim, df_cells


def main() -> None:
    S3 = _load_step03()
    df_screen, _, df_pair_sum = run_72dir_screen_and_fresh_draws(S3)
    df_lim, df_cells = run_conditional_infinite_locus_limit(S3)
    cand = df_screen[df_screen["is_pairwise_candidate"]]
    n_rev = int(((cand["split"] > 0) & (cand["target"] < 0) & (cand["split_ratio"] > 0) & (cand["target_ratio"] < 0)).sum())
    r_add = df_pair_sum[df_pair_sum["draw_set"] == "additional_draws"].iloc[0]
    r_lim = df_lim[(df_lim["case"] == "limit") & np.isclose(df_lim["lambda_value"], 0.05)].iloc[0]
    r_ali = df_lim[df_lim["case"] == "oracle_direction_only"].iloc[0]
    print(f"72-direction screen: {n_rev}/72 reversing directions under both aggregations")
    print(f"BIO1+BIO2 fresh 200 draws: split {r_add['split_delta_mean_pp']:+.2f} pp, target {r_add['target_delta_mean_pp']:+.2f} pp ({int(r_add['reversal_equal_cell_count'])}/200 reversals)")
    print(f"Conditional limit (lambda=0.05, angle={r_lim['angle_deg']:.2f} deg): split {r_lim['split_delta_pp']:+.2f} pp, target {r_lim['target_delta_pp']:+.2f} pp ({int(r_lim['n_target_loss'])}/21 cell reversals)")
    print(f"Direction aligned (0 deg): split {r_ali['split_delta_pp']:+.2f} pp, target {r_ali['target_delta_pp']:+.2f} pp ({int(r_ali['n_target_loss'])}/21 cell reversals)")
    print(f"Cell-level table written: {len(df_cells)} rows")


if __name__ == "__main__":
    main()
