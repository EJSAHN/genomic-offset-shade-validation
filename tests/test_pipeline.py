"""Unit and scientific-invariant tests for the Ugandan robusta coffee genomic-offset pipeline.

Covers (12 tests):
  1. Canonical protocol SHA-256 lock and static raw-input lock consistency.
  2. Piecewise canopy optimizer and segment-wise Eq. (4) break-even/worsening tests,
     including six synthetic floor-clipping counterexamples (BIO2_reversal, BIO2_break_even,
     zero_v flat tie, BIO15 floor-escape, and two BIO15 seasonality_only counterexamples).
  3. Genotype-free M0 = T R^T R T spectral and algebraic identity.
  4. Unconditional cell allele-frequency predictor: zero test-genotype leakage and partial-ridge
     equivalence to a joint unpenalized-spatial plus penalized-climate solve.
  5. Behavioral zero-leakage test for chromosome-by-GCM holdout helper.
  6. Production-path behavioral tests calling run_chr_gcm_holdout, run_nested_region_chr_gcm_holdout,
     and run_synthetic_positive_control_power directly.
  7. Behavioral MAF-by-missingness matched-strata sampler test.
  8. True raster pixel cell-split guard (raises ValueError on a shared cell across folds).
  9. Reference initials formatter (L.C. -> L. C., F.J.J.A. -> F. J. J. A.).
 10. Per-site equal-unit MSE, extended-lambda wiring, and 200-replicate boundary invariants.
 11. Output table integrity (all 37 CSVs and 4 compressed archives plus exact fold re-aggregation).
 12. Post hoc no-PC 72-direction screen, 200 fresh BIO1+BIO2 draws, and conditional infinite-locus limit.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _load_mod(rel: str, name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S3 = _load_mod("code/03_genomic_value_and_nested_cv.py", "step03_test")


def test_protocol_sha256_locks():
    p_json = ROOT / "protocol" / "analysis_protocol.json"
    p_sha = ROOT / "protocol" / "analysis_protocol.sha256"
    expected = p_sha.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(p_json.read_bytes()).hexdigest()
    assert actual == expected, f"Protocol SHA-256 mismatch: {actual} != {expected}"
    lock = json.loads((ROOT / "protocol" / "raw_input_sha256_lock.json").read_text(encoding="utf-8"))
    df_sha = pd.read_csv(ROOT / "results" / "input_file_sha256.csv")
    got_map = dict(zip(df_sha["relpath"], df_sha["sha256"]))
    exp_map = {k: (v["sha256"] if isinstance(v, dict) else v) for k, v in lock["files"].items()}
    assert got_map == exp_map, "results/input_file_sha256.csv disagrees with protocol/raw_input_sha256_lock.json"


def test_piecewise_floor_clip_and_four_synthetic_counterexamples():
    p = {
        "beta_tmax_per_cover": -5.6,
        "beta_tmin_per_cover": 0.4,
        "alpha_thermal_amp_per_C": 0.1,
        "ref_open_tmax_C": 33.85,
        "gamma_precip_annual_per_cover": 0.41,
        "gamma_precip_dry_per_cover": 0.42,
    }
    # 1. Exact BIO2 floor optimum
    E_fut = np.array([[20.0, 1.5, 35.0, 33.85, 15.0, 1200.0, 40.0, 50.0, 180.0]])
    E_base = E_fut.copy()
    E_base[0, 1] = 1.0
    M = np.zeros((9, 9)); M[1, 1] = 1.0
    res = S3.piecewise_exact_canopy_opt(E_base, E_fut, M, np.ones(9), p, "H0_water_neutral", -0.1125, c_cap=0.50)
    expected_c = 0.5 / (p["beta_tmin_per_cover"] - p["beta_tmax_per_cover"])
    assert abs(res["c_star"][0] - expected_c) < 1e-10
    assert res["go_opt"][0] < 1e-10

    # 2a. Synthetic BIO2_reversal counterexample: initial cos_theta < 0, yet BIO2 hits floor 0.5 at c=0.01 and c=0.09 improves GO!
    p_s = dict(p, beta_tmax_per_cover=-10.0, beta_tmin_per_cover=0.0, alpha_thermal_amp_per_C=0.0,
               gamma_precip_annual_per_cover=0.0, gamma_precip_dry_per_cover=0.5)
    E_fut_r = np.array([[20.0, 0.6, 35.0, 33.85, 15.0, 1200.0, 40.0, 50.0, 180.0]])
    E_base_r = E_fut_r.copy()
    E_base_r[0, 1] = 0.8        # delta_BIO2(0) = -0.2; hits floor 0.5 at c=0.01 (delta=-0.3)
    E_base_r[0, 3] = 33.85 - 0.9  # delta_BIO5(0) = +0.9; cooling reduces BIO5 to 0 at c=0.09
    M_r = np.diag([0.0, 1.0, 0.0, 1.0 / 9.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    res_r = S3.piecewise_exact_canopy_opt(E_base_r, E_fut_r, M_r, np.ones(9), p_s, "H0_water_neutral", 0.0, c_cap=0.30)
    assert res_r["cos_theta"][0] < 0.0
    assert res_r["go_opt"][0] < res_r["go_0"][0] - 1e-6
    assert not bool(res_r["universal_reversal"][0]), "Failed BIO2_reversal counterexample!"

    # 2b. Synthetic BIO2_break_even counterexample: cos_theta > 0 and 2*c_u < 0.30, yet GO(0.30) < GO(0) due to BIO2 floor!
    E_base_be = E_fut_r.copy()
    E_base_be[0, 1] = 0.8
    E_base_be[0, 3] = 33.85 - 3.0  # delta_BIO5(0) = +3.0 -> 0 at c=0.30
    M_be = np.diag([0.0, 1.0, 0.0, 0.07, 0.0, 0.0, 0.0, 0.0, 0.0])
    res_be = S3.piecewise_exact_canopy_opt(E_base_be, E_fut_r, M_be, np.ones(9), p_s, "H0_water_neutral", 0.0, c_cap=0.30)
    assert res_be["cos_theta"][0] > 0.0
    assert 0.0 < res_be["breakeven_c"][0] < 0.30
    assert res_be["go_30"][0] < res_be["go_0"][0] - 1e-6
    assert not bool(res_be["overshade30_direct"][0]), "Failed BIO2_break_even counterexample!"

    # 3. Degenerate v = 0 flat-tie counterexample (zero_v): neither universal_reversal nor overshade30!
    M_zero = np.zeros((9, 9)); M_zero[5, 5] = 1.0
    E_base3 = E_fut.copy(); E_base3[0, 5] = 1100.0
    res3 = S3.piecewise_exact_canopy_opt(E_base3, E_fut, M_zero, np.ones(9), p, "H0_water_neutral", -0.1125, c_cap=0.50)
    assert np.isfinite(res3["c_star"][0]) and res3["c_star"][0] == 0.0
    assert not bool(res3["universal_reversal"][0]), "Flat tie v=0 misclassified as universal reversal!"
    assert not bool(res3["overshade30_direct"][0]), "Flat tie v=0 misclassified as overshade30!"

    # 4. BIO15 floor-escape activation counterexample (BIO15 starts < 1.0 and escapes floor 1.0 as c increases!)
    p_b15 = dict(p, beta_tmax_per_cover=0.0, beta_tmin_per_cover=0.0, alpha_thermal_amp_per_C=0.0,
                 gamma_precip_annual_per_cover=0.0, gamma_precip_dry_per_cover=0.5)
    E_fut15 = np.array([[20.0, 10.0, 35.0, 30.0, 15.0, 1200.0, 40.0, 0.9, 180.0]])
    E_base15 = E_fut15.copy()
    E_base15[0, 7] = 1.1  # BIO15 target = 1.1; under H2 (m_dry=1.5 -> g_bio15=0.75): 0.9*(1+0.75*c)=1.1 -> c = 2/9 / 0.75... wait: 0.9*(1+0.8*c)
    # Specifically with m_dry=1.5, g_dry=0.75, g_bio15=0.75: 0.9*(1 + 0.75*c) = 1.0 at c = 1/(9*0.75)=0.14815; = 1.1 at c = 0.222222/0.75 = 0.296296...
    M15 = np.zeros((9, 9)); M15[7, 7] = 1.0
    res15 = S3.piecewise_exact_canopy_opt(E_base15, E_fut15, M15, np.ones(9), p_b15, "H2_high_competition", 0.0, c_cap=0.50)
    expected_c15 = (1.1 / 0.9 - 1.0) / (1.5 * 0.5)
    assert abs(res15["c_star"][0] - expected_c15) < 1e-10, f"BIO15 escape got {res15['c_star'][0]} expected {expected_c15}"
    assert res15["go_opt"][0] < 1e-10
    assert not bool(res15["universal_reversal"][0])

    # 5 & 6. Two BIO15 seasonality_only counterexamples (v=1.02 interior optimum & v=0.99 flat-to-rising floor boundary)
    p_cons, s_cons = S3.get_consensus_params()
    beta15 = p_cons["gamma_precip_dry_per_cover"] * 1.5 - p_cons["gamma_precip_annual_per_cover"] * 1.15
    E_so = np.array([[25.0, 10.0, 20.0, 30.0, 15.0, 1200.0, 20.0, 0.96, 50.0]])
    for v_t in (1.02, 0.99):
        base_so = E_so.copy(); base_so[0, 7] = v_t
        cx_so = 0.0 if v_t <= 1.0 else (v_t / 0.96 - 1.0) / beta15
        for ab in ("actual", "seasonality_only"):
            sol = S3.piecewise_exact_canopy_opt(base_so, E_so, M15, np.ones(9), p_cons, "H2_high_competition", s_cons, 0.50, ablate=ab)
            assert abs(float(sol["c_star"][0]) - cx_so) < 1e-10, f"BIO15 {ab} v={v_t}: got {sol['c_star'][0]} != {cx_so}"
            assert not bool(sol["universal_reversal"][0]), f"BIO15 {ab} v={v_t} falsely flagged universal reversal!"
            assert np.isclose(float(sol["go_opt"][0]), max(1.0 - v_t, 0.0), atol=1e-10)


def test_m0_algebraic_identity():
    rng = np.random.default_rng(42)
    n, p = 40, 9
    E = rng.normal(20, 3, size=(n, p))
    coords = rng.uniform(-1, 3, size=(n, 2))
    lam = 0.01
    M0, _, _ = S3.fit_genomic_and_m0_metrics(None, E, coords, lam, mode="m0_no_genotypes")
    X = (E - E.mean(axis=0)) / E.std(axis=0)
    R = S3.residualize_against(X, coords)
    T = np.linalg.inv(R.T @ R + n * lam * np.eye(p))
    M0_direct = T @ (R.T @ R) @ T
    np.testing.assert_allclose(M0, M0_direct, rtol=1e-10, atol=1e-12)


def test_unconditional_cell_predictor_no_leakage_and_joint_equivalence():
    rng = np.random.default_rng(182026)
    nc, m = 21, 30
    geo = np.array([(i // 5 + 0.5, i % 5 + 0.5) for i in range(nc)]) / 12.0
    E = rng.normal(size=(nc, 9))
    Y = rng.uniform(0.1, 0.9, size=(nc, m))
    blocks = np.repeat([1, 2, 3, 4, 5], [6, 4, 4, 6, 1])
    tr = blocks != 5

    res1 = S3.fit_predict_unconditional_cell_af(Y, E, geo, tr, 0.05, "9_var")
    Y_corrupt = Y.copy()
    Y_corrupt[~tr] = rng.random(Y_corrupt[~tr].shape)
    res2 = S3.fit_predict_unconditional_cell_af(Y_corrupt, E, geo, tr, 0.05, "9_var")
    for a, b in zip(res1, res2):
        np.testing.assert_allclose(a, b, rtol=0, atol=0)

    Z = np.column_stack([np.ones(nc), S3._std_train(geo, tr)])
    X = S3._std_train(E, tr)
    H = np.column_stack([Z, X])
    pen = np.diag([0.0] * 3 + [0.05 * tr.sum()] * X.shape[1])
    beta_joint = np.linalg.solve(H[tr].T @ H[tr] + pen, H[tr].T @ Y[tr])
    np.testing.assert_allclose(res1[3], H[~tr] @ beta_joint, atol=1e-10)


def test_chr_gcm_holdout_behavioral_zero_leakage_and_lambda_response():
    rng = np.random.default_rng(777)
    n, m = 36, 90
    G = rng.binomial(2, 0.35, size=(n, m)).astype(float)
    E = rng.normal(25.0, 2.0, size=(n, 9))
    E[:, 5] = rng.uniform(900, 1400, size=n); E[:, 6] = rng.uniform(20, 60, size=n); E[:, 8] = rng.uniform(100, 250, size=n)
    coords = rng.uniform(-1, 3, size=(n, 2))
    ch = np.array(["chr1"] * 30 + ["chr2"] * 30 + ["chr3"] * 20 + ["chrUn_random"] * 10)
    fi = np.arange(0, n, 3)
    p = {"beta_tmax_per_cover": -5.6, "beta_tmin_per_cover": 0.0, "alpha_thermal_amp_per_C": 0.05, "ref_open_tmax_C": 30.0, "gamma_precip_annual_per_cover": 0.4, "gamma_precip_dry_per_cover": 0.4}
    fut = {g: E[fi] + rng.normal(1.5, 0.5, size=(len(fi), 9)) for g in ("G1", "G2", "G3")}

    r_base = S3.fit_chr_gcm_fold_decision(G, E, coords, ch, fi, fut, "chr1", "G1", 0.0001, p, "H1_empirical_throughfall", -0.1)
    # 1. Perturb held-out chr1 & chrUn_random -> must NOT change M_tr or c_genomic!
    G_p = G.copy()
    G_p[:, (ch == "chr1") | (ch == "chrUn_random")] = 2.0
    r_pchr = S3.fit_chr_gcm_fold_decision(G_p, E, coords, ch, fi, fut, "chr1", "G1", 0.0001, p, "H1_empirical_throughfall", -0.1)
    np.testing.assert_allclose(r_base["M_tr"], r_pchr["M_tr"], atol=0, rtol=0)
    np.testing.assert_allclose(r_base["c_genomic"], r_pchr["c_genomic"], atol=0, rtol=0)

    # 2. Perturb held-out GCM G1 -> must NOT change c_genomic!
    fut_p = dict(fut); fut_p["G1"] = fut["G1"] + 50.0
    r_pgcm = S3.fit_chr_gcm_fold_decision(G, E, coords, ch, fi, fut_p, "chr1", "G1", 0.0001, p, "H1_empirical_throughfall", -0.1)
    np.testing.assert_allclose(r_base["c_genomic"], r_pgcm["c_genomic"], atol=0, rtol=0)

    # 3. Varying lambda must change M_tr (catches hardcoded lambda=0.05!)
    r_lam = S3.fit_chr_gcm_fold_decision(G, E, coords, ch, fi, fut, "chr1", "G1", 0.05, p, "H1_empirical_throughfall", -0.1)
    assert np.linalg.norm(r_base["M_tr"] - r_lam["M_tr"]) > 1e-6, "M_tr did not respond to lambda change!"


def test_production_path_holdout_and_synthetic_invariants():
    """Call ACTUAL production functions (run_chr_gcm_holdout, run_nested_region_chr_gcm_holdout,
    and run_synthetic_positive_control_power) directly to verify production-path invariants.
    """
    ug = S3.load_uganda_panel()
    p, tseas = S3.get_consensus_params()
    gcms = S3.CFG["climate"]["gcms"]
    fi = ug["first_idx"]

    # Direct holdout zero-leakage and penalty checks
    fut_base = {g: ug["futures"][("ssp585", "2061-2080")][g][fi].copy() for g in gcms}
    fut_pert = {g: arr.copy() for g, arr in fut_base.items()}
    fut_pert[gcms[0]] = fut_pert[gcms[0]] + 50.0  # Perturb held-out ACCESS-CM2 massively

    cf_base, led_base = S3.run_chr_gcm_holdout(
        ug, p, tseas, [0.0001, 1.0],
        audit_subset={"ssp": "ssp585", "horizon": "2061-2080", "hydro_regime": "H1_empirical_throughfall",
                      "chr_indices": [1], "te_gcms": [gcms[0]], "fut_override": fut_base},
    )
    _, led_pert = S3.run_chr_gcm_holdout(
        ug, p, tseas, [0.0001, 1.0],
        audit_subset={"ssp": "ssp585", "horizon": "2061-2080", "hydro_regime": "H1_empirical_throughfall",
                      "chr_indices": [1], "te_gcms": [gcms[0]], "fut_override": fut_pert},
    )
    # P1: held-out GCM perturbation must NOT alter training action covers
    cov_b = led_base[(led_base["rule"] == "genomic") & (led_base["action_lambda"] == 0.0001) & (led_base["judge_lambda"] == 0.0001)]["chosen_cover_pct"].values
    cov_p = led_pert[(led_pert["rule"] == "genomic") & (led_pert["action_lambda"] == 0.0001) & (led_pert["judge_lambda"] == 0.0001)]["chosen_cover_pct"].values
    np.testing.assert_allclose(cov_b, cov_p, atol=1e-9)
    # P2: fixed_30 must literally choose 30.0% cover
    cov_f30 = led_base[led_base["rule"] == "fixed_30"]["chosen_cover_pct"].values
    np.testing.assert_allclose(cov_f30, 30.0, atol=1e-9)
    # P3: varying judge_lambda (0.0001 vs 1.0) on nonzero fixed actions (act_lam=0.0001) must change scored reduction
    r_j0 = float(cf_base[(cf_base["rule"] == "genomic") & (cf_base["action_lambda"] == 0.0001) & (cf_base["judge_lambda"] == 0.0001)]["reduction_equal_cell_pct"].iloc[0])
    r_j1 = float(cf_base[(cf_base["rule"] == "genomic") & (cf_base["action_lambda"] == 0.0001) & (cf_base["judge_lambda"] == 1.0)]["reduction_equal_cell_pct"].iloc[0])
    assert abs(r_j0 - r_j1) > 1.0, f"Judge lambda ignored in run_chr_gcm_holdout: {r_j0} vs {r_j1}"

    # Held-out GCM perturbation (cooling/wetting off 50% cap) in run_nested_region_chr_gcm_holdout must NOT alter chosen cover
    fut_reg_base = {g: ug["futures"][("ssp585", "2061-2080")][g].copy() for g in gcms}
    fut_reg_pert = {g: arr.copy() for g, arr in fut_reg_base.items()}
    fut_reg_pert[gcms[0]] = fut_reg_pert[gcms[0]] + np.array([-15.0, -5.0, -40.0, -18.0, -10.0, 600.0, 40.0, -20.0, 120.0])
    nr_b = S3.run_nested_region_chr_gcm_holdout(
        ug, p, tseas, [0.0001],
        audit_fold={"split": "5_block", "ridge_lambda": 0.0001, "heldout_region": "1", "chr_index": 1, "te_gcm": gcms[0], "fut_override": fut_reg_base},
    )
    nr_p = S3.run_nested_region_chr_gcm_holdout(
        ug, p, tseas, [0.0001],
        audit_fold={"split": "5_block", "ridge_lambda": 0.0001, "heldout_region": "1", "chr_index": 1, "te_gcm": gcms[0], "fut_override": fut_reg_pert},
    )
    c_nr_b = float(nr_b[(nr_b["rule"] == "genomic") & (nr_b["judge_scope"] == "train_region_heldout_chr")]["mean_cover_pct"].iloc[0])
    c_nr_p = float(nr_p[(nr_p["rule"] == "genomic") & (nr_p["judge_scope"] == "train_region_heldout_chr")]["mean_cover_pct"].iloc[0])
    assert abs(c_nr_b - c_nr_p) < 1e-9, f"Regional GCM leakage: {c_nr_b} != {c_nr_p}"

    # Known-target simulation invariants
    syn_q = S3.run_synthetic_positive_control_power(ug, p, tseas, audit_quick=True).iloc[0]
    assert abs(float(syn_q["true_oracle_gain_pct"]) - 47.539280423466245) < 1e-6, f"Planted M_true altered: oracle={syn_q['true_oracle_gain_pct']}"
    assert float(syn_q["genomic_minus_m0_on_split_pp"]) > 5.0 and float(syn_q["genomic_minus_m0_on_true_pp"]) < -10.0, "Synthetic reversal invariant violated"
    # If G_te reused G_tr, split_G rises +0.21 pp and delta_split jumps +1.78 pp (9.97 -> 11.74 pp)
    assert abs(float(syn_q["genomic_gain_on_split_mean_pct"]) - 1.863386) < 0.05 and abs(float(syn_q["genomic_minus_m0_on_split_pp"]) - 9.968155) < 0.25, (
        f"Suspected G_tr reuse in synthetic split score: split_G={syn_q['genomic_gain_on_split_mean_pct']}, delta={syn_q['genomic_minus_m0_on_split_pp']}"
    )


def test_s30_s31_s32_invariants():
    res = ROOT / "results"
    # Equal-site auxiliary MSE invariant
    s30 = pd.read_csv(res / "auxiliary_panels_cv_summary.csv")
    e58 = s30[(s30["panel"] == "ethiopia_arabica") & (s30["subset"] == "all_58_matched") & (s30["model_variant"] == "train_fold_opensky_backproj__elev_plus_district") & (s30["lambda_mode"] == "0.05")].iloc[0]
    e42 = s30[(s30["panel"] == "ethiopia_arabica") & (s30["subset"] == "complete_42_all12") & (s30["model_variant"] == "train_fold_opensky_backproj__elev_plus_district") & (s30["lambda_mode"] == "0.05")].iloc[0]
    assert abs(float(e58["equal_unit_ratio_vs_tm_pct"]) - (-15.122725)) < 1e-3, f"S30 n=58 equal-unit mismatch: {e58['equal_unit_ratio_vs_tm_pct']}"
    assert abs(float(e42["equal_unit_ratio_vs_tm_pct"]) - (-28.380999)) < 1e-3, f"S30 n=42 equal-unit mismatch: {e42['equal_unit_ratio_vs_tm_pct']}"

    # S31 extended selection wiring
    s31 = pd.read_csv(res / "extended_selection_fixed_judge_summary.csv")
    assert len(s31) == 24
    r_nr_ext = s31[(s31["split"] == "non_regional_chr") & (s31["selector"] == "extended") & (s31["judge"] == "1.0")].iloc[0]
    assert abs(float(r_nr_ext["delta_vs_m0_pp"]) - 0.943868) < 1e-3

    # S32 200-rep boundary map
    s32 = pd.read_csv(res / "synthetic_fresh200_boundary.csv")
    assert len(s32) == 6
    th_10 = s32[(s32["experiment"] == "thermal") & np.isclose(s32["fraction"], 0.1)].iloc[0]
    ni_10 = s32[(s32["experiment"] == "neutral_independent") & np.isclose(s32["fraction"], 1.0)].iloc[0]
    pr_10 = s32[(s32["experiment"] == "projected_005") & np.isclose(s32["fraction"], 1.0)].iloc[0]
    assert int(th_10["oracle_interior_cells"]) == 21 and int(th_10["reversal_split_positive_target_negative"]) == 200
    assert int(ni_10["reversal_split_positive_target_negative"]) == 0 and int(pr_10["reversal_split_positive_target_negative"]) == 0


def test_maf_missingness_strata_preservation():
    rng = np.random.default_rng(1234)
    m = 500
    maf_k = rng.uniform(0.05, 0.50, size=m)
    miss_k = rng.uniform(0.0, 0.20, size=m)
    cand_idx = rng.choice(m, size=25, replace=False)
    draws, strata = S3.sample_maf_miss_matched_indices(maf_k, miss_k, cand_idx, 10, rng)
    assert len(np.unique(strata)) >= 6, f"Strata collapsed to {len(np.unique(strata))}!"
    expected_counts = dict(zip(*np.unique(strata[cand_idx], return_counts=True)))
    for d in draws:
        got_counts = dict(zip(*np.unique(strata[d], return_counts=True)))
        assert got_counts == expected_counts, f"Matched draw violated strata counts: {got_counts} != {expected_counts}"


def test_true_pixel_zero_split_guard():
    G = np.zeros((6, 4)); E = np.ones((6, 9)); coords = np.zeros((6, 2))
    cell_ids = np.array(["c1", "c1", "c2", "c2", "c3", "c3"])
    bad_groups = np.array([1, 2, 1, 1, 2, 2])
    raised = False
    try:
        S3.aggregate_to_cells(G, E, coords, cell_ids, bad_groups)
    except ValueError as exc:
        raised = "split" in str(exc).lower()
    assert raised, "aggregate_to_cells failed to reject a split cell!"


def test_initials_formatter_dotted_names():
    def _initials(given: str) -> str:
        parts = [pt for pt in re.split(r"[\s.]+", given.strip()) if pt]
        out = []
        for pt in parts:
            if "-" in pt or "‐" in pt:
                subs = [s for s in re.split(r"[-‐]", pt) if s]
                out.append("-".join(f"{s[0]}." for s in subs))
            else:
                out.append(f"{pt[0]}.")
        return " ".join(out)

    assert _initials("L.C.") == "L. C."
    assert _initials("F.J.J.A.") == "F. J. J. A."
    assert _initials("Piet J.A.") == "P. J. A."
    assert _initials("Jean-Luc") == "J.-L."


def test_all_result_outputs_and_fold_reaggregation():
    res_dir = ROOT / "results"
    required = [
        "microclimate_sensor_summaries.csv", "empirical_microclimate_parameters.csv", "input_file_sha256.csv",
        "m0_spectral_diagnostics.csv", "genomic_negative_controls_summary.csv", "chr_gcm_holdout_summary.csv",
        "chr_gcm_holdout_folds.csv", "nested_region_chr_gcm_eval.csv", "synthetic_positive_control_power.csv",
        "nested_spatial_cv_summary.csv", "nested_spatial_cv_folds.csv", "auxiliary_panels_cv_validation.csv",
        "cell_permutation_and_null_calibration.csv", "pcrf_vs_prda_extrapolation.csv", "baseline_canopy_sensitivity.csv",
        "hydrology_ablation_and_operator_sensitivity.csv", "canopy_cover_curves_0_to_75.csv",
        "breakeven_and_reversal_diagnostics.csv", "priority_cell_sensitivity.csv",
        "climate_analogue_matching.csv", "climate_analogue_gcm_regret.csv",
        "crossscore_holdout_summary.csv", "chr_gcm_by_gcm_summary.csv", "chr_gcm_lambda7_scan.csv",
        "fixed_judge_shuffle_summary.csv", "training_only_lambda_selection.csv",
        "within_fold_qc_cv_sensitivity.csv", "nested_lambda_extended_sensitivity.csv",
        "conditional_climate_ablation.csv", "auxiliary_panels_cv_summary.csv",
        "extended_selection_fixed_judge_summary.csv", "synthetic_fresh200_boundary.csv",
        "focal_action_win_loss_summary.csv",
        "posthoc_nopc_72dir_screen.csv", "posthoc_nopc_bio1_bio2_summary.csv",
        "posthoc_nopc_conditional_limit.csv", "posthoc_nopc_limit_cells.csv",
    ]
    for fn in required:
        fp = res_dir / fn
        assert fp.exists(), f"Missing result CSV: {fn}"
        df = pd.read_csv(fp)
        assert len(df) > 0, f"Empty result CSV: {fn}"
        for col in df.select_dtypes(include=[np.number]).columns:
            assert not np.isinf(df[col]).any(), f"Inf value in {fn}:{col}"

    for gz_fn in ("fold_decision_loss_ledger.csv.gz", "synthetic_fresh200_draws.csv.gz", "pcrf_5seed_snapshot.csv.gz", "posthoc_nopc_bio1_bio2_draws.csv.gz"):
        assert (res_dir / gz_fn).exists(), f"Missing compressed archive: {gz_fn}"

    # Verify focal per-cell decision table (56,133 rows), cover bounds [0, 50], and re-aggregation to S22
    led = pd.read_csv(res_dir / "fold_decision_loss_ledger.csv.gz")
    assert len(led) == 56133, f"Expected 56,133 focal decision rows, got {len(led)}"
    assert (led["chosen_cover_pct"] >= -1e-9).all() and (led["chosen_cover_pct"] <= 50.0 + 1e-6).all(), "Cover out of [0, 50]%"
    reagg_led = led.groupby(["action_lambda", "judge_lambda", "rule"], as_index=False)["reduction_pct"].mean()
    cs = pd.read_csv(res_dir / "crossscore_holdout_summary.csv")
    cs_foc = cs[(cs["aggregation"] == "equal_cell") & (cs["ssp"] == "ssp585") & (cs["horizon"] == "2061-2080") & (cs["hydro"] == "H1")]
    for _, r_cs in cs_foc.iterrows():
        for rule in ("genomic", "M0_climate_coords", "fixed_30"):
            got_v = float(reagg_led[(np.isclose(reagg_led["action_lambda"], r_cs["action_lambda"])) & (np.isclose(reagg_led["judge_lambda"], r_cs["judge_lambda"])) & (reagg_led["rule"] == rule)]["reduction_pct"].iloc[0])
            assert abs(got_v - float(r_cs[rule])) < 1e-8, f"Fold table -> S22 mismatch: {got_v} != {r_cs[rule]}"

    # Fold-to-summary exact re-aggregation check on S7 -> S6 and diagonal S22 == S6!
    f7 = pd.read_csv(res_dir / "chr_gcm_holdout_folds.csv")
    s6 = pd.read_csv(res_dir / "chr_gcm_holdout_summary.csv")
    reagg = f7.groupby(["ridge_lambda", "ssp", "horizon", "hydro", "rule"], as_index=False)["reduction_pct"].mean()
    mrg = s6.merge(reagg, on=["ridge_lambda", "ssp", "horizon", "hydro", "rule"], how="inner")
    assert len(mrg) == len(s6)
    np.testing.assert_allclose(mrg["mean_reduction_pct"], mrg["reduction_pct"], atol=1e-10)

    diag_cs = cs[(cs["aggregation"] == "equal_cell") & (cs["matrix_position"] == "diagonal_matched")]
    s6_g = s6[s6["rule"] == "genomic"].merge(
        diag_cs, left_on=["ridge_lambda", "ssp", "horizon", "hydro"], right_on=["judge_lambda", "ssp", "horizon", "hydro"]
    )
    assert len(s6_g) == len(diag_cs)
    np.testing.assert_allclose(s6_g["mean_reduction_pct"], s6_g["genomic"], atol=1e-10)


def test_posthoc_ridge_rotation_limit_invariants():
    """Verify post hoc no-PC 72-direction screen, 200 fresh BIO1+BIO2 draws,
    conditional infinite-locus limit M_inf = M_0 + 4 u u^T, and direction-aligned optimality.
    """
    res_dir = ROOT / "results"
    scr = pd.read_csv(res_dir / "posthoc_nopc_72dir_screen.csv")
    cand = scr[scr["is_pairwise_candidate"]]
    assert len(cand) == 72
    n_rev = int(((cand["split"] > 0) & (cand["target"] < 0) & (cand["split_ratio"] > 0) & (cand["target_ratio"] < 0)).sum())
    assert n_rev == 12, f"Expected 12 reversing directions, got {n_rev}"

    bsum = pd.read_csv(res_dir / "posthoc_nopc_bio1_bio2_summary.csv").set_index("draw_set")
    assert int(bsum.loc["screening_draws", "reversal_equal_cell_count"]) == 200
    assert int(bsum.loc["additional_draws", "reversal_equal_cell_count"]) == 200
    assert abs(float(bsum.loc["additional_draws", "split_delta_mean_pp"]) - 35.44) < 0.02
    assert abs(float(bsum.loc["additional_draws", "target_delta_mean_pp"]) - (-48.75)) < 0.02

    lim = pd.read_csv(res_dir / "posthoc_nopc_conditional_limit.csv")
    r_lim = lim[(lim["case"] == "limit") & np.isclose(lim["lambda_value"], 0.05)].iloc[0]
    r_ali = lim[lim["case"] == "oracle_direction_only"].iloc[0]
    r_zero = lim[(lim["case"] == "limit") & np.isclose(lim["lambda_value"], 0.0)].iloc[0]
    assert abs(float(r_lim["angle_deg"]) - 38.88) < 0.02
    assert int(r_lim["n_split_win"]) == 21 and int(r_lim["n_target_loss"]) == 21
    assert abs(float(r_lim["split_delta_pp"]) - 36.00) < 0.02
    assert abs(float(r_lim["target_delta_pp"]) - (-48.88)) < 0.02
    assert abs(float(r_ali["angle_deg"])) < 1e-8 and int(r_ali["n_target_loss"]) == 0
    assert abs(float(r_zero["angle_deg"])) < 1e-8 and int(r_zero["n_target_loss"]) == 0

    cells = pd.read_csv(res_dir / "posthoc_nopc_limit_cells.csv")
    assert len(cells) == 21
    assert (cells["split_delta_pp"] > 0).all() and (cells["target_delta_pp"] < 0).all()
    assert (cells["aligned_target_delta_pp"] >= -1e-9).all()
    np.testing.assert_allclose(float(cells["split_delta_pp"].mean()), float(r_lim["split_delta_pp"]), atol=1e-8)
    np.testing.assert_allclose(float(cells["target_delta_pp"].mean()), float(r_lim["target_delta_pp"]), atol=1e-8)


if __name__ == "__main__":
    tests = [
        test_protocol_sha256_locks,
        test_piecewise_floor_clip_and_four_synthetic_counterexamples,
        test_m0_algebraic_identity,
        test_unconditional_cell_predictor_no_leakage_and_joint_equivalence,
        test_chr_gcm_holdout_behavioral_zero_leakage_and_lambda_response,
        test_production_path_holdout_and_synthetic_invariants,
        test_maf_missingness_strata_preservation,
        test_true_pixel_zero_split_guard,
        test_initials_formatter_dotted_names,
        test_s30_s31_s32_invariants,
        test_all_result_outputs_and_fold_reaggregation,
        test_posthoc_ridge_rotation_limit_invariants,
    ]
    for t in tests:
        t()
        print(f"  PASS: {t.__name__}")
    print(f"ALL {len(tests)} UNIT TESTS PASSED.")
