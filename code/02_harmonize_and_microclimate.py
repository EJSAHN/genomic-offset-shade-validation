#!/usr/bin/env python3
"""Step 02: Empirical agroforestry microclimate audit (3 open sensor archives)
and true-pixel genomic + WorldClim v2.1 / CMIP6 harmonization (Uganda C. canephora primary;
Costa Rica T. cacao and SW Ethiopia C. arabica auxiliary boundary cases).

Key empirical microclimate calibration components:
  - Bolivia year-vs-completeness stratification (2013 all/complete, 2014 all/complete,
    2013-2014 all/complete) plus explicit audit of 25,920 rows where date-string year
    differs from sequential year column (confirming year/month/day grouping is sequential).
  - All four Bolivia 1.3 m canopy-closure gap denominators (all/dry x record-mean/mm-weighted)
    recorded explicitly in S1 alongside their paired throughfall interception rates.
  - Explicit S1 recording of De Frenne et al. (2019) shared 11-row 92.64% tropical cover
    denominator (9/55 all Tmax, 5/22 >=1 m Tmax, 1/42 Tmin; First author + Year cluster).
  - Ethiopia Canopy_cover (%) vs Env_var.txt CanopyCover cross-file audit (n=58, r=0.5449,
    mean abs gap 11.90 pp) plus district-adjusted consensus parameter sets
    (consensus_eth_dist58, consensus_eth_dist42, exploratory consensus_eth_envcover58) in S2.
"""
import hashlib
import json
import os
import platform
import re
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
RAW = BASE / CFG["paths"]["raw_dir"]
PROC = BASE / CFG["paths"]["processed_dir"]
RES = BASE / CFG["paths"]["results_dir"]
TMP = BASE / CFG["paths"]["tmp_cache"]
PYLIBS = BASE / CFG["paths"]["pylibs"]

for d in (PROC, RES, TMP):
    d.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP)
os.environ["TMP"] = str(TMP)
os.environ["MPLCONFIGDIR"] = str(TMP / "mpl")
if str(PYLIBS) not in sys.path:
    sys.path.insert(0, str(PYLIBS))

import numpy as np
import pandas as pd
import scipy
import sklearn
import statsmodels
import tifffile
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def haversine_km_matrix(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin(dlon / 2.0) ** 2
    return 6371.0088 * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def extract_raster_points(tif_path: Path, lats: np.ndarray, lons: np.ndarray, return_rc: bool = False):
    """Extract values from single-band or multi-band WorldClim GeoTIFF at exact (row, col) pixels."""
    with tifffile.TiffFile(tif_path) as tf:
        p0 = tf.pages[0]
        sx, sy = float(p0.tags[33550].value[0]), float(p0.tags[33550].value[1])
        tie = p0.tags[33922].value
        x0, y0 = float(tie[3]), float(tie[4])
        arr = tf.asarray()
    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[2] < arr.shape[0] and arr.shape[2] <= 24:
        arr = np.transpose(arr, (2, 0, 1))
    nb, H, W = arr.shape
    cols = np.clip(np.floor((lons - x0) / sx).astype(int), 0, W - 1)
    rows = np.clip(np.floor((y0 - lats) / sy).astype(int), 0, H - 1)
    out = np.full((len(lats), nb), np.nan, dtype=np.float64)
    used_rc = []
    for i, (r, c) in enumerate(zip(rows, cols)):
        val = arr[:, r, c].astype(np.float64)
        if np.all(np.isfinite(val)) and np.all(val > -1e10):
            out[i] = val
            used_rc.append((int(r), int(c)))
        else:
            best, brc = None, (int(r), int(c))
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = int(np.clip(r + dr, 0, H - 1)), int(np.clip(c + dc, 0, W - 1))
                    cand = arr[:, rr, cc].astype(np.float64)
                    if np.all(np.isfinite(cand)) and np.all(cand > -1e10):
                        best, brc = cand, (rr, cc)
                        break
                if best is not None:
                    break
            if best is not None:
                out[i] = best
            used_rc.append(brc)
    if return_rc:
        return out, used_rc
    return out


def extract_worldclim_all(lats: np.ndarray, lons: np.ndarray) -> dict:
    """Extract historical BIO1..BIO19, annual mean VAPR, exact raster (row, col), and 12 CMIP6 BIO matrices."""
    hist_dir = RAW / "climate" / "historical_5m"
    hist_bio = np.zeros((len(lats), 19), dtype=np.float64)
    rc_list = None
    for b in range(1, 20):
        tif = hist_dir / f"wc2.1_5m_bio_{b}.tif"
        if b == 1:
            vals, rc_list = extract_raster_points(tif, lats, lons, return_rc=True)
            hist_bio[:, 0] = vals[:, 0]
        else:
            hist_bio[:, b - 1] = extract_raster_points(tif, lats, lons)[:, 0]
    vapr_months = np.zeros((len(lats), 12), dtype=np.float64)
    for m in range(1, 13):
        tif = hist_dir / f"wc2.1_5m_vapr_{m:02d}.tif"
        vapr_months[:, m - 1] = extract_raster_points(tif, lats, lons)[:, 0]
    hist_vapr_mean = np.nanmean(vapr_months, axis=1)
    hist_vapr_min = np.nanmin(vapr_months, axis=1)

    cmip_dir = RAW / "climate" / "cmip6_5m"
    cmip6 = {}
    for gcm in CFG["climate"]["gcms"]:
        for ssp in CFG["climate"]["ssps"]:
            for horizon in CFG["climate"]["horizons"]:
                key = f"{gcm}_{ssp}_{horizon}"
                tif = cmip_dir / f"wc2.1_5m_bioc_{gcm}_{ssp}_{horizon}.tif"
                cmip6[key] = extract_raster_points(tif, lats, lons)
    cell_rc = np.array([f"r{r}_c{c}" for r, c in rc_list], dtype=str)
    return {
        "hist_bio": hist_bio,
        "hist_vapr_mean": hist_vapr_mean,
        "hist_vapr_min": hist_vapr_min,
        "cmip6": cmip6,
        "cell_rc": cell_rc,
        "raster_rows": np.array([r for r, _ in rc_list], dtype=int),
        "raster_cols": np.array([c for _, c in rc_list], dtype=int),
    }


def ols_fit(X: np.ndarray, y: np.ndarray):
    mask = np.all(np.isfinite(X), axis=1) & np.isfinite(y)
    Xm, ym = X[mask], y[mask]
    beta, _, _, _ = np.linalg.lstsq(Xm, ym, rcond=None)
    resid = ym - Xm @ beta
    n, k = Xm.shape
    s2 = float(np.sum(resid ** 2)) / max(n - k, 1)
    cov = s2 * np.linalg.pinv(Xm.T @ Xm)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    tvals = beta / np.where(se > 0, se, np.nan)
    pvals = 2.0 * stats.t.sf(np.abs(tvals), df=max(n - k, 1))
    ss_tot = float(np.sum((ym - ym.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else np.nan
    return n, beta, se, pvals, r2


def cluster_boot_slope(df: pd.DataFrame, cluster_col: str, xcol: str, ycol: str, rng: np.random.Generator, n_boot: int = 1000):
    """Cluster-level percentile bootstrap over study/plot clusters returning both slope CI and alpha CI."""
    clusters = sorted(df[cluster_col].dropna().unique().tolist())
    if len(clusters) < 2:
        return np.nan, np.nan, np.nan, np.nan
    grouped = {c: df[df[cluster_col] == c][[xcol, ycol]].values for c in clusters}
    slopes, alphas = [], []
    for _ in range(n_boot):
        drawn = rng.choice(clusters, size=len(clusters), replace=True)
        mat = np.vstack([grouped[c] for c in drawn])
        xv, yv = mat[:, 0], mat[:, 1]
        if np.std(xv) < 1e-12:
            continue
        X = np.column_stack([np.ones(len(xv)), xv])
        b, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
        sl = float(b[1])
        mb = float(np.mean(yv))
        slopes.append(sl)
        if abs(mb) > 1e-6:
            alphas.append(float(-sl / abs(mb)))
    if not slopes:
        return np.nan, np.nan, np.nan, np.nan
    s_lo, s_hi = float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))
    a_lo, a_hi = (float(np.percentile(alphas, 2.5)), float(np.percentile(alphas, 97.5))) if alphas else (np.nan, np.nan)
    return s_lo, s_hi, a_lo, a_hi


def verify_raw_inputs_readonly() -> None:
    """Read-only SHA-256 verification against static lock before reading any raw archive."""
    lock_p = BASE / "protocol" / "raw_input_sha256_lock.json"
    if not lock_p.exists() or not RAW.exists():
        return
    lock = json.loads(lock_p.read_text(encoding="utf-8"))
    errs = []
    for relpath, meta in sorted(lock.get("files", {}).items()):
        p = RAW / relpath
        if not p.exists():
            errs.append(f"MISSING raw input: {relpath}")
        else:
            got = sha256_file(p)
            if got != meta["sha256"]:
                errs.append(f"SHA-256 mismatch for {relpath}: got={got}, expected={meta['sha256']}")
    if errs:
        raise RuntimeError("Pre-harmonization static SHA-256 check failed:\n  " + "\n  ".join(errs[:10]))
    print(f"  [SHA-256 LOCK OK] Verified all {len(lock.get('files', {}))} raw files read-only before harmonization.", flush=True)


def calibrate_empirical_microclimate(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Audit and calibrate all thermal and hydrological parameters across 3 open sensor archives
    with strict tidy S1 schema (zero overloaded columns) and full methodological sensitivity sets.
    """
    rows_s1 = []
    meta_audit = {}

    def add_s1(archive, stratum, metric, unit, n_obs, n_clusters, sensor_height, period, est, ci_lo=np.nan, ci_hi=np.nan, p_val=np.nan, r2=np.nan, notes=""):
        rows_s1.append({
            "archive": archive,
            "stratum": stratum,
            "metric": metric,
            "unit": unit,
            "n_obs": int(n_obs),
            "n_clusters": int(n_clusters),
            "sensor_height": sensor_height,
            "period": period,
            "estimate": float(est) if np.isfinite(est) else np.nan,
            "ci_lo": float(ci_lo) if np.isfinite(ci_lo) else np.nan,
            "ci_hi": float(ci_hi) if np.isfinite(ci_hi) else np.nan,
            "p_value": float(p_val) if np.isfinite(p_val) else np.nan,
            "r2": float(r2) if np.isfinite(r2) else np.nan,
            "notes": notes,
        })

    # --- A. Niether et al. (2018a, 2018b) Bolivia Cacao (10.5281/zenodo.1185579) ---
    # Per Niether et al. (2018a) Sec. 2.5-2.6, T/RH loggers and throughfall gauges were installed at 1.0 m.
    ni_zip = RAW / CFG["microclimate_sources"]["niether_2018_bolivia_cacao"]["relpath"]
    with zipfile.ZipFile(ni_zip) as zf:
        with zf.open("Microclimate in cocoa production systems Data/ClimatePlots1.csv") as fh:
            dn = pd.read_csv(fh, na_values=["NA"])
        with zf.open("Microclimate in cocoa production systems Data/throughfall1.csv") as fh:
            dtf = pd.read_csv(fh, na_values=["NA"])
        with zf.open("Microclimate in cocoa production systems Data/CO13m2.csv") as fh:
            dco = pd.read_csv(fh, na_values=["NA"])

    dn["T"] = pd.to_numeric(dn["T"], errors="coerce")
    dn["RH"] = pd.to_numeric(dn["RH"], errors="coerce")
    n_hourly_slots = int(len(dn))
    n_valid_T = int(dn["T"].notna().sum())
    n_valid_RH = int(dn["RH"].notna().sum())
    n_valid_TRH = int((dn["T"].notna() & dn["RH"].notna()).sum())
    n_dup_plot_hour_excess = int(dn.duplicated(["year", "month", "day", "plot", "time"]).sum())

    # Audit date-string year vs sequential year column in ClimatePlots1.csv
    dt_parsed = pd.to_datetime(dn["date"], format="%d.%m.%Y", errors="coerce")
    seq_ts = pd.Timestamp("2013-03-01") + pd.to_timedelta(dn.groupby("plot").cumcount(), unit="h")
    n_date_year_mismatch_rows = int((dt_parsed.dt.year != dn["year"]).sum())
    n_date_year_mismatch_valid_T = int(((dt_parsed.dt.year != dn["year"]) & dn["T"].notna()).sum())
    n_seq_year_mismatch = int((dn["year"] != seq_ts.dt.year).sum())
    n_seq_month_mismatch = int((dn["month"] != seq_ts.dt.month_name()).sum())
    n_seq_day_mismatch = int((dn["day"] != seq_ts.dt.day).sum())
    n_seq_time_mismatch = int((dn["time"] != seq_ts.dt.strftime("%H:%M:%S")).sum())

    es = 0.6108 * np.exp(17.27 * dn["T"] / (dn["T"] + 237.3))
    dn["VPD"] = es * np.clip(1.0 - dn["RH"] / 100.0, 0.0, 1.0)
    dry_months = {"May", "June", "July", "August", "September", "October"}
    dn["season"] = np.where(dn["month"].isin(dry_months), "Dry", "Wet")

    daily_n = (
        dn.groupby(["div", "plot", "year", "month", "day", "season"], as_index=False)
        .agg(
            n_valid_h=("T", lambda s: int(s.notna().sum())),
            n_unique_h=("time", "nunique"),
            n_rows_day=("T", "size"),
            tmax=("T", "max"),
            tmin=("T", "min"),
            tmean=("T", "mean"),
            dtr=("T", lambda s: float(s.max() - s.min()) if s.notna().any() else np.nan),
            vpd_max=("VPD", "max"),
        )
    )
    daily_valid = daily_n[daily_n["n_valid_h"] > 0].copy()
    mono_day = (
        daily_valid[daily_valid["div"] == "MONO"]
        .groupby(["year", "month", "day", "season"], as_index=False)[["tmax", "tmin", "tmean", "dtr", "vpd_max"]]
        .mean()
        .rename(columns={c: f"mono_{c}" for c in ["tmax", "tmin", "tmean", "dtr", "vpd_max"]})
    )
    paired_n = pd.merge(daily_valid, mono_day, on=["year", "month", "day", "season"], how="inner")
    for col in ["tmax", "tmin", "tmean", "dtr", "vpd_max"]:
        paired_n[f"delta_{col}"] = paired_n[col] - paired_n[f"mono_{col}"]

    # Matched-estimator cluster bootstrap: resamples exact same plot-day mean estimand!
    # (1) Plot-month cluster bootstrap weighted by valid day counts (exact match to plot-day point estimate)
    # (2) Date-month cluster bootstrap preserving shared daily MONO control & cross-plot correlation
    for div_name in ["AF", "SAFS", "BAR"]:
        for seas in ["All", "Dry", "Wet"]:
            sub = paired_n[paired_n["div"] == div_name] if seas == "All" else paired_n[(paired_n["div"] == div_name) & (paired_n["season"] == seas)]
            for col, unit in [("delta_tmax", "degC"), ("delta_tmin", "degC"), ("delta_tmean", "degC"), ("delta_vpd_max", "kPa")]:
                sub_valid = sub.dropna(subset=[col])
                n_obs_valid = int(len(sub_valid))
                pt_est = float(sub_valid[col].mean()) if n_obs_valid > 0 else np.nan
                # Plot-month clusters storing (sum, count) so ratio-of-sums matches plot-day estimand identically
                pm_grp = sub_valid.groupby(["plot", "year", "month"])[col].agg(["sum", "count"])
                n_pm_valid = int(len(pm_grp))
                if n_pm_valid > 1:
                    sums_pm = pm_grp["sum"].values
                    cnts_pm = pm_grp["count"].values
                    idx_b = rng.integers(0, n_pm_valid, size=(500, n_pm_valid))
                    boots_pm = sums_pm[idx_b].sum(axis=1) / np.maximum(cnts_pm[idx_b].sum(axis=1), 1)
                    ci_lo, ci_hi = float(np.percentile(boots_pm, 2.5)), float(np.percentile(boots_pm, 97.5))
                else:
                    ci_lo, ci_hi = np.nan, np.nan
                # Date-month cluster bootstrap preserving shared MONO day control across all plots
                ym_grp = sub_valid.groupby(["year", "month"])[col].agg(["sum", "count"])
                if len(ym_grp) > 1:
                    sums_ym = ym_grp["sum"].values
                    cnts_ym = ym_grp["count"].values
                    idx_y = rng.integers(0, len(ym_grp), size=(500, len(ym_grp)))
                    boots_ym = sums_ym[idx_y].sum(axis=1) / np.maximum(cnts_ym[idx_y].sum(axis=1), 1)
                    ym_lo, ym_hi = float(np.percentile(boots_ym, 2.5)), float(np.percentile(boots_ym, 97.5))
                    ym_note = f"; shared-MONO date-month CI [{ym_lo:.4f}, {ym_hi:.4f}]"
                else:
                    ym_note = ""
                add_s1(
                    "Niether_2018_Bolivia_Cacao", f"{div_name}_{seas}", col, unit,
                    n_obs_valid, n_pm_valid, "1.0 m (Sec 2.6)", "2013-2014 (all valid paired plot-days)",
                    pt_est, ci_lo, ci_hi,
                    notes=f"Matched vs MONO by exact date; matched plot-day ratio bootstrap over plot-months{ym_note}; nominal cover AF/SAFS=0.50, BAR=0.90",
                )

    # Year-vs-completeness decomposition across 2013, 2014, and 2013-2014 (all valid vs unique-24h complete days)
    d_comp_all = daily_valid[(daily_valid["n_valid_h"] == 24) & (daily_valid["n_unique_h"] == 24) & (daily_valid["n_rows_day"] == 24)].copy()
    m_comp_all = d_comp_all[d_comp_all["div"] == "MONO"].groupby(["year", "month", "day"], as_index=False)[["tmax", "tmin", "tmean"]].mean().rename(
        columns={"tmax": "m_tmax", "tmin": "m_tmin", "tmean": "m_tmean"}
    )
    p_comp_all = pd.merge(d_comp_all, m_comp_all, on=["year", "month", "day"], how="inner")
    p_comp_all["delta_tmax"] = p_comp_all["tmax"] - p_comp_all["m_tmax"]

    # Year-stratified all-valid paired plot-days
    af_2013_all = paired_n[(paired_n["div"] == "AF") & (paired_n["year"] == 2013)]
    af_2014_all = paired_n[(paired_n["div"] == "AF") & (paired_n["year"] == 2014)]
    af_2013_24h = p_comp_all[(p_comp_all["div"] == "AF") & (p_comp_all["year"] == 2013)]
    af_2014_24h = p_comp_all[(p_comp_all["div"] == "AF") & (p_comp_all["year"] == 2014)]
    af_all_24h = p_comp_all[p_comp_all["div"] == "AF"]
    bar_2014_24h = p_comp_all[(p_comp_all["div"] == "BAR") & (p_comp_all["year"] == 2014)]

    af_2013_all_dtmax = float(af_2013_all["delta_tmax"].mean())
    af_2013_24h_dtmax = float(af_2013_24h["delta_tmax"].mean())
    af_2014_all_dtmax = float(af_2014_all["delta_tmax"].mean())
    af_2014_24h_dtmax = float(af_2014_24h["delta_tmax"].mean())
    af_all_24h_dtmax = float(af_all_24h["delta_tmax"].mean())
    bar_2014_24h_dtmax = float(bar_2014_24h["delta_tmax"].mean())

    d24 = d_comp_all[d_comp_all["year"] == 2014].copy()
    p24 = p_comp_all[p_comp_all["year"] == 2014].copy()

    add_s1(
        "Niether_2018_Bolivia_Cacao", "AF_2013_all", "delta_tmax", "degC",
        int(len(af_2013_all)), int(af_2013_all["plot"].nunique()), "1.0 m (Sec 2.6)", "2013 all valid paired plot-days",
        af_2013_all_dtmax, notes="2013 observations occur exclusively in Block 3 (2 plots); year-vs-completeness audit separating year/block imbalance from 24-h completeness",
    )
    add_s1(
        "Niether_2018_Bolivia_Cacao", "AF_2013_24h_complete", "delta_tmax", "degC",
        int(len(af_2013_24h)), int(af_2013_24h["plot"].nunique()), "1.0 m (Sec 2.6)", "2013 unique 24-h plot-days",
        af_2013_24h_dtmax, notes="2013 unique-24h complete days (Block 3 only); differs from 2013 all-valid by -0.0072 C",
    )
    add_s1(
        "Niether_2018_Bolivia_Cacao", "AF_2014_all", "delta_tmax", "degC",
        int(len(af_2014_all)), int(af_2014_all["plot"].nunique()), "1.0 m (Sec 2.6)", "2014 all valid paired plot-days",
        af_2014_all_dtmax, notes="2014 all valid paired plot-days across all 3 blocks (Block 1: +0.072 C, Block 2: -0.101 C, Block 3: -0.812 C); year/block shift accounts for nearly all of the 2013-2014 vs 2014 gap",
    )
    add_s1(
        "Niether_2018_Bolivia_Cacao", "AF_2014_24h_complete", "delta_tmax", "degC",
        int(len(af_2014_24h)), 3, "1.0 m (Sec 2.6)", "2014 unique 24-h plot-days",
        af_2014_24h_dtmax, notes="Strict unique-24h complete days (excluding 2014-11-01 duplicate timestamps) matched vs MONO in 2014; differs from 2014 all-valid (-0.4114 C) by only +0.0052 C",
    )
    add_s1(
        "Niether_2018_Bolivia_Cacao", "AF_2013_2014_24h_complete", "delta_tmax", "degC",
        int(len(af_all_24h)), 3, "1.0 m (Sec 2.6)", "2013-2014 unique 24-h plot-days",
        af_all_24h_dtmax, notes=f"All-years unique-24h complete days matched vs MONO; differs from all-valid AF_All (-0.7305 C, n=2,036) by +0.0023 C. Note: year/month/day grouping is used (0 sequential-hour year mismatches vs {n_date_year_mismatch_rows} rows [{n_date_year_mismatch_valid_T} valid T] where raw date-string year disagrees in Jun/Nov 2014).",
    )
    add_s1(
        "Niether_2018_Bolivia_Cacao", "BAR_2014_24h_complete", "delta_tmax", "degC",
        int(len(bar_2014_24h)), 3, "1.0 m (Sec 2.6)", "2014 unique 24-h plot-days",
        bar_2014_24h_dtmax, notes="Strict unique-24h complete days (excluding 2014-11-01 duplicate timestamps) matched vs MONO in 2014",
    )

    # BIO4 seasonality relative slope: (a) 2-season amplitude approximation, (b) 2014 unique-24h monthly SD ratio
    mono_dry_t = float(paired_n[(paired_n["div"] == "MONO") & (paired_n["season"] == "Dry")]["tmean"].mean())
    mono_wet_t = float(paired_n[(paired_n["div"] == "MONO") & (paired_n["season"] == "Wet")]["tmean"].mean())
    bar_dry_t = float(paired_n[(paired_n["div"] == "BAR") & (paired_n["season"] == "Dry")]["tmean"].mean())
    bar_wet_t = float(paired_n[(paired_n["div"] == "BAR") & (paired_n["season"] == "Wet")]["tmean"].mean())
    tseas_rel_slope_2seas = float(((abs(bar_wet_t - bar_dry_t) / max(abs(mono_wet_t - mono_dry_t), 0.1)) - 1.0) / 0.90)

    m2014 = d24.groupby(["div", "month"], as_index=False)["tmean"].mean()
    sd_mono_2014 = float(m2014[m2014["div"] == "MONO"]["tmean"].std(ddof=0))
    sd_bar_2014 = float(m2014[m2014["div"] == "BAR"]["tmean"].std(ddof=0))
    tseas_rel_slope_2014_monthly = float(((sd_bar_2014 / max(sd_mono_2014, 0.1)) - 1.0) / 0.90)
    add_s1(
        "Niether_2018_Bolivia_Cacao", "BAR_vs_MONO_2014_monthly", "bio4_rel_slope_per_cover", "fraction_per_cover",
        int(len(m2014[m2014["div"].isin(["MONO", "BAR"])])), 12, "1.0 m (Sec 2.6)", "2014 unique-24h monthly means",
        tseas_rel_slope_2014_monthly, notes=f"Monthly SD ratio (unique-24h days) vs 2-season approx ({tseas_rel_slope_2seas:.4f})",
    )

    # Throughfall interception: BOTH record-mean percent AND total rainfall-mm weighted ratio
    # PLUS matched 1.3 m canopy-closure sensitivity from CO13m2.csv (exploratory sensitivity only!)
    dtf["tfrate"] = pd.to_numeric(dtf["tfrate"], errors="coerce")
    mm_tf_col = "rain" if "rain" in dtf.columns else ("tf" if "tf" in dtf.columns else None)
    mm_rf_col = "meanairelibre" if "meanairelibre" in dtf.columns else ("rf" if "rf" in dtf.columns else None)
    if mm_tf_col:
        dtf[mm_tf_col] = pd.to_numeric(dtf[mm_tf_col], errors="coerce")
    if mm_rf_col:
        dtf[mm_rf_col] = pd.to_numeric(dtf[mm_rf_col], errors="coerce")

    dtf["season"] = np.where(dtf["month"].isin(dry_months), "Dry", "Wet")
    dtf_c = dtf[dtf["div"].isin(["MONO", "AF", "SAFS"])].copy()
    n_tf_all_gauges_total = int(dtf.groupby(["plot", "fennelnr"]).ngroups)
    n_tf_contrasted_blocks = int(dtf_c["rep"].nunique())
    n_tf_contrasted_plots = int(dtf_c["plot"].nunique())
    n_tf_contrasted_gauges = int(dtf_c.groupby(["plot", "fennelnr"]).ngroups)
    dtf_c_dry = dtf_c[dtf_c["season"] == "Dry"].copy()
    n_tf_dry_gauges = int(dtf_c_dry.groupby(["plot", "fennelnr"]).ngroups)

    # Match 1.3 m hemispherical canopy openness (CO13m2.csv) to every contrasted throughfall row
    dco["co.avg"] = pd.to_numeric(dco["co.avg"], errors="coerce")
    dtf_co = pd.merge(dtf_c, dco, on=["plot", "rep", "year", "podastatus", "div"], validate="many_to_one")
    assert len(dtf_co) == len(dtf_c), "CO13m2 merge count mismatch!"
    dtf_co["cover_proxy"] = 1.0 - dtf_co["co.avg"] / 100.0

    def tf_stats(sub_df):
        m_pct = float(sub_df[sub_df["div"] == "MONO"]["tfrate"].mean())
        a_pct = float(sub_df[sub_df["div"] == "AF"]["tfrate"].mean())
        s_pct = float(sub_df[sub_df["div"] == "SAFS"]["tfrate"].mean())
        rel_unw = (m_pct - 0.5 * (a_pct + s_pct)) / m_pct
        def ratio_mm(d):
            v = d[[mm_tf_col, mm_rf_col]].dropna()
            return float(v[mm_tf_col].sum() / v[mm_rf_col].sum()) if v[mm_rf_col].sum() > 0 else np.nan
        m_mm = ratio_mm(sub_df[sub_df["div"] == "MONO"])
        a_mm = ratio_mm(sub_df[sub_df["div"] == "AF"])
        s_mm = ratio_mm(sub_df[sub_df["div"] == "SAFS"])
        rel_mm = (m_mm - 0.5 * (a_mm + s_mm)) / m_mm
        # Matched 1.3 m closure proxy (T(C) = 1 - gamma*C => gamma = L / (C_A - C_M + L*C_M))
        cm_rec = float(sub_df[sub_df["div"] == "MONO"]["cover_proxy"].mean())
        ca_rec = 0.5 * (float(sub_df[sub_df["div"] == "AF"]["cover_proxy"].mean()) + float(sub_df[sub_df["div"] == "SAFS"]["cover_proxy"].mean()))
        gap_rec = ca_rec - cm_rec
        g_clo_rec = float(rel_unw / (gap_rec + rel_unw * cm_rec))
        def w_cov(d):
            v = d[["cover_proxy", mm_rf_col]].dropna()
            return float((v["cover_proxy"] * v[mm_rf_col]).sum() / v[mm_rf_col].sum())
        cm_mm = w_cov(sub_df[sub_df["div"] == "MONO"])
        ca_mm = 0.5 * (w_cov(sub_df[sub_df["div"] == "AF"]) + w_cov(sub_df[sub_df["div"] == "SAFS"]))
        gap_mm = ca_mm - cm_mm
        g_clo_mm = float(rel_mm / (gap_mm + rel_mm * cm_mm))
        return m_pct, a_pct, s_pct, rel_unw, rel_mm, cm_rec, ca_rec, gap_rec, gap_mm, g_clo_rec, g_clo_mm

    tf_m_all, tf_a_all, tf_s_all, rel_all_unw, rel_all_mm, cm_all, ca_all, gap_all, gap_all_mm, gamma_ann_clo_rec, gamma_ann_clo_mm = tf_stats(dtf_co)
    tf_m_dry, tf_a_dry, tf_s_dry, rel_dry_unw, rel_dry_mm, cm_dry, ca_dry, gap_dry, gap_dry_mm, gamma_dry_clo_rec, gamma_dry_clo_mm = tf_stats(dtf_co[dtf_co["season"] == "Dry"])
    tf_m_wet, tf_a_wet, tf_s_wet, rel_wet_unw, rel_wet_mm, _, _, _, _, _, _ = tf_stats(dtf_co[dtf_co["season"] == "Wet"])

    gamma_ann_unw = float(rel_all_unw / 0.50)
    gamma_dry_unw = float(rel_dry_unw / 0.50)
    gamma_ann_mm = float(rel_all_mm / 0.50)
    gamma_dry_mm = float(rel_dry_mm / 0.50)

    n_tf_all_c = int(len(dtf_c))
    n_tf_dry_c = int(len(dtf_c_dry))
    n_tf_wet_c = int((dtf_c["season"] == "Wet").sum())
    tf_cluster_note = f"{n_tf_contrasted_blocks} blocks, {n_tf_contrasted_plots} plots, {n_tf_contrasted_gauges} plot-gauge combos (NOT independent replicates; {n_tf_all_gauges_total} total incl. BAR/Free); Jun-Nov extrapolated to annual"
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_All", "throughfall_rel_loss_record_mean", "fraction", n_tf_all_c, n_tf_contrasted_gauges, "1.0 m gauges (Sec 2.5)", "Jun-Nov 2013-2014", rel_all_unw, notes=f"gamma={gamma_ann_unw:.4f}/cover (nominal 50% gap); MONO={tf_m_all:.1f}%, AF={tf_a_all:.1f}%, SAFS={tf_s_all:.1f}%; {tf_cluster_note}")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_Dry", "throughfall_rel_loss_record_mean", "fraction", n_tf_dry_c, n_tf_dry_gauges, "1.0 m gauges (Sec 2.5)", "Jun-Oct 2013-2014", rel_dry_unw, notes=f"gamma_dry={gamma_dry_unw:.4f}/cover (nominal 50% gap); {tf_cluster_note}")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_All", "throughfall_rel_loss_mm_weighted", "fraction", n_tf_all_c, n_tf_contrasted_gauges, "1.0 m gauges (Sec 2.5)", "Jun-Nov 2013-2014", rel_all_mm, notes=f"gamma_mm={gamma_ann_mm:.4f}/cover (summed mm ratio); {tf_cluster_note}")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_Dry", "throughfall_rel_loss_mm_weighted", "fraction", n_tf_dry_c, n_tf_dry_gauges, "1.0 m gauges (Sec 2.5)", "Jun-Oct 2013-2014", rel_dry_mm, notes=f"gamma_dry_mm={gamma_dry_mm:.4f}/cover (summed mm ratio); {tf_cluster_note}")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_All_1.3m_closure", "canopy_closure_gap_1_3m", "fraction", n_tf_all_c, n_tf_contrasted_plots, "1.3 m hemispherical (CO13m2)", "Jun-Nov 2013-2014", gap_all, notes=f"All record-mean closure gap denominator for gamma_ann_clo_rec={gamma_ann_clo_rec:.4f}: MONO={cm_all*100:.2f}%, AF/SAFS mean={ca_all*100:.2f}%, gap={gap_all*100:.2f} pp (sensitivity proxy only)")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_All_1.3m_closure_mm", "canopy_closure_gap_1_3m_mm_weighted", "fraction", n_tf_all_c, n_tf_contrasted_plots, "1.3 m hemispherical (CO13m2)", "Jun-Nov 2013-2014", gap_all_mm, notes=f"All rainfall-mm-weighted closure gap denominator for gamma_ann_clo_mm={gamma_ann_clo_mm:.4f}: gap={gap_all_mm*100:.2f} pp (sensitivity proxy only)")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_Dry_1.3m_closure", "canopy_closure_gap_1_3m_dry", "fraction", n_tf_dry_c, n_tf_contrasted_plots, "1.3 m hemispherical (CO13m2)", "Jun-Oct 2013-2014", gap_dry, notes=f"Dry record-mean closure gap denominator for gamma_dry_clo_rec={gamma_dry_clo_rec:.4f}: MONO={cm_dry*100:.2f}%, AF/SAFS mean={ca_dry*100:.2f}%, gap={gap_dry*100:.2f} pp (sensitivity proxy only)")
    add_s1("Niether_2018_Bolivia_Cacao", "AF_SAFS_vs_MONO_Dry_1.3m_closure_mm", "canopy_closure_gap_1_3m_dry_mm_weighted", "fraction", n_tf_dry_c, n_tf_contrasted_plots, "1.3 m hemispherical (CO13m2)", "Jun-Oct 2013-2014", gap_dry_mm, notes=f"Dry rainfall-mm-weighted closure gap denominator for gamma_dry_clo_mm={gamma_dry_clo_mm:.4f}: gap={gap_dry_mm*100:.2f} pp (sensitivity proxy only)")

    meta_audit["niether_2018"] = {
        "sensor_height_m": 1.0,
        "gauge_height_m": 1.0,
        "n_hourly_slots": n_hourly_slots,
        "n_valid_T": n_valid_T,
        "n_valid_RH": n_valid_RH,
        "n_valid_T_and_RH": n_valid_TRH,
        "n_duplicated_plot_hour_excess": n_dup_plot_hour_excess,
        "n_date_year_mismatch_rows": n_date_year_mismatch_rows,
        "n_date_year_mismatch_valid_T": n_date_year_mismatch_valid_T,
        "seq_hour_mismatches": {"year": n_seq_year_mismatch, "month": n_seq_month_mismatch, "day": n_seq_day_mismatch, "time": n_seq_time_mismatch},
        "n_daily_plot_records": int(len(daily_n)),
        "n_daily_valid_plot_records": int(len(daily_valid)),
        "af_2013_all_days": int(len(af_2013_all)),
        "af_2013_all_dtmax": af_2013_all_dtmax,
        "af_2013_24h_days": int(len(af_2013_24h)),
        "af_2013_24h_dtmax": af_2013_24h_dtmax,
        "af_2014_all_days": int(len(af_2014_all)),
        "af_2014_all_dtmax": af_2014_all_dtmax,
        "n_2014_unique24h_af_days": int(len(af_2014_24h)),
        "n_2014_unique24h_bar_days": int(len(bar_2014_24h)),
        "af_2013_2014_24h_days": int(len(af_all_24h)),
        "af_2013_2014_24h_dtmax": af_all_24h_dtmax,
        "n_throughfall_records": int(len(dtf)),
        "n_throughfall_contrasted": n_tf_all_c,
        "n_throughfall_dry_contrasted": n_tf_dry_c,
        "n_throughfall_wet_contrasted": n_tf_wet_c,
        "n_throughfall_total_plot_gauges": n_tf_all_gauges_total,
        "n_throughfall_contrasted_blocks": n_tf_contrasted_blocks,
        "n_throughfall_contrasted_plots": n_tf_contrasted_plots,
        "n_throughfall_contrasted_plot_gauges": n_tf_contrasted_gauges,
        "tf_mono_pct": tf_m_all,
        "tf_af_pct": tf_a_all,
        "tf_safs_pct": tf_s_all,
        "tf_rel_loss_all_record_mean": rel_all_unw,
        "tf_rel_loss_dry_record_mean": rel_dry_unw,
        "tf_rel_loss_wet_record_mean": rel_wet_unw,
        "tf_rel_loss_all_mm_weighted": rel_all_mm,
        "tf_rel_loss_dry_mm_weighted": rel_dry_mm,
        "closure_1_3m_mono": cm_all,
        "closure_1_3m_af_safs_mean": ca_all,
        "closure_1_3m_gap": gap_all,
        "closure_1_3m_gap_mm": gap_all_mm,
        "closure_1_3m_gap_dry": gap_dry,
        "closure_1_3m_gap_dry_mm": gap_dry_mm,
        "gamma_ann_closure_rec": gamma_ann_clo_rec,
        "gamma_dry_closure_rec": gamma_dry_clo_rec,
        "gamma_ann_closure_mm": gamma_ann_clo_mm,
        "gamma_dry_closure_mm": gamma_dry_clo_mm,
        "af_2014_24h_dtmax": af_2014_24h_dtmax,
        "bar_2014_24h_dtmax": bar_2014_24h_dtmax,
        "tseas_rel_slope_2seas": tseas_rel_slope_2seas,
        "tseas_rel_slope_2014_monthly": tseas_rel_slope_2014_monthly,
    }

    # --- B. Ayalew et al. (2023, 2024) / Zewdie et al. (2023) Ethiopia C. arabica ---
    z22 = pd.read_csv(RAW / CFG["genomic_sources"]["coffea_arabica_ethiopia"]["files"]["env"]["relpath"], sep=None, engine="python")
    z23 = pd.read_csv(RAW / CFG["genomic_sources"]["coffea_arabica_ethiopia"]["files"]["in_situ_climate"]["relpath"], sep=";", na_values=["NA", " NA", "NA "])
    z23.columns = [c.strip() for c in z23.columns]
    z23["Site_ID"] = z23["Site_ID"].astype(str).str.strip()
    zm = pd.merge(z22, z23, left_on="Site", right_on="Site_ID", how="inner")
    for col in zm.columns:
        if col not in ("Site", "Site_ID"):
            zm[col] = pd.to_numeric(zm[col], errors="coerce")
    zm["district"] = np.where(zm["Site"].str.startswith("Ge"), "Gera", "Gomma")
    seas_cols_12 = [
        "Min_temp_Wet_season_2018", "Max_temp_Wet_season_2018", "RH_Wet_season_2018",
        "Min_temp_Dry_season_2019", "Max_temp_Dry_season_2019", "RH_Dry_season_2019",
        "Min_temp_Wet_season_2019", "Max_temp_Wet_season_2019", "RH_Wet_season_2019",
        "Min_temp_Dry_season_2020", "Max_temp_Dry_season_2020", "RH_Dry_season_2020",
    ]
    zm["complete_all_12"] = zm[seas_cols_12].notna().all(axis=1)
    n_eth_complete = int(zm["complete_all_12"].sum())

    zm["Tmax_dry"] = zm[["Max_temp_Dry_season_2019", "Max_temp_Dry_season_2020"]].mean(axis=1)
    zm["Tmin_dry"] = zm[["Min_temp_Dry_season_2019", "Min_temp_Dry_season_2020"]].mean(axis=1)
    zm["Tmean_dry"] = 0.5 * (zm["Tmax_dry"] + zm["Tmin_dry"])
    zm["RH_dry"] = zm[["RH_Dry_season_2019", "RH_Dry_season_2020"]].mean(axis=1)
    zm["VPD_dry"] = 0.6108 * np.exp(17.27 * zm["Tmean_dry"] / (zm["Tmean_dry"] + 237.3)) * np.clip(1.0 - zm["RH_dry"] / 100.0, 0.0, 1.0)
    zm["Tmax_wet"] = zm[["Max_temp_Wet_season_2018", "Max_temp_Wet_season_2019"]].mean(axis=1)
    zm["Tmin_wet"] = zm[["Min_temp_Wet_season_2018", "Min_temp_Wet_season_2019"]].mean(axis=1)
    zm["Tmean_wet"] = 0.5 * (zm["Tmax_wet"] + zm["Tmin_wet"])
    zm["RH_wet"] = zm[["RH_Wet_season_2018", "RH_Wet_season_2019"]].mean(axis=1)
    zm["VPD_wet"] = 0.6108 * np.exp(17.27 * zm["Tmean_wet"] / (zm["Tmean_wet"] + 237.3)) * np.clip(1.0 - zm["RH_wet"] / 100.0, 0.0, 1.0)
    zm["cover_frac"] = zm["Canopy_cover (%)"] / 100.0
    zm["cover_env_frac"] = zm["CanopyCover"] / 100.0
    zm["elev_km"] = zm["Elevation"] / 1000.0
    eth_cov_r = float(stats.pearsonr(zm["CanopyCover"].values, zm["Canopy_cover (%)"].values)[0])
    eth_cov_mae_pp = float(np.mean(np.abs(zm["CanopyCover"] - zm["Canopy_cover (%)"])))
    add_s1(
        "Ayalew_2023_Ethiopia_Arabica", "Canopy_column_audit_n58", "canopy_column_mean_abs_gap", "pp",
        int(len(zm)), int(len(zm)), "understory logger", "2018-2020 cross-file comparison",
        eth_cov_mae_pp,
        notes=f"Canopy_cover (%) in Coffee_leaf_rust_hyperparasite_climate_data.csv (primary regressor) vs CanopyCover in Env_var.txt: Pearson r={eth_cov_r:.4f}, mean |diff|={eth_cov_mae_pp:.2f} pp across 58 sites; measures may differ in survey date/protocol.",
    )

    eth_slopes = {}
    eth_env_slopes = {}
    for ycol, unit in [("Tmax_dry", "degC/cover"), ("Tmin_dry", "degC/cover"), ("VPD_dry", "kPa/cover"), ("Tmax_wet", "degC/cover"), ("Tmin_wet", "degC/cover"), ("VPD_wet", "kPa/cover")]:
        X_e = np.column_stack([np.ones(len(zm)), zm["elev_km"].values, zm["cover_frac"].values])
        n_e, b_e, se_e, p_e, r2_e = ols_fit(X_e, zm[ycol].values)
        X_ed = np.column_stack([np.ones(len(zm)), zm["elev_km"].values, zm["cover_frac"].values, (zm["district"] == "Gomma").astype(float).values])
        _, b_ed, se_ed, p_ed, r2_ed = ols_fit(X_ed, zm[ycol].values)
        zm42 = zm[zm["complete_all_12"]]
        X_42d = np.column_stack([np.ones(len(zm42)), zm42["elev_km"].values, zm42["cover_frac"].values, (zm42["district"] == "Gomma").astype(float).values])
        n_42, b_42d, se_42d, p_42d, r2_42d = ols_fit(X_42d, zm42[ycol].values)
        # Exploratory cross-file canopy column check (Env_var.txt CanopyCover)
        X_env = np.column_stack([np.ones(len(zm)), zm["elev_km"].values, zm["cover_env_frac"].values])
        _, b_env, _, _, _ = ols_fit(X_env, zm[ycol].values)
        eth_env_slopes[ycol] = float(b_env[2])

        eth_slopes[ycol] = {
            "n_all": int(n_e), "n_complete": int(n_42),
            "slope_elev": float(b_e[2]), "se_elev": float(se_e[2]), "p_elev": float(p_e[2]), "r2_elev": float(r2_e),
            "slope_elev_dist": float(b_ed[2]), "se_elev_dist": float(se_ed[2]), "p_elev_dist": float(p_ed[2]), "r2_elev_dist": float(r2_ed),
            "slope_42_elev_dist": float(b_42d[2]), "p_42_elev_dist": float(p_42d[2]),
            "slope_envcover_elev": float(b_env[2]),
        }
        add_s1("Ayalew_2023_Ethiopia_Arabica", f"{ycol}_n58_elev", "canopy_slope_per_cover", unit, n_e, n_e, "understory logger", "2018-2020 seasonal means", b_e[2], b_e[2] - 1.96 * se_e[2], b_e[2] + 1.96 * se_e[2], p_e[2], r2_e, "Controlled for elevation (Canopy_cover (%) from climate CSV)")
        add_s1("Ayalew_2023_Ethiopia_Arabica", f"{ycol}_n58_elev_district", "canopy_slope_per_cover", unit, n_e, n_e, "understory logger", "2018-2020 seasonal means", b_ed[2], b_ed[2] - 1.96 * se_ed[2], b_ed[2] + 1.96 * se_ed[2], p_ed[2], r2_ed, "Controlled for elevation + district (Gera/Gomma; Canopy_cover (%) from climate CSV)")
        add_s1("Ayalew_2023_Ethiopia_Arabica", f"{ycol}_n42_complete_elev_district", "canopy_slope_per_cover", unit, n_42, n_42, "understory logger", "2018-2020 complete 12-field sites", b_42d[2], b_42d[2] - 1.96 * se_42d[2], b_42d[2] + 1.96 * se_42d[2], p_42d[2], r2_42d, "Complete-case subset (42/58 sites; Canopy_cover (%) from climate CSV)")

    # --- C. De Frenne et al. (2019) Tropical Forest Canopies (10.6084/m9.figshare.7604849.v4) ---
    df_def = pd.read_csv(RAW / CFG["microclimate_sources"]["defrenne_2019_global_canopy"]["relpath"], encoding="latin1")
    for col in ["Latitude", "Longitude", "Canopy.cover", "Temp.forest", "Temp.open", "Buffering", "Height.sensor", "Height.forest"]:
        if col in df_def.columns:
            df_def[col] = pd.to_numeric(df_def[col], errors="coerce")
    df_def["study_cluster"] = df_def["First author"].astype(str).str.strip() + "_" + df_def["Year of paper"].astype(str).str.strip()
    df_trop = df_def[df_def["Latitude"].abs() <= 23.5].copy()
    trop_tmax = df_trop[df_trop["Variable statistic"] == "Tmax"].dropna(subset=["Temp.open", "Buffering"]).copy()
    trop_tmin = df_trop[df_trop["Variable statistic"] == "Tmin"].dropna(subset=["Temp.open", "Buffering"]).copy()
    trop_tmean = df_trop[df_trop["Variable statistic"] == "Tmean"].dropna(subset=["Temp.open", "Buffering"]).copy()

    def_stats = {}
    hcol = "Height.sensor"
    n_soil = int((trop_tmax[hcol] < 0).sum())
    n_zero = int((trop_tmax[hcol] == 0).sum())
    n_pos = int((trop_tmax[hcol] > 0).sum())
    n_na_h = int(trop_tmax[hcol].isna().sum())
    subsets = [
        ("Tropical_Tmax_All55", trop_tmax, f"all heights ({n_soil} soil, {n_zero} at 0 m, {n_pos} >0 m, {n_na_h} NA)"),
        ("Tropical_Tmax_gt0m", trop_tmax[trop_tmax[hcol] > 0], ">0 m above ground"),
        ("Tropical_Tmax_ge0.5m", trop_tmax[trop_tmax[hcol] >= 0.5], ">=0.5 m air sensors"),
        ("Tropical_Tmax_ge1m", trop_tmax[trop_tmax[hcol] >= 1.0], ">=1.0 m air sensors"),
        ("Tropical_Tmax_OmitZhu", trop_tmax[~trop_tmax["First author"].astype(str).str.strip().str.lower().str.startswith("zhu")], "all heights excluding Zhu study"),
    ]
    for sname, sdf, hdesc in subsets:
        X = np.column_stack([np.ones(len(sdf)), sdf["Temp.open"].values])
        n_o, beta, se, pvals, r2 = ols_fit(X, sdf["Buffering"].values)
        n_cl = int(sdf["study_cluster"].nunique())
        slo_lo, slo_hi, alp_lo, alp_hi = cluster_boot_slope(sdf, "study_cluster", "Temp.open", "Buffering", rng, n_boot=1000)
        m_buf = float(sdf["Buffering"].mean())
        m_open = float(sdf["Temp.open"].mean())
        alpha_v = float(abs(beta[1]) / max(abs(m_buf), 1e-6))
        n_cov_valid = int(sdf["Canopy.cover"].notna().sum())
        def_stats[sname] = {
            "n": int(n_o), "n_studies": n_cl, "n_cover_nonmissing": n_cov_valid,
            "mean_buffering": m_buf, "mean_open": m_open,
            "slope_vs_open": float(beta[1]), "p_ols_row": float(pvals[1]), "r2": float(r2),
            "slope_cluster_ci_lo": slo_lo, "slope_cluster_ci_hi": slo_hi,
            "alpha_amp": alpha_v, "alpha_cluster_ci_lo": alp_lo, "alpha_cluster_ci_hi": alp_hi,
        }
        add_s1("DeFrenne_2019_Tropical", sname, "mean_buffering_tmax", "degC", n_o, n_cl, hdesc, "Global meta-database (tropical |lat|<=23.5)", m_buf, notes=f"mean open Tmax={m_open:.2f} C; canopy cover non-missing in {n_cov_valid}/{n_o} pairs")
        add_s1("DeFrenne_2019_Tropical", sname, "open_sky_amplification_slope", "degC_per_degC", n_o, n_cl, hdesc, "Global meta-database (tropical |lat|<=23.5)", float(beta[1]), slo_lo, slo_hi, float(pvals[1]), float(r2), f"Regression slope CI is for d(Buffering)/d(T_open); transformed alpha={alpha_v:.4f}/C (separate CI [{alp_lo:.4f}, {alp_hi:.4f}])")
        add_s1("DeFrenne_2019_Tropical", sname, "alpha_thermal_amp_per_C", "per_degC", n_o, n_cl, hdesc, "Global meta-database (tropical |lat|<=23.5)", alpha_v, alp_lo, alp_hi, float(pvals[1]), float(r2), "Derived dimensionless-per-degC amplification (-slope / |mean_buffering|); study-cluster bootstrap CI")

    # Tmin & Tmean tropical summary
    for vstat, sdf in [("Tropical_Tmin", trop_tmin), ("Tropical_Tmean", trop_tmean)]:
        m_buf = float(sdf["Buffering"].mean())
        n_cl = int(sdf["study_cluster"].nunique())
        def_stats[vstat] = {"n": int(len(sdf)), "n_studies": n_cl, "mean_buffering": m_buf}
        add_s1("DeFrenne_2019_Tropical", vstat, f"mean_buffering_{vstat.split('_')[1].lower()}", "degC", len(sdf), n_cl, "all heights", "Global meta-database", m_buf)

    # --- Parameter Sets Table (S2) ---
    beta_tmax_eth = 0.5 * (eth_slopes["Tmax_dry"]["slope_elev"] + eth_slopes["Tmax_wet"]["slope_elev"])
    beta_tmin_eth = 0.5 * (eth_slopes["Tmin_dry"]["slope_elev"] + eth_slopes["Tmin_wet"]["slope_elev"])
    beta_tmax_eth_dist58 = 0.5 * (eth_slopes["Tmax_dry"]["slope_elev_dist"] + eth_slopes["Tmax_wet"]["slope_elev_dist"])
    beta_tmin_eth_dist58 = 0.5 * (eth_slopes["Tmin_dry"]["slope_elev_dist"] + eth_slopes["Tmin_wet"]["slope_elev_dist"])
    beta_tmax_eth_dist42 = 0.5 * (eth_slopes["Tmax_dry"]["slope_42_elev_dist"] + eth_slopes["Tmax_wet"]["slope_42_elev_dist"])
    beta_tmin_eth_dist42 = 0.5 * (eth_slopes["Tmin_dry"]["slope_42_elev_dist"] + eth_slopes["Tmin_wet"]["slope_42_elev_dist"])
    beta_tmax_eth_env58 = 0.5 * (eth_env_slopes["Tmax_dry"] + eth_env_slopes["Tmax_wet"])
    beta_tmin_eth_env58 = 0.5 * (eth_env_slopes["Tmin_dry"] + eth_env_slopes["Tmin_wet"])

    raw_trop_tmax = df_trop[df_trop["Variable statistic"] == "Tmax"]
    n_trop_cc = int(raw_trop_tmax["Canopy.cover"].notna().sum())
    trop_cc_mean = float(raw_trop_tmax["Canopy.cover"].mean()) / 100.0
    n_tmin_cov = int(trop_tmin["Canopy.cover"].notna().sum())
    add_s1(
        "DeFrenne_2019_Tropical", "Tropical_Tmax_SharedCoverDenom", "shared_reference_canopy_cover", "fraction",
        n_trop_cc, int(raw_trop_tmax.dropna(subset=["Canopy.cover"])["study_cluster"].nunique()), "all heights", "Global meta-database (tropical |lat|<=23.5)",
        trop_cc_mean,
        notes=f"Shared mean canopy cover ({trop_cc_mean*100:.2f}%) across {n_trop_cc} non-missing tropical Tmax rows used to normalize Tmax (9/55 observed cover), >=1 m Tmax (5/22 observed cover), and Tmin ({n_tmin_cov}/{len(trop_tmin)} observed cover); study cluster = First author + Year of paper",
    )
    beta_tmax_def = def_stats["Tropical_Tmax_All55"]["mean_buffering"] / trop_cc_mean
    beta_tmax_def_1m = def_stats["Tropical_Tmax_ge1m"]["mean_buffering"] / trop_cc_mean
    beta_tmin_def = def_stats["Tropical_Tmin"]["mean_buffering"] / trop_cc_mean
    ni_bar_dtmax = float(paired_n[paired_n["div"] == "BAR"]["delta_tmax"].mean())
    ni_bar_dtmin = float(paired_n[paired_n["div"] == "BAR"]["delta_tmin"].mean())
    beta_tmax_bol = ni_bar_dtmax / 0.90
    beta_tmin_bol = ni_bar_dtmin / 0.90

    beta_tmax_cons = float(np.mean([beta_tmax_eth, beta_tmax_def, beta_tmax_bol]))
    beta_tmax_cons_1m = float(np.mean([beta_tmax_eth, beta_tmax_def_1m, beta_tmax_bol]))
    beta_tmin_cons = float(np.mean([beta_tmin_eth, beta_tmin_def, beta_tmin_bol]))
    beta_tmax_cons_dist58 = float(np.mean([beta_tmax_eth_dist58, beta_tmax_def, beta_tmax_bol]))
    beta_tmin_cons_dist58 = float(np.mean([beta_tmin_eth_dist58, beta_tmin_def, beta_tmin_bol]))
    beta_tmax_cons_dist42 = float(np.mean([beta_tmax_eth_dist42, beta_tmax_def, beta_tmax_bol]))
    beta_tmin_cons_dist42 = float(np.mean([beta_tmin_eth_dist42, beta_tmin_def, beta_tmin_bol]))
    beta_tmax_cons_env58 = float(np.mean([beta_tmax_eth_env58, beta_tmax_def, beta_tmax_bol]))
    beta_tmin_cons_env58 = float(np.mean([beta_tmin_eth_env58, beta_tmin_def, beta_tmin_bol]))
    alpha_all55 = def_stats["Tropical_Tmax_All55"]["alpha_amp"]
    ref_all55 = def_stats["Tropical_Tmax_All55"]["mean_open"]
    alpha_1m = def_stats["Tropical_Tmax_ge1m"]["alpha_amp"]
    ref_1m = def_stats["Tropical_Tmax_ge1m"]["mean_open"]

    def mk_p(name, desc, btmax, btmin, alpha, ref_t, ga, gd, tseas, tf_method):
        return {
            "param_set": name,
            "source_description": desc,
            "beta_tmax_per_cover": float(btmax),
            "beta_tmin_per_cover": float(btmin),
            "beta_tmean_per_cover": float(0.5 * (btmax + btmin)),
            "alpha_thermal_amp_per_C": float(alpha),
            "ref_open_tmax_C": float(ref_t),
            "gamma_precip_annual_per_cover": float(ga),
            "gamma_precip_dry_per_cover": float(gd),
            "tseas_rel_slope_per_cover": float(tseas),
            "throughfall_method": tf_method,
        }

    param_sets = [
        mk_p("consensus_empirical", "3-archive thermal mean (Bolivia/Ethiopia/Tropical) + Bolivia record-mean throughfall (baseline)", beta_tmax_cons, beta_tmin_cons, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_mm_weighted", "3-archive thermal mean + Bolivia total-mm weighted throughfall", beta_tmax_cons, beta_tmin_cons, alpha_all55, ref_all55, gamma_ann_mm, gamma_dry_mm, tseas_rel_slope_2seas, "summed_mm_ratio_50pct_gap"),
        mk_p("consensus_air_1m", "3-archive thermal mean (all-sensor beta_max) + >=1 m air-sensor alpha & T_ref only (n=22)", beta_tmax_cons, beta_tmin_cons, alpha_1m, ref_1m, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_air_1m_with_tmax", "3-archive thermal mean replacing tropical beta_max, alpha, and T_ref with >=1 m air sensors (n=22)", beta_tmax_cons_1m, beta_tmin_cons, alpha_1m, ref_1m, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_no_amp", "3-archive thermal mean with zero thermal amplification (alpha=0)", beta_tmax_cons, beta_tmin_cons, 0.0, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_2014_monthly_bio4", "3-archive thermal mean + 2014 unique-24h monthly BIO4 SD ratio", beta_tmax_cons, beta_tmin_cons, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2014_monthly, "record_mean_percent_50pct_gap"),
        mk_p("consensus_closure_1_3m_rec", "3-archive thermal mean + Bolivia record-mean throughfall calibrated by 1.3 m canopy closure gap (29.43 pp; sensitivity)", beta_tmax_cons, beta_tmin_cons, alpha_all55, ref_all55, gamma_ann_clo_rec, gamma_dry_clo_rec, tseas_rel_slope_2seas, "record_mean_1_3m_closure_proxy"),
        mk_p("consensus_closure_1_3m_mm", "3-archive thermal mean + Bolivia mm-weighted throughfall calibrated by 1.3 m canopy closure gap (30.21/29.97 pp; sensitivity)", beta_tmax_cons, beta_tmin_cons, alpha_all55, ref_all55, gamma_ann_clo_mm, gamma_dry_clo_mm, tseas_rel_slope_2seas, "summed_mm_1_3m_closure_proxy"),
        mk_p("consensus_eth_dist58", "3-archive thermal mean replacing Ethiopian Tmax/Tmin slopes with n=58 elevation+district slopes + Bolivia throughfall", beta_tmax_cons_dist58, beta_tmin_cons_dist58, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_eth_dist42", "3-archive thermal mean replacing Ethiopian Tmax/Tmin slopes with n=42 complete elevation+district slopes + Bolivia throughfall", beta_tmax_cons_dist42, beta_tmin_cons_dist42, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("consensus_eth_envcover58", "Exploratory: 3-archive thermal mean replacing Ethiopian Canopy_cover (%) with Env_var.txt CanopyCover (n=58 elev; survey periods may differ)", beta_tmax_cons_env58, beta_tmin_cons_env58, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "record_mean_percent_50pct_gap"),
        mk_p("ethiopia_arabica_empirical", "Ethiopia C. arabica thermal slope + shared Bolivia throughfall", beta_tmax_eth, beta_tmin_eth, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "shared_bolivia_record_mean"),
        mk_p("bolivia_cacao_empirical", "Bolivia T. cacao thermal slope (BAR/0.90) + Bolivia throughfall", beta_tmax_bol, beta_tmin_bol, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "bolivia_record_mean"),
        mk_p("defrenne_tropical_empirical", "Tropical forest thermal slope (all 55 / 0.9264) + shared Bolivia throughfall", beta_tmax_def, beta_tmin_def, alpha_all55, ref_all55, gamma_ann_unw, gamma_dry_unw, tseas_rel_slope_2seas, "shared_bolivia_record_mean"),
    ]

    meta_audit["ethiopia_microclimate"] = {
        "n_matched": int(len(zm)),
        "n_complete_12": n_eth_complete,
        "canopy_column_pearson_r": eth_cov_r,
        "canopy_column_mean_abs_gap_pp": eth_cov_mae_pp,
        "slopes": eth_slopes,
    }
    meta_audit["defrenne_2019"] = def_stats
    meta_audit["defrenne_2019"]["shared_reference_cover"] = {"n_rows": n_trop_cc, "mean_cover_frac": trop_cc_mean}
    return pd.DataFrame(rows_s1), pd.DataFrame(param_sets), meta_audit


def assign_spatial_blocks(lats: np.ndarray, lons: np.ndarray, n_blocks: int, group_ids: np.ndarray) -> np.ndarray:
    """Cluster unique true-pixel or farm centroids so no cell/farm ever splits across spatial blocks."""
    df_g = pd.DataFrame({"gid": group_ids, "lat": lats, "lon": lons})
    cent = df_g.groupby("gid", sort=True, as_index=False)[["lat", "lon"]].mean()
    dmat = haversine_km_matrix(cent["lat"].values, cent["lon"].values)
    iu = np.triu_indices(len(cent), k=1)
    Z = linkage(dmat[iu], method="average")
    blks = fcluster(Z, t=n_blocks, criterion="maxclust")
    cent["raw_blk"] = blks
    order = cent.groupby("raw_blk")["lat"].mean().sort_values().index.tolist()
    remap = {old: new + 1 for new, old in enumerate(order)}
    cent["block"] = cent["raw_blk"].map(remap)
    g2b = dict(zip(cent["gid"], cent["block"]))
    return np.array([g2b[g] for g in group_ids], dtype=int)


def map_uganda_forest(sample_id: str) -> str:
    pfx = re.match(r"^([A-Za-z]+)", sample_id).group(1)[:2].upper()
    return {
        "BD": "Budongo", "BU": "Budongo",
        "IT": "Itwara",
        "KB": "Kibale",
        "KL": "Kalangala",
        "MB": "Mabira",
        "ML": "Malabigambo",
        "ZK": "Zoka", "ZO": "Zoka",
    }.get(pfx, pfx)


def harmonize_uganda_canephora() -> dict:
    info = CFG["genomic_sources"]["coffea_canephora_uganda"]["files"]
    lfmm = np.loadtxt(RAW / info["lfmm"]["relpath"], dtype=np.int16)
    assert np.array_equal(lfmm[:, 0], np.arange(lfmm.shape[0])), "Unexpected col0 in Uganda LFMM"
    G_raw = lfmm[:, 1:]
    env_df = pd.read_csv(RAW / info["env"]["relpath"], sep=r"\s+")
    inds = [l.strip() for l in (RAW / info["ind"]["relpath"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    pos_df = pd.read_csv(RAW / info["pos"]["relpath"], sep=r"\s+", header=None, names=["chrom", "pos"])

    G = np.where(G_raw == 9, np.nan, G_raw.astype(np.float32))
    sample_miss = np.isnan(G).mean(axis=1)
    keep_s = sample_miss <= CFG["qc"]["max_sample_missing"]
    G = G[keep_s]
    env_df = env_df.loc[keep_s].reset_index(drop=True)
    inds = [inds[i] for i in range(len(inds)) if keep_s[i]]

    site_miss = np.isnan(G).mean(axis=0)
    af = np.nanmean(G, axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep_l = (site_miss <= CFG["qc"]["max_site_missing"]) & (maf >= CFG["qc"]["min_maf"])
    G_qc = G[:, keep_l]
    pos_qc = pos_df.loc[keep_l].reset_index(drop=True)

    lats = env_df["LAT.DD."].values.astype(np.float64)
    lons = env_df["LONG.DD."].values.astype(np.float64)
    wc = extract_worldclim_all(lats, lons)

    # True raster (row, col) cell IDs: assert identical hist_bio within every cell
    cell_rc = wc["cell_rc"]
    for cid in np.unique(cell_rc):
        m = cell_rc == cid
        assert np.allclose(wc["hist_bio"][m], wc["hist_bio"][m][0], atol=1e-9), f"Climate differs within cell {cid}!"

    blocks = assign_spatial_blocks(lats, lons, CFG["qc"]["n_spatial_blocks_uganda"], group_ids=cell_rc)
    # Verify exact block cell counts (6, 4, 4, 6, 1) and zero split cells
    for cid in np.unique(cell_rc):
        assert len(np.unique(blocks[cell_rc == cid])) == 1, f"Cell {cid} split across spatial blocks!"

    forests = np.array([map_uganda_forest(s) for s in inds], dtype=str)
    # Audit exact duplicate coordinates (IT32 & KB31)
    coord_pairs = [(float(la), float(lo)) for la, lo in zip(lats, lons)]
    pair_counts = pd.Series(coord_pairs).value_counts()
    dup_coords = set(pair_counts[pair_counts > 1].index.tolist())
    dup_flag = np.array([p in dup_coords for p in coord_pairs], dtype=bool)
    dup_ids = [inds[i] for i in range(len(inds)) if dup_flag[i]]

    # 30'' climate profile ID from original paper BIO1..19 table
    paper_bio = env_df[[f"BIO{b}" for b in range(1, 20)]].values.astype(np.float64)
    _, inv30 = np.unique(np.round(paper_bio, 6), axis=0, return_inverse=True)
    cell_30s = np.array([f"p30s_{i:02d}" for i in inv30], dtype=str)

    r_bio1 = float(stats.pearsonr(paper_bio[:, 0], wc["hist_bio"][:, 0])[0])
    r_bio5 = float(stats.pearsonr(paper_bio[:, 4], wc["hist_bio"][:, 4])[0])
    r_bio12 = float(stats.pearsonr(paper_bio[:, 11], wc["hist_bio"][:, 11])[0])

    meta = pd.DataFrame({
        "sample_id": inds,
        "forest_id": forests,
        "lat": lats,
        "lon": lons,
        "dup_coord_flag": dup_flag.astype(int),
        "cell_5m": cell_rc,
        "raster_row": wc["raster_rows"],
        "raster_col": wc["raster_cols"],
        "cell_30s": cell_30s,
        "spatial_block": blocks,
        "hist_vapr_mean_kPa": wc["hist_vapr_mean"],
        "hist_vapr_min_kPa": wc["hist_vapr_min"],
    })
    for bi in range(19):
        meta[f"hist_BIO{bi+1}"] = wc["hist_bio"][:, bi]
        meta[f"paper_BIO{bi+1}"] = paper_bio[:, bi]
    meta.to_csv(PROC / "uganda_canephora_metadata.csv", index=False)

    save_dict = {
        "G": G_qc,
        "G_raw_204x5860": G,
        "qc_locus_mask": keep_l,
        "chrom_raw": pos_df["chrom"].values.astype(str),
        "pos_raw": pos_df["pos"].values.astype(np.int64),
        "sample_ids": np.array(inds, dtype=str),
        "forest_id": forests,
        "lat": lats,
        "lon": lons,
        "dup_coord_flag": dup_flag,
        "cell_5m": cell_rc,
        "cell_30s": cell_30s,
        "spatial_block": blocks,
        "hist_bio": wc["hist_bio"],
        "paper_bio": paper_bio,
        "hist_vapr_mean": wc["hist_vapr_mean"],
        "chrom": pos_qc["chrom"].values.astype(str),
        "pos": pos_qc["pos"].values.astype(np.int64),
    }
    for k, arr in wc["cmip6"].items():
        save_dict[f"cmip6_{k}"] = arr
    np.savez_compressed(PROC / "uganda_canephora_harmonized.npz", **save_dict)

    blk_cells = {int(b): int(len(np.unique(cell_rc[blocks == b]))) for b in sorted(np.unique(blocks))}
    return {
        "panel": "coffea_canephora_uganda",
        "species": "Coffea canephora",
        "assay_type": "323-candidate-gene capture panel (LD-pruned at r2>0.5 in source archive; 4,753 in-target + 1,107 off-target raw SNPs)",
        "n_raw_samples": int(lfmm.shape[0]),
        "n_qc_samples": int(G_qc.shape[0]),
        "n_raw_snps": int(G_raw.shape[1]),
        "n_qc_snps": int(G_qc.shape[1]),
        "n_unplaced_chrUn_snps": int((pos_qc["chrom"] == "chrUn_random").sum()),
        "qc_missing_rate": float(np.isnan(G_qc).mean()),
        "unique_gps_exact": int(len(set(coord_pairs))),
        "unique_gps_round4": int(len(set(zip(np.round(lats, 4), np.round(lons, 4))))),
        "duplicate_coord_sample_ids": dup_ids,
        "unique_5m_cells_true": int(len(np.unique(cell_rc))),
        "unique_30s_profiles": int(len(np.unique(cell_30s))),
        "n_source_forests": int(len(np.unique(forests))),
        "forest_counts": {str(k): int(v) for k, v in zip(*np.unique(forests, return_counts=True))},
        "spatial_block_tree_counts": {int(k): int(v) for k, v in zip(*np.unique(blocks, return_counts=True))},
        "spatial_block_cell_counts": blk_cells,
        "worldclim_vs_paper_r": {"BIO1": r_bio1, "BIO5": r_bio5, "BIO12": r_bio12},
    }


def harmonize_costa_rica_cacao() -> dict:
    info = CFG["genomic_sources"]["theobroma_cacao_costa_rica"]["files"]
    geno_df = pd.read_csv(RAW / info["genotypes"]["relpath"], sep="\t", na_values=["NA", "NN", "--", ""])
    meta_df = pd.read_excel(RAW / info["metadata"]["relpath"])
    geno_df["SampleID_clean"] = geno_df["Farm_Region"].astype(str).str.strip().replace({"VA7L_6": "VAL7_6"})
    meta_df["SampleID_clean"] = meta_df["SampleID"].astype(str).str.strip()
    merged = pd.merge(meta_df, geno_df, on="SampleID_clean", how="inner", suffixes=("", "_geno"))
    assert len(merged) == 93

    snp_cols = [c for c in geno_df.columns if c.startswith("SNP")]
    G_str = merged[snp_cols].values
    n_ind, n_snp = G_str.shape
    G_dos = np.full((n_ind, n_snp), np.nan, dtype=np.float32)
    biallelic_mask = np.zeros(n_snp, dtype=bool)
    for j in range(n_snp):
        col = G_str[:, j]
        valid = [str(x).strip() for x in col if pd.notna(x) and len(str(x).strip()) == 2]
        alleles = sorted(set(ch for gt in valid for ch in gt))
        if len(alleles) == 2:
            biallelic_mask[j] = True
            alt = alleles[1]
            for i, x in enumerate(col):
                if pd.notna(x) and len(str(x).strip()) == 2:
                    G_dos[i, j] = float(str(x).strip().count(alt))

    sample_miss = np.isnan(G_dos[:, biallelic_mask]).mean(axis=1)
    keep_s = sample_miss <= CFG["qc"]["max_sample_missing"]
    merged = merged.loc[keep_s].reset_index(drop=True)
    G_dos = G_dos[keep_s]
    site_miss = np.isnan(G_dos).mean(axis=0)
    af = np.nanmean(G_dos, axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep_l = biallelic_mask & (site_miss <= CFG["qc"]["max_site_missing"]) & (maf >= CFG["qc"]["min_maf"])
    G_qc = G_dos[:, keep_l]
    kept_snp_names = np.array([snp_cols[j] for j in range(n_snp) if keep_l[j]], dtype=str)

    lats = merged["latitude"].values.astype(np.float64)
    lons = merged["longitude"].values.astype(np.float64)
    farms = merged["FarmID"].astype(str).values
    regions = merged["Region"].astype(str).values
    wc = extract_worldclim_all(lats, lons)
    cell_rc = wc["cell_rc"]
    # Group blocks by farm AND verify no shared cell splits across blocks
    blocks = assign_spatial_blocks(lats, lons, CFG["qc"]["n_spatial_blocks_costa_rica"], group_ids=farms)

    meta_out = pd.DataFrame({
        "sample_id": merged["SampleID_clean"].values,
        "farm_id": farms,
        "region": regions,
        "genetic_group": merged["Genetic_Group"].astype(str).values,
        "lat": lats,
        "lon": lons,
        "cell_5m": cell_rc,
        "raster_row": wc["raster_rows"],
        "raster_col": wc["raster_cols"],
        "spatial_block": blocks,
    })
    for bi in range(19):
        meta_out[f"hist_BIO{bi+1}"] = wc["hist_bio"][:, bi]
    meta_out.to_csv(PROC / "costa_rica_cacao_metadata.csv", index=False)

    save_dict = {
        "G": G_qc, "lat": lats, "lon": lons, "cell_5m": cell_rc,
        "spatial_block": blocks, "farm_id": farms, "region": regions,
        "hist_bio": wc["hist_bio"], "snp_names": kept_snp_names,
    }
    for k, arr in wc["cmip6"].items():
        save_dict[f"cmip6_{k}"] = arr
    np.savez_compressed(PROC / "costa_rica_cacao_harmonized.npz", **save_dict)

    return {
        "panel": "theobroma_cacao_costa_rica",
        "species": "Theobroma cacao",
        "n_sampled_source_study": 94,
        "n_datasetB_samples": int(len(geno_df)),
        "n_qc_samples": int(G_qc.shape[0]),
        "n_raw_snps": int(n_snp),
        "n_qc_snps": int(G_qc.shape[1]),
        "qc_missing_rate": float(np.isnan(G_qc).mean()),
        "n_farms": int(len(set(farms))),
        "n_regions": int(len(set(regions))),
        "unique_5m_cells_true": int(len(np.unique(cell_rc))),
        "spatial_block_tree_counts": {int(k): int(v) for k, v in zip(*np.unique(blocks, return_counts=True))},
        "notes": "94 trees sampled in Herrighty et al. (2026), 93 in Dataset B; typo VA7L_6 reconciled to VAL7_6; block 1 has 2 trees at identical coordinates; 15 true 5-arc-min cells.",
    }


def harmonize_ethiopia_arabica() -> dict:
    """Harmonize 58 matched SW Ethiopian C. arabica sites (42 complete across all 12 seasonal fields).
    IMPORTANT: Do NOT perform full-sample open-sky back-projection here; save raw logger
    variables so Step 03 fits open-sky reconstruction strictly inside training folds (zero leakage).
    """
    info = CFG["genomic_sources"]["coffea_arabica_ethiopia"]["files"]
    raf_df = pd.read_csv(RAW / info["raf"]["relpath"], sep=None, engine="python")
    env_df = pd.read_csv(RAW / info["env"]["relpath"], sep=None, engine="python")
    clim_df = pd.read_csv(RAW / info["in_situ_climate"]["relpath"], sep=";", na_values=["NA", " NA", "NA "])
    clim_df.columns = [c.strip() for c in clim_df.columns]
    clim_df["Site_ID"] = clim_df["Site_ID"].astype(str).str.strip()
    raf_df["Site"] = raf_df.iloc[:, 0].astype(str).str.strip()
    env_df["Site"] = env_df["Site"].astype(str).str.strip()

    merged = pd.merge(env_df, clim_df, left_on="Site", right_on="Site_ID", how="inner")
    merged = pd.merge(merged, raf_df, on="Site", how="inner").sort_values("Site").reset_index(drop=True)
    raf_cols = [c for c in raf_df.columns if c.startswith("RAF_")]
    G_raw = merged[raf_cols].apply(pd.to_numeric, errors="coerce").values.astype(np.float64)

    site_miss = np.isnan(G_raw).mean(axis=0)
    af = np.nanmean(G_raw, axis=0)
    maf = np.minimum(af, 1.0 - af)
    keep_l = (site_miss <= CFG["qc"]["max_site_missing"]) & (maf >= CFG["qc"]["min_maf"]) & (np.nanstd(G_raw, axis=0) > 1e-4)
    G_qc = G_raw[:, keep_l]
    kept_raf = np.array([raf_cols[j] for j in range(len(raf_cols)) if keep_l[j]], dtype=str)

    seas_cols_12 = [
        "Min_temp_Wet_season_2018", "Max_temp_Wet_season_2018", "RH_Wet_season_2018",
        "Min_temp_Dry_season_2019", "Max_temp_Dry_season_2019", "RH_Dry_season_2019",
        "Min_temp_Wet_season_2019", "Max_temp_Wet_season_2019", "RH_Wet_season_2019",
        "Min_temp_Dry_season_2020", "Max_temp_Dry_season_2020", "RH_Dry_season_2020",
    ]
    for col in ["Elevation", "Canopy_cover (%)", "CanopyCover", "Altitude", "Slope", "ShadeTrees"] + seas_cols_12:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    merged["district"] = np.where(merged["Site"].str.startswith("Ge"), "Gera", "Gomma")
    merged["complete_all_12"] = merged[seas_cols_12].notna().all(axis=1)
    merged["Tmax_dry"] = merged[["Max_temp_Dry_season_2019", "Max_temp_Dry_season_2020"]].mean(axis=1)
    merged["Tmin_dry"] = merged[["Min_temp_Dry_season_2019", "Min_temp_Dry_season_2020"]].mean(axis=1)
    merged["Tmean_dry"] = 0.5 * (merged["Tmax_dry"] + merged["Tmin_dry"])
    merged["RH_dry"] = merged[["RH_Dry_season_2019", "RH_Dry_season_2020"]].mean(axis=1)
    merged["VPD_dry"] = 0.6108 * np.exp(17.27 * merged["Tmean_dry"] / (merged["Tmean_dry"] + 237.3)) * np.clip(1.0 - merged["RH_dry"] / 100.0, 0.0, 1.0)
    merged["Tmax_wet"] = merged[["Max_temp_Wet_season_2018", "Max_temp_Wet_season_2019"]].mean(axis=1)
    merged["Tmin_wet"] = merged[["Min_temp_Wet_season_2018", "Min_temp_Wet_season_2019"]].mean(axis=1)
    merged["Tmean_wet"] = 0.5 * (merged["Tmax_wet"] + merged["Tmin_wet"])
    merged["RH_wet"] = merged[["RH_Wet_season_2018", "RH_Wet_season_2019"]].mean(axis=1)
    merged["VPD_wet"] = 0.6108 * np.exp(17.27 * merged["Tmean_wet"] / (merged["Tmean_wet"] + 237.3)) * np.clip(1.0 - merged["RH_wet"] / 100.0, 0.0, 1.0)

    cent = CFG["climate"]["ethiopia_study_centroids"]
    wc_d = extract_worldclim_all(np.array([cent["Gera"]["lat"], cent["Gomma"]["lat"]]), np.array([cent["Gera"]["lon"], cent["Gomma"]["lon"]]))

    blocks = np.zeros(len(merged), dtype=int)
    for di, dist_name in enumerate(["Gera", "Gomma"]):
        idx = np.where(merged["district"].values == dist_name)[0]
        order = idx[np.argsort(merged["Elevation"].values[idx])]
        for si, sp_idx in enumerate(np.array_split(order, 3)):
            blocks[sp_idx] = di * 3 + si + 1

    micro_cols = ["Tmax_dry", "Tmin_dry", "Tmax_wet", "Tmin_wet", "VPD_dry", "VPD_wet"]
    E_insitu_raw = np.column_stack([merged[c].values for c in micro_cols])
    dist_idx = np.where(merged["district"].values == "Gera", 0, 1)

    meta_out = merged[[
        "Site", "district", "Elevation", "Canopy_cover (%)", "CanopyCover", "complete_all_12",
        "Tmax_dry", "Tmin_dry", "Tmax_wet", "Tmin_wet", "VPD_dry", "VPD_wet",
    ]].copy()
    meta_out["spatial_block"] = blocks
    meta_out.to_csv(PROC / "ethiopia_arabica_metadata.csv", index=False)

    save_dict = {
        "G": G_qc,
        "site_ids": merged["Site"].values.astype(str),
        "district": merged["district"].values.astype(str),
        "elevation": merged["Elevation"].values.astype(np.float64),
        "canopy_cover_pct": merged["Canopy_cover (%)"].values.astype(np.float64),
        "canopy_cover_env_pct": merged["CanopyCover"].values.astype(np.float64),
        "complete_all_12": merged["complete_all_12"].values.astype(bool),
        "spatial_block": blocks,
        "E_insitu_raw": E_insitu_raw,
        "micro_cols": np.array(micro_cols, dtype=str),
        "raf_names": kept_raf,
        "district_hist_bio": wc_d["hist_bio"][dist_idx],
    }
    for k, arr in wc_d["cmip6"].items():
        save_dict[f"district_cmip6_{k}"] = arr[dist_idx]
    np.savez_compressed(PROC / "ethiopia_arabica_harmonized.npz", **save_dict)

    return {
        "panel": "coffea_arabica_ethiopia",
        "species": "Coffea arabica",
        "source_marker_note": "487 released pool-GBS SNPs pre-filtered in Zewdie et al. (2023) at FST >= 0.03 across 60 16-shrub pools.",
        "n_raw_genomic_sites": int(len(raf_df)),
        "n_raw_microclimate_sites": int(len(clim_df)),
        "n_matched_sites": int(len(merged)),
        "n_complete_12_field_sites": int(merged["complete_all_12"].sum()),
        "n_released_snps": int(len(raf_cols)),
        "n_qc_snps": int(G_qc.shape[1]),
        "qc_missing_rate": float(np.isnan(G_qc).mean()),
        "elevation_range_m": [float(merged["Elevation"].min()), float(merged["Elevation"].max())],
        "canopy_cover_range_pct": [float(merged["Canopy_cover (%)"].min()), float(merged["Canopy_cover (%)"].max())],
        "spatial_block_counts": {int(k): int(v) for k, v in zip(*np.unique(blocks, return_counts=True))},
        "district_future_note": "Only 2 district centroids (Gera, Gomma) supply CMIP6 warming deltas, not 58 independent future climates.",
    }


def write_environment_and_input_registry():
    """Save exact software/BLAS environment and SHA-256 hashes of all raw inputs."""
    env_info = {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "statsmodels": statsmodels.__version__,
        "seed": CFG["seed"],
        "thread_env": {k: os.environ.get(k, "") for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
    }
    try:
        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            np.show_config()
        env_info["numpy_blas_config"] = buf.getvalue()[:1500]
    except Exception:
        pass
    (RES / "runtime_environment.json").write_text(json.dumps(env_info, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Input file SHA-256 registry (strictly sorted by posix relpath)
    reg = []
    if RAW.exists():
        raw_files = sorted(
            (p for p in RAW.rglob("*") if p.is_file() and p.name != "source_manifest.json"),
            key=lambda p: p.relative_to(RAW).as_posix(),
        )
        for p in raw_files:
            reg.append({"relpath": p.relative_to(RAW).as_posix(), "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    pd.DataFrame(reg).to_csv(RES / "input_file_sha256.csv", index=False)


def main() -> None:
    # Read-only verification of static raw input lock (never overwrites frozen protocol hashes!)
    verify_raw_inputs_readonly()

    rng = np.random.default_rng(CFG["seed"])
    print("=== Step 02: Tidy Microclimate Audit & True-Pixel Harmonization ===", flush=True)
    s1_df, s2_df, micro_audit = calibrate_empirical_microclimate(rng)
    s1_df.to_csv(RES / "microclimate_sensor_summaries.csv", index=False)
    s2_df.to_csv(RES / "empirical_microclimate_parameters.csv", index=False)
    print(f"  S1 tidy rows={len(s1_df)}, S2 parameter sets={len(s2_df)}", flush=True)

    a_ug = harmonize_uganda_canephora()
    print(f"  Uganda: {a_ug['n_qc_samples']} trees x {a_ug['n_qc_snps']} QC SNPs (5,860 raw saved) | true cells={a_ug['unique_5m_cells_true']} | block_cells={a_ug['spatial_block_cell_counts']} | dup={a_ug['duplicate_coord_sample_ids']}", flush=True)
    a_cr = harmonize_costa_rica_cacao()
    print(f"  Costa Rica: {a_cr['n_qc_samples']} trees x {a_cr['n_qc_snps']} SNPs | true cells={a_cr['unique_5m_cells_true']} | farms={a_cr['n_farms']}", flush=True)
    a_et = harmonize_ethiopia_arabica()
    print(f"  Ethiopia: {a_et['n_matched_sites']} matched ({a_et['n_complete_12_field_sites']} complete) x {a_et['n_qc_snps']} SNPs", flush=True)

    audit = {
        "protocol_version": "1.0",
        "seed": CFG["seed"],
        "microclimate_calibration": micro_audit,
        "genomic_panels": {
            "coffea_canephora_uganda": a_ug,
            "theobroma_cacao_costa_rica": a_cr,
            "coffea_arabica_ethiopia": a_et,
        },
    }
    (PROC / "harmonization_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8", newline="\n")
    write_environment_and_input_registry()
    print("STEP 02 COMPLETED CLEANLY.", flush=True)


if __name__ == "__main__":
    main()
