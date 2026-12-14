#!/usr/bin/env python3
"""Download and SHA-256 verify all primary genomic, empirical microclimate, and
WorldClim v2.1 / CMIP6 raster datasets into the project data directory.
"""
import hashlib
import json
import os
import socket
import sys
import zipfile
from pathlib import Path
import requests
import urllib3.util.connection as urllib3_conn

urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

BASE = Path(__file__).resolve().parents[1]
CFG = json.loads((BASE / "config.json").read_text(encoding="utf-8"))
RAW = BASE / CFG["paths"]["raw_dir"]
TMP = BASE / CFG["paths"]["tmp_cache"]
PYLIBS = BASE / CFG["paths"]["pylibs"]
TMP.mkdir(parents=True, exist_ok=True)
os.environ["TEMP"] = str(TMP)
os.environ["TMP"] = str(TMP)
os.environ["MPLCONFIGDIR"] = str(TMP / "mpl")
if str(PYLIBS) not in sys.path:
    sys.path.insert(0, str(PYLIBS))

import numpy as np
import tifffile

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) CanopyGenomicOffset/1.0"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_url(url: str, dest: Path, use_curl_http1: bool = False, min_bytes: int = 200) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= min_bytes:
        print(f"  [OK cached] {dest.relative_to(BASE)} ({dest.stat().st_size:,} B)", flush=True)
        return
    tmp_part = dest.with_suffix(dest.suffix + ".part")
    if tmp_part.exists():
        tmp_part.unlink()
    print(f"  [FETCH] {url} -> {dest.relative_to(BASE)}", flush=True)
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=180, stream=True, allow_redirects=True)
            r.raise_for_status()
            with open(tmp_part, "wb") as fh:
                for ch in r.iter_content(chunk_size=1 << 19):
                    if ch:
                        fh.write(ch)
            if tmp_part.stat().st_size < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({tmp_part.stat().st_size} B) for {url}")
            tmp_part.replace(dest)
            print(f"  [DONE] {dest.relative_to(BASE)} ({dest.stat().st_size:,} B)", flush=True)
            return
        except Exception as e:
            last_err = e
            if tmp_part.exists():
                tmp_part.unlink()
    raise RuntimeError(f"Failed to download {url} after 3 attempts: {last_err}")


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_against_static_lock(raw_dir: Path, lock_path: Path) -> None:
    """Verify raw input SHA-256 digests against the static read-only lock file without modifying it."""
    if not lock_path.exists():
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    mismatches = []
    for relpath, meta in sorted(lock.get("files", {}).items()):
        p = raw_dir / relpath
        if not p.exists():
            mismatches.append(f"MISSING: {relpath}")
            continue
        got = sha256_file(p)
        if got != meta["sha256"]:
            mismatches.append(f"HASH MISMATCH: {relpath} got={got} expected={meta['sha256']}")
    if mismatches:
        raise RuntimeError("Static raw-input SHA-256 verification failed:\n  " + "\n  ".join(mismatches))
    print(f"  Verified {len(lock.get('files', {}))} raw files against static lock {lock_path.name}.", flush=True)


def inspect_geotiff(tif_path: Path) -> dict:
    with tifffile.TiffFile(tif_path) as tf:
        p0 = tf.pages[0]
        arr = tf.asarray()
        valid = arr[np.isfinite(arr) & (arr > -1e20)]
        return {
            "shape": list(arr.shape),
            "dtype": str(arr.dtype),
            "pixel_scale": list(p0.tags[33550].value) if 33550 in p0.tags else None,
            "tiepoint": list(p0.tags[33922].value) if 33922 in p0.tags else None,
            "finite_min": float(np.nanmin(valid)) if valid.size else None,
            "finite_max": float(np.nanmax(valid)) if valid.size else None,
        }


def main() -> None:
    manifest = {"genomic_sources": {}, "microclimate_sources": {}, "climate_sources": {}, "geotiff_audit": {}}

    print("=== 1. Fetching Verified Genomic Datasets (3 Species) ===", flush=True)
    for key, info in CFG["genomic_sources"].items():
        print(f"\n[{key}] {info['species']} ({info['region']})", flush=True)
        manifest["genomic_sources"][key] = {
            "canonical_doi": info.get("canonical_doi") or info.get("canonical_url"),
            "paper_doi": info.get("paper_doi"),
            "license": info.get("license"),
            "files": {},
        }
        for fk, fmeta in info["files"].items():
            dest = RAW / fmeta["relpath"]
            fetch_url(fmeta["url"], dest, use_curl_http1=False)
            manifest["genomic_sources"][key]["files"][fk] = {
                "relpath": f"data/raw/{fmeta['relpath']}",
                "url": fmeta["url"],
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }

    print("\n=== 2. Fetching Empirical Agroforestry & Forest Microclimate Archives ===", flush=True)
    for key, info in CFG["microclimate_sources"].items():
        url = info["url"]  # Pinned directly (Figshare v4 file 14118641; never query unversioned latest API)
        dest = RAW / info["relpath"]
        fetch_url(url, dest, use_curl_http1=False)
        if "verified_md5" in info:
            got_md5 = md5_file(dest)
            if got_md5 != info["verified_md5"]:
                raise RuntimeError(f"MD5 mismatch for {dest.name}: got {got_md5}, expected {info['verified_md5']}")
        manifest["microclimate_sources"][key] = {
            "canonical_doi": info["canonical_doi"],
            "paper_doi": info["paper_doi"],
            "license": info["license"],
            "relpath": f"data/raw/{info['relpath']}",
            "url": url,
            "bytes": dest.stat().st_size,
            "sha256": sha256_file(dest),
            "md5": md5_file(dest),
        }

    print("\n=== 3. Fetching WorldClim v2.1 Historical (5m bio & vapr) ===", flush=True)
    hist_dir = RAW / "climate" / "historical_5m"
    hist_dir.mkdir(parents=True, exist_ok=True)
    for var_key, url in CFG["climate"]["historical_urls"].items():
        zdest = RAW / "climate" / f"wc2.1_5m_{var_key}.zip"
        fetch_url(url, zdest, use_curl_http1=True, min_bytes=1_000_000)
        manifest["climate_sources"][f"historical_{var_key}_zip"] = {
            "relpath": f"data/raw/climate/{zdest.name}",
            "url": url,
            "bytes": zdest.stat().st_size,
            "sha256": sha256_file(zdest),
        }
        with zipfile.ZipFile(zdest) as zf:
            for member in zf.namelist():
                if member.endswith(".tif"):
                    out_tif = hist_dir / Path(member).name
                    if not out_tif.exists():
                        with zf.open(member) as src, open(out_tif, "wb") as dst:
                            dst.write(src.read())
    sample_bio1 = hist_dir / "wc2.1_5m_bio_1.tif"
    if sample_bio1.exists():
        manifest["geotiff_audit"]["historical_bio1"] = inspect_geotiff(sample_bio1)
        print("  Verified historical BIO1:", manifest["geotiff_audit"]["historical_bio1"], flush=True)

    print("\n=== 4. Fetching WorldClim v2.1 CMIP6 Projections (3 GCMs x 2 SSPs x 2 Horizons) ===", flush=True)
    cmip_dir = RAW / "climate" / "cmip6_5m"
    cmip_dir.mkdir(parents=True, exist_ok=True)
    for gcm in CFG["climate"]["gcms"]:
        for ssp in CFG["climate"]["ssps"]:
            for horizon in CFG["climate"]["horizons"]:
                url = CFG["climate"]["cmip6_url_template"].format(gcm=gcm, ssp=ssp, horizon=horizon)
                fname = f"wc2.1_5m_bioc_{gcm}_{ssp}_{horizon}.tif"
                dest = cmip_dir / fname
                fetch_url(url, dest, use_curl_http1=True, min_bytes=500_000)
                k = f"{gcm}_{ssp}_{horizon}"
                manifest["climate_sources"][k] = {
                    "relpath": f"data/raw/climate/cmip6_5m/{fname}",
                    "url": url,
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                }
                if gcm == CFG["climate"]["gcms"][0] and ssp == "ssp585" and horizon == "2061-2080":
                    manifest["geotiff_audit"][k] = inspect_geotiff(dest)
                    print(f"  Verified CMIP6 {k}:", manifest["geotiff_audit"][k], flush=True)

    out_manifest = RAW / "source_manifest.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    verify_against_static_lock(RAW, BASE / "protocol" / "raw_input_sha256_lock.json")
    print(f"\nALL SOURCES VERIFIED & MANIFEST WRITTEN: {out_manifest}", flush=True)


if __name__ == "__main__":
    main()
