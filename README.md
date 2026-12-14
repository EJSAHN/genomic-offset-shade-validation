# When Independent Locus Splits Favor the Wrong Decision: Genomic Offset Shade Optimization in Robusta Coffee

What can a second set of loci tell us about a shade decision? This repository contains the code and derived data for a study of genomic offset in wild Ugandan robusta coffee (*Coffea canephora*). The analysis compares shade recommendations with a rule based on climate and coordinates (M0), an isotropic control, and fixed shade. The empirical data include no field measurements of the fitness effects of these recommendations.

## Reading the comparisons

In one simulation (SNR = 2, λ = 0.05), the genomic rule beat M0 on held-out loci in all 20 replicates. Against the planted target it won 0/20. The two fits share the design and regularization. In a separate, deliberately selected example without structure covariates, their limiting metrics coincide. Genomic recommendations rank the 21 cells similarly to their optimal cover (Spearman ρ = 0.905) but fall below it in every cell. M0 comes closer in all 21.

In the empirical holdouts with both penalties set to 1, the genomic rule won 255 comparisons against M0. None of those wins improved on open sky. These counts describe overlapping evaluations of 21 cells.

Run `python -B code/06_decision_contrasts.py` to calculate the post hoc contrasts from the archived decisions and limiting optima. The script also compares the frequency and magnitude of gains and losses against fixed 30% cover and rescores the 22 nonzero `λ = 1` prescriptions (two Kalangala cells across 11 chromosomes with MIROC6 held out) across all three evaluation penalties.

## Open Data Sources

- **Wild Ugandan *C. canephora* (Focal):** Dryad DOI `10.5061/dryad.6t1g1jx0m` (CC0-1.0)
- **Southwestern Ethiopian *C. arabica* (Auxiliary & Microclimate):** Dryad DOIs `10.5061/dryad.70rxwdc0n` and `10.5061/dryad.zgmsbcck2` (CC0-1.0)
- **Costa Rican *T. cacao* (Auxiliary):** `https://github.com/Specht-Lab/Costa_Rican_Cacao_Mol_Ecol` (Herrighty et al., 2026)
- **Bolivian *T. cacao* Microclimate (1.0 m loggers & rain gauges):** Zenodo DOI `10.5281/zenodo.1185579` (CC-BY-4.0)
- **Tropical Forest Temperature Buffering:** Figshare DOI `10.6084/m9.figshare.7604849.v4` (file `14118641`, CC-BY-4.0)
- **Gridded Historical & CMIP6 Climate:** WorldClim version 2.1 five-arc-minute grids (`https://www.worldclim.org/data/cmip6/cmip6_clim5m.html`)

## Repository Structure

```text
├── config.json                                        # Study parameters, archive URLs, and random seeds
├── run_all.py                                         # Deterministic runner (full / offline-replay)
├── requirements.txt                                   # Pure-Python package dependencies
├── protocol/
│   ├── analysis_protocol.json                         # Study design and parameter specification
│   ├── analysis_protocol.sha256                       # SHA-256 digest
│   └── raw_input_sha256_lock.json                     # 60-file primary input SHA-256 manifest
├── code/
│   ├── 01_fetch_sources.py                            # Download and checksum primary public archives
│   ├── 02_harmonize_and_microclimate.py               # Pixel harmonization and empirical microclimate calibration
│   ├── 03_genomic_value_and_nested_cv.py              # Decoupled cross-scoring, known-target tests, spatial CV & PC-RF
│   ├── 04_baseline_hydrology_and_analogue_matching.py # Baselines, hydrology, piecewise reversals & analogue regret
│   ├── 04b_ridge_rotation_limit.py                    # No-PC 72-direction screen, 200-draw check & infinite-locus limit
│   ├── 05_make_figures.py                             # Vector PDF & 300 DPI PNG generator (Fig1–Fig5, FigS1–FigS2)
│   └── 06_decision_contrasts.py                       # Rank, calibration, and paired decision comparisons
├── data/processed/                                    # Compact harmonized QC matrices & metadata
├── results/                                           # 37 result CSVs, 4 compressed archives (.csv.gz), and manifests
├── figures/                                           # Publication figures Fig1–Fig5 & FigS1–FigS2 (.pdf & .png)
├── tests/
│   └── test_pipeline.py                               # 12 unit and scientific-invariant tests
├── SHA256SUMS.txt                                     # SHA-256 integrity checksums
└── LICENSE                                            # MIT License
```

## Quick Start

```bash
pip install -r requirements.txt
python -B run_all.py --mode offline-replay --with-figures
python -B tests/test_pipeline.py
```

For full end-to-end reproduction starting from raw public archives:

```bash
python -B run_all.py --mode full --with-figures
python -B tests/test_pipeline.py
```

## License

Released under the MIT License; see [LICENSE](LICENSE).
