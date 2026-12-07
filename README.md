# Sentinel-Isolate Selection Across Fungal and Oomycete Crop Pathosystems

Reproducible Python analysis pipeline, centralized configuration parameters, and summary result tables supporting:

> **Scale- and Population-Aware Sentinel-Isolate Selection for Crop Disease Resistance Screening Across Fungal and Oomycete Pathosystems**  
> Seunghyun Lim, Insuck Baek, Rakesh K. Upadhyay, Minhyeok Cha, Moon S. Kim, Lyndel W. Meinhardt, and Ezekiel Ahn

## Overview

This repository evaluates how sentinel-isolate panel design affects out-of-population top-k host selection regret across three public-domain (CC0-1.0) multi-host crop pathosystem datasets:

| Pathosystem | Primary Publication | Canonical Dataset DOI (License) | Download Mirror | Scope |
|---|---|---|---|---|
| *Phytophthora sojae* – Soybean | Hebb et al. (2022) | `10.5061/dryad.kwh70rz1d` (CC0-1.0) | Zenodo `5484368` | 455 isolates (IN 115, KY 94, OH 246; 62 fields) × 15 *Rps* differential lines + Williams check, 14 IL binary-only isolates, 34 repeated isolate records, 19 diploid SSR loci (*n* = 215) |
| *Zymoseptoria tritici* – Wheat | Dutta et al. (2021a) | `10.5061/dryad.j3tx95x9m` (CC0-1.0) | Zenodo `4110942` | 145 isolates across 4 geographic regions (AU 27, IL 30, joint OR 56 [`Oregon.R` 26 + `Oregon.S` 30], CH 32) × 12 cultivars, 11,019 seedling leaves (PLACL and pycnidia/cm²) |
| *Botrytis cinerea* – 7 Eudicot Crops | Caseys et al. (2021) | `10.25338/B8Z91N` (CC0-1.0) | Zenodo `4768042` | 98 isolates (96–98 complete per crop) × 84 genotypes across 7 crop species, 42,200 quality-filtered detached leaves with nested blocks, 271,749 biallelic SNPs (*n* = 93) |

## Repository Structure

```text
sentinel-isolate-screening/
├── .gitattributes                     # Enforces LF line endings across operating systems
├── .gitignore                         # Excludes downloaded sources, intermediate data, and bytecode
├── config.json                        # Random seeds, panel sizes, and simulation parameters
├── LICENSE                            # MIT License
├── README.md                          # Overview and reproduction instructions
├── requirements.txt                   # Python package dependencies
├── run_all.py                         # End-to-end analysis runner
├── SHA256SUMS.txt                     # SHA-256 checksums for code, configuration, and summary tables
├── scripts/
│   ├── fetch_sources.py               # Downloads CC0-1.0 Dryad mirrors from Zenodo with SHA-256 checks
│   ├── 01_harmonize_datasets.py       # Dataset harmonization and summary checks
│   ├── 02_sentinel_evaluation.py      # Out-of-population benchmarks, 2x2 scoring, genomics, spatial, leaf allocation
│   └── 03_simulation_models.py        # 200-breeding-line simulations and observation-model comparisons
└── results/                           # Summary CSV tables (20 files) and MAIN_TABLES.md
```

## Installation and Reproduction

Requires Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -B run_all.py
```

`run_all.py` downloads the three CC0-1.0 Dryad archives (via their Zenodo mirrors) into `sources/` (skipping files already present and matching SHA-256 checksums), writes harmonized intermediate tables into `data/processed/`, and regenerates all 20 summary CSV tables in `results/`.

## Licensing

Analysis scripts and summary tables in this repository are released under the MIT License (`LICENSE`). Raw source datasets are not redistributed here; `scripts/fetch_sources.py` downloads their mirrored files under their original Dryad CC0-1.0 dedications (`10.5061/dryad.kwh70rz1d`, `10.5061/dryad.j3tx95x9m`, and `10.25338/B8Z91N`).

## Funding

Supported by USDA-ARS In-House Projects Nos. 8042-21220-258-000-D and 8042-21000-303-000-D.
