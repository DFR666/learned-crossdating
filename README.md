# Learned versus classical tree-ring crossdating: a four-species benchmark

Code, data, run reports, result tables, model weights and figures for the manuscript

> Dong, F. *When does learned crossdating help? A four-species benchmark of learned versus classical tree-ring dating.* In preparation.

The benchmark compares a small convolutional scorer (7,220 parameters) with six classical crossdating statistics on 30-, 50- and 80-year segments of ring-width series from the International Tree-Ring Data Bank (ITRDB), for *Pinus ponderosa* (PIPO), *Pseudotsuga menziesii* (PSME) and *Pinus edulis* (PIED) in the south-western United States and *Quercus alba* (QUAL) in the eastern United States, under spatially blocked cross-validation.

`PAPER_MAP.md` lists, for every table and figure of the manuscript, the report or result file it was taken from.

## Repository layout

| Folder | Contents |
| --- | --- |
| `main/` | PIPO (region code `SW`) and QUAL (`EA`): scripts, run reports (`reports/`), result tables (`results/`), raw-data snapshot, metadata and model weights (`data/`), the Natural Earth state boundaries used for Fig. 1 and the environment records of the main runs |
| `psme/` | PSME replication: the same pipeline with `config_psme.py` |
| `pied/` | PIED replication, generated from the PSME scripts by `tools/make_pied_project_v2.py` (genus and species changed only) |
| `tools/` | Scripts that work across projects: building the PIED project, statistical robustness, gradient-boosting baseline, historic timbers, Table 1 statistics and comparison of the clean re-run |
| `figures/` | Figs 1–9 of the manuscript; Figs 1 and 3–9 as PNG (300 dpi) and PDF from `main/step18_figures_v6.py`, Fig. 2 (schematic) as PNG |
| `data_manifest/` | `site_list.csv` (645 ITRDB sites with file names, NOAA landing pages, coordinates, folds and contributors), SHA-256 checksums of the raw-data snapshot, `table1_data_summary.csv` and checksums of the release attachments |
| `rerun_records/` | Records of the clean re-run of the main analysis and of PSME |

Script versions are kept side by side (`_v2`, `_v3`, ...); later versions import functions from earlier ones. `run_pipeline.py` (and `run_pied.py` for PIED) lists the versions used for the paper, and reports of superseded versions are kept for transparency; `PAPER_MAP.md` names the reports the paper relies on. Code comments and report texts are in Chinese.

## Data

The frozen snapshot of the raw ITRDB files used in the paper (downloaded in November 2026) is included unchanged in `main/data/raw` and `psme/data/raw`, with the file headers and site metadata in `main/data/meta` and `psme/data/meta`; `pied/data` holds the subset of the *Pinus* files used for PIED. SHA-256 checksums of every file are in `data_manifest/`; line endings are stored unchanged (`.gitattributes`), so the checksums apply to the files exactly as cloned on any system. NOAA's World Data Service for Paleoclimatology makes these data freely available; they remain the work of the ITRDB contributors listed in `data_manifest/site_list.csv`, are redistributed here for reproducibility, and should be cited from the original data sets when reused. `step1_list_and_meta.py` and `step2_select_and_download.py` show how the snapshot was obtained.

Model weights are in `*/data/models`, one file per model, region, fold and seed (`<model>_<region>_fold<k>_seed<s>.pt`, with `SW`/`EA` as region codes): in `main/` the combination control and learned scorer models saved by `step14_radius_sensitivity.py`, which are used from step 16 onwards; in `psme/` and `pied/` all models saved by `step10_a_full_v2.py` (combination control, learned scorer, deep-features-only control, reference-only control). The 30 files without a seed suffix in `main/data/models` are the feasibility-stage models of `step8b_train_eval.py`.

The following are attached to the GitHub release as zip archives, with checksums in `data_manifest/release_assets.csv`; each archive unpacks into the project folder named in that file:

- `main_data_results.zip` (46 files, unpack into `main`)
- `main_data_tidy.zip` (17 files, unpack into `main`)
- `main_figures_earlier_versions.zip` (12 files, unpack into `main`)
- `pied_data_results.zip` (19 files, unpack into `pied`)
- `pied_data_tidy.zip` (16 files, unpack into `pied`)
- `pied_logs.zip` (1 file, unpack into `pied`)
- `psme_data_results.zip` (27 files, unpack into `psme`)
- `psme_data_tidy.zip` (16 files, unpack into `psme`)
- `rerun_main_logs.zip` (35 files, unpack into `rerun_records/main`)
- `rerun_psme_logs.zip` (25 files, unpack into `rerun_records/psme`)

Intermediate data and predictions can also be regenerated from the raw snapshot with the scripts.

## Software environment

Python 3.11 with the packages pinned in `requirements.txt`; `requirements_lock.txt` lists the complete environment at the time of upload, and `main/environment_dendro.yml` and `main/requirements_lock.txt` record the environment of the main runs (scikit-learn and SciPy were added later, for the gradient-boosting baseline only). PyTorch was installed from the CUDA 12.6 wheel index:

```
conda env create -f environment.yml
```

or

```
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
```

Models were trained with fixed seeds and deterministic GPU algorithms on an NVIDIA GeForce RTX 4060 Laptop GPU under Windows; the main analysis of PIPO, QUAL and PSME was re-run from the raw snapshot in a clean folder and reproduced every report, table and model file bit for bit (`rerun_records/`).

## Reproducing the analyses

Each project folder is self-contained: scripts are run from inside it and write intermediate files to `data/tidy` and `data/results` (not tracked) and reports to `reports/`. The raw-data snapshot is already in place, so the steps can be run directly:

1. Main pipeline (PIPO and QUAL): in `main/`, `python run_pipeline.py main`
2. PSME: in `psme/`, `python run_pipeline.py psme`; then in `main/`, `python run_pipeline.py main_final --psme ../psme`
3. PIED: from the repository root, `python tools/make_pied_project_v2.py main psme <new folder>`, then in the new folder `python run_pied.py`
4. Supplementary analyses, in the order they were run:
   - in `main/`: `python step24_mixture_calibration.py ../psme`
   - in `main/`: `python step25_absent_ring_gate.py ../psme` (version 1, validation only), `python step25_absent_ring_gate_v2.py ../psme`, then `python step25_absent_ring_gate_v2.py ../psme --test`
   - in `main/`: `python step26_pied_confirmation.py ../pied`
   - in each of `main/`, `psme/` and `pied/`: `python step27_holdout_controls.py`
   - from the repository root: `python tools/step28_stats_robustness.py --main main --psme psme --pied pied`
   - from the repository root: `python tools/step29_gbm_baseline.py --main main --psme psme --pied pied`
   - in `main/` and `psme/`: `python step30_ablation.py`
   - from the repository root: `python tools/step31_historic_timbers.py --main main --psme psme`
5. Figures: in `main/`, `python step18_figures_v6.py --psme ../psme --pied ../pied`; the PIED column of Table 1: `python tools/pied_table1_stats.py pied`

Steps marked `--test` evaluate the test set and were run once, after the method had been frozen on validation data; the option `--quick` of some scripts only checks that they run, and writes no results. Usage examples in script comments refer to the original Windows folders (`E:\research3\...`). The clean re-run used `prepare_rerun.py <new folder>`, run from inside a project folder, which copies the final scripts and the raw-data snapshot and verifies their checksums, and `compare_runs.py <project> <new folder>`, which compares every report, table, intermediate file and model file of the two runs.

## Licence and citation

Code is released under the MIT licence (`LICENSE`); reports, result tables and figures are released under CC BY 4.0. Ring-width data remain the work of the ITRDB contributors and are not covered by these licences; please cite the original data sets. State boundaries are from Natural Earth (public domain). Citation information is in `CITATION.cff`.

Contact: Fengrui Dong, College of Information Science and Engineering, Shandong Agricultural University (ORCID [0009-0003-2466-3765](https://orcid.org/0009-0003-2466-3765)).
