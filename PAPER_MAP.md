# Where each result of the manuscript comes from

Numbering follows the manuscript version of 2026-11-27. `*` stands for each of `main`, `psme` and `pied` (where the analysis exists for that project).

| Manuscript item | Source |
| --- | --- |
| Section 2.1–2.2: files parsed, skipped and removed | `*/reports/step3_check.txt`, `*/reports/step3_flags.csv`, `*/reports/step4_inventory.txt` |
| Table 1 | `data_manifest/table1_data_summary.csv` (PIPO, QUAL, PSME; `tools/collect_paper_materials.py`); `pied/reports/pied_table1_stats.txt` with `pied/reports/step4_inventory.txt`, `step5_qc.txt` and `step6_queries_v2.txt` (PIED) |
| Table 2 | `*/reports/step5_qc.txt` |
| Table 3 | `*/reports/step6b_local_masters.txt`; exact medians in `*/data/tidy/local_master_summary.csv` (release attachment) |
| Table 4 | `*/results/tables/main_results.csv` (C@2%, accuracy, AURC, intervals); `main/reports/step28_stats_robustness.txt` (Holm-adjusted p-values of both tests, folds won, leave-one-cell-out ranges) |
| Table 5 | `main/reports/step29_gbm_baseline.txt`; control models in `*/results/tables/main_results.csv` |
| Section 3.2: signature-year baselines and agreement rule | `*/reports/step7c_signature_baselines.txt`; `*/reports/step17_stats_tables.txt` |
| Table 6, Fig. 4 | `*/reports/step16_calibration_v2.txt`; unstratified calibration on mixtures: `main/reports/step24_mixture_calibration.txt` (PIPO, PSME) and `pied/reports/step26_pied_confirmation.txt` (PIED) |
| Section 3.4: reference radius, Fig. 5a | `main/reports/step14_radius_sensitivity.txt`, `main/reports/step14b_radius_extra.txt` |
| Section 3.4: periods, Fig. 6 | `*/results/supp_by_period_v2.csv`, `*/reports/step13_supplementary_v2.txt` |
| Table 7 | `main/reports/step22_multi_sample_v2.txt`, `psme/reports/step22_multi_sample_v2.txt` |
| Table 8 | `main/reports/step23_provenance_v2.txt`, `psme/reports/step23_provenance_v2.txt` |
| Table 9 | `main/reports/step30_ablation.txt`, `psme/reports/step30_ablation.txt` |
| Table 10 | `main/reports/step31_historic_timbers.txt` |
| Section 3.4: inference time | `main/reports/step21_inference_time_v2.txt` |
| Table 11, Figs 5b–c and 7 | `*/reports/step15_temporal_holdout.txt`, `*/reports/step15c_block_holdout.txt` (learned scorer); `*/reports/step27_holdout_controls.txt` (control models, fallback criterion); `main/reports/step28_stats_robustness.txt` (classical share of weights) |
| Table 12 | `*/results/tables/main_results.csv` (absent-ring and mixture strata); gated column: `main/reports/step25_absent_ring_gate_v2_test.txt`, `pied/reports/step26_pied_confirmation.txt` |
| Section 3.6: near misses, Fig. 8 | `*/reports/step16_calibration_v2.txt` (offsets of wrong dates); `*/reports/step19_a_plus_b_v5.txt` (share placed too early) |
| Table 13, Fig. 9 | `main/reports/step11_b_v3.txt`, `main/reports/step12_b_realistic.txt` |
| Reference-only control and chance rate | `main/reports/step10_a_full.txt`, `psme/reports/step10_a_full_v2.txt`, `pied/reports/step10_a_full_v2.txt` |
| PIED pre-specified confirmation | `pied/reports/step26_pied_confirmation.txt` |
| Table A1 | `main/reports/step19_a_plus_b.txt`, `step19_a_plus_b_v2.txt`, `step19_a_plus_b_v5.txt` and the same files in `psme/reports/` |
| Table A2 and Appendix A.2 (abstention gate) | `main/reports/step25_absent_ring_gate_cal.txt` (version 1, validation), `main/reports/step25_absent_ring_gate_v2_cal.txt`, `main/reports/step25_absent_ring_gate_v2_test.txt`, `pied/reports/step26_pied_confirmation.txt` |
| Section 2.13: clean re-run | `rerun_records/` |
| Figs 1 and 3–9 | `figures/`, drawn by `main/step18_figures_v6.py` from the files above |
