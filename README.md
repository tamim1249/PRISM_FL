# Results of the final run

Files in this folder were produced by the notebook in `notebooks/` on Kaggle (4 CPU cores) with the default configuration. Figures are notebook-resolution previews. Re-running the pipeline writes 300 dpi PNG and PDF versions to `<OUT_DIR>/figures`.

## Tables: output file → manuscript

| Output file (`tables/`) | Manuscript |
|---|---|
| `T2a_dataset_summary`, `T2b_condition_prevalence`, `T2d_data_split` | Tables 2a, 2b, 2c |
| `T3_notation` | Table 3 |
| `T4b_cv_summary_mean_sd`, `T4c_test_performance` | Tables 4a, 4b |
| `T5_statistical_tests` | Table 5 |
| `T6_subgroup_fairness` | Table 6 |
| `T7a_patient_conformal` | Table 7a |
| `T7b_state_conformal_coverage` + `T16b_SAE_conformal_coverage` | Table 7b |
| `T16_small_area_accuracy` | Table 8 |
| `T17_SAE_optimization_comparison` | Table 9 |
| `T9_VSS_EVPI_VRP` + `T17b_VRP_SAE` | Table 10 |
| `T18_seed_robustness_summary` | Table 11 |
| `T10_ablation` | Table 12 |
| `T11_sensitivity_budget_disruption` | Table 13 |
| `T12_resilience_stress_test` | Table 14 |
| `T19_cost_parameter_robustness` | Table 15 |
| `T14_DC_decision_attribution` | Table 16 |
| `T15_policy_counterfactuals` | Table 17 |
| `T_candidate_DCs`, `T13_computational_effort`, `T2c_feature_dictionary`, `T4d_per_condition_performance`, `T_SHAP_global_importance`, `T_state_demand_inputs`, `T_SAA_convergence`, `T_Pareto_lambda` | Supplementary Tables S1–S8 |
| `T8_optimization_results_OOS` | main-run comparison with the model-based variant (superseded by Table 9) |

## Figures: output file → manuscript

| Output file (`figures/`) | Manuscript |
|---|---|
| `../figures/Fig1_workflow.*` | Fig. 1 |
| `Fig2_predicted_risk_map` | Fig. 2 |
| `Fig3_4_ROC_PR_calibration` | Fig. 3 |
| `Fig5a/5b/5c_SHAP_*` | Fig. 4 |
| `Fig5d_SHAP_state_heatmap` | Fig. 5 |
| `Fig6_conformal_coverage_state_intervals` | Fig. 6 |
| `Fig13_small_area_estimators` | Fig. 7 |
| `Fig7_network_maps` | Fig. 8 |
| `Fig14_SAE_comparison` | Fig. 9 |
| `Fig11_SAA_convergence` | Fig. 10 |
| `Fig9_Pareto_cost_CVaR` | Fig. 11 |
| `Fig10_sensitivity_heatmaps` | Fig. 12 |
| `Fig_resilience_stress_test` | Fig. 13 |
| `Fig16_cost_parameter_robustness` | Fig. 14 |
| `Fig12_decision_attribution` | Fig. 15 |
| `Fig_counterfactual_policies` | Fig. 16 |
| `Fig_network_nodes`, `Fig_EDA1…`, `Fig_EDA3…`, `Fig_EDA2…`, `Fig_CV_boxplots`, `Fig_confusion_riskdist`, `Fig_subgroup_fairness`, `Fig8_OOS_cost_unmet_boxplots` | Supplementary Figs. S1–S8 |

Output file names follow the order in which the code was developed; the manuscript numbers follow the order of first citation.

## Known limitation of the stored outputs

These CSVs were exported from the notebook's display output. In `T_candidate_DCs.csv`, long hospital names are truncated with "..." by the notebook display; all numeric columns are complete. Re-running the pipeline writes the untruncated table to `<OUT_DIR>/tables/T_candidate_DCs.csv`.
