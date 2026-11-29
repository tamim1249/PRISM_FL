"""End-to-end smoke test on synthetic data (about 5–10 min on CPU).

Checks that every cell (C2–C19) runs and that the main tables and figures are written.
Usage: python tests/smoke_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXPECTED_TABLES = ["T4b_cv_summary_mean_sd", "T4c_test_performance", "T5_statistical_tests", "T7b_state_conformal_coverage",
                   "T8_optimization_results_OOS", "T9_VSS_EVPI_VRP", "T10_ablation", "T12_resilience_stress_test",
                   "T14_DC_decision_attribution", "T15_policy_counterfactuals", "T16_small_area_accuracy",
                   "T17_SAE_optimization_comparison", "T18_seed_robustness_summary", "T19_cost_parameter_robustness"]
SMALL = {"CV_N": 3000, "CV_FOLDS": 2, "SLOW_MAX_N": 3000, "SHAP_PER_STATE": 20, "BOOT_AUC": 5, "BOOT_SE": 30,
         "N_DEMAND": 30, "N_CAND": 12, "S_RAW": 60, "S_TRAIN": 8, "S_OOS": 40, "N_OOS_SMALL": 20, "SAA_SIZES": [3],
         "SAA_REPS": 1, "LAMBDAS": [0, 1], "BUDGETS": [5000], "QFAILS": [0.05], "TIME_LIMIT": 60}


def main():
    tmp = tempfile.mkdtemp(prefix="prismfl_")
    data, out = os.path.join(tmp, "data"), os.path.join(tmp, "out")
    try:
        subprocess.run([sys.executable, os.path.join(ROOT, "tests", "make_synthetic_data.py"), data], check=True)
        sets = [f"{k}={json.dumps(v)}" for k, v in SMALL.items()]
        subprocess.run([sys.executable, os.path.join(ROOT, "scripts", "run_pipeline.py"), "--input-root", data,
                        "--out-dir", out, "--set", *sets], check=True)
        missing = [t for t in EXPECTED_TABLES if not os.path.exists(os.path.join(out, "tables", f"{t}.csv"))]
        n_fig = len([f for f in os.listdir(os.path.join(out, "figures")) if f.endswith(".png")])
        assert not missing, f"missing tables: {missing}"
        assert n_fig >= 25, f"only {n_fig} figures written"
        assert os.path.exists(os.path.join(out, "run_summary.json"))
        print(f"SMOKE TEST PASSED: {len(EXPECTED_TABLES)} key tables, {n_fig} figures")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
