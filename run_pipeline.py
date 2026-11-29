"""Run the complete PRISM-FL pipeline (cells C2–C19) as a script.

Examples:
    # full replication (about 2–3 h on 4 CPU cores)
    python scripts/run_pipeline.py --input-root data/raw --out-dir outputs

    # quick run with reduced settings (minutes; numbers will NOT match the paper)
    python scripts/run_pipeline.py --input-root data/raw --out-dir outputs_quick --quick

    # override any configuration key
    python scripts/run_pipeline.py --input-root data/raw --set S_TRAIN=20 LAMBDA=1.0
"""
import argparse
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.join(HERE, "..", "src", "prism_fl_pipeline.py")

QUICK = {"CV_N": 20000, "CV_FOLDS": 3, "SLOW_MAX_N": 20000, "SHAP_PER_STATE": 100, "BOOT_AUC": 20, "BOOT_SE": 50,
         "S_RAW": 100, "S_TRAIN": 10, "S_OOS": 100, "N_OOS_SMALL": 50, "SAA_SIZES": [5, 10], "SAA_REPS": 1,
         "LAMBDAS": [0, 0.5, 1], "BUDGETS": [1800, 5000], "QFAILS": [0.0, 0.1], "TIME_LIMIT": 120}


def parse_value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", default="/kaggle/input", help="folder containing 2015.csv, 2013.csv and us_hospital_locations.csv")
    ap.add_argument("--out-dir", default="outputs", help="folder for figures, tables and run_summary.json")
    ap.add_argument("--quick", action="store_true", help="reduced settings for a fast functional check")
    ap.add_argument("--gpu", action="store_true", help="train XGBoost on CUDA")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override CFG keys (JSON values)")
    a = ap.parse_args()

    cfg = {"INPUT_ROOT": os.path.abspath(a.input_root), "OUT_DIR": os.path.abspath(a.out_dir), "USE_GPU": a.gpu}
    if a.quick:
        cfg.update(QUICK)
    for kv in a.set:
        k, v = kv.split("=", 1)
        cfg[k] = parse_value(v)
    os.environ["PRISM_CFG_OVERRIDE"] = json.dumps(cfg)
    os.environ.setdefault("MPLBACKEND", "Agg")
    print("Configuration overrides:", json.dumps(cfg, indent=1))
    runpy.run_path(PIPELINE, run_name="__main__")


if __name__ == "__main__":
    sys.exit(main())
