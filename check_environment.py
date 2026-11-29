"""C1 — environment, dataset discovery and schema check.

Run this first (on Kaggle or locally) to confirm that the BRFSS and hospital files are found
and that the required columns and packages are available.

Usage:
    python scripts/check_environment.py --input-root /kaggle/input
"""
import argparse
import importlib
import os
import platform
import subprocess
import sys

import pandas as pd

KEY = ["_STATE", "_LLCPWT",
       "DIABETE3", "CVDINFR4", "CVDCRHD4", "_MICHD", "CVDSTRK3", "CHCKIDNY", "CHCCOPD1", "ASTHMA3",
       "_RFHYPE5", "TOLDHI2", "_CHOLCHK", "_BMI5", "SMOKE100", "_SMOKER3", "_TOTINDA", "_FRTLT1", "_VEGLT1",
       "_RFDRHV5", "HLTHPLN1", "MEDCOST", "CHECKUP1", "PERSDOC2", "GENHLTH", "MENTHLTH", "PHYSHLTH", "DIFFWALK",
       "SEX", "_AGEG5YR", "EDUCA", "INCOME2", "_RACE"]
KEY13 = ["_STATE", "_LLCPWT", "DIABETE3", "CVDINFR4", "CVDCRHD4", "CVDSTRK3", "CHCKIDNY", "CHCCOPD1"]  # 2013: targets only
PACKAGES = ["numpy", "pandas", "scipy", "sklearn", "lightgbm", "xgboost", "catboost", "shap",
            "matplotlib", "seaborn", "openpyxl", "plotly"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-root", default="/kaggle/input", help="folder that contains the downloaded datasets")
    args = ap.parse_args(argv)

    print("=" * 80)
    print("Python:", sys.version.split()[0], "| OS:", platform.platform(), "| CPU cores:", os.cpu_count())
    try:
        import psutil
        print(f"RAM: {psutil.virtual_memory().total / 1e9:.1f} GB")
    except ImportError:
        pass
    try:
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"],
                             capture_output=True, text=True).stdout or "No GPU")
    except FileNotFoundError:
        print("No GPU")

    print("=" * 80, "\nPACKAGES")
    for p in PACKAGES:
        try:
            m = importlib.import_module(p)
            print(f"[OK] {p:12s} {getattr(m, '__version__', '')}")
        except ImportError:
            print(f"[--] {p:12s} NOT available")
    from scipy.optimize import milp  # noqa: F401  (HiGHS MILP interface, SciPy >= 1.9)
    print("[OK] scipy.optimize.milp (HiGHS) available")

    print("=" * 80, "\nINPUT FILES")
    files = []
    for root, _, fs in os.walk(args.input_root):
        for f in fs:
            if f.endswith((".csv", ".json")):
                path = os.path.join(root, f)
                files.append(path)
                print(f"{os.path.getsize(path) / 1e6:10.1f} MB  {path}")

    print("=" * 80, "\nBRFSS SCHEMA")
    for year in ("2015", "2013"):
        hits = [f for f in files if os.path.basename(f) == f"{year}.csv"]
        if not hits:
            print(f"!! {year}.csv not found under {args.input_root}")
            continue
        cols = pd.read_csv(hits[0], nrows=0).columns
        need = KEY if year == "2015" else KEY13
        print(f"{year}.csv | {len(cols)} columns | missing required columns: {[c for c in need if c not in cols]}")

    print("=" * 80, "\nHOSPITALS")
    hosp = [f for f in files if os.path.basename(f) == "us_hospital_locations.csv"]
    if hosp:
        h = pd.read_csv(hosp[0], low_memory=False)
        print(f"{hosp[0]} | shape {h.shape}")
        print(h["STATUS"].value_counts().to_string())
    else:
        print("!! us_hospital_locations.csv not found")
    print("=" * 80, "\nC1 done.")


if __name__ == "__main__":
    main()
