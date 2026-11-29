# %% [markdown]
# # PRISM-FL: From Patient Risk to Network Design
# **P**rediction-driven, **R**isk-**I**nformed **S**tochastic **M**odel for **F**acility **L**ocation:
# a resilient and explainable chronic-care distribution network designed from patient-level risk.
#
# Data: CDC BRFSS 2015 (+2013 for temporal drift / historical benchmark) and HIFLD US hospital locations.
# Outputs: `<OUT_DIR>/figures` (PNG 300 dpi + PDF), `<OUT_DIR>/tables` (CSV + one Excel workbook), `run_summary.json`.
#
# Cells: C2 config | C3 data | C4 EDA | C5 split | C6 CV | C7 final models + tests | C8 fairness | C9 patient conformal |
# C10 SHAP | C11 state demand + conformal | C12 network | C13 optimiser | C14 scenarios, plans, VSS/EVPI/VRP |
# C15 SAA / Pareto / sensitivity / stress | C16 decision attribution + counterfactuals | C17 maps, export |
# C18 Fay–Herriot small-area demand (PRISM-SAE) | C19 cost-parameter robustness.
#
# Run as a notebook (Kaggle) or as a script: `python scripts/run_pipeline.py --input-root <data dir>`.
# Any CFG key can be overridden with the JSON environment variable PRISM_CFG_OVERRIDE.

# %% [C2] Config, imports, utilities
import os, glob, time, json, math, warnings, gc
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from scipy.stats import rankdata, norm, wilcoxon, chi2, friedmanchisquare
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss, log_loss, f1_score,
                             precision_score, recall_score, balanced_accuracy_score, confusion_matrix,
                             roc_curve, precision_recall_curve)
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
import shap
try:
    from IPython.display import display
except Exception:
    display = None

CFG = dict(
    SEED=42, INPUT_ROOT="/kaggle/input", OUT_DIR="/kaggle/working/prism_fl", TARGET="ANY_CC",
    USE_GPU=False,                       # True -> XGBoost on CUDA (T4). CPU is deterministic and fast enough.
    # ---- ML ----
    CV_FOLDS=5, CV_N=120_000,            # 5-fold CV on a 120k stratified-random subsample of TRAIN (runtime control)
    SLOW_MAX_N=150_000,                  # RF / MLP final fit subsample cap
    SHAP_PER_STATE=600, BOOT_AUC=200, BOOT_SE=200,
    # ---- network ----
    N_DEMAND=120, N_CAND=40, DMAX=1.2,   # demand clusters, candidate DCs, max arc length (1000 km units)
    TOTAL_DEMAND=10_000.0, TC=1.0, PENALTY=4.0,     # TC per unit per 1000 km; PENALTY per unit of unmet demand
    CAP_S_FRAC=1/18, CAP_L_FRAC=1/9, FIX_S_FRAC=0.012, FIX_L_FRAC=0.020, BUDGET=5000.0,
    # ---- stochastic ----
    S_RAW=300, S_TRAIN=30, S_OOS=300, Q_FAIL=0.05, P_REGION=0.15, REGION_CAP=0.5,
    CVAR_ALPHA=0.90, LAMBDA=0.5, CONF_ALPHA=0.10, TIME_LIMIT=300, MIP_GAP=0.01,
    # ---- analyses ----
    SAA_SIZES=[5, 10, 20, 30, 50], SAA_REPS=3, LAMBDAS=[0, 0.25, 0.5, 1, 2, 4],
    BUDGETS=[1200, 1800, 2600, 5000], QFAILS=[0.0, 0.05, 0.10, 0.20], N_OOS_SMALL=150,
)
CFG.update(json.loads(os.environ.get("PRISM_CFG_OVERRIDE", "{}")))   # optional quick-run override
SEED = CFG["SEED"]; TARGET = CFG["TARGET"]
np.random.seed(SEED)
OUT = CFG["OUT_DIR"]; FIG = f"{OUT}/figures"; TAB = f"{OUT}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.titlesize": 11,
                     "axes.labelsize": 10, "legend.fontsize": 8, "font.family": "DejaVu Sans"})
PAL = sns.color_palette("tab10")
TABLES, RUN = {}, {}

def show(df):
    if display is not None:
        try:
            display(df); return
        except Exception:
            pass
    print(df.to_string(max_rows=60))

def save_tab(df, name):
    df.to_csv(f"{TAB}/{name}.csv", index=False); TABLES[name] = df
    print(f"\n[TABLE] {name}"); show(df)

def save_fig(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight"); fig.savefig(f"{FIG}/{name}.pdf", bbox_inches="tight")
    print(f"[FIG] {name}"); plt.show(); plt.close(fig)

def ece_score(y, p, n_bins=10):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1); e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e

def prob_metrics(y, p):
    return dict(AUC=roc_auc_score(y, p), PR_AUC=average_precision_score(y, p), Brier=brier_score_loss(y, p),
                ECE=ece_score(y, p), LogLoss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))

def thr_metrics(y, p, thr):
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(Threshold=thr, F1=f1_score(y, yh), Precision=precision_score(y, yh, zero_division=0),
                Recall=recall_score(y, yh), Specificity=tn / max(tn + fp, 1), BalAcc=balanced_accuracy_score(y, yh))

def best_f1_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p); f = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[np.nanargmax(f[:-1])])

def delong_test(y, p1, p2):
    """Fast DeLong (Sun & Xu 2014) for two correlated AUCs. Returns auc1, auc2, z, p."""
    y = np.asarray(y).astype(int); order = np.argsort(-y, kind="mergesort"); m = int(y.sum()); n = len(y) - m
    P = np.vstack([p1, p2])[:, order]
    tx = np.array([rankdata(P[r, :m]) for r in range(2)]); ty = np.array([rankdata(P[r, m:]) for r in range(2)])
    tz = np.array([rankdata(P[r]) for r in range(2)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n; l = np.array([1.0, -1.0])
    z = (aucs[0] - aucs[1]) / np.sqrt(max(l @ S @ l, 1e-18))
    return aucs[0], aucs[1], z, 2 * norm.sf(abs(z))

def mcnemar(y, a, b):
    ca, cb = a == y, b == y; n01 = int(np.sum(ca & ~cb)); n10 = int(np.sum(~ca & cb))
    stat = (abs(n01 - n10) - 1) ** 2 / max(n01 + n10, 1); return stat, chi2.sf(stat, 1)

def gini(x):
    x = np.sort(np.clip(np.asarray(x, float), 0, None)); n = len(x)
    return 0.0 if x.sum() == 0 else (2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum())

def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

def fmt(m, s, d=4): return f"{m:.{d}f} ± {s:.{d}f}"
print("C2 ready | output:", OUT)

# %% [C3] Load + clean BRFSS 2015 (patient level) and 2013 (temporal drift / historical baseline)
def find_file(name):
    hits = glob.glob(os.path.join(CFG["INPUT_ROOT"], "**", name), recursive=True)
    if not hits: raise FileNotFoundError(name)
    return sorted(hits)[0]
F15, F13, FH = find_file("2015.csv"), find_file("2013.csv"), find_file("us_hospital_locations.csv")

FIPS2ABBR = {1:"AL",2:"AK",4:"AZ",5:"AR",6:"CA",8:"CO",9:"CT",10:"DE",11:"DC",12:"FL",13:"GA",15:"HI",16:"ID",17:"IL",
             18:"IN",19:"IA",20:"KS",21:"KY",22:"LA",23:"ME",24:"MD",25:"MA",26:"MI",27:"MN",28:"MS",29:"MO",30:"MT",
             31:"NE",32:"NV",33:"NH",34:"NJ",35:"NM",36:"NY",37:"NC",38:"ND",39:"OH",40:"OK",41:"OR",42:"PA",44:"RI",
             45:"SC",46:"SD",47:"TN",48:"TX",49:"UT",50:"VT",51:"VA",53:"WA",54:"WV",55:"WI",56:"WY",66:"GU",72:"PR"}
REGIONS = ["Northeast", "Midwest", "South", "West"]
_REG = {0: [9,23,25,33,44,50,34,36,42], 1: [17,18,26,39,55,19,20,27,29,31,38,46],
        2: [10,11,12,13,24,37,45,51,54,1,21,28,47,5,22,40,48], 3: [4,8,16,30,32,35,49,56,6,41,53]}
FIPS2REG = {f: r for r, fs in _REG.items() for f in fs}
CONTIG = sorted(FIPS2REG)          # 48 contiguous states + DC (network scope)
NS = len(CONTIG)
CONDS = ["DIAB", "CHD", "STROKE", "CKD", "COPD"]

def yn(s): return s.map({1: 1.0, 2: 0.0})

def clean_targets(r):
    t = pd.DataFrame(index=r.index)
    t["DIAB"] = r["DIABETE3"].map({1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0})   # 2 = gestational only, 4 = prediabetes -> 0
    if "_MICHD" in r.columns:
        t["CHD"] = r["_MICHD"].map({1: 1.0, 2: 0.0})
    else:
        a, b = r["CVDINFR4"], r["CVDCRHD4"]
        t["CHD"] = np.where((a == 1) | (b == 1), 1.0, np.where((a == 2) & (b == 2), 0.0, np.nan))
    t["STROKE"] = yn(r["CVDSTRK3"]); t["CKD"] = yn(r["CHCKIDNY"]); t["COPD"] = yn(r["CHCCOPD1"])
    any1 = (t[CONDS] == 1).any(axis=1); allobs = t[CONDS].notna().all(axis=1)
    t["ANY_CC"] = np.where(any1, 1.0, np.where(allobs, 0.0, np.nan))
    t["STATE"] = r["_STATE"].astype(int); t["W"] = r["_LLCPWT"].astype(float)
    return t

RACE_NAMES = {1: "White", 2: "Black", 3: "AIAN", 4: "Asian", 5: "NHPI", 6: "Other", 7: "Multi", 8: "Hispanic"}
def clean_features(r):
    f = pd.DataFrame(index=r.index)
    f["HighBP"] = r["_RFHYPE5"].map({1: 0.0, 2: 1.0})
    f["HighChol"] = yn(r["TOLDHI2"])
    f["CholCheck"] = r["_CHOLCHK"].map({1: 1.0, 2: 0.0, 3: 0.0})
    f["BMI"] = r["_BMI5"] / 100.0
    f["Smoker"] = yn(r["SMOKE100"])
    f["SmokerStatus"] = r["_SMOKER3"].where(r["_SMOKER3"].isin([1, 2, 3, 4]))   # 1 daily,2 some days,3 former,4 never
    f["PhysActivity"] = r["_TOTINDA"].map({1: 1.0, 2: 0.0})
    f["Fruits"] = r["_FRTLT1"].map({1: 1.0, 2: 0.0})
    f["Veggies"] = r["_VEGLT1"].map({1: 1.0, 2: 0.0})
    f["HvyAlcohol"] = r["_RFDRHV5"].map({1: 0.0, 2: 1.0})
    f["AnyHealthcare"] = yn(r["HLTHPLN1"])
    f["NoDocbcCost"] = yn(r["MEDCOST"])
    f["Checkup"] = r["CHECKUP1"].map({1: 1.0, 2: 2.0, 3: 3.0, 4: 4.0, 8: 5.0})
    f["PersDoc"] = r["PERSDOC2"].map({1: 1.0, 2: 1.0, 3: 0.0})
    f["GenHlth"] = r["GENHLTH"].where(r["GENHLTH"].between(1, 5))
    for src, dst in [("MENTHLTH", "MentHlth"), ("PHYSHLTH", "PhysHlth")]:
        v = r[src].where(~r[src].isin([77, 99])).replace(88, 0); f[dst] = v.where(v.between(0, 30))
    f["DiffWalk"] = yn(r["DIFFWALK"])
    f["Sex"] = r["SEX"].map({1: 1.0, 2: 0.0})                       # 1 = male
    f["Age"] = r["_AGEG5YR"].where(r["_AGEG5YR"].between(1, 13))
    f["Education"] = r["EDUCA"].where(r["EDUCA"].between(1, 6))
    f["Income"] = r["INCOME2"].where(r["INCOME2"].between(1, 8))
    f["Asthma"] = yn(r["ASTHMA3"])
    race = r["_RACE"].where(r["_RACE"].between(1, 8))
    for k, nm in RACE_NAMES.items(): f[f"Race_{nm}"] = (race == k).astype(float)
    f["RaceCode"] = race                                             # fairness grouping only (not a model input)
    return f

USE15 = ["_STATE","_LLCPWT","DIABETE3","_MICHD","CVDINFR4","CVDCRHD4","CVDSTRK3","CHCKIDNY","CHCCOPD1","_RFHYPE5",
         "TOLDHI2","_CHOLCHK","_BMI5","SMOKE100","_SMOKER3","_TOTINDA","_FRTLT1","_VEGLT1","_RFDRHV5","HLTHPLN1",
         "MEDCOST","CHECKUP1","PERSDOC2","GENHLTH","MENTHLTH","PHYSHLTH","DIFFWALK","SEX","_AGEG5YR","EDUCA",
         "INCOME2","_RACE","ASTHMA3"]
t0 = time.time()
r15 = pd.read_csv(F15, usecols=USE15, low_memory=False)
N_RAW15 = len(r15)
data = pd.concat([clean_features(r15), clean_targets(r15)], axis=1); del r15; gc.collect()
data = data[data[TARGET].notna()].reset_index(drop=True)
FEATS = [c for c in data.columns if c not in CONDS + ["ANY_CC", "STATE", "W", "RaceCode"]]
X = data[FEATS].to_numpy(dtype=np.float32); y = data[TARGET].astype(int).to_numpy()

USE13 = ["_STATE","_LLCPWT","DIABETE3","CVDINFR4","CVDCRHD4","CVDSTRK3","CHCKIDNY","CHCCOPD1"]
c13 = pd.read_csv(F13, nrows=0).columns
d13 = clean_targets(pd.read_csv(F13, usecols=[c for c in USE13 if c in c13], low_memory=False))
d13 = d13[d13[TARGET].notna()].reset_index(drop=True)
print(f"2015 raw={N_RAW15:,} analytic={len(data):,} | features={len(FEATS)} | 2013 analytic={len(d13):,} | {time.time()-t0:.1f}s")
print("Target prevalence (unweighted):", round(y.mean(), 4))

# %% [C4] EDA: dataset summary, feature dictionary, prevalence, missingness, correlation
def wmean(v, w):
    m = ~np.isnan(v); return float(np.sum(v[m] * w[m]) / np.sum(w[m]))

rows = []
for c in CONDS + ["ANY_CC"]:
    v = data[c].to_numpy(float); w = data["W"].to_numpy(float)
    rows.append(dict(Condition=c, N_valid=int(np.sum(~np.isnan(v))), Cases=int(np.nansum(v)),
                     Prevalence_unweighted=np.nanmean(v), Prevalence_weighted=wmean(v, w)))
T_prev = pd.DataFrame(rows)
T_ds = pd.DataFrame([dict(Item="BRFSS 2015 respondents (raw)", Value=N_RAW15),
                     dict(Item="Analytic sample (target observed)", Value=len(data)),
                     dict(Item="States/territories", Value=data.STATE.nunique()),
                     dict(Item="Contiguous states + DC (network scope)", Value=NS),
                     dict(Item="Model features", Value=len(FEATS)),
                     dict(Item="BRFSS 2013 analytic respondents", Value=len(d13))])
save_tab(T_ds, "T2a_dataset_summary"); save_tab(T_prev.round(4), "T2b_condition_prevalence")

feat_dict = pd.DataFrame({"Feature": FEATS, "Missing_%": [100 * np.isnan(X[:, i]).mean() for i in range(len(FEATS))],
                          "Mean": np.nanmean(X, 0), "SD": np.nanstd(X, 0), "Min": np.nanmin(X, 0), "Max": np.nanmax(X, 0)})
save_tab(feat_dict.round(3), "T2c_feature_dictionary")

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].bar(T_prev.Condition, 100 * T_prev.Prevalence_weighted, color=PAL[0]); ax[0].set_ylabel("Weighted prevalence (%)")
ax[0].set_title("(a) Chronic-condition prevalence, BRFSS 2015")
for i, v in enumerate(100 * T_prev.Prevalence_weighted): ax[0].text(i, v + 0.3, f"{v:.1f}", ha="center", fontsize=8)
miss = feat_dict.sort_values("Missing_%", ascending=False).head(15)
ax[1].barh(miss.Feature[::-1], miss["Missing_%"][::-1], color=PAL[3]); ax[1].set_xlabel("Missing (%)")
ax[1].set_title("(b) Feature missingness (top 15)")
save_fig(fig, "Fig_EDA1_prevalence_missingness")

def state_wmean(st, w, v):
    d = pd.DataFrame({"S": st, "wv": w * v, "w": w * (~np.isnan(v))}).dropna(subset=["wv"])
    g = d.groupby("S")[["wv", "w"]].sum(); return (g.wv / g.w).reindex(CONTIG)

E_all15 = state_wmean(data.STATE.values, data.W.values, data[TARGET].values.astype(float))
H13 = state_wmean(d13.STATE.values, d13.W.values, d13[TARGET].values.astype(float))
o = E_all15.sort_values().index
fig, ax = plt.subplots(figsize=(14, 4))
xx = np.arange(NS)
ax.bar(xx - 0.2, 100 * E_all15[o], 0.4, label="2015", color=PAL[0]); ax.bar(xx + 0.2, 100 * H13[o], 0.4, label="2013", color=PAL[1])
ax.set_xticks(xx); ax.set_xticklabels([FIPS2ABBR[s] for s in o], rotation=90, fontsize=7)
ax.set_ylabel("Weighted ANY_CC prevalence (%)"); ax.legend(); ax.set_title("State-level chronic-care demand prevalence (contiguous US + DC)")
save_fig(fig, "Fig_EDA2_state_prevalence_2013_2015")

corr = data[FEATS[:23] + CONDS + ["ANY_CC"]].corr()
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(corr, cmap="RdBu_r", center=0, ax=ax, cbar_kws={"shrink": 0.6}, xticklabels=True, yticklabels=True)
ax.set_title("Pearson correlation: risk factors and chronic conditions")
save_fig(fig, "Fig_EDA3_correlation_heatmap")

# %% [C5] Stratified split (state x target): 60% train / 10% calibration / 30% test
strat = data["STATE"].astype(str) + "_" + data[TARGET].astype(int).astype(str)
idx_all = np.arange(len(data))
tr_idx, te_idx = train_test_split(idx_all, test_size=0.30, stratify=strat, random_state=SEED)
tr_idx, ca_idx = train_test_split(tr_idx, test_size=1 / 7, stratify=strat.iloc[tr_idx], random_state=SEED)
y_tr, y_ca, y_te = y[tr_idx], y[ca_idx], y[te_idx]
save_tab(pd.DataFrame([dict(Split=n, N=len(i), Positives=int(y[i].sum()), Prevalence=round(y[i].mean(), 4))
                       for n, i in [("Train", tr_idx), ("Calibration", ca_idx), ("Test", te_idx)]]), "T2d_data_split")

# %% [C6] Baseline + proposed risk models, 5-fold stratified CV
def make_models(seed=SEED):
    xgb_dev = dict(device="cuda") if CFG["USE_GPU"] else {}
    return {
        "LR": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=3000)),
        "RF": make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=20,
                                                   max_features="sqrt", n_jobs=-1, random_state=seed)),
        "MLP": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-4, batch_size=1024,
                                           learning_rate_init=1e-3, early_stopping=True, max_iter=100, random_state=seed)),
        "XGBoost": xgb.XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8,
                                     colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0, tree_method="hist",
                                     eval_metric="logloss", n_jobs=4, random_state=seed, **xgb_dev),
        "LightGBM": lgb.LGBMClassifier(n_estimators=800, learning_rate=0.03, num_leaves=63, min_child_samples=50,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                       random_state=seed, n_jobs=4, verbose=-1),
        "CatBoost": CatBoostClassifier(iterations=800, learning_rate=0.06, depth=6, l2_leaf_reg=3, random_seed=seed,
                                       verbose=0, thread_count=4, allow_writing_files=False),
    }
SLOW = {"RF", "MLP"}
BASE_NAMES = ["LR", "RF", "MLP", "XGBoost", "LightGBM", "CatBoost"]

def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

class PRISMRisk:
    """Layer 1: stacked GBM ensemble (LightGBM+XGBoost+CatBoost) -> logistic meta-learner -> isotonic calibration."""
    def __init__(self, base_names=("LightGBM", "XGBoost", "CatBoost"), inner_folds=3, seed=SEED):
        self.base_names, self.inner_folds, self.seed = list(base_names), inner_folds, seed
    def fit(self, X, y, X_cal=None, y_cal=None):
        X = np.asarray(X, np.float32); y = np.asarray(y); oof = np.zeros((len(y), len(self.base_names)))
        for tr, va in StratifiedKFold(self.inner_folds, shuffle=True, random_state=self.seed).split(X, y):
            ms = make_models(self.seed)
            for b, nm in enumerate(self.base_names):
                oof[va, b] = ms[nm].fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
        self.meta = LogisticRegression(max_iter=1000).fit(_logit(oof), y)
        ms = make_models(self.seed); self.bases = [ms[nm].fit(X, y) for nm in self.base_names]
        self.oof_raw = self.meta.predict_proba(_logit(oof))[:, 1]
        pc, yc = (self.predict_raw(X_cal), np.asarray(y_cal)) if X_cal is not None else (self.oof_raw, y)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(pc, yc)
        self.oof_cal = self.iso.predict(self.oof_raw)
        return self
    def base_preds(self, X):
        X = np.asarray(X, np.float32); return np.column_stack([m.predict_proba(X)[:, 1] for m in self.bases])
    def predict_raw(self, X): return self.meta.predict_proba(_logit(self.base_preds(X)))[:, 1]
    def predict_proba(self, X):
        p = self.iso.predict(self.predict_raw(X)); return np.column_stack([1 - p, p])

rng = np.random.default_rng(SEED)
cv_idx = tr_idx if len(tr_idx) <= CFG["CV_N"] else train_test_split(
    tr_idx, train_size=CFG["CV_N"], stratify=y[tr_idx], random_state=SEED)[0]
Xcv, ycv = X[cv_idx], y[cv_idx]
cv_rows = []
for fold, (a, b) in enumerate(StratifiedKFold(CFG["CV_FOLDS"], shuffle=True, random_state=SEED).split(Xcv, ycv)):
    for nm in BASE_NAMES + ["PRISM-Risk"]:
        t0 = time.time()
        m = PRISMRisk().fit(Xcv[a], ycv[a]) if nm == "PRISM-Risk" else make_models()[nm].fit(Xcv[a], ycv[a])
        p = m.predict_proba(Xcv[b])[:, 1]
        cv_rows.append(dict(Model=nm, Fold=fold + 1, **prob_metrics(ycv[b], p), FitTime_s=time.time() - t0))
    print(f"fold {fold+1} done")
cv = pd.DataFrame(cv_rows); cv.to_csv(f"{TAB}/T4a_cv_per_fold.csv", index=False)
mcols = ["AUC", "PR_AUC", "Brier", "ECE", "LogLoss", "FitTime_s"]
order_models = BASE_NAMES + ["PRISM-Risk"]
agg = cv.groupby("Model")[mcols].agg(["mean", "std"]).reindex(order_models)
T4 = pd.DataFrame({"Model": order_models})
for c in mcols: T4[c] = [fmt(agg.loc[mm, (c, "mean")], agg.loc[mm, (c, "std")], 2 if c == "FitTime_s" else 4) for mm in order_models]
save_tab(T4, "T4b_cv_summary_mean_sd")
auc_mat = cv.pivot(index="Fold", columns="Model", values="AUC")[order_models]
fr = friedmanchisquare(*[auc_mat[c].values for c in order_models])
RUN["Friedman_AUC"] = dict(stat=float(fr.statistic), p=float(fr.pvalue)); print("Friedman (AUC across folds):", RUN["Friedman_AUC"])
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=cv, x="Model", y="AUC", order=order_models, ax=ax[0], color=PAL[0]); ax[0].tick_params(axis="x", rotation=30)
ax[0].set_title(f"(a) {CFG['CV_FOLDS']}-fold CV AUC (Friedman p={fr.pvalue:.2g})")
sns.boxplot(data=cv, x="Model", y="Brier", order=order_models, ax=ax[1], color=PAL[1]); ax[1].tick_params(axis="x", rotation=30)
ax[1].set_title("(b) CV Brier score")
save_fig(fig, "Fig_CV_boxplots")

# %% [C7] Final fit on full TRAIN, calibrate on CAL, evaluate on TEST (+ DeLong, McNemar, bootstrap CI, per-condition)
fitted, P_te, P_ca, FT = {}, {}, {}, {}
for nm, m in make_models().items():
    fit_idx = tr_idx
    if nm in SLOW and len(tr_idx) > CFG["SLOW_MAX_N"]:
        fit_idx = rng.choice(tr_idx, CFG["SLOW_MAX_N"], replace=False)
    t0 = time.time(); m.fit(X[fit_idx], y[fit_idx]); FT[nm] = time.time() - t0
    fitted[nm] = m; P_te[nm] = m.predict_proba(X[te_idx])[:, 1]; P_ca[nm] = m.predict_proba(X[ca_idx])[:, 1]
    print(f"{nm}: {FT[nm]:.1f}s")
t0 = time.time(); prism = PRISMRisk().fit(X[tr_idx], y_tr, X[ca_idx], y_ca); FT["PRISM-Risk"] = time.time() - t0
P_te["PRISM-Risk (uncal.)"] = prism.predict_raw(X[te_idx]); P_ca["PRISM-Risk (uncal.)"] = prism.predict_raw(X[ca_idx])
P_te["PRISM-Risk"] = prism.iso.predict(P_te["PRISM-Risk (uncal.)"]); P_ca["PRISM-Risk"] = prism.iso.predict(P_ca["PRISM-Risk (uncal.)"])
FT["PRISM-Risk (uncal.)"] = FT["PRISM-Risk"]
ALLM = BASE_NAMES + ["PRISM-Risk (uncal.)", "PRISM-Risk"]
print(f"PRISM-Risk: {FT['PRISM-Risk']:.1f}s")

THR = {nm: best_f1_thr(y_ca, P_ca[nm]) for nm in ALLM}
rows = []
for nm in ALLM:
    bs = []
    rb = np.random.default_rng(SEED)
    for _ in range(CFG["BOOT_AUC"]):
        ii = rb.integers(0, len(y_te), len(y_te)); bs.append(roc_auc_score(y_te[ii], P_te[nm][ii]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    rows.append(dict(Model=nm, **prob_metrics(y_te, P_te[nm]), AUC_95CI=f"[{lo:.4f}, {hi:.4f}]",
                     **thr_metrics(y_te, P_te[nm], THR[nm]), FitTime_s=FT[nm]))
T4c = pd.DataFrame(rows); save_tab(T4c.round(4), "T4c_test_performance")

rows = []
yh_ref = (P_te["PRISM-Risk"] >= THR["PRISM-Risk"]).astype(int)
for nm in ALLM[:-1]:
    a1, a2, z, p = delong_test(y_te, P_te["PRISM-Risk"], P_te[nm])
    st, pm = mcnemar(y_te, yh_ref, (P_te[nm] >= THR[nm]).astype(int))
    rows.append(dict(Comparison=f"PRISM-Risk vs {nm}", AUC_PRISM=a1, AUC_other=a2, dAUC=a1 - a2, DeLong_z=z,
                     DeLong_p=p, McNemar_chi2=st, McNemar_p=pm))
save_tab(pd.DataFrame(rows).round(6), "T5_statistical_tests")

fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
for i, nm in enumerate(ALLM):
    fpr, tpr, _ = roc_curve(y_te, P_te[nm]); pr, rc, _ = precision_recall_curve(y_te, P_te[nm])
    lw = 2.4 if nm == "PRISM-Risk" else 1.1
    ax[0].plot(fpr, tpr, lw=lw, label=f"{nm} ({roc_auc_score(y_te, P_te[nm]):.3f})", color=PAL[i % 10])
    ax[1].plot(rc, pr, lw=lw, label=f"{nm} ({average_precision_score(y_te, P_te[nm]):.3f})", color=PAL[i % 10])
    qs = pd.qcut(P_te[nm], 10, labels=False, duplicates="drop")
    ax[2].plot(pd.Series(P_te[nm]).groupby(qs).mean(), pd.Series(y_te).groupby(qs).mean(), "o-", lw=lw, ms=3,
               label=f"{nm} (ECE {ece_score(y_te, P_te[nm]):.3f})", color=PAL[i % 10])
ax[0].plot([0, 1], [0, 1], "k--", lw=0.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate", title="(a) ROC (test)")
ax[1].axhline(y_te.mean(), color="k", ls="--", lw=0.8); ax[1].set(xlabel="Recall", ylabel="Precision", title="(b) Precision-Recall (test)")
ax[2].plot([0, 1], [0, 1], "k--", lw=0.8); ax[2].set(xlabel="Mean predicted risk", ylabel="Observed prevalence", title="(c) Reliability (deciles)")
for a in ax: a.legend(loc="lower right" if a is not ax[1] else "upper right", fontsize=7)
save_fig(fig, "Fig3_4_ROC_PR_calibration")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
cm = confusion_matrix(y_te, yh_ref)
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax[0], cbar=False,
            xticklabels=["No CC", "CC"], yticklabels=["No CC", "CC"])
ax[0].set(xlabel="Predicted", ylabel="Observed", title=f"(a) PRISM-Risk confusion matrix (thr={THR['PRISM-Risk']:.3f})")
ax[1].hist(P_te["PRISM-Risk"][y_te == 0], bins=50, alpha=0.6, density=True, label="No chronic condition")
ax[1].hist(P_te["PRISM-Risk"][y_te == 1], bins=50, alpha=0.6, density=True, label="≥1 chronic condition")
ax[1].set(xlabel="Calibrated risk", ylabel="Density", title="(b) Risk distribution by outcome"); ax[1].legend()
save_fig(fig, "Fig_confusion_riskdist")

rows = []
for c in CONDS:
    v = data[c].to_numpy(float)
    tr_c, ca_c, te_c = [i[~np.isnan(v[i])] for i in (tr_idx, ca_idx, te_idx)]
    m = make_models()["LightGBM"].fit(X[tr_c], v[tr_c].astype(int))
    iso = IsotonicRegression(out_of_bounds="clip").fit(m.predict_proba(X[ca_c])[:, 1], v[ca_c])
    p = iso.predict(m.predict_proba(X[te_c])[:, 1]); yt = v[te_c].astype(int)
    thr = best_f1_thr(v[ca_c].astype(int), iso.predict(m.predict_proba(X[ca_c])[:, 1]))
    rows.append(dict(Condition=c, N_test=len(te_c), Prevalence=yt.mean(), **prob_metrics(yt, p), **thr_metrics(yt, p, thr)))
save_tab(pd.DataFrame(rows).round(4), "T4d_per_condition_performance")

# %% [C8] Subgroup fairness (test set, PRISM-Risk)
te = data.iloc[te_idx].reset_index(drop=True); pt = P_te["PRISM-Risk"]
groups = {
    "Sex": te.Sex.map({1.0: "Male", 0.0: "Female"}),
    "Age": pd.cut(te.Age, [0, 5, 9, 13], labels=["18-44", "45-64", "65+"]).astype(object),
    "Income": pd.cut(te.Income, [0, 4, 6, 8], labels=["<$25k", "$25-50k", "≥$50k"]).astype(object),
    "Race": te.RaceCode.map({1.0: "White", 2.0: "Black", 8.0: "Hispanic"}).fillna("Other/Unknown"),
    "Region": te.STATE.map(lambda s: REGIONS[FIPS2REG[s]] if s in FIPS2REG else "AK/HI/Terr."),
}
rows = []
for gname, g in groups.items():
    for lvl in pd.Series(g).dropna().unique():
        m = (g == lvl).to_numpy()
        if m.sum() < 50 or y_te[m].min() == y_te[m].max(): continue
        rows.append(dict(Attribute=gname, Group=lvl, N=int(m.sum()), Prevalence=y_te[m].mean(), MeanPred=pt[m].mean(),
                         AUC=roc_auc_score(y_te[m], pt[m]), Brier=brier_score_loss(y_te[m], pt[m]), ECE=ece_score(y_te[m], pt[m]),
                         TPR=recall_score(y_te[m], (pt[m] >= THR["PRISM-Risk"]).astype(int))))
T6 = pd.DataFrame(rows); save_tab(T6.round(4), "T6_subgroup_fairness")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
lab = T6.Attribute + ": " + T6.Group.astype(str)
ax[0].barh(lab, T6.AUC, color=[PAL[list(groups).index(a)] for a in T6.Attribute]); ax[0].set_xlim(T6.AUC.min() - 0.03, 1)
ax[0].set_xlabel("AUC"); ax[0].set_title("(a) Discrimination by subgroup")
ax[1].scatter(T6.Prevalence, T6.MeanPred, c=[PAL[list(groups).index(a)] for a in T6.Attribute])
for _, r in T6.iterrows(): ax[1].annotate(str(r.Group), (r.Prevalence, r.MeanPred), fontsize=7)
lim = [0, max(T6.Prevalence.max(), T6.MeanPred.max()) * 1.1]; ax[1].plot(lim, lim, "k--", lw=0.8)
ax[1].set(xlabel="Observed prevalence", ylabel="Mean predicted risk", title="(b) Calibration-in-the-large by subgroup")
save_fig(fig, "Fig_subgroup_fairness")

# %% [C9] Patient-level split conformal prediction (marginal + Mondrian / class-conditional)
def conformal_eval(alpha, mondrian):
    pc, pte = P_ca["PRISM-Risk"], P_te["PRISM-Risk"]; s = np.where(y_ca == 1, 1 - pc, pc)
    def qhat(v):
        n = len(v); return np.quantile(v, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
    q1, q0 = (qhat(s[y_ca == 1]), qhat(s[y_ca == 0])) if mondrian else (qhat(s),) * 2
    in1, in0 = (1 - pte) <= q1, pte <= q0
    cov = np.where(y_te == 1, in1, in0); size = in1.astype(int) + in0.astype(int)
    return dict(Method="Mondrian" if mondrian else "Marginal", alpha=alpha, Target_coverage=1 - alpha,
                Coverage=cov.mean(), Coverage_pos=cov[y_te == 1].mean(), Coverage_neg=cov[y_te == 0].mean(),
                Avg_set_size=size.mean(), Singleton_rate=(size == 1).mean(), Empty_rate=(size == 0).mean())
T7a = pd.DataFrame([conformal_eval(a, m) for m in (False, True) for a in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]])
save_tab(T7a.round(4), "T7a_patient_conformal")

# %% [C10] SHAP explainability (LightGBM base learner of PRISM-Risk; state-stratified test sample)
rs = np.random.default_rng(SEED); sel = []
te_full = data.iloc[te_idx]
for s, g in te_full[te_full.STATE.isin(CONTIG)].groupby("STATE"):
    sel.extend(rs.choice(g.index.values, min(len(g), CFG["SHAP_PER_STATE"]), replace=False))
shap_idx = np.array(sel)
Xs = pd.DataFrame(X[shap_idx], columns=FEATS)
expl = shap.TreeExplainer(prism.bases[0])
sv = expl.shap_values(Xs.values)
if isinstance(sv, list): sv = sv[1]
sv = np.asarray(sv)
if sv.ndim == 3: sv = sv[:, :, 1]
imp = pd.DataFrame({"Feature": FEATS, "Mean_|SHAP|": np.abs(sv).mean(0), "Mean_SHAP": sv.mean(0)}).sort_values("Mean_|SHAP|", ascending=False)
imp["Rank"] = np.arange(1, len(imp) + 1); save_tab(imp.round(5), "T_SHAP_global_importance")
TOPF = imp.Feature.head(12).tolist()

plt.figure(); shap.summary_plot(sv, Xs, show=False, max_display=15); save_fig(plt.gcf(), "Fig5a_SHAP_beeswarm")
plt.figure(); shap.summary_plot(sv, Xs, plot_type="bar", show=False, max_display=15); save_fig(plt.gcf(), "Fig5b_SHAP_bar")
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for a, f in zip(axs, TOPF[:3]): shap.dependence_plot(f, sv, Xs, ax=a, show=False)
save_fig(fig, "Fig5c_SHAP_dependence_top3")

SV = pd.DataFrame(sv, columns=FEATS); SV["STATE"] = data.STATE.values[shap_idx]
ST_SHAP = SV.groupby("STATE")[FEATS].mean().reindex(CONTIG).fillna(0.0)    # mean log-odds contribution per state
fig, ax = plt.subplots(figsize=(10, 12))
sns.heatmap(ST_SHAP[TOPF].rename(index=FIPS2ABBR), cmap="RdBu_r", center=0, ax=ax, cbar_kws={"label": "Mean SHAP (log-odds)"})
ax.set_title("State-level risk drivers: mean SHAP of top-12 features"); ax.set_ylabel("")
save_fig(fig, "Fig5d_SHAP_state_heatmap")

# %% [C11] Layer 2a: state-level demand estimates, bootstrap SEs, state-level conformal calibration, temporal drift
def state_boot_se(st, w, v, B=CFG["BOOT_SE"], seed=SEED):
    rb = np.random.default_rng(seed); out = {}
    for s in CONTIG:
        m = (st == s) & ~np.isnan(v); vv, ww = v[m], w[m]; n = len(vv)
        if n < 5: out[s] = np.nan; continue
        bi = rb.integers(0, n, (B, n)); out[s] = np.std((vv[bi] * ww[bi]).sum(1) / ww[bi].sum(1), ddof=1)
    return pd.Series(out).reindex(CONTIG)

ST, WW, YF = data.STATE.values, data.W.values, data[TARGET].values.astype(float)
plan_idx = np.concatenate([tr_idx, ca_idx])
p_plan = np.concatenate([prism.oof_cal, P_ca["PRISM-Risk"]])               # out-of-fold on train, held-out on cal
p_plan_raw = np.concatenate([prism.oof_raw, P_ca["PRISM-Risk (uncal.)"]])
st_tab = pd.DataFrame(index=CONTIG)
st_tab["Abbr"] = [FIPS2ABBR[s] for s in CONTIG]; st_tab["Region"] = [REGIONS[FIPS2REG[s]] for s in CONTIG]
st_tab["P_hat"] = state_wmean(ST[plan_idx], WW[plan_idx], p_plan)
st_tab["P_raw"] = state_wmean(ST[plan_idx], WW[plan_idx], p_plan_raw)
st_tab["E_plan"] = state_wmean(ST[plan_idx], WW[plan_idx], YF[plan_idx])
st_tab["pred_cal"] = state_wmean(ST[ca_idx], WW[ca_idx], P_ca["PRISM-Risk"])
st_tab["obs_cal"] = state_wmean(ST[ca_idx], WW[ca_idx], YF[ca_idx])
st_tab["T_test"] = state_wmean(ST[te_idx], WW[te_idx], YF[te_idx])
st_tab["H13"] = H13
st_tab["se_plan"] = state_boot_se(ST[plan_idx], WW[plan_idx], YF[plan_idx])
st_tab["se_cal"] = state_boot_se(ST[ca_idx], WW[ca_idx], YF[ca_idx])
st_tab["se_test"] = state_boot_se(ST[te_idx], WW[te_idx], YF[te_idx])
st_tab["se_hist"] = state_boot_se(d13.STATE.values, d13.W.values, d13[TARGET].values.astype(float))
st_tab = st_tab.apply(lambda c: c.fillna(c.median()) if c.dtype.kind == "f" else c)

r_cal = (st_tab.obs_cal - st_tab.pred_cal).abs() / st_tab.se_cal          # normalized nonconformity (state level)
def q_conf(alpha):
    n = len(r_cal); return float(np.quantile(r_cal, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))
rows = []
for a in [0.05, 0.10, 0.20, 0.30]:
    q = q_conf(a); zc = norm.ppf(1 - a / 2)
    rows.append(dict(alpha=a, Target=1 - a, q_hat=q,
                     Conformal_coverage=((st_tab.T_test - st_tab.P_hat).abs() <= q * st_tab.se_cal).mean(),
                     Conformal_mean_halfwidth=(q * st_tab.se_cal).mean(),
                     Naive_coverage=((st_tab.T_test - st_tab.P_hat).abs() <= zc * st_tab.se_plan).mean(),
                     Naive_mean_halfwidth=(zc * st_tab.se_plan).mean()))
T7b = pd.DataFrame(rows); save_tab(T7b.round(5), "T7b_state_conformal_coverage")
Q_CONF = q_conf(CFG["CONF_ALPHA"]); KAPPA = Q_CONF / norm.ppf(1 - CFG["CONF_ALPHA"] / 2)
logr = np.log(E_all15 / H13).dropna()
SIG_NAT = max(abs(float(logr.mean())), 0.01); SIG_ST = float(logr.std())
RUN.update(Q_CONF=Q_CONF, KAPPA=KAPPA, DRIFT_MEAN_LOG=float(logr.mean()), SIG_NAT=SIG_NAT, SIG_ST=SIG_ST)
print(f"q_conf={Q_CONF:.3f}  kappa={KAPPA:.3f}  sigma_nat={SIG_NAT:.4f}  sigma_state={SIG_ST:.4f}")
save_tab(st_tab.reset_index().rename(columns={"index": "FIPS"}).round(5), "T_state_demand_inputs")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].plot(T7a[T7a.Method == "Marginal"].Target_coverage, T7a[T7a.Method == "Marginal"].Coverage, "o-", label="Patient: marginal")
ax[0].plot(T7a[T7a.Method == "Mondrian"].Target_coverage, T7a[T7a.Method == "Mondrian"].Coverage, "s-", label="Patient: Mondrian")
ax[0].plot(T7b.Target, T7b.Conformal_coverage, "^-", label="State: conformal")
ax[0].plot(T7b.Target, T7b.Naive_coverage, "v--", label="State: naive bootstrap")
ax[0].plot([0.65, 1], [0.65, 1], "k:", lw=0.8); ax[0].set(xlabel="Target coverage 1-α", ylabel="Empirical coverage (test)",
                                                          title="(a) Conformal coverage vs α"); ax[0].legend()
o = st_tab.sort_values("P_hat").index
ax[1].errorbar(np.arange(NS), 100 * st_tab.loc[o, "P_hat"], yerr=100 * Q_CONF * st_tab.loc[o, "se_cal"], fmt="o", ms=3, label="PRISM P̂ ± conformal (90%)")
ax[1].scatter(np.arange(NS), 100 * st_tab.loc[o, "T_test"], marker="x", color="r", s=14, label="Observed (test)", zorder=3)
ax[1].set_xticks(np.arange(NS)); ax[1].set_xticklabels(st_tab.loc[o, "Abbr"], rotation=90, fontsize=6)
ax[1].set(ylabel="ANY_CC prevalence (%)", title="(b) State demand intervals"); ax[1].legend()
save_fig(fig, "Fig6_conformal_coverage_state_intervals")

# %% [C12] Network: demand clusters (hospital catchments) and candidate regional DCs / stockpiles
H = pd.read_csv(FH, low_memory=False)
KEEP_TYPES = ["GENERAL ACUTE CARE", "CRITICAL ACCESS", "LONG TERM CARE", "CHRONIC DISEASE", "REHABILITATION", "SPECIAL"]
H["BEDS"] = pd.to_numeric(H.BEDS, errors="coerce"); H["ST_FIPS"] = pd.to_numeric(H.ST_FIPS, errors="coerce")
H = H[(H.STATUS == "OPEN") & (H.BEDS > 0) & H.ST_FIPS.isin(CONTIG) & H.TYPE.isin(KEEP_TYPES)].copy()
H["ST_FIPS"] = H.ST_FIPS.astype(int); H = H.reset_index(drop=True)
COSLAT = np.cos(np.radians(38.0))
XY = np.column_stack([H.LONGITUDE * COSLAT, H.LATITUDE])
km_d = KMeans(CFG["N_DEMAND"], n_init=5, random_state=SEED).fit(XY, sample_weight=H.BEDS)
H["cluster"] = km_d.labels_
H["wlat"], H["wlon"] = H.LATITUDE * H.BEDS, H.LONGITUDE * H.BEDS
cl = H.groupby("cluster").agg(beds=("BEDS", "sum"), n_hosp=("BEDS", "size"), wlat=("wlat", "sum"), wlon=("wlon", "sum"))
cl["lat"], cl["lon"] = cl.wlat / cl.beds, cl.wlon / cl.beds
cl["state"] = H.groupby("cluster").apply(lambda g: g.groupby("ST_FIPS")["BEDS"].sum().idxmax()).map(FIPS2ABBR)
NI = len(cl)
M = H.pivot_table(index="cluster", columns="ST_FIPS", values="BEDS", aggfunc="sum").reindex(index=cl.index, columns=CONTIG).fillna(0.0).values
MT = M.T                                                                          # states x clusters
big = H[H.BEDS >= 100] if (H.BEDS >= 100).sum() >= CFG["N_CAND"] * 2 else H
XYb = np.column_stack([big.LONGITUDE * COSLAT, big.LATITUDE])
km_c = KMeans(CFG["N_CAND"], n_init=5, random_state=SEED).fit(XYb)
snap = np.unique([int(np.argmin(((XYb - c) ** 2).sum(1))) for c in km_c.cluster_centers_])
cand = big.iloc[snap][["NAME", "CITY", "ST_FIPS", "LATITUDE", "LONGITUDE", "BEDS"]].reset_index(drop=True)
cand["state"] = cand.ST_FIPS.map(FIPS2ABBR); cand["region"] = cand.ST_FIPS.map(FIPS2REG)
COST_IDX = np.array([1.25, 0.95, 0.90, 1.15])                                    # regional land/labour cost index
cand["cost_idx"] = COST_IDX[cand.region.values]
NJ = len(cand); CAND_REG = cand.region.values
DIST = haversine_km(cl.lat.values[:, None], cl.lon.values[:, None], cand.LATITUDE.values[None, :], cand.LONGITUDE.values[None, :]) / 1000.0
mask = DIST <= CFG["DMAX"]
for i in range(NI): mask[i, np.argsort(DIST[i])[:3]] = True
AI, AJ = np.where(mask); AD = DIST[AI, AJ]
TOT = CFG["TOTAL_DEMAND"]
CAP = np.array([CFG["CAP_S_FRAC"], CFG["CAP_L_FRAC"]]) * TOT
FIX = np.outer(cand.cost_idx.values, np.array([CFG["FIX_S_FRAC"], CFG["FIX_L_FRAC"]]) * TOT)   # J x K
SCALE = TOT / float(st_tab.P_hat.values @ MT @ np.ones(NI))
RUN.update(N_hospitals=len(H), N_clusters=NI, N_candidates=NJ, N_arcs=len(AI), SCALE=SCALE, CAP=CAP.tolist())
print(f"hospitals={len(H)} clusters={NI} candidates={NJ} arcs={len(AI)}")
save_tab(cand.assign(FixS=FIX[:, 0], FixL=FIX[:, 1]).round(3), "T_candidate_DCs")
fig, ax = plt.subplots(figsize=(11, 6.5))
ax.scatter(H.LONGITUDE, H.LATITUDE, s=2, c="lightgray", label=f"Hospitals (n={len(H):,})")
ax.scatter(cl.lon, cl.lat, s=cl.beds / cl.beds.max() * 250, c=PAL[0], alpha=0.6, label=f"Demand clusters (n={NI})")
ax.scatter(cand.LONGITUDE, cand.LATITUDE, marker="*", s=160, c=PAL[3], edgecolor="k", label=f"Candidate DCs (n={NJ})")
ax.set(xlabel="Longitude", ylabel="Latitude", title="Network nodes: hospital demand clusters and candidate DC sites"); ax.legend(loc="lower left")
save_fig(fig, "Fig_network_nodes")

# %% [C13] Layer 3: two-stage stochastic capacitated FLP with CVaR (HiGHS via scipy.optimize.milp) + 2nd-stage evaluator
class FLModel:
    def __init__(self, ai, aj, ad, I, J, cap, fix, tc, pen):
        self.ai, self.aj, self.ad, self.I, self.J = ai, aj, ad, I, J
        self.cap, self.fix, self.tc, self.pen, self.nA, self.K = cap, fix, tc, pen, len(ai), len(cap)
        nA = self.nA
        self.c2 = np.concatenate([tc * ad, np.full(I, pen)])
        self.Aeq = sparse.csr_matrix((np.ones(nA + I), (np.concatenate([ai, np.arange(I)]), np.arange(nA + I))), shape=(I, nA + I))
        self.Aub = sparse.csr_matrix((np.ones(nA), (aj, np.arange(nA))), shape=(J, nA + I))

    def solve(self, D, Av, p, lam=0.0, alpha=0.9, budget=None, n_open=None, uncap=False, sizes=(0, 1), use_fix=True,
              time_limit=None, gap=None, strong=True):
        D = np.atleast_2d(D); Av = np.atleast_2d(Av); p = np.asarray(p, float); S = len(D)
        I, J, K, nA = self.I, self.J, self.K, self.nA
        nz = J * K; ix0 = nz; iu0 = ix0 + nA * S; ieta = iu0 + I * S; inu0 = ieta + 1; nv = inu0 + S
        c = np.zeros(nv); c[:nz] = self.fix.reshape(-1) if use_fix else 0.0
        for s in range(S):
            c[ix0 + s * nA: ix0 + (s + 1) * nA] = p[s] * self.tc * self.ad
            c[iu0 + s * I: iu0 + (s + 1) * I] = p[s] * self.pen
        if lam > 0: c[ieta] = lam; c[inu0:] = lam * p / (1 - alpha)
        R, C, V, LB, UB = [], [], [], [], []; r = 0
        arA = np.arange(nA); arI = np.arange(I); arJ = np.arange(J)
        for s in range(S):                                               # demand balance
            R += [r + self.ai, r + arI]; C += [ix0 + s * nA + arA, iu0 + s * I + arI]; V += [np.ones(nA), np.ones(I)]
            LB.append(D[s]); UB.append(D[s]); r += I
        for s in range(S):
            if not uncap:                                                # capacity with scenario availability
                R.append(r + self.aj); C.append(ix0 + s * nA + arA); V.append(np.ones(nA))
                for k in range(K): R.append(r + arJ); C.append(arJ * K + k); V.append(-self.cap[k] * Av[s])
                LB.append(np.full(J, -np.inf)); UB.append(np.zeros(J)); r += J
            if not uncap and strong:                                     # strong linking cut x_ijs <= D_is * sum_k z_jk
                R.append(r + arA); C.append(ix0 + s * nA + arA); V.append(np.ones(nA))
                for k in range(K): R.append(r + arA); C.append(self.aj * K + k); V.append(-D[s][self.ai])
                LB.append(np.full(nA, -np.inf)); UB.append(np.zeros(nA)); r += nA
            if uncap:                                                    # linking x <= D * open (p-median)
                R.append(r + arA); C.append(ix0 + s * nA + arA); V.append(np.ones(nA))
                for k in range(K): R.append(r + arA); C.append(self.aj * K + k); V.append(-D[s][self.ai] * Av[s][self.aj])
                LB.append(np.full(nA, -np.inf)); UB.append(np.zeros(nA)); r += nA
        R.append(r + np.repeat(arJ, K)); C.append(np.arange(nz)); V.append(np.ones(nz))
        LB.append(np.full(J, -np.inf)); UB.append(np.ones(J)); r += J      # one size per site
        if budget is not None:
            R.append(np.full(nz, r)); C.append(np.arange(nz)); V.append(self.fix.reshape(-1))
            LB.append([-np.inf]); UB.append([budget]); r += 1
        if n_open is not None:
            R.append(np.full(nz, r)); C.append(np.arange(nz)); V.append(np.ones(nz)); LB.append([n_open]); UB.append([n_open]); r += 1
        if lam > 0:                                                      # CVaR: cost_s - eta - nu_s <= 0
            for s in range(S):
                R += [np.full(nA, r), np.full(I, r), [r], [r]]
                C += [ix0 + s * nA + arA, iu0 + s * I + arI, [ieta], [inu0 + s]]
                V += [self.tc * self.ad, np.full(I, self.pen), [-1.0], [-1.0]]
                LB.append([-np.inf]); UB.append([0.0]); r += 1
        A = sparse.csr_matrix((np.concatenate(V).astype(float), (np.concatenate(R).astype(int), np.concatenate(C).astype(int))), shape=(r, nv))
        lo, hi = np.zeros(nv), np.full(nv, np.inf); hi[:nz] = 1.0
        for k in range(K):
            if k not in sizes: hi[arJ * K + k] = 0.0
        if lam > 0: lo[ieta] = -np.inf
        else: hi[ieta] = 0.0; hi[inu0:] = 0.0
        integ = np.zeros(nv); integ[:nz] = 1
        t0 = time.time()
        res = milp(c, constraints=LinearConstraint(A, np.concatenate(LB), np.concatenate(UB)), integrality=integ,
                   bounds=Bounds(lo, hi), options=dict(time_limit=time_limit or CFG["TIME_LIMIT"],
                                                       mip_rel_gap=gap or CFG["MIP_GAP"], disp=False))
        if res.x is None: raise RuntimeError(f"MILP failed: {res.message}")
        z = np.round(res.x[:nz]).reshape(J, K)
        return dict(z=z, obj=float(res.fun), status=int(res.status), gap=float(getattr(res, "mip_gap", np.nan) or 0.0),
                    time=time.time() - t0, n_vars=nv, n_cons=r, n_scen=S)

    def evaluate(self, z, D, Av, return_flows=False):
        D = np.atleast_2d(D); Av = np.atleast_2d(Av); capj = (z * self.cap[None, :]).sum(1); fixed = float((z * self.fix).sum())
        rows, flows, unmet_rate = [], np.zeros(self.nA), np.zeros(self.I)
        for s in range(len(D)):
            res = linprog(self.c2, A_ub=self.Aub, b_ub=capj * Av[s], A_eq=self.Aeq, b_eq=D[s], bounds=(0, None), method="highs")
            x, u = res.x[:self.nA], res.x[self.nA:]; td = D[s].sum(); trans = self.tc * float(self.ad @ x)
            rows.append(dict(fixed=fixed, transport=trans, penalty=self.pen * u.sum(), total=fixed + trans + self.pen * u.sum(),
                             unmet_pct=100 * u.sum() / td, served500_pct=100 * x[self.ad <= 0.5].sum() / td,
                             avg_dist_km=1000 * float(self.ad @ x) / max(x.sum(), 1e-9)))
            flows += x / len(D); unmet_rate += u / np.maximum(D[s], 1e-9) / len(D)
        ev = pd.DataFrame(rows)
        return (ev, flows, unmet_rate) if return_flows else ev

NET = FLModel(AI, AJ, AD, NI, NJ, CAP, FIX, CFG["TC"], CFG["PENALTY"])

def summarize(name, sol, ev, unmet_rate=None):
    tot = ev.total.values; var = np.quantile(tot, CFG["CVAR_ALPHA"]); z = sol["z"]
    return dict(Model=name, nDC=int(z.sum()), nLarge=int(z[:, 1].sum()), Fixed=ev.fixed.iloc[0], Exp_transport=ev.transport.mean(),
                Exp_penalty=ev.penalty.mean(), Exp_total=tot.mean(), SD_total=tot.std(), VaR90=var, CVaR90=tot[tot >= var].mean(),
                Unmet_pct=ev.unmet_pct.mean(), P95_unmet_pct=np.percentile(ev.unmet_pct, 95), Served500km_pct=ev.served500_pct.mean(),
                Avg_dist_km=ev.avg_dist_km.mean(), Gini_unmet=gini(unmet_rate) if unmet_rate is not None else np.nan,
                Solve_s=sol["time"], MIP_gap=sol["gap"], Status=sol["status"], Vars=sol["n_vars"], Cons=sol["n_cons"])
print("C13 optimizer ready")

# %% [C14] Layer 2b scenarios + all plans (proposed, baselines, ablations) + out-of-sample evaluation + VSS/EVPI/VRP
Q_FAIL, P_REG, REG_CAP = CFG["Q_FAIL"], CFG["P_REGION"], CFG["REGION_CAP"]

def gen_prev(center, se, kappa, n, rng):
    c, s = np.asarray(center, float)[None, :], np.asarray(se, float)[None, :]
    P = c + kappa * s * rng.standard_normal((n, c.shape[1]))
    P = P * np.exp(rng.normal(0, SIG_NAT, (n, 1))) * np.exp(rng.normal(0, SIG_ST, (n, c.shape[1])))
    return np.clip(P, 1e-3, 0.999)

def gen_avail(n, rng, q=Q_FAIL):
    A = (rng.random((n, NJ)) >= q).astype(float)
    shock = rng.random(n) < P_REG; reg = rng.integers(0, 4, n)
    for s in np.where(shock)[0]: A[s, CAND_REG == reg[s]] *= REG_CAP
    return A

SRC = {"prism": ("P_hat", "se_cal", "K"), "prism_noconf": ("P_hat", "se_plan", 1.0), "prism_nocal": ("P_raw", "se_cal", "K"),
       "empirical": ("E_plan", "se_plan", 1.0), "historical": ("H13", "se_hist", 1.0), "truth": ("T_test", "se_test", 1.0)}
def build_scen(kind, n, seed, q=Q_FAIL, disrupt=True, center=None):
    rg = np.random.default_rng(seed); cn, sn, kap = SRC[kind]
    cen = st_tab[cn].values if center is None else np.asarray(center)
    P = gen_prev(cen, st_tab[sn].values, KAPPA if kap == "K" else kap, n, rg)
    A = gen_avail(n, rg, q) if disrupt else np.ones((n, NJ))
    return P @ MT * SCALE, A

def reduce_scen(D, A, k, seed):
    Z = np.hstack([(D - D.mean(0)) / (D.std(0) + 1e-9), (A - A.mean(0)) / (A.std(0) + 1e-9)])
    km = KMeans(k, n_init=5, random_state=seed).fit(Z); reps, pr = [], []
    for c in range(k):
        mem = np.where(km.labels_ == c)[0]
        if len(mem) == 0: continue
        reps.append(mem[np.argmin(((Z[mem] - km.cluster_centers_[c]) ** 2).sum(1))]); pr.append(len(mem))
    return D[reps], A[reps], np.array(pr, float) / len(D)

def plan_scen(kind, seed=1, q=Q_FAIL, disrupt=True, k=None, center=None):
    D, A = build_scen(kind, CFG["S_RAW"], seed, q, disrupt, center)
    return reduce_scen(D, A, min(k or CFG["S_TRAIN"], CFG["S_RAW"]), seed)

LAM, ALP, BUD = CFG["LAMBDA"], CFG["CVAR_ALPHA"], CFG["BUDGET"]
Dtr, Atr, ptr = plan_scen("prism")
Doos, Aoos = build_scen("truth", CFG["S_OOS"], 999)
D_mean = st_tab.P_hat.values @ MT * SCALE
plans, SC = {}, {}
def run(name, D, A, p, **kw):
    sol = NET.solve(D, A, p, **kw); plans[name] = sol
    print(f"{name:32s} DCs={int(sol['z'].sum()):3d} obj={sol['obj']:.1f} t={sol['time']:.1f}s status={sol['status']}")
    return sol

run("PRISM-FL (proposed)", Dtr, Atr, ptr, lam=LAM, alpha=ALP, budget=BUD); SC["PRISM-FL (proposed)"] = (Dtr, Atr, ptr)
run("B4 Risk-neutral SP", Dtr, Atr, ptr, lam=0.0, budget=BUD)
run("B2 Deterministic CFLP", D_mean, np.ones((1, NJ)), [1.0], budget=BUD)
run("B1 p-median", D_mean, np.ones((1, NJ)), [1.0], uncap=True, use_fix=False, n_open=int(plans["PRISM-FL (proposed)"]["z"].sum()), sizes=(1,))
upper = (st_tab.P_hat + Q_CONF * st_tab.se_cal).values * np.exp(norm.ppf(ALP) * np.sqrt(SIG_NAT ** 2 + SIG_ST ** 2))
derate = 1 - Q_FAIL - P_REG * (1 - REG_CAP) / 4
run("B5 Box-robust", (upper @ MT * SCALE)[None, :], np.full((1, NJ), derate), [1.0], budget=BUD)
for kind, nm in [("historical", "B3 Historical-SP (2013)"), ("empirical", "B3' Empirical-SP (no ML)")]:
    D_, A_, p_ = plan_scen(kind); SC[nm] = (D_, A_, p_); run(nm, D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD)
for kind, kw, nm in [("prism_noconf", {}, "A1 w/o conformal"), ("prism", dict(disrupt=False), "A2 w/o disruption"),
                     ("prism_nocal", {}, "A3 w/o calibration")]:
    D_, A_, p_ = plan_scen(kind, **kw); run(nm, D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD)

EVAL, rows = {}, []
for nm, sol in plans.items():
    ev, fl, ur = NET.evaluate(sol["z"], Doos, Aoos, return_flows=True); EVAL[nm] = (ev, fl, ur)
    rows.append(summarize(nm, sol, ev, ur))
T8 = pd.DataFrame(rows)
ref = EVAL["PRISM-FL (proposed)"][0].total.values
T8["dCost_vs_PRISM_%"] = 100 * (T8.Exp_total - ref.mean()) / ref.mean()
def _wil(a, b):
    d = a - b
    if np.allclose(d, 0): return 1.0                       # identical network -> no difference
    try: return float(wilcoxon(a, b).pvalue)
    except Exception: return np.nan
T8["Wilcoxon_p_vs_PRISM"] = [np.nan if nm == "PRISM-FL (proposed)" else _wil(EVAL[nm][0].total.values, ref) for nm in T8.Model]
T8["Same_network_as_PRISM"] = [bool(np.array_equal(plans[nm]["z"], plans["PRISM-FL (proposed)"]["z"])) for nm in T8.Model]
MAIN = ["PRISM-FL (proposed)", "B1 p-median", "B2 Deterministic CFLP", "B3 Historical-SP (2013)", "B3' Empirical-SP (no ML)",
        "B4 Risk-neutral SP", "B5 Box-robust"]
ABL = ["PRISM-FL (proposed)", "A1 w/o conformal", "A2 w/o disruption", "A3 w/o calibration", "B4 Risk-neutral SP"]
save_tab(T8[T8.Model.isin(MAIN)].round(4), "T8_optimization_results_OOS")
save_tab(T8[T8.Model.isin(ABL)].round(4).assign(Ablation=lambda d: d.Model.map(
    {"PRISM-FL (proposed)": "Full model", "A1 w/o conformal": "– conformal scenarios", "A2 w/o disruption": "– disruption scenarios",
     "A3 w/o calibration": "– isotonic calibration", "B4 Risk-neutral SP": "– CVaR (λ=0)"})), "T10_ablation")
save_tab(T8[["Model", "Vars", "Cons", "Solve_s", "MIP_gap", "Status"]].round(4), "T13_computational_effort")

# VSS / EVPI (risk-neutral, in-sample PRISM scenarios) and VRP (out-of-sample)
RP = plans["B4 Risk-neutral SP"]["obj"]
EEV = float(ptr @ NET.evaluate(plans["B2 Deterministic CFLP"]["z"], Dtr, Atr).total.values)
WS = float(sum(ptr[s] * NET.solve(Dtr[s:s + 1], Atr[s:s + 1], [1.0], budget=BUD)["obj"] for s in range(len(ptr))))
oos = T8.set_index("Model").Exp_total
T9 = pd.DataFrame([dict(Metric="RP (risk-neutral SP objective)", Value=RP), dict(Metric="EEV (deterministic plan, SP scenarios)", Value=EEV),
                   dict(Metric="WS (wait-and-see)", Value=WS), dict(Metric="VSS = EEV - RP", Value=EEV - RP),
                   dict(Metric="VSS (% of EEV)", Value=100 * (EEV - RP) / EEV), dict(Metric="EVPI = RP - WS", Value=RP - WS),
                   dict(Metric="EVPI (% of RP)", Value=100 * (RP - WS) / RP),
                   dict(Metric="VRP vs historical = OOS(B3) - OOS(PRISM)", Value=oos["B3 Historical-SP (2013)"] - oos["PRISM-FL (proposed)"]),
                   dict(Metric="VRP vs empirical = OOS(B3') - OOS(PRISM)", Value=oos["B3' Empirical-SP (no ML)"] - oos["PRISM-FL (proposed)"]),
                   dict(Metric="VRP vs historical (%)", Value=100 * (oos["B3 Historical-SP (2013)"] - oos["PRISM-FL (proposed)"]) / oos["B3 Historical-SP (2013)"]),
                   dict(Metric="VRP vs empirical (%)", Value=100 * (oos["B3' Empirical-SP (no ML)"] - oos["PRISM-FL (proposed)"]) / oos["B3' Empirical-SP (no ML)"])])
save_tab(T9.round(4), "T9_VSS_EVPI_VRP")

lab = [m.replace(" (proposed)", "*") for m in MAIN]
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
ax[0].boxplot([EVAL[m][0].total.values for m in MAIN], showfliers=False); ax[0].set_xticks(range(1, len(MAIN) + 1)); ax[0].set_xticklabels(lab, rotation=30, ha="right")
ax[0].set(ylabel="Total cost (out-of-sample)", title=f"(a) Out-of-sample total cost, {CFG['S_OOS']} scenarios")
ax[1].boxplot([EVAL[m][0].unmet_pct.values for m in MAIN], showfliers=False); ax[1].set_xticks(range(1, len(MAIN) + 1)); ax[1].set_xticklabels(lab, rotation=30, ha="right")
ax[1].set(ylabel="Unmet demand (%)", title="(b) Out-of-sample unmet demand")
save_fig(fig, "Fig8_OOS_cost_unmet_boxplots")

# %% [C15] SAA convergence, cost-risk Pareto (λ), budget x disruption sensitivity, resilience stress test
NS_OOS = CFG["N_OOS_SMALL"]; Doos_s, Aoos_s = Doos[:NS_OOS], Aoos[:NS_OOS]
rows = []
for S_ in CFG["SAA_SIZES"]:
    for rep in range(CFG["SAA_REPS"]):
        D_, A_, p_ = plan_scen("prism", seed=100 + rep, k=S_)
        sol = NET.solve(D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD); ev = NET.evaluate(sol["z"], Doos_s, Aoos_s)
        rows.append(dict(S=S_, Rep=rep, InSample_obj=sol["obj"], OOS_mean=ev.total.mean(), nDC=int(sol["z"].sum()), Solve_s=sol["time"]))
T_saa = pd.DataFrame(rows); save_tab(T_saa.round(3), "T_SAA_convergence")
g = T_saa.groupby("S").agg(ins=("InSample_obj", "mean"), ins_sd=("InSample_obj", "std"), oos=("OOS_mean", "mean"), oos_sd=("OOS_mean", "std")).fillna(0)
fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(g.index, g.ins, yerr=g.ins_sd, fmt="o-", capsize=3, label="In-sample objective")
ax.errorbar(g.index, g.oos, yerr=g.oos_sd, fmt="s--", capsize=3, label="Out-of-sample expected cost")
ax.set(xlabel="Number of SAA scenarios S", ylabel="Cost", title="SAA convergence and stability"); ax.legend()
save_fig(fig, "Fig11_SAA_convergence")

rows = []
for lm in CFG["LAMBDAS"]:
    sol = NET.solve(Dtr, Atr, ptr, lam=lm, alpha=ALP, budget=BUD); ev = NET.evaluate(sol["z"], Doos, Aoos)
    rows.append(dict(Lambda=lm, **{k: v for k, v in summarize(f"λ={lm}", sol, ev).items() if k in
                                   ["nDC", "nLarge", "Fixed", "Exp_total", "CVaR90", "Unmet_pct", "P95_unmet_pct"]}))
T_par = pd.DataFrame(rows); save_tab(T_par.round(3), "T_Pareto_lambda")
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(T_par.Exp_total, T_par.CVaR90, "o-", color=PAL[0])
for _, r in T_par.iterrows(): ax.annotate(f"λ={r.Lambda:g} ({int(r.nDC)} DCs)", (r.Exp_total, r.CVaR90), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.set(xlabel="Expected total cost (OOS)", ylabel="CVaR$_{0.90}$ of total cost (OOS)", title="Cost–risk Pareto frontier")
save_fig(fig, "Fig9_Pareto_cost_CVaR")

rows = []
for q in CFG["QFAILS"]:
    D_, A_, p_ = plan_scen("prism", q=q); Do, Ao = build_scen("truth", NS_OOS, 999, q=q)
    for b in CFG["BUDGETS"]:
        sol = NET.solve(D_, A_, p_, lam=LAM, alpha=ALP, budget=b); ev = NET.evaluate(sol["z"], Do, Ao)
        rows.append(dict(Budget=b, Q_fail=q, nDC=int(sol["z"].sum()), Exp_total=ev.total.mean(), Unmet_pct=ev.unmet_pct.mean(),
                         CVaR90=ev.total[ev.total >= ev.total.quantile(ALP)].mean()))
T11 = pd.DataFrame(rows); save_tab(T11.round(3), "T11_sensitivity_budget_disruption")
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for a, col, t in zip(ax, ["Exp_total", "Unmet_pct", "nDC"], ["(a) Expected total cost", "(b) Unmet demand (%)", "(c) Open DCs"]):
    sns.heatmap(T11.pivot(index="Q_fail", columns="Budget", values=col), annot=True, fmt=".1f" if col != "nDC" else ".0f", cmap="viridis", ax=a)
    a.set_title(t)
save_fig(fig, "Fig10_sensitivity_heatmaps")

D_true_mean = (st_tab.T_test.values @ MT * SCALE)[None, :]
rows = []
for nm in MAIN:
    z = plans[nm]["z"]; _, fl, _ = NET.evaluate(z, D_true_mean, np.ones((1, NJ)), return_flows=True)
    vol = np.bincount(AJ, weights=fl, minlength=NJ); openj = np.where(z.sum(1) > 0)[0]; rank = openj[np.argsort(-vol[openj])]
    for k in range(4):
        Av = np.ones((1, NJ)); Av[0, rank[:k]] = 0.0; ev = NET.evaluate(z, D_true_mean, Av)
        rows.append(dict(Model=nm, Failed_top_k=k, Total=ev.total.iloc[0], Unmet_pct=ev.unmet_pct.iloc[0], Avg_dist_km=ev.avg_dist_km.iloc[0]))
T12 = pd.DataFrame(rows); save_tab(T12.round(3), "T12_resilience_stress_test")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for i, nm in enumerate(MAIN):
    d = T12[T12.Model == nm]; ax.plot(d.Failed_top_k, d.Unmet_pct, "o-", lw=2.5 if i == 0 else 1.2, label=nm, color=PAL[i])
ax.set(xlabel="Number of highest-volume DCs failed", ylabel="Unmet demand (%)", title="Resilience stress test (mean observed demand)")
ax.set_xticks(range(4)); ax.legend(fontsize=7)
save_fig(fig, "Fig_resilience_stress_test")

# %% [C16] Layer 4: decision-level explainability (SHAP -> DC attribution) + policy counterfactuals
z_p = plans["PRISM-FL (proposed)"]["z"]
_, fl_p, _ = NET.evaluate(z_p, D_true_mean, np.ones((1, NJ)), return_flows=True)
Msh = M / np.maximum(M.sum(1, keepdims=True), 1e-9)                       # cluster -> state demand share
Wjs = np.zeros((NJ, NS))
np.add.at(Wjs, AJ, fl_p[:, None] * Msh[AI])                               # DC x state served volume
openj = np.where(z_p.sum(1) > 0)[0]; vol = Wjs.sum(1)
Wn = Wjs / np.maximum(vol[:, None], 1e-9)
ATT = pd.DataFrame(Wn @ ST_SHAP.values, columns=FEATS)                    # volume-weighted mean SHAP of catchment
catch_prev = Wn @ st_tab.P_hat.values
rows = []
for j in openj[np.argsort(-vol[openj])]:
    top = ATT.loc[j].sort_values(key=np.abs, ascending=False).head(3)
    rows.append(dict(DC=f"{cand.CITY[j].title()}, {cand.state[j]}", Size="Large" if z_p[j, 1] else "Small", Served_volume=vol[j],
                     Catchment_risk=catch_prev[j], Driver1=f"{top.index[0]} ({top.iloc[0]:+.3f})",
                     Driver2=f"{top.index[1]} ({top.iloc[1]:+.3f})", Driver3=f"{top.index[2]} ({top.iloc[2]:+.3f})"))
T14 = pd.DataFrame(rows); save_tab(T14.round(4), "T14_DC_decision_attribution")
dcl = [f"{cand.CITY[j].title()}, {cand.state[j]}" for j in openj]
fig, ax = plt.subplots(1, 2, figsize=(16, max(4, 0.35 * len(openj))), gridspec_kw={"width_ratios": [2.2, 1]})
sns.heatmap(ATT.loc[openj, TOPF].set_index(pd.Index(dcl)), cmap="RdBu_r", center=0, ax=ax[0], cbar_kws={"label": "Volume-weighted mean SHAP"})
ax[0].set_title("(a) Why each DC is opened: risk drivers of its catchment")
jt = openj[np.argmax(vol[openj])]; s_ = ATT.loc[jt, TOPF].sort_values()
ax[1].barh(s_.index, s_.values, color=[PAL[3] if v > 0 else PAL[0] for v in s_.values])
ax[1].set(title=f"(b) Highest-volume DC: {cand.CITY[jt].title()}, {cand.state[jt]}", xlabel="Contribution (log-odds)")
save_fig(fig, "Fig12_decision_attribution")

fi = {f: i for i, f in enumerate(FEATS)}
def cf_modify(Xa, kind, rgen):
    Xm = Xa.copy()
    if kind in ("Obesity -10% BMI", "Combined"):
        b = Xm[:, fi["BMI"]]; m = b >= 30; Xm[m, fi["BMI"]] = b[m] * 0.9
    if kind in ("Smoking cessation 30%", "Combined"):
        sel = np.isin(Xm[:, fi["SmokerStatus"]], [1, 2]) & (rgen.random(len(Xm)) < 0.3); Xm[sel, fi["SmokerStatus"]] = 3
    if kind in ("Physical activity +30%", "Combined"):
        sel = (Xm[:, fi["PhysActivity"]] == 0) & (rgen.random(len(Xm)) < 0.3); Xm[sel, fi["PhysActivity"]] = 1
    return Xm
Xplan = X[plan_idx]; base_pred = prism.predict_proba(Xplan)[:, 1]
base_state = state_wmean(ST[plan_idx], WW[plan_idx], base_pred)
open_base = set(np.where(z_p.sum(1) > 0)[0]); rows = []; RATIO = {}
for kind in ["Obesity -10% BMI", "Smoking cessation 30%", "Physical activity +30%", "Combined"]:
    pm = prism.predict_proba(cf_modify(Xplan, kind, np.random.default_rng(SEED)))[:, 1]
    ratio = (state_wmean(ST[plan_idx], WW[plan_idx], pm) / base_state).values; RATIO[kind] = ratio
    D_, A_, p_ = plan_scen("prism", center=st_tab.P_hat.values * ratio)
    sol = NET.solve(D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD)
    Do, Ao = build_scen("truth", NS_OOS, 999, center=st_tab.T_test.values * ratio)
    ev = NET.evaluate(sol["z"], Do, Ao); ev0 = NET.evaluate(z_p, Do, Ao)
    op = set(np.where(sol["z"].sum(1) > 0)[0])
    rows.append(dict(Scenario=kind, National_demand_change_pct=100 * ((st_tab.P_hat.values * ratio) @ MT).sum() / (st_tab.P_hat.values @ MT).sum() - 100,
                     nDC=len(op), Jaccard_vs_base=len(op & open_base) / len(op | open_base), Closed=len(open_base - op), Newly_opened=len(op - open_base),
                     Exp_total_replanned=ev.total.mean(), Exp_total_keep_base_network=ev0.total.mean(),
                     Saving_from_replanning=ev0.total.mean() - ev.total.mean(), Unmet_pct=ev.unmet_pct.mean()))
T15 = pd.DataFrame(rows); save_tab(T15.round(4), "T15_policy_counterfactuals")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.2))
o = np.argsort(RATIO["Combined"])
ax[0].bar(np.arange(NS), 100 * (RATIO["Combined"][o] - 1), color=PAL[2]); ax[0].set_xticks(np.arange(NS))
ax[0].set_xticklabels(st_tab.Abbr.values[o], rotation=90, fontsize=6); ax[0].set(ylabel="Δ predicted demand (%)", title="(a) Combined prevention scenario: state demand change")
ax[1].bar(T15.Scenario, T15.Jaccard_vs_base, color=PAL[4]); ax[1].set_ylim(0, 1.05); ax[1].tick_params(axis="x", rotation=20)
for i, r in T15.iterrows(): ax[1].text(i, r.Jaccard_vs_base + 0.02, f"{r.National_demand_change_pct:+.1f}% demand", ha="center", fontsize=7)
ax[1].set(ylabel="Jaccard (open DC set vs base)", title="(b) Location-decision stability under prevention policies")
save_fig(fig, "Fig_counterfactual_policies")

# %% [C17] Maps, framework diagram, notation table, Excel + JSON export
def draw_network(ax, nm, title):
    z = plans[nm]["z"]; _, fl, _ = NET.evaluate(z, D_true_mean, np.ones((1, NJ)), return_flows=True)
    dem = D_true_mean[0]
    for a in np.where(fl > 0.01 * dem[AI])[0]:
        ax.plot([cl.lon.values[AI[a]], cand.LONGITUDE[AJ[a]]], [cl.lat.values[AI[a]], cand.LATITUDE[AJ[a]]], "-", color="gray",
                lw=0.3 + 1.5 * fl[a] / fl.max(), alpha=0.6, zorder=1)
    ax.scatter(cl.lon, cl.lat, s=10 + 120 * dem / dem.max(), c=PAL[0], alpha=0.6, zorder=2)
    oj = np.where(z.sum(1) > 0)[0]
    ax.scatter(cand.LONGITUDE[oj], cand.LATITUDE[oj], marker="*", s=np.where(z[oj, 1] > 0, 320, 160), c=PAL[3], edgecolor="k", zorder=3)
    cj = np.setdiff1d(np.arange(NJ), oj); ax.scatter(cand.LONGITUDE[cj], cand.LATITUDE[cj], marker="x", s=20, c="k", alpha=0.4, zorder=2)
    ax.set_title(f"{title}\n{len(oj)} DCs ({int(z[:, 1].sum())} large), OOS cost={T8.set_index('Model').Exp_total[nm]:.0f}")
    ax.set_xticks([]); ax.set_yticks([])
fig, ax = plt.subplots(1, 3, figsize=(20, 5.5))
draw_network(ax[0], "PRISM-FL (proposed)", "(a) PRISM-FL"); draw_network(ax[1], "B2 Deterministic CFLP", "(b) Deterministic CFLP")
draw_network(ax[2], "B3' Empirical-SP (no ML)", "(c) Empirical SP (no ML)")
save_fig(fig, "Fig7_network_maps")

fig, ax = plt.subplots(figsize=(11, 6.5))
pv = H.ST_FIPS.map(st_tab.P_hat)
sc = ax.scatter(H.LONGITUDE, H.LATITUDE, c=100 * pv, cmap="YlOrRd", s=4 + 20 * H.BEDS / H.BEDS.max())
cen = H.groupby("ST_FIPS")[["LONGITUDE", "LATITUDE"]].median()
for s, r in cen.iterrows(): ax.text(r.LONGITUDE, r.LATITUDE, FIPS2ABBR[s], fontsize=7, ha="center", weight="bold")
plt.colorbar(sc, ax=ax, label="Predicted ANY_CC prevalence (%)"); ax.set_xticks([]); ax.set_yticks([])
ax.set_title("PRISM-Risk predicted chronic-care demand intensity (hospital locations coloured by state risk)")
save_fig(fig, "Fig2_predicted_risk_map")
try:
    import plotly.express as px
    px.choropleth(st_tab.assign(Risk_pct=100 * st_tab.P_hat), locations="Abbr", locationmode="USA-states", color="Risk_pct",
                  scope="usa", color_continuous_scale="YlOrRd", title="Predicted ANY_CC prevalence (%)").write_html(f"{FIG}/Fig2_choropleth_interactive.html")
except Exception as e:
    print("plotly choropleth skipped:", e)

fig, ax = plt.subplots(figsize=(15, 5)); ax.axis("off")
boxes = [("Layer 1\nPatient Risk Engine", "BRFSS 2015 (n≈441k)\nLGBM+XGB+CatBoost stack\nisotonic calibration", PAL[0]),
         ("Layer 2\nUncertainty → Scenarios", "state aggregation (survey wt)\nconformal inflation κ\ndrift + disruption, k-medoid SAA", PAL[1]),
         ("Layer 3\nStochastic CFLP + CVaR", "open/size DCs (1st stage)\nflows, unmet (2nd stage)\nE[cost] + λ·CVaR, budget", PAL[2]),
         ("Layer 4\nDecision Explainability", "SHAP (patient/state)\nDC driver attribution\npolicy counterfactuals", PAL[4])]
for i, (t, d, c) in enumerate(boxes):
    x0 = 0.02 + i * 0.245
    ax.add_patch(plt.Rectangle((x0, 0.25), 0.2, 0.6, fc=c, alpha=0.25, ec=c, lw=2, transform=ax.transAxes))
    ax.text(x0 + 0.1, 0.72, t, ha="center", va="center", weight="bold", fontsize=11, transform=ax.transAxes)
    ax.text(x0 + 0.1, 0.45, d, ha="center", va="center", fontsize=9, transform=ax.transAxes)
    if i < 3: ax.annotate("", xy=(x0 + 0.24, 0.55), xytext=(x0 + 0.205, 0.55), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=2))
ax.text(0.5, 0.1, "Evaluation: out-of-sample cost/CVaR/unmet, VSS, EVPI, VRP, SAA stability, sensitivity, stress test, fairness",
        ha="center", fontsize=9, style="italic", transform=ax.transAxes)
ax.set_title("PRISM-FL framework: from patient risk to resilient, explainable network design", fontsize=12, weight="bold")
save_fig(fig, "Fig1_framework")

T3 = pd.DataFrame([
    ("I, i", "Set of demand clusters (hospital catchments)"), ("J, j", "Set of candidate DC / stockpile sites"),
    ("K, k", "Capacity modules {small, large}"), ("Ω, s", "SAA scenarios with probability p_s"),
    ("D_is", "Chronic-care demand of cluster i in scenario s = SCALE·Σ_state beds_i,state·prev_state,s"),
    ("a_js", "Capacity availability of site j in scenario s (failure / regional shock)"),
    ("f_jk, C_k", "Fixed cost and capacity of module k at site j"), ("d_ij, c", "Distance (1000 km) and unit transport cost"),
    ("π", "Penalty per unit of unmet demand"), ("B", "Investment budget"),
    ("z_jk ∈ {0,1}", "1st stage: open module k at j"), ("x_ijs ≥ 0", "2nd stage: flow from j to i in s"),
    ("u_is ≥ 0", "2nd stage: unmet demand"), ("η, ν_s", "CVaR auxiliary variables"), ("λ, α", "Risk weight and CVaR level"),
    ("P̂_st, κ, σ", "Predicted state prevalence, conformal inflation, drift volatilities")], columns=["Symbol", "Definition"])
save_tab(T3, "T3_notation")
RUN.update(CFG={k: v for k, v in CFG.items()}, n_train=len(tr_idx), n_cal=len(ca_idx), n_test=len(te_idx))
with open(f"{OUT}/run_summary.json", "w") as f: json.dump(RUN, f, indent=2, default=float)
try:
    with pd.ExcelWriter(f"{OUT}/PRISM_FL_all_tables.xlsx") as xw:
        for nm, df in TABLES.items(): df.to_excel(xw, sheet_name=nm[:31], index=False)
except Exception as e:
    print("Excel export skipped (CSV files are complete):", e)
import shutil; shutil.make_archive(f"{OUT}_results", "zip", OUT)   # one zip to download: /kaggle/working/prism_fl_results.zip
print("\nDONE. Figures:", len(glob.glob(f"{FIG}/*.png")), "| Tables:", len(TABLES))
print(json.dumps({k: v for k, v in RUN.items() if k != "CFG"}, indent=2, default=float))
# %% [C18] PRISM-SAE: Fay–Herriot small-area composite (model-based + direct survey) -> re-plan + compare
# Why: the risk engine is state-agnostic, so state prevalence is compressed toward the national mean (slope < 1).
# FH composite borrows strength: P_FH = γ_s·Direct_s + (1-γ_s)·Model_s,  γ_s = τ² / (τ² + se_s²).
# Uses objects created in C2–C17. Runtime ≈ 5–10 min.

def fay_herriot(direct, se, model):
    res = direct - model
    tau2 = max(float(np.mean(res ** 2 - se ** 2)), 1e-6)          # Prasad–Rao moment estimator (no intercept)
    g = tau2 / (tau2 + se ** 2)
    return g * direct + (1 - g) * model, g, tau2

# (1) Split-conformal calibration of the FH estimator: build FH on TRAIN only (OOF model preds), score on CAL
E_tr = state_wmean(ST[tr_idx], WW[tr_idx], YF[tr_idx])
P_tr = state_wmean(ST[tr_idx], WW[tr_idx], prism.oof_cal)
se_tr = state_boot_se(ST[tr_idx], WW[tr_idx], YF[tr_idx]).fillna(st_tab.se_plan.median())
FH_tr, _, _ = fay_herriot(E_tr, se_tr, P_tr)
r_fh = (st_tab.obs_cal - FH_tr).abs() / st_tab.se_cal
def q_fh(alpha):
    n = len(r_fh); return float(np.quantile(r_fh, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher"))

# (2) Final FH on the full planning sample (train + cal)
st_tab["P_FH"], st_tab["gamma_FH"], TAU2 = fay_herriot(st_tab.E_plan, st_tab.se_plan, st_tab.P_hat)
Q_FH = q_fh(CFG["CONF_ALPHA"]); KAPPA_FH = Q_FH / norm.ppf(1 - CFG["CONF_ALPHA"] / 2)
RUN.update(TAU2_FH=TAU2, Q_FH=Q_FH, KAPPA_FH=KAPPA_FH)
print(f"tau^2={TAU2:.3e}  gamma mean={st_tab.gamma_FH.mean():.2f} [{st_tab.gamma_FH.min():.2f}, {st_tab.gamma_FH.max():.2f}]  q_FH={Q_FH:.3f}  kappa_FH={KAPPA_FH:.3f}")

# (3) Small-area accuracy against the held-out TEST prevalence (T16)
rows = []
for nm, col in [("Model-based (PRISM-Risk)", "P_hat"), ("Direct survey (empirical)", "E_plan"),
                ("Historical 2013", "H13"), ("PRISM-SAE (Fay–Herriot)", "P_FH")]:
    e = st_tab[col] - st_tab.T_test
    rows.append(dict(Estimator=nm, RMSE=np.sqrt((e ** 2).mean()), MAE=e.abs().mean(), Bias=e.mean(),
                     Corr=np.corrcoef(st_tab[col], st_tab.T_test)[0, 1], Calib_slope=np.polyfit(st_tab.T_test, st_tab[col], 1)[0],
                     Max_abs_err=e.abs().max()))
T16 = pd.DataFrame(rows); save_tab(T16.round(5), "T16_small_area_accuracy")
rows = []
for a in [0.05, 0.10, 0.20, 0.30]:
    q = q_fh(a)
    rows.append(dict(alpha=a, Target=1 - a, q_hat=q, Coverage=((st_tab.T_test - st_tab.P_FH).abs() <= q * st_tab.se_cal).mean(),
                     Mean_halfwidth=(q * st_tab.se_cal).mean()))
save_tab(pd.DataFrame(rows).round(5), "T16b_SAE_conformal_coverage")

fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), sharex=True, sharey=True)
lim = [st_tab[["P_hat", "E_plan", "P_FH", "T_test"]].min().min() * 0.95, st_tab[["P_hat", "E_plan", "P_FH", "T_test"]].max().max() * 1.03]
for a, (col, t) in zip(ax, [("P_hat", "(a) Model-based (state-agnostic)"), ("E_plan", "(b) Direct survey estimate"),
                            ("P_FH", "(c) PRISM-SAE (Fay–Herriot)")]):
    r_ = T16.set_index("Estimator").iloc[["P_hat", "E_plan", "H13", "P_FH"].index(col)]
    a.scatter(st_tab.T_test, st_tab[col], s=18, c=PAL[0])
    for _, rr in st_tab.iterrows(): a.annotate(rr.Abbr, (rr.T_test, rr[col]), fontsize=6, alpha=0.7)
    a.plot(lim, lim, "k--", lw=0.8); a.set_xlim(lim); a.set_ylim(lim)
    a.set(xlabel="Observed prevalence (held-out test)", title=f"{t}\nRMSE={r_.RMSE:.4f}, slope={r_.Calib_slope:.2f}")
ax[0].set_ylabel("Estimated state prevalence")
save_fig(fig, "Fig13_small_area_estimators")

# (4) Re-plan with SAE scenarios and compare out-of-sample on the SAME truth scenarios (Doos, Aoos)
SRC["prism_sae"] = ("P_FH", "se_cal", KAPPA_FH)
D_, A_, p_ = plan_scen("prism_sae"); SC["PRISM-SAE-FL"] = (D_, A_, p_)
run("PRISM-SAE-FL", D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD)
run("PRISM-SAE-FL (λ=0)", D_, A_, p_, lam=0.0, budget=BUD)
for nm in ["PRISM-SAE-FL", "PRISM-SAE-FL (λ=0)"]:
    ev, fl, ur = NET.evaluate(plans[nm]["z"], Doos, Aoos, return_flows=True); EVAL[nm] = (ev, fl, ur)
CMP = ["PRISM-SAE-FL", "PRISM-FL (proposed)", "B3' Empirical-SP (no ML)", "B3 Historical-SP (2013)", "B5 Box-robust",
       "PRISM-SAE-FL (λ=0)", "B4 Risk-neutral SP", "B2 Deterministic CFLP", "B1 p-median"]
ref_sae = EVAL["PRISM-SAE-FL"][0].total.values; ref_emp = EVAL["B3' Empirical-SP (no ML)"][0].total.values
rows = []
for nm in CMP:
    s = summarize(nm, plans[nm], EVAL[nm][0], EVAL[nm][2]); tot = EVAL[nm][0].total.values
    s["dCost_vs_SAE_%"] = 100 * (tot.mean() - ref_sae.mean()) / ref_sae.mean()
    s["dCVaR_vs_SAE_%"] = 100 * (s["CVaR90"] - summarize("x", plans["PRISM-SAE-FL"], EVAL["PRISM-SAE-FL"][0])["CVaR90"]) / summarize("x", plans["PRISM-SAE-FL"], EVAL["PRISM-SAE-FL"][0])["CVaR90"]
    s["Wilcoxon_p_vs_SAE"] = np.nan if nm == "PRISM-SAE-FL" else _wil(tot, ref_sae)
    rows.append(s)
T17 = pd.DataFrame(rows); save_tab(T17.round(4), "T17_SAE_optimization_comparison")
oos2 = T17.set_index("Model").Exp_total
save_tab(pd.DataFrame([
    dict(Metric="VRP_SAE vs empirical = OOS(B3') - OOS(SAE)", Value=oos2["B3' Empirical-SP (no ML)"] - oos2["PRISM-SAE-FL"]),
    dict(Metric="VRP_SAE vs empirical (%)", Value=100 * (oos2["B3' Empirical-SP (no ML)"] - oos2["PRISM-SAE-FL"]) / oos2["B3' Empirical-SP (no ML)"]),
    dict(Metric="VRP_SAE vs historical = OOS(B3) - OOS(SAE)", Value=oos2["B3 Historical-SP (2013)"] - oos2["PRISM-SAE-FL"]),
    dict(Metric="VRP_SAE vs historical (%)", Value=100 * (oos2["B3 Historical-SP (2013)"] - oos2["PRISM-SAE-FL"]) / oos2["B3 Historical-SP (2013)"]),
    dict(Metric="VRP_SAE vs model-only PRISM-FL (%)", Value=100 * (oos2["PRISM-FL (proposed)"] - oos2["PRISM-SAE-FL"]) / oos2["PRISM-FL (proposed)"])]).round(4),
    "T17b_VRP_SAE")

# (5) Robustness: repeat the SAE vs empirical vs model-only comparison over 5 independent planning/truth seeds
rows = []
for rep in range(5):
    Do, Ao = build_scen("truth", CFG["N_OOS_SMALL"], 2000 + rep)
    for kind, nm in [("prism_sae", "PRISM-SAE-FL"), ("prism", "PRISM-FL (model-only)"), ("empirical", "B3' Empirical-SP (no ML)")]:
        D_, A_, p_ = plan_scen(kind, seed=50 + rep); sol = NET.solve(D_, A_, p_, lam=LAM, alpha=ALP, budget=BUD)
        ev = NET.evaluate(sol["z"], Do, Ao); tot = ev.total.values; var = np.quantile(tot, ALP)
        rows.append(dict(Rep=rep, Model=nm, nDC=int(sol["z"].sum()), Exp_total=tot.mean(), CVaR90=tot[tot >= var].mean(), Unmet_pct=ev.unmet_pct.mean()))
    print(f"robustness rep {rep} done")
T18 = pd.DataFrame(rows); T18.to_csv(f"{TAB}/T18_seed_robustness_raw.csv", index=False)
agg = T18.groupby("Model")[["nDC", "Exp_total", "CVaR90", "Unmet_pct"]].agg(["mean", "std"])
T18s = pd.DataFrame({"Model": agg.index})
for c in ["nDC", "Exp_total", "CVaR90", "Unmet_pct"]: T18s[c] = [fmt(agg.loc[m, (c, "mean")], agg.loc[m, (c, "std")], 2) for m in agg.index]
piv = T18.pivot(index="Rep", columns="Model", values="Exp_total")
T18s["Wins_vs_empirical_(of 5)"] = [int((piv[m] < piv["B3' Empirical-SP (no ML)"]).sum()) if m != "B3' Empirical-SP (no ML)" else np.nan for m in agg.index]
save_tab(T18s, "T18_seed_robustness_summary")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
lab2 = [m.replace("B3' Empirical-SP (no ML)", "B3' Empirical").replace(" (proposed)", "") for m in CMP]
ax[0].boxplot([EVAL[m][0].total.values for m in CMP], showfliers=False); ax[0].set_xticks(range(1, len(CMP) + 1))
ax[0].set_xticklabels(lab2, rotation=35, ha="right"); ax[0].set(ylabel="Total cost (OOS)", title="(a) Out-of-sample cost incl. PRISM-SAE-FL")
ax[1].scatter(T17.Exp_total, T17.CVaR90, s=40, c=[PAL[i % 10] for i in range(len(T17))])
for _, r in T17.iterrows(): ax[1].annotate(r.Model.replace(" (proposed)", ""), (r.Exp_total, r.CVaR90), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax[1].set(xlabel="Expected total cost (OOS)", ylabel="CVaR$_{0.90}$ (OOS)", title="(b) Cost–risk position of all plans")
save_fig(fig, "Fig14_SAE_comparison")

with open(f"{OUT}/run_summary.json", "w") as f: json.dump(RUN, f, indent=2, default=float)
try:
    with pd.ExcelWriter(f"{OUT}/PRISM_FL_all_tables.xlsx") as xw:
        for nm, df in TABLES.items(): df.to_excel(xw, sheet_name=nm[:31], index=False)
except Exception as e:
    print("Excel export skipped:", e)
import shutil; shutil.make_archive(f"{OUT}_results", "zip", OUT)
print("C18 DONE")
# %% [C19] Cost-parameter robustness (penalty π x fixed-cost scale) + simple framework figure (with SAE).
# The publication workflow diagram (paper Fig. 1) is produced by figures/make_fig1_workflow.py.
rows = []
D_d, A_d = Dtr, Atr                                     # same PRISM scenarios for every setting
for pen in [2.0, 4.0, 8.0]:
    for fscale in [0.5, 1.0, 1.5]:
        net_ = FLModel(AI, AJ, AD, NI, NJ, CAP, FIX * fscale, CFG["TC"], pen)
        res_ = {}
        for nm, lam_ in [("Deterministic CFLP", None), ("Risk-neutral SP", 0.0), ("PRISM-FL", LAM)]:
            if lam_ is None: sol = net_.solve(D_mean, np.ones((1, NJ)), [1.0], budget=BUD * fscale)
            else: sol = net_.solve(D_d, A_d, ptr, lam=lam_, alpha=ALP, budget=BUD * fscale)
            ev = net_.evaluate(sol["z"], Doos[:CFG["N_OOS_SMALL"]], Aoos[:CFG["N_OOS_SMALL"]]); tot = ev.total.values
            res_[nm] = dict(nDC=int(sol["z"].sum()), Exp=tot.mean(), CVaR=tot[tot >= np.quantile(tot, ALP)].mean(), Unmet=ev.unmet_pct.mean())
        p_, d_, r_ = res_["PRISM-FL"], res_["Deterministic CFLP"], res_["Risk-neutral SP"]
        rows.append(dict(Penalty=pen, FixedCost_scale=fscale, nDC_PRISM=p_["nDC"], nDC_Det=d_["nDC"], nDC_RN=r_["nDC"],
                         Exp_PRISM=p_["Exp"], Exp_Det=d_["Exp"], Exp_RN=r_["Exp"], CVaR_PRISM=p_["CVaR"], CVaR_Det=d_["CVaR"], CVaR_RN=r_["CVaR"],
                         Unmet_PRISM=p_["Unmet"], Unmet_Det=d_["Unmet"],
                         dCost_vs_Det_pct=100 * (p_["Exp"] - d_["Exp"]) / d_["Exp"], dCVaR_vs_Det_pct=100 * (p_["CVaR"] - d_["CVaR"]) / d_["CVaR"],
                         dCost_vs_RN_pct=100 * (p_["Exp"] - r_["Exp"]) / r_["Exp"], dCVaR_vs_RN_pct=100 * (p_["CVaR"] - r_["CVaR"]) / r_["CVaR"]))
        print(f"pi={pen} fscale={fscale} done")
T19 = pd.DataFrame(rows); save_tab(T19.round(3), "T19_cost_parameter_robustness")
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for a, col, t in zip(ax, ["dCost_vs_Det_pct", "dCVaR_vs_RN_pct"], ["(a) PRISM-FL vs deterministic: Δ expected cost (%)", "(b) PRISM-FL vs risk-neutral: Δ CVaR$_{0.90}$ (%)"]):
    sns.heatmap(T19.pivot(index="Penalty", columns="FixedCost_scale", values=col), annot=True, fmt=".1f", cmap="RdYlGn_r", center=0, ax=a)
    a.set(xlabel="Fixed-cost scale", ylabel="Unmet-demand penalty π", title=t)
save_fig(fig, "Fig16_cost_parameter_robustness")

fig, ax = plt.subplots(figsize=(15, 5)); ax.axis("off")
boxes = [("Layer 1\nPatient Risk Engine", "BRFSS 2015 (n=436,707)\nLGBM+XGB+CatBoost stack\nisotonic calibration", PAL[0]),
         ("Layer 2\nDemand & Uncertainty", "survey-weighted state demand\nFay–Herriot small-area (SAE)\nconformal κ, drift, disruptions\nk-medoid SAA scenarios", PAL[1]),
         ("Layer 3\nStochastic CFLP + CVaR", "open/size DCs (1st stage)\nflows, unmet (2nd stage)\nE[cost] + λ·CVaR, budget", PAL[2]),
         ("Layer 4\nDecision Explainability", "SHAP (patient/state)\nDC driver attribution\npolicy counterfactuals", PAL[4])]
for i, (t, d, c) in enumerate(boxes):
    x0 = 0.02 + i * 0.245
    ax.add_patch(plt.Rectangle((x0, 0.22), 0.2, 0.63, fc=c, alpha=0.25, ec=c, lw=2, transform=ax.transAxes))
    ax.text(x0 + 0.1, 0.74, t, ha="center", va="center", weight="bold", fontsize=11, transform=ax.transAxes)
    ax.text(x0 + 0.1, 0.43, d, ha="center", va="center", fontsize=9, transform=ax.transAxes)
    if i < 3: ax.annotate("", xy=(x0 + 0.24, 0.55), xytext=(x0 + 0.205, 0.55), xycoords="axes fraction", arrowprops=dict(arrowstyle="-|>", lw=2))
ax.text(0.5, 0.08, "Evaluation: out-of-sample cost / CVaR / unmet demand, VSS, EVPI, VRP, SAA stability, seed robustness, sensitivity, stress test, fairness",
        ha="center", fontsize=9, style="italic", transform=ax.transAxes)
ax.set_title("PRISM-FL framework: from patient risk to resilient, explainable network design", fontsize=12, weight="bold")
save_fig(fig, "Fig1_framework_simple")

try:
    with pd.ExcelWriter(f"{OUT}/PRISM_FL_all_tables.xlsx") as xw:
        for nm, df in TABLES.items(): df.to_excel(xw, sheet_name=nm[:31], index=False)
except Exception as e:
    print("Excel export skipped:", e)
import shutil; shutil.make_archive(f"{OUT}_results", "zip", OUT)
print("C19 DONE")
