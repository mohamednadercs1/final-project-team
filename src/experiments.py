"""Compare model variants with CV on the TRAIN period only. The test set is never used.

Run from the project root:
    python src/experiments.py
Output: a table on screen and reports/experiments_cv.csv
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from xgboost import XGBClassifier

import config
from features import FeatureBuilder, temporal_split
from train_models import TARGET_COLS, make_models

warnings.filterwarnings("ignore")

df = pd.read_pickle(config.MODELING_FRAME)
train, _ = temporal_split(df)                      # the test part is discarded
train = train.sort_values("release_date").reset_index(drop=True)
builder = FeatureBuilder().fit(train)
X = builder.transform(train)[builder.greenlight_features_].reset_index(drop=True)
y = train[TARGET_COLS["roi"]].values
years = train["release_date"].dt.year.values
models = make_models(y)


def fit_plain(name):
    def f(Xa, ya, yra, Xb):
        return clone(models[name]).fit(Xa, ya).predict_proba(Xb)[:, 1]
    return f


def fit_weighted(name, tau):
    """Recent films get larger sample weights: w = exp((year - newest_year) / tau)."""
    def f(Xa, ya, yra, Xb):
        w = np.exp((yra - yra.max()) / tau)
        return clone(models[name]).fit(Xa, ya, sample_weight=w).predict_proba(Xb)[:, 1]
    return f


def fit_ensemble(names):
    def f(Xa, ya, yra, Xb):
        return np.mean([clone(models[n]).fit(Xa, ya).predict_proba(Xb)[:, 1] for n in names], axis=0)
    return f


def fit_xgb_regularised(Xa, ya, yra, Xb):
    m = XGBClassifier(n_estimators=500, learning_rate=0.02, max_depth=3, min_child_weight=5,
                      subsample=0.7, colsample_bytree=0.7, reg_lambda=5.0, eval_metric="logloss",
                      tree_method="hist", random_state=config.SEED, n_jobs=1,
                      scale_pos_weight=(ya == 0).sum() / max((ya == 1).sum(), 1))
    return m.fit(Xa, ya).predict_proba(Xb)[:, 1]


variants = {
    "XGBoost (current)": fit_plain("XGBoost"),
    "XGBoost + recency weights (tau=15)": fit_weighted("XGBoost", 15),
    "XGBoost + recency weights (tau=30)": fit_weighted("XGBoost", 30),
    "XGBoost regularised": fit_xgb_regularised,
    "Ensemble LR+LGBM+XGB": fit_ensemble(["Logistic Regression", "LightGBM", "XGBoost"]),
    "Ensemble LGBM+XGB": fit_ensemble(["LightGBM", "XGBoost"]),
}

splitters = {
    "stratified 5-fold": list(StratifiedKFold(5, shuffle=True, random_state=config.SEED).split(X, y)),
    "time-respecting (5 expanding folds)": list(TimeSeriesSplit(5).split(X)),
}

rows = []
for sname, splits in splitters.items():
    for vname, fn in variants.items():
        scores, lifts = [], []
        for tr, va in splits:
            p = fn(X.iloc[tr], y[tr], years[tr], X.iloc[va])
            ap = average_precision_score(y[va], p)
            scores.append(ap)
            lifts.append(ap - y[va].mean())
        rows.append({"CV": sname, "variant": vname,
                     "PR-AUC": np.mean(scores), "lift over base rate": np.mean(lifts)})
        print(f"{sname:38s} {vname:36s} PR-AUC {np.mean(scores):.4f}", flush=True)

res = pd.DataFrame(rows)
print("\n" + res.round(4).to_string(index=False))
config.REPORTS_DIR.mkdir(exist_ok=True)
res.round(4).to_csv(config.REPORTS_DIR / "experiments_cv.csv", index=False)
print(f"\nSaved -> {config.REPORTS_DIR / 'experiments_cv.csv'}")
