"""Zajednicke funkcije za evaluaciju (faze 5 i 6)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42
META = ["user", "activity", "label"]
NO_MAG_PREFIXES = ("acc_", "lin_acc_", "gyro_", "hr_", "imp_")


def project_root():
    return Path("..") if Path.cwd().name == "notebooks" else Path(".")


def load_split(with_mag=False):
    """Vraca (train, test, feature_names). Testni korisnici iz data/test_users.json."""
    root = project_root()
    features = pd.read_parquet(root / "data/processed/features.parquet")
    test_users = json.loads((root / "data/test_users.json").read_text(encoding="utf-8"))["test_users"]
    prefixes = NO_MAG_PREFIXES + (("mag_",) if with_mag else ())
    cols = [c for c in features.columns if c.startswith(prefixes)]
    is_test = features.user.isin(test_users)
    return (features[~is_test].reset_index(drop=True),
            features[is_test].reset_index(drop=True), cols)


def best_params():
    path = project_root() / "results/tables/04_najbolji_parametri.json"
    return json.loads(path.read_text(encoding="utf-8"))


def make_model(name, params=None):
    """Pipeline s imputacijom (i skaliranjem za LogReg) i modelom s danim parametrima."""
    params = dict(params or {})
    if name == "Logistička regresija":
        model = LogisticRegression(max_iter=5000, random_state=RANDOM_STATE, **params)
        return Pipeline([("imputer", SimpleImputer(strategy="median")),
                         ("scaler", StandardScaler()), ("model", model)])
    if name == "Random Forest":
        model = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **params)
    elif name == "XGBoost":
        model = XGBClassifier(random_state=RANDOM_STATE, n_jobs=2, **params)
    else:
        raise ValueError(name)
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", model)])


def oof_proba(pipe, X, y, groups, cv):
    """Vjerojatnost pada za svaku snimku, predvidena modelom koji tu snimku nije vidio."""
    return cross_val_predict(pipe, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]


def threshold_for_recall(y, proba, target):
    """Najveci prag uz koji je recall >= target (najmanje laznih alarma za taj recall)."""
    y = np.asarray(y)
    for t in np.sort(np.unique(proba))[::-1]:
        if recall_score(y, proba >= t) >= target:
            return float(t)
    return float(proba.min())


def summarize(y, proba, threshold):
    """Metrike za dani prag + broj laznih alarma i propustenih padova."""
    y = np.asarray(y)
    pred = proba >= threshold
    return {
        "prag": threshold,
        "recall": recall_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred),
        "F2": fbeta_score(y, pred, beta=2),
        "AP": average_precision_score(y, proba),
        "ROC-AUC": roc_auc_score(y, proba),
        "lažni alarmi": int((pred & (y == 0)).sum()),
        "udio ADL s alarmom": float(pred[y == 0].mean()),
        "propušteni padovi": int((~pred & (y == 1)).sum()),
    }
