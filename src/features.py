"""Izracun znacajki po snimci (jedan red = jedna snimka).

Dvije skupine znacajki:
  1. Osnovne (kao u radovima autora skupa): 7 statistika po signalu
     (max, min, mean, median, std, skew, kurtosis) za svaku os i iznos
     vektora svakog senzora, te za puls.
  2. Znacajke udarca (prefiks "imp_"): opisuju sto se dogada oko vrha
     akceleracije - jacina udarca, mirovanje nakon njega i promjena
     orijentacije zapesca.

Sve znacajke su statistike ili udjeli, pa ne ovise o duljini snimke.
"""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.base import BaseEstimator, TransformerMixin

SENSORS = ["acc", "lin_acc", "gyro", "mag"]
STATS = {
    "max": np.max,
    "min": np.min,
    "mean": np.mean,
    "median": np.median,
    "std": np.std,
    "skew": skew,
    "kurt": kurtosis,
}
G = 9.81
GAP = 5       # uzorci izmedu vrha i prozora (sam udarac nije dio prozora)
WINDOW = 40   # duljina prozora prije i poslije vrha, u uzorcima


def _stats(values, prefix):
    if len(values) < 3:
        return {f"{prefix}_{name}": np.nan for name in STATS}
    out = {}
    for name, fn in STATS.items():
        if name in ("skew", "kurt") and np.std(values) < 1e-6:
            out[f"{prefix}_{name}"] = 0.0  # konstantan signal: oblik distribucije nije definiran
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[f"{prefix}_{name}"] = float(fn(values))
    return out


def _angle(v1, v2):
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def _impact_features(acc_xyz, gyro_norm):
    norm = np.linalg.norm(acc_xyz, axis=1)
    peak = int(np.argmax(norm))
    pre = acc_xyz[max(0, peak - GAP - WINDOW): max(0, peak - GAP)]
    post = acc_xyz[peak + GAP: peak + GAP + WINDOW]
    post_norm = np.linalg.norm(post, axis=1)

    f = {
        "imp_peak": norm[peak],
        "imp_frac_above_2g": float(np.mean(norm > 2 * G)),
        "imp_post_std": float(np.std(post_norm)) if len(post) >= 3 else np.nan,
        "imp_post_dev_g": float(abs(np.mean(post_norm) - G)) if len(post) >= 3 else np.nan,
        "imp_orient_change": (
            _angle(pre.mean(axis=0), post.mean(axis=0))
            if len(pre) >= 3 and len(post) >= 3 else np.nan
        ),
    }
    # vrh rotacije u okolini udarca (zeroskop i akcelerometar imaju slican broj uzoraka)
    lo, hi = max(0, peak - 10), min(len(gyro_norm), peak + 11)
    f["imp_gyro_peak_near"] = float(gyro_norm[lo:hi].max()) if hi > lo else np.nan
    return f


def recording_features(rec_sensors, rec_hr):
    """Znacajke jedne snimke. rec_sensors i rec_hr su podaci samo te snimke."""
    f = {}
    signals = {}
    for s in SENSORS:
        d = rec_sensors[rec_sensors.sensor == s].sort_values("sample")
        xyz = d[["x", "y", "z"]].to_numpy()
        signals[s] = xyz
        f.update(_stats(xyz[:, 0], f"{s}_x"))
        f.update(_stats(xyz[:, 1], f"{s}_y"))
        f.update(_stats(xyz[:, 2], f"{s}_z"))
        f.update(_stats(np.linalg.norm(xyz, axis=1), f"{s}_norm"))

    f.update(_stats(rec_hr.sort_values("sample")["bpm"].to_numpy(), "hr_bpm"))
    f.update(_impact_features(signals["acc"], np.linalg.norm(signals["gyro"], axis=1)))
    return f


def build_features(sensors, hr):
    """Tablica znacajki: jedan red po snimci, plus stupci user, activity, label."""
    hr_groups = dict(tuple(hr.groupby(["user", "activity"])))
    empty_hr = hr.iloc[0:0]
    rows = []
    for (user, activity), rec in sensors.groupby(["user", "activity"]):
        f = recording_features(rec, hr_groups.get((user, activity), empty_hr))
        f.update(user=user, activity=activity, label=int(rec["label"].iloc[0]))
        rows.append(f)
    df = pd.DataFrame(rows)
    meta = ["user", "activity", "label"]
    return df[meta + [c for c in df.columns if c not in meta]]


def feature_groups(columns):
    """Grupe znacajki po prefiksu - za ablaciju senzora."""
    groups = {s: [c for c in columns if c.startswith(f"{s}_")] for s in SENSORS}
    groups["hr"] = [c for c in columns if c.startswith("hr_")]
    groups["impact"] = [c for c in columns if c.startswith("imp_")]
    return groups



class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Izbacuje znacajke koje su s nekom ranijom znacajkom korelirane vise od praga.

    Koristi se kao korak u Pipeline-u, tako da se korelacije racunaju
    samo na trening dijelu svakog preklopa.
    """

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        corr = pd.DataFrame(np.asarray(X)).corr(method="spearman").abs().to_numpy()
        upper = np.triu(corr, k=1)
        self.keep_ = ~(upper > self.threshold).any(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.keep_]
