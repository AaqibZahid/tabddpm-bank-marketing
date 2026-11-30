"""Utility, fidelity and limited privacy diagnostics for held-out evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from .data import CATEGORICAL, FEATURES, NUMERIC


def classifier_encoder(train):
    encoder = ColumnTransformer([
        ("numeric", MinMaxScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])
    encoder.fit(train[FEATURES])
    return encoder


def select_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)]) if len(thresholds) else 0.5


def utility(y, scores, threshold):
    predicted = scores >= threshold
    return {"precision": float(precision_score(y, predicted, zero_division=0)),
            "recall": float(recall_score(y, predicted, zero_division=0)),
            "f1": float(f1_score(y, predicted, zero_division=0)),
            "pr_auc": float(average_precision_score(y, scores))}


def invalid_rate(frame, train):
    invalid = np.zeros(len(frame), dtype=bool)
    for c in CATEGORICAL:
        invalid |= ~frame[c].isin(train[c].unique()).to_numpy()
    for c in NUMERIC:
        v = pd.to_numeric(frame[c], errors="coerce").to_numpy()
        invalid |= ~np.isfinite(v) | (v < train[c].min()) | (v > train[c].max()) | ~np.isclose(v, np.rint(v))
        if c == "pdays":
            invalid |= (v < 0) & (v != -1)
    return float(invalid.mean())


def normalize_generated(frame, train):
    """Explicit integer/domain projection; raw invalid rate is recorded separately."""
    result = frame.copy()
    for c in NUMERIC:
        result[c] = np.rint(pd.to_numeric(result[c], errors="raise")).clip(train[c].min(), train[c].max()).astype(int)
    result.loc[result.pdays.lt(0), "pdays"] = -1
    result["y"] = "yes"
    return result[FEATURES + ["y"]]


def contact_history_violation_rate(frame):
    """Empirical Bank Marketing constraint, distinct from marginal-domain validity."""
    return float((frame.pdays.eq(-1) != frame.previous.eq(0)).mean())


def fidelity(train, test, synth, raw_invalid_rate=0.0):
    positive = train.loc[train.y.eq("yes"), FEATURES]
    test_positive = test.loc[test.y.eq("yes"), FEATURES]
    ks = {c: float(ks_2samp(positive[c], synth[c]).statistic) for c in NUMERIC}
    tv = {}
    for c in CATEGORICAL:
        p = positive[c].value_counts(normalize=True)
        q = synth[c].value_counts(normalize=True)
        categories = p.index.union(q.index)
        tv[c] = float((p.reindex(categories, fill_value=0) - q.reindex(categories, fill_value=0)).abs().sum() / 2)
    real_corr = positive[NUMERIC].corr().fillna(0).to_numpy()
    synthetic_corr = synth[NUMERIC].corr().fillna(0).to_numpy()
    off_diagonal = ~np.eye(len(NUMERIC), dtype=bool)
    train_hashes = set(pd.util.hash_pandas_object(train[FEATURES].reset_index(drop=True), index=False).tolist())
    matches = pd.util.hash_pandas_object(synth[FEATURES].reset_index(drop=True), index=False).isin(train_hashes)
    # A mixed Manhattan distance: numeric train-range units and 0/1 category mismatch, averaged over 15 features.
    encoder = classifier_encoder(train)
    reference = encoder.transform(positive)
    reference[:, len(NUMERIC):] *= 0.5
    nn = NearestNeighbors(n_neighbors=1, metric="manhattan", n_jobs=1).fit(reference)
    def distances(frame):
        values = encoder.transform(frame.sample(min(500, len(frame)), random_state=42))
        values[:, len(NUMERIC):] *= 0.5
        return nn.kneighbors(values, return_distance=True)[0].flatten() / len(FEATURES)
    d_synth, d_test = distances(synth), distances(test_positive)
    return {"numerical_ks": ks, "categorical_tv": tv, "mean_ks": float(np.mean(list(ks.values()))),
            "mean_categorical_tv": float(np.mean(list(tv.values()))),
            "correlation_mae": float(np.abs(real_corr - synthetic_corr)[off_diagonal].mean()),
            "invalid_value_rate": invalid_rate(synth, train), "raw_invalid_value_rate": raw_invalid_rate,
            "semantic_contact_violation_rate": contact_history_violation_rate(synth),
            "exact_train_match_count": int(matches.sum()), "exact_train_match_rate": float(matches.mean()),
            "nearest_neighbor": {"synthetic_to_train_median": float(np.median(d_synth)),
                                 "holdout_to_train_median": float(np.median(d_test)),
                                 "synthetic_to_train_p05": float(np.quantile(d_synth, 0.05)),
                                 "holdout_to_train_p05": float(np.quantile(d_test, 0.05)),
                                 "query_rows": len(d_synth), "reference_rows": len(positive),
                                 "metric": "mean mixed Manhattan, train-range numerical, 0/1 categorical; positive-class reference"}}


def distributions(train, synths):
    frames = {"real": train.loc[train.y.eq("yes")], **synths}
    numeric, categorical = [], []
    for c in NUMERIC:
        bounds = np.unique(np.quantile(frames["real"][c], np.linspace(0, 1, 11)))
        if len(bounds) < 2:
            bounds = np.array([bounds[0] - 0.5, bounds[0] + 0.5])
        bounds[0], bounds[-1] = -np.inf, np.inf
        bins = []
        for i in range(len(bounds) - 1):
            low, high = bounds[i:i + 2]
            label = f"{'−∞' if np.isneginf(low) else round(low, 1)}–{'∞' if np.isposinf(high) else round(high, 1)}"
            row = {"label": label}
            for name, frame in frames.items():
                row[name] = float(((frame[c] >= low) & (frame[c] < high)).mean())
            bins.append(row)
        numeric.append({"feature": c, "bins": bins})
    for c in CATEGORICAL:
        bins = []
        for category in sorted(train[c].unique()):
            bins.append({"label": category, **{name: float(frame[c].eq(category).mean()) for name, frame in frames.items()}})
        categorical.append({"feature": c, "bins": bins})
    return {"numeric": numeric, "categorical": categorical}
