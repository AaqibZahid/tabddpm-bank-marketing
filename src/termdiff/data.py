"""Leakage-safe Bank Marketing loading and invertible mixed preprocessing."""
from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import QuantileTransformer

ROOT = Path(__file__).resolve().parents[2]
NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
FEATURES = NUMERIC + CATEGORICAL
DATA_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_bank() -> pd.DataFrame:
    target = ROOT / "data/raw/bank-full.csv"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        archive = target.parent / "bank-marketing.zip"
        if not archive.exists():
            urllib.request.urlretrieve(DATA_URL, archive)
        with zipfile.ZipFile(archive) as outer:
            inner_bytes = outer.read("bank.zip")
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
            target.write_bytes(inner.read("bank-full.csv"))
    frame = pd.read_csv(target, sep=";")
    if len(frame) != 45211 or set(frame.y.unique()) != {"yes", "no"}:
        raise ValueError("Unexpected dataset; expected UCI bank-full.csv (45,211 rows)")
    return frame.drop(columns="duration")[FEATURES + ["y"]]


def split_bank(frame: pd.DataFrame, seed: int = 42):
    train, holdout = train_test_split(frame, test_size=0.30, stratify=frame.y, random_state=seed)
    validation, test = train_test_split(holdout, test_size=0.5, stratify=holdout.y, random_state=seed)
    return train.copy(), validation.copy(), test.copy()


class MixedPreprocessor:
    """Train-fitted Gaussian quantiles, explicit categories and pdays sentinel."""

    def fit(self, train: pd.DataFrame):
        self.categories = {c: sorted(train[c].astype(str).unique()) for c in CATEGORICAL}
        self.categories["was_contacted"] = ["no", "yes"]
        self.category_names = list(self.categories)
        self.cardinalities = [len(v) for v in self.categories.values()]
        self.bounds = {c: (int(train[c].min()), int(train[c].max())) for c in NUMERIC}
        self.quantiles = QuantileTransformer(n_quantiles=min(1000, len(train)), output_distribution="normal", random_state=42)
        self.quantiles.fit(self._numeric(train))
        self.fitted_index = train.index.to_numpy()
        return self

    @staticmethod
    def _numeric(frame):
        values = frame[NUMERIC].copy()
        values["pdays"] = values.pdays.clip(lower=0)
        return values

    def transform(self, frame):
        nums = self.quantiles.transform(self._numeric(frame)).astype(np.float32)
        augmented = frame.assign(was_contacted=np.where(frame.pdays.eq(-1), "no", "yes"))
        cats = []
        for c, categories in self.categories.items():
            mapping = {v: i for i, v in enumerate(categories)}
            encoded = augmented[c].astype(str).map(mapping)
            if encoded.isna().any():
                raise ValueError(f"Unknown held-out category in {c}; generators accept train records only")
            cats.append(encoded.to_numpy(dtype=np.int64))
        return nums, np.column_stack(cats)

    def inverse(self, nums, cats):
        values = self.quantiles.inverse_transform(np.asarray(nums))
        result = pd.DataFrame(np.rint(values).astype(np.int64), columns=NUMERIC)
        for j, c in enumerate(self.category_names):
            result[c] = np.asarray(self.categories[c])[np.asarray(cats)[:, j]]
        result.loc[result.was_contacted.eq("no"), "pdays"] = -1
        result = result.drop(columns="was_contacted")
        return result[FEATURES]
