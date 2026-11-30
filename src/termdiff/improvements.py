"""Isolated exploratory checks: weighting, split sensitivity, calibration and constraints."""
from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

from .data import FEATURES, ROOT, load_bank, sha256, split_bank
from .diffusion import TabDDPM
from .evaluation import (
    classifier_encoder,
    contact_history_violation_rate,
    normalize_generated,
    select_threshold,
    utility,
)
from .run import ctgan_positive

PROTOCOL = {
    "status": "exploratory_after_original_test_observed",
    "split_seeds": [42, 43, 44],
    "classifier_seed": 42,
    "sampling_seed": 42,
    "ratios": [0.5, 1.0],
    "validation_partition": "Stratified equal halves: selection/threshold versus calibration; random_state=2026",
    "l2_candidates": [1.0, 10.0],
    "l2_selection": "Real-only selection-half AP; one setting shared across methods within a split",
    "class_weight": "balanced",
    "calibration": "FrozenEstimator plus sigmoid CalibratedClassifierCV; calibration-half only",
    "threshold": "Maximum F1 on selection-half, separately before and after calibration",
    "constraint": "Keep generated rows iff (pdays == -1) equals (previous == 0)",
    "constraint_source": "Previously documented contact-history relationship, verified on original training only",
    "constraint_counts": "Preserve accepted original-pool order; replenish from original generator with seeds 2026..2035",
    "constraint_scope": "Original split/model seed42 only; original shared classifier settings and full validation thresholds",
    "test_role": "Evaluation only; no method, constraint, calibration or threshold selected using test scores",
    "ece": "10 equal-width probability bins; descriptive and bin-dependent",
}


def contact_mask(frame):
    return frame.pdays.eq(-1).eq(frame.previous.eq(0))


def calibration_metrics(y, scores, bins=10):
    y, scores = np.asarray(y, dtype=float), np.asarray(scores, dtype=float)
    if y.shape != scores.shape or not len(y) or not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Provide equal nonempty labels/probabilities in [0,1].")
    if not np.isin(y, [0, 1]).all() or type(bins) is not int or bins < 1:
        raise ValueError("Binary labels and a positive integer bin count are required.")
    assigned = np.minimum((scores * bins).astype(int), bins - 1)
    reliability, ece = [], 0.0
    for index in range(bins):
        selected = assigned == index
        count = int(selected.sum())
        mean = float(scores[selected].mean()) if count else None
        fraction = float(y[selected].mean()) if count else None
        if count:
            ece += count / len(y) * abs(mean - fraction)
        reliability.append({"lower": index / bins, "upper": (index + 1) / bins,
                            "count": count, "mean_probability": mean, "positive_fraction": fraction})
    return {"brier": float(brier_score_loss(y, scores)), "ece": float(ece), "reliability": reliability}


def evaluate(y, scores, selection_y, selection_scores):
    scores = np.asarray(scores, dtype=float)
    threshold = select_threshold(selection_y, selection_scores)
    return {**utility(y, scores, threshold), "threshold": threshold,
            **calibration_metrics(y, scores)}


def validation_halves(validation):
    selection, calibration = train_test_split(validation, test_size=0.5, stratify=validation.y, random_state=2026)
    assert set(selection.index).isdisjoint(calibration.index)
    return selection.copy(), calibration.copy()


def verified_artifacts():
    manifest = json.loads((ROOT / "results/summaries/artifact-manifest.json").read_text(encoding="utf-8"))
    required = ["tabddpm.pt", "ctgan.pkl", "generator-preprocessor.joblib", "tabddpm-synthetic.csv", "ctgan-synthetic.csv"]
    required += [f"classifier-{method}-{ratio}.joblib" for method in ("tabddpm", "ctgan") for ratio in (0.5, 1.0)]
    hashes = {}
    for name in required:
        path = ROOT / "artifacts/research" / name
        item = next(item for item in manifest if item["path"] == path.relative_to(ROOT).as_posix())
        if not path.is_file() or sha256(path) != item["sha256"]:
            raise ValueError(f"Original artifact failed verification: {name}")
        hashes[name] = item["sha256"]
    return hashes


def main():
    started = time.perf_counter()
    torch.set_num_threads(4)
    output = ROOT / "artifacts/improvements"
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results/summaries/research.json"
    original_hash = sha256(source)
    summary = json.loads(source.read_text(encoding="utf-8"))
    source_hashes = {name: sha256(ROOT / name) for name in
                     ("src/termdiff/improvements.py", "src/termdiff/data.py", "src/termdiff/evaluation.py",
                      "src/termdiff/diffusion.py", "src/termdiff/run.py", "uv.lock", "data/raw/bank-full.csv")}
    hashes = verified_artifacts()
    protocol = {**PROTOCOL, "source_hashes": source_hashes, "original_artifact_hashes": hashes}
    # Freeze the rule and evaluation plan on disk before fitting or test evaluation.
    protocol_path = output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8", newline="\n")
    frame = load_bank()
    baseline_experiments = []
    base_parameters = summary["metadata"]["classifier"]["parameters"].copy()
    for split_seed in PROTOCOL["split_seeds"]:
        train, validation, test = split_bank(frame, split_seed)
        selection, calibration = validation_halves(validation)
        encoder = classifier_encoder(train)
        x_train = encoder.transform(train[FEATURES])
        x_selection = encoder.transform(selection[FEATURES])
        y_selection = selection.y.eq("yes")
        candidates = []
        for l2 in PROTOCOL["l2_candidates"]:
            parameters = {**base_parameters, "l2_regularization": l2}
            clf = HistGradientBoostingClassifier(**parameters).fit(x_train, train.y.eq("yes"))
            score = utility(y_selection, clf.predict_proba(x_selection)[:, 1], 0.5)["pr_auc"]
            candidates.append((score, l2, clf))
        selected = max(candidates, key=lambda candidate: candidate[0])
        parameters = {**base_parameters, "l2_regularization": selected[1]}
        for method, ratio in (("Real only", 0), ("Class weighted", 0), ("Random oversampling", 0.5), ("Random oversampling", 1.0)):
            fit_started = time.perf_counter()
            clf = selected[2]
            if method == "Class weighted":
                clf = HistGradientBoostingClassifier(**parameters, class_weight="balanced").fit(x_train, train.y.eq("yes"))
            elif method == "Random oversampling":
                positive = train.loc[train.y.eq("yes")]
                augmented = pd.concat([train, positive.sample(round(len(positive) * ratio), replace=True, random_state=42)])
                clf = HistGradientBoostingClassifier(**parameters).fit(encoder.transform(augmented[FEATURES]), augmented.y.eq("yes"))
            fit_seconds = time.perf_counter() - fit_started
            # The calibration subset never selected classifier settings or thresholds.
            calibrated = CalibratedClassifierCV(FrozenEstimator(clf), method="sigmoid")
            calibrated.fit(encoder.transform(calibration[FEATURES]), calibration.y.eq("yes"))
            entry = {"method": method, "ratio": ratio, "split_seed": split_seed,
                     "selected_l2": selected[1], "selection_ap": selected[0],
                     "train_rows": len(train), "selection_rows": len(selection), "calibration_rows": len(calibration),
                     "test_rows": len(test), "fit_seconds_excluding_shared_selection": fit_seconds}
            for label, estimator in (("uncalibrated", clf), ("sigmoid_calibrated", calibrated)):
                entry[label] = evaluate(test.y.eq("yes"), estimator.predict_proba(encoder.transform(test[FEATURES]))[:, 1],
                                        y_selection, estimator.predict_proba(x_selection)[:, 1])
            baseline_experiments.append(entry)
            joblib.dump({"classifier": clf, "calibrated_classifier": calibrated, "encoder": encoder,
                         "features": FEATURES, "thresholds": {key: entry[key]["threshold"] for key in ("uncalibrated", "sigmoid_calibrated")}},
                        output / f"split-{split_seed}-{method.lower().replace(' ', '-')}-{ratio}.joblib")
            print(f"Split {split_seed}, {method} {ratio}: AP {entry['uncalibrated']['pr_auc']:.4f}; Brier {entry['uncalibrated']['brier']:.4f} -> {entry['sigmoid_calibrated']['brier']:.4f}", flush=True)

    train, validation, test = split_bank(frame, 42)
    if not contact_mask(train).all():
        raise ValueError("The training data do not support the predefined contact-history rule.")
    artifact = ROOT / "artifacts/research"
    encoder = classifier_encoder(train)
    preprocessor = joblib.load(artifact / "generator-preprocessor.joblib")
    n_positive = int(train.y.eq("yes").sum())
    pool_info, constraint_experiments = {}, []
    for model_name in ("tabddpm", "ctgan"):
        raw_pool = pd.read_csv(artifact / f"{model_name}-synthetic.csv")
        accepted = raw_pool.loc[contact_mask(raw_pool)].copy()
        drawn, rejected = len(raw_pool), len(raw_pool) - len(accepted)
        generator = None
        used_seeds = []
        for seed in range(2026, 2036):
            if len(accepted) >= n_positive:
                break
            if generator is None:
                generator = TabDDPM.load(artifact / "tabddpm.pt") if model_name == "tabddpm" else CTGAN.load(artifact / "ctgan.pkl")
            if model_name == "tabddpm":
                nums, cats = generator.sample(n_positive, 1, seed)
                generated = preprocessor.inverse(nums, cats).assign(y="yes")
            else:
                generated, _ = ctgan_positive(generator, n_positive, seed)
            generated = normalize_generated(generated, train)
            valid = contact_mask(generated)
            accepted = pd.concat([accepted, generated.loc[valid]], ignore_index=True)
            drawn += len(generated)
            rejected += int((~valid).sum())
            used_seeds.append(seed)
        if len(accepted) < n_positive:
            raise RuntimeError("Fixed constraint replenishment budget exhausted; no substitute rows accepted.")
        accepted = accepted.iloc[:n_positive].copy()
        accepted.to_csv(output / f"{model_name}-constraint-filtered.csv", index=False)
        pool_info[model_name] = {"original_rows": len(raw_pool), "original_violation_rate": contact_history_violation_rate(raw_pool),
                                 "filtered_rows": len(accepted), "filtered_violation_rate": contact_history_violation_rate(accepted),
                                 "total_positive_candidates": drawn, "rejected_candidates": rejected, "replenishment_seeds": used_seeds}
        for ratio in (0.5, 1.0):
            count = round(n_positive * ratio)
            for filtered in (False, True):
                if filtered:
                    augmented = pd.concat([train, accepted.iloc[:count]])
                    clf = HistGradientBoostingClassifier(**base_parameters).fit(encoder.transform(augmented[FEATURES]), augmented.y.eq("yes"))
                else:
                    bundle = joblib.load(artifact / f"classifier-{model_name}-{ratio}.joblib")
                    clf = bundle["classifier"]
                result = evaluate(test.y.eq("yes"), clf.predict_proba(encoder.transform(test[FEATURES]))[:, 1],
                                  validation.y.eq("yes"), clf.predict_proba(encoder.transform(validation[FEATURES]))[:, 1])
                constraint_experiments.append({"method": model_name.upper() if model_name == "ctgan" else "TabDDPM", "ratio": ratio,
                                               "filtered": filtered, "synthetic_rows": count, **result})
                if not filtered:
                    reference = next(row for row in summary["experiments"] if row["method"] == constraint_experiments[-1]["method"]
                                     and row["ratio"] == ratio and row["seed"] == 42)
                    if any(abs(result[key] - reference[key]) > 1e-12 for key in ("pr_auc", "precision", "recall", "f1", "threshold")):
                        raise ValueError("The unfiltered comparison failed to reproduce the original seed-42 evaluation.")
                if filtered:
                    joblib.dump({"classifier": clf, "encoder": encoder, "features": FEATURES, "threshold": result["threshold"]},
                                output / f"classifier-{model_name}-constraint-{ratio}.joblib")
                print(f"Constraint {model_name} ratio {ratio}, filtered={filtered}: AP {result['pr_auc']:.4f}", flush=True)
    aggregate = []
    for method, ratio in (("Real only", 0), ("Class weighted", 0), ("Random oversampling", 0.5), ("Random oversampling", 1.0)):
        rows = [row for row in baseline_experiments if row["method"] == method and row["ratio"] == ratio]
        aggregate.append({"method": method, "ratio": ratio,
                          **{label: {metric: {"mean": float(np.mean([row[label][metric] for row in rows])),
                                              "sd": float(np.std([row[label][metric] for row in rows], ddof=1))}
                                     for metric in ("pr_auc", "precision", "recall", "f1", "brier", "ece")}
                             for label in ("uncalibrated", "sigmoid_calibrated")}})
    assert sha256(source) == original_hash, "The original evidence changed."
    result = {"metadata": {"status": "completed", "study": "exploratory-quality-and-baseline-checks",
                            "generated_at": datetime.now(UTC).isoformat(), "seconds": time.perf_counter() - started,
                            "python": platform.python_version(), "sklearn": version("scikit-learn"),
                            "protocol": protocol, "protocol_sha256": sha256(protocol_path), "original_summary_sha256": original_hash},
              "baselines": {"experiments": baseline_experiments, "aggregate": aggregate},
              "constraints": {"training_violation_rate": contact_history_violation_rate(train), "pools": pool_info,
                              "experiments": constraint_experiments},
              "artifact_manifest": [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                                     "sha256": sha256(path)} for path in sorted(output.iterdir()) if path.is_file()],
              "budget_selection": json.loads((ROOT / "results/summaries/extension-selection.json").read_text(encoding="utf-8")),
              "limitations": ["Exploratory follow-up after seeing the original test results; no confirmatory significance claim.",
                              "Split sensitivity covers conventional baselines only; generators were not retrained on multiple splits.",
                              "Repeated split partitions overlap; their SD is descriptive, not independent evidence or a confidence interval.",
                              "Constraint filtering tests one training-supported relationship, not complete semantic correctness or privacy.",
                              "Constraint models use only original generator seed42; no three-seed constraint study.",
                              "Calibration uses half the validation records; results may vary with calibration partition and binning.",
                              "Brier loss reflects discrimination and calibration; ECE/reliability are additional descriptive diagnostics.",
                              "The previous pooled budget pilot is limited validation tuning, not a separate exhaustive search for each generator."]}
    destination = ROOT / "results/summaries/improvements.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    print(f"Completed isolated follow-up: {destination}", flush=True)


if __name__ == "__main__":
    main()
