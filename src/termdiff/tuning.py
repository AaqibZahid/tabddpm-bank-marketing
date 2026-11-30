"""Exploratory per-generator budget selection using the existing validation pilot."""
from __future__ import annotations

import json
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from sklearn.ensemble import HistGradientBoostingClassifier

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


def select_budgets(base, longer, minimum_gain=0.001):
    if longer["metadata"].get("status") != "validation-only":
        raise ValueError("The longer-budget selection source must be validation-only.")
    selected = []
    for model, method in (("tabddpm", "TabDDPM"), ("ctgan", "CTGAN")):
        scores = []
        for study in (base, longer):
            rows = [row for row in study["experiments"] if row["method"] == method]
            if len(rows) != 6 or {(row["ratio"], row["seed"]) for row in rows} != {(ratio, seed) for ratio in (0.5, 1.0) for seed in (42, 43, 44)}:
                raise ValueError("Budget selection needs both ratios and three sampling draws per generator.")
            values = [row["validation_pr_auc"] for row in rows]
            if not all(np.isfinite(value) and 0 <= value <= 1 for value in values):
                raise ValueError("Validation average precision is invalid.")
            scores.append(float(np.mean(values)))
        gain = scores[1] - scores[0]
        selected.append({"model": model, "base_validation_ap": scores[0], "long_validation_ap": scores[1],
                         "validation_gain": gain, "minimum_gain": minimum_gain,
                         "selected_budget": "long" if gain >= minimum_gain else "base"})
    return selected


def verified_path(directory, manifest_path, name):
    path = directory / name
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next(item for item in manifest if item["path"] == path.relative_to(ROOT).as_posix())
    if not path.is_file() or sha256(path) != entry["sha256"]:
        raise ValueError(f"Saved tuning source failed verification: {name}")
    return path


def main():
    started = time.perf_counter()
    torch.set_num_threads(4)
    base_path = ROOT / "results/summaries/research.json"
    pilot_path = ROOT / "results/summaries/extension-pilot-validation.json"
    long_source = ROOT / "results/runs/extension/long-seed42/results/research.json"
    if sha256(pilot_path) != sha256(long_source):
        raise ValueError("The saved longer-budget pilot differs from the frozen validation evidence.")
    base = json.loads(base_path.read_text(encoding="utf-8"))
    longer = json.loads(pilot_path.read_text(encoding="utf-8"))
    selection = select_budgets(base, longer)
    output = ROOT / "artifacts/tuning"
    output.mkdir(parents=True, exist_ok=True)
    protocol = {"status": "exploratory_after_original_test_observed", "selection": selection,
                "selection_uses_test": False, "split_seed": 42, "training_seed": 42,
                "sampling_seeds": [42, 43, 44], "ratios": [0.5, 1.0],
                "classifier_parameters": base["metadata"]["classifier"]["parameters"],
                "threshold_selection": "Original validation F1; test is evaluation only",
                "original_summary_sha256": sha256(base_path), "pilot_summary_sha256": sha256(pilot_path),
                "source_sha256": sha256(ROOT / "src/termdiff/tuning.py")}
    # This is a separate per-model decision, not a replacement for the frozen pooled pilot.
    protocol_path = output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2), encoding="utf-8", newline="\n")
    train, validation, test = split_bank(load_bank(), 42)
    encoder = classifier_encoder(train)
    x_validation, x_test = encoder.transform(validation[FEATURES]), encoder.transform(test[FEATURES])
    y_validation, y_test = validation.y.eq("yes"), test.y.eq("yes")
    count = int(train.y.eq("yes").sum())
    experiments, sources = [], []
    for selected in selection:
        name = selected["model"]
        directory = ROOT / ("results/runs/extension/long-seed42/artifacts" if selected["selected_budget"] == "long" else "artifacts/research")
        manifest = directory.parent / "results/artifact-manifest.json" if selected["selected_budget"] == "long" else ROOT / "results/summaries/artifact-manifest.json"
        model_path = verified_path(directory, manifest, "tabddpm.pt" if name == "tabddpm" else "ctgan.pkl")
        preprocessor_path = verified_path(directory, manifest, "generator-preprocessor.joblib")
        generator = TabDDPM.load(model_path) if name == "tabddpm" else CTGAN.load(model_path)
        preprocessor = joblib.load(preprocessor_path)
        sources.append({"model": name, "budget": selected["selected_budget"], "checkpoint": model_path.relative_to(ROOT).as_posix(),
                        "sha256": sha256(model_path), "preprocessor_sha256": sha256(preprocessor_path)})
        for seed in (42, 43, 44):
            sampled = time.perf_counter()
            if name == "tabddpm":
                nums, cats = generator.sample(count, 1, seed)
                generated = preprocessor.inverse(nums, cats).assign(y="yes")
            else:
                generated, _ = ctgan_positive(generator, count, seed)
            generated = normalize_generated(generated, train)
            sample_seconds = time.perf_counter() - sampled
            generated.to_csv(output / f"{name}-seed{seed}.csv", index=False)
            for ratio in (0.5, 1.0):
                added = round(count * ratio)
                augmented = pd.concat([train, generated.iloc[:added]])
                clf = HistGradientBoostingClassifier(**protocol["classifier_parameters"])
                trained = time.perf_counter()
                clf.fit(encoder.transform(augmented[FEATURES]), augmented.y.eq("yes"))
                train_seconds = time.perf_counter() - trained
                validation_scores = clf.predict_proba(x_validation)[:, 1]
                threshold = select_threshold(y_validation, validation_scores)
                result = utility(y_test, clf.predict_proba(x_test)[:, 1], threshold)
                experiments.append({"model": name, "method": "TabDDPM" if name == "tabddpm" else "CTGAN",
                                    "budget": selected["selected_budget"], "ratio": ratio, "seed": seed, "synthetic_rows": added,
                                    "threshold": threshold, "validation_pr_auc": utility(y_validation, validation_scores, threshold)["pr_auc"],
                                    "sampling_seconds": sample_seconds, "classifier_train_seconds": train_seconds,
                                    "contact_history_violation_rate": contact_history_violation_rate(generated), **result})
                joblib.dump({"classifier": clf, "encoder": encoder, "threshold": threshold, "features": FEATURES},
                            output / f"classifier-{name}-{ratio}-seed{seed}.joblib")
                print(f"Per-model budget {name} {selected['selected_budget']}, ratio {ratio}, draw {seed}: AP {result['pr_auc']:.4f}", flush=True)
    baseline = next(row["pr_auc"] for row in base["experiments"] if row["method"] == "Real only")
    conditions = []
    for model in ("tabddpm", "ctgan"):
        for ratio in (0.5, 1.0):
            rows = [row for row in experiments if row["model"] == model and row["ratio"] == ratio]
            metrics = {key: {"mean": float(np.mean([row[key] for row in rows])), "sd": float(np.std([row[key] for row in rows], ddof=1))}
                       for key in ("pr_auc", "precision", "recall", "f1")}
            conditions.append({"model": model, "method": rows[0]["method"], "budget": rows[0]["budget"], "ratio": ratio,
                               "evaluations": 3, "metrics": metrics, "delta_pr_auc_vs_real": metrics["pr_auc"]["mean"] - baseline})
    result = {"metadata": {"status": "completed", "study": "exploratory-per-generator-budget-selection",
                            "generated_at": datetime.now(UTC).isoformat(), "seconds": time.perf_counter() - started,
                            "protocol": protocol, "protocol_sha256": sha256(protocol_path), "sources": sources},
              "selection": selection, "experiments": experiments, "conditions": conditions, "real_only_pr_auc": baseline,
              "artifact_manifest": [{"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size,
                                     "sha256": sha256(path)} for path in sorted(output.iterdir()) if path.is_file()],
              "limitations": ["Exploratory follow-up after observing original test results; it does not replace the earlier frozen pooled decision.",
                              "Two already-trained budget candidates per generator, not an exhaustive hyperparameter search.",
                              "One split and one generator training seed; three sampling draws are not three independent generator fits.",
                              "Validation both selects budgets and thresholds; test is used only for final evaluation."]}
    destination = ROOT / "results/summaries/generator-tuning.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    print(f"Completed per-generator budget check: {destination}", flush=True)


if __name__ == "__main__":
    main()
