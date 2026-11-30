"""Resumable, validation-selected exploratory extension of the original study."""
from __future__ import annotations

import json
import platform
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import version

from .data import ROOT, sha256


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def validation_score(summary):
    rows = [row for row in summary["experiments"] if row["method"] in ("TabDDPM", "CTGAN")]
    assert len(rows) == 12, "Both generators, both ratios and all three draws are required"
    return statistics.mean(row["validation_pr_auc"] for row in rows)


def verify_training_inputs(directory, config):
    state = json.loads((directory / "artifacts/training-state.json").read_text(encoding="utf-8"))
    recorded = state["fingerprint"]
    assert recorded["config"] == config, "Saved training configuration changed"
    assert recorded["python"] == platform.python_version(), "Saved Python version changed"
    assert recorded["packages"] == {p: version(p) for p in recorded["packages"]}, "Saved package versions changed"
    assert recorded["dataset_sha256"] == sha256(ROOT / "data/raw/bank-full.csv"), "Saved dataset changed"
    for path, digest in recorded["source_hashes"].items():
        assert sha256(ROOT / path) == digest, f"Saved training/evaluation source changed: {path}"
    for name, digest in state["files"].items():
        assert sha256(directory / "artifacts" / name) == digest, f"Saved model changed: {name}"


def aggregate(runs):
    """Sampling draws are nested within independent generator training seeds."""
    rows = []
    for training_seed, summary in runs:
        for row in summary["experiments"]:
            if training_seed != 42 and row["method"] in ("Real only", "Random oversampling"):
                continue
            rows.append({**row, "training_seed": training_seed if row["method"] in ("TabDDPM", "CTGAN") else None})
    conditions = []
    for method, ratio in [("Real only", 0)] + [(m, r) for m in ("Random oversampling", "CTGAN", "TabDDPM") for r in (.5, 1.)]:
        selected = [row for row in rows if row["method"] == method and row["ratio"] == ratio]
        seeds = sorted({row["training_seed"] for row in selected if row["training_seed"] is not None})
        metrics = {}
        for metric in ("pr_auc", "f1", "precision", "recall"):
            if seeds:
                groups = [[row[metric] for row in selected if row["training_seed"] == seed] for seed in seeds]
                units = [statistics.mean(group) for group in groups]
            else:
                groups, units = [], [row[metric] for row in selected]
            metrics[metric] = {"mean": statistics.mean(units),
                               "sd": statistics.stdev(units) if len(units) > 1 else None,
                               "unit_means": units,
                               "mean_within_training_sd": statistics.mean(statistics.stdev(group) for group in groups) if groups else None}
        conditions.append({"method": method, "ratio": ratio, "training_seeds": seeds,
                           "evaluations": len(selected), "independent_units": len(seeds) if seeds else len(selected),
                           "sd_unit": "generator training-seed means" if seeds else "oversampling draws" if ratio else "single fixed reference",
                           "metrics": metrics})
    return {"conditions": conditions, "experiments": rows}


def main():
    base_path = ROOT / "results/summaries/research.json"
    baseline = json.loads(base_path.read_text(encoding="utf-8"))
    base_cfg = json.loads((ROOT / "configs/research.json").read_text())
    assert baseline["metadata"]["config"] == base_cfg
    assert baseline["metadata"]["status"] == "completed"
    assert baseline["metadata"]["seed"] == 42
    assert baseline["metadata"]["classifier"]["parameters"]["random_state"] == 42
    assert baseline["metadata"]["classifier"]["parameters"]["l2_regularization"] == 1.0
    assert baseline["metadata"]["dataset_sha256"] == sha256(ROOT / "data/raw/bank-full.csv")
    assert baseline["metadata"]["packages"] == {p: version(p) for p in baseline["metadata"]["packages"]}
    for path, digest in baseline["metadata"]["source_hashes"].items():
        assert sha256(ROOT / path) == digest, f"Original generator source/environment changed: {path}"
    for item in json.loads((ROOT / "results/summaries/artifact-manifest.json").read_text()):
        assert sha256(ROOT / item["path"]) == item["sha256"]
    study = ROOT / "results/runs/extension"
    summary_root = ROOT / "results/summaries"
    study.mkdir(parents=True, exist_ok=True)
    long_cfg = json.loads(json.dumps(base_cfg))
    long_cfg.update(classifier_seed=42, run_id="exploratory-long-seed42")
    long_cfg["classifier"]["l2_candidates"] = [1.0]
    long_cfg["diffusion"]["steps"] = 5000
    long_cfg["ctgan"]["epochs"] = 60
    protocol = {"study": "exploratory-training-seed-extension", "version": 1,
                "original_summary_sha256": sha256(base_path),
                "split_seed": 42, "classifier_seed": 42, "training_seeds": [42, 43, 44],
                "sampling_seeds": [42, 43, 44], "ratios": [.5, 1.0],
                "base_config": base_cfg, "long_config": long_cfg,
                "selection": "Mean validation average precision across both generators, both ratios and three sampling draws at training seed 42. Use the longer budget only if its gain is at least 0.001; otherwise prefer the cheaper original budget.",
                "minimum_validation_gain": .001,
                "test_policy": "No test transforms, utility or nearest-neighbour diagnostics in the long-budget pilot. Freeze selection before final test evaluation. Original test results were already observed, so this is exploratory, not a fresh blind confirmation.",
                "aggregation": "Average draws within training seed first; SD across three training-seed means. Deduplicate fixed real-only and oversampling references."}
    protocol_path = summary_root / "extension-protocol.json"
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, "Frozen extension protocol changed"
    else:
        write_json(protocol_path, protocol)

    def execute(directory, config, validation_only=False):
        directory.mkdir(parents=True, exist_ok=True)
        config_path = directory / "config.json"
        write_json(config_path, config)
        result_path = directory / "results/research.json"
        expected_status = "validation-only" if validation_only else "completed"
        if result_path.exists():
            existing = json.loads(result_path.read_text(encoding="utf-8"))
            if existing["metadata"]["status"] == expected_status and existing["metadata"]["config"] == config:
                verify_training_inputs(directory, config)
                for item in json.loads((directory / "results/artifact-manifest.json").read_text()):
                    assert sha256(ROOT / item["path"]) == item["sha256"]
                return existing
        command = [sys.executable, "-m", "termdiff.run", "--config", str(config_path),
                   "--run-dir", str(directory), "--resume"]
        if validation_only:
            command.append("--validation-only")
        write_json(study / "status.json", {"stage": directory.name, "validation_only": validation_only,
                                          "started_at": datetime.now(UTC).isoformat(), "log": str(directory / "run.log")})
        print(f"Running {directory.name}, {expected_status}; log: {directory / 'run.log'}", flush=True)
        with (directory / "run.log").open("a", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        return json.loads(result_path.read_text(encoding="utf-8"))

    pilot_dir = study / "long-seed42"
    pilot_path = pilot_dir / "validation-summary.json"
    if pilot_path.exists():
        verify_training_inputs(pilot_dir, long_cfg)
        pilot = json.loads(pilot_path.read_text(encoding="utf-8"))
        assert pilot["metadata"]["config"] == long_cfg and pilot["metadata"]["status"] == "validation-only"
    else:
        pilot = execute(pilot_dir, long_cfg, validation_only=True)
        write_json(pilot_path, pilot)
    selection_path = summary_root / "extension-selection.json"
    base_score, long_score = validation_score(baseline), validation_score(pilot)
    selection = {"protocol_sha256": sha256(protocol_path), "pilot_summary_sha256": sha256(pilot_path),
                 "base_validation_ap": base_score, "long_validation_ap": long_score,
                 "validation_gain": long_score - base_score,
                 "selected_budget": "long" if long_score - base_score >= .001 else "base",
                 "selection_uses_test": False}
    if selection_path.exists():
        assert json.loads(selection_path.read_text()) == selection, "Frozen budget selection changed"
    else:
        write_json(selection_path, selection)
    write_json(summary_root / "extension-pilot-validation.json", pilot)
    print(f"Frozen budget selection: {selection}", flush=True)
    runs = []
    for seed in protocol["training_seeds"]:
        if seed == 42 and selection["selected_budget"] == "base":
            result = baseline
            path = base_path
        else:
            config = json.loads(json.dumps(long_cfg if selection["selected_budget"] == "long" else base_cfg))
            config.update(seed=seed, classifier_seed=42, run_id=f"exploratory-{selection['selected_budget']}-seed{seed}")
            config["classifier"]["l2_candidates"] = [1.0]
            if seed == 42:
                config = long_cfg  # Reuse the exact pilot-trained weights, not a warm start.
            directory = study / f"{selection['selected_budget']}-seed{seed}"
            result = execute(directory, config)
            path = directory / "results/research.json"
        assert result["metadata"]["status"] == "completed"
        assert result["metadata"]["classifier"]["parameters"] == baseline["metadata"]["classifier"]["parameters"]
        runs.append((seed, result, path))
    combined = aggregate([(seed, result) for seed, result, _ in runs])
    summary = {"metadata": {"status": "completed", "study": protocol["study"],
                            "generated_at": datetime.now(UTC).isoformat(), "training_seeds": protocol["training_seeds"],
                            "sampling_seeds": protocol["sampling_seeds"], "split_seed": 42, "classifier_seed": 42,
                            "selected_budget": selection["selected_budget"], "selection": selection,
                            "original_test_previously_observed": True,
                            "sources": [{"training_seed": seed, "path": path.relative_to(ROOT).as_posix(), "sha256": sha256(path)} for seed, _, path in runs]},
               **combined,
               "generators": [{"training_seed": seed, "models": result["generators"]} for seed, result, _ in runs],
               "limitations": ["Exploratory extension after the original test results were observed.",
                               "Three generator training seeds share one fixed split; no temporal or population-generalization claim.",
                               "Sampling draws are nested within generator training seeds; SD is descriptive, not a significance test.",
                               "Real-only is one fixed classifier reference; oversampling has three unique draws.",
                               "No differential privacy guarantee or subgroup fairness evaluation."]}
    write_json(summary_root / "extension.json", summary)
    write_json(study / "status.json", {"stage": "completed", "completed_at": datetime.now(UTC).isoformat()})
    assert sha256(base_path) == protocol["original_summary_sha256"], "Original study was modified"
    print(f"Completed: {summary_root / 'extension.json'}", flush=True)


if __name__ == "__main__":
    main()
