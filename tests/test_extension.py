import json
import math
import shutil
import sys

from sklearn.compose import ColumnTransformer
from test_research import example_frame

from termdiff import run
from termdiff.campaign import aggregate, validation_score
from termdiff.data import split_bank


def test_validation_pilot_skips_test_and_resumes_trained_models(tmp_path, monkeypatch):
    source_root = run.ROOT
    frame = example_frame()
    train, validation, test = split_bank(frame)
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "load_bank", lambda: frame)
    shutil.copyfile(source_root / "uv.lock", tmp_path / "uv.lock")
    for name in ("run", "diffusion", "data", "evaluation"):
        destination = tmp_path / f"src/termdiff/{name}.py"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_root / f"src/termdiff/{name}.py", destination)
    raw = tmp_path / "data/raw/bank-full.csv"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"test fixture")
    canonical = tmp_path / "data/processed/research/train-indices.csv"
    canonical.parent.mkdir(parents=True)
    canonical.write_bytes(b"original split must remain unchanged")
    transform = ColumnTransformer.transform

    def guarded_transform(encoder, records):
        assert not records.equals(test), "Pilot accessed test features"
        return transform(encoder, records)

    original_fidelity = run.fidelity

    def guarded_fidelity(training, holdout, generated, raw_invalid):
        assert holdout.equals(validation), "Pilot used test diagnostics"
        assert training.equals(train)
        return original_fidelity(training, holdout, generated, raw_invalid)

    monkeypatch.setattr(ColumnTransformer, "transform", guarded_transform)
    monkeypatch.setattr(run, "fidelity", guarded_fidelity)
    cfg = {"seed": 43, "classifier_seed": 42, "split_seed": 42, "threads": 1,
           "sampling_seeds": [42], "ratios": [0.5, 1.0],
           "diffusion": {"steps": 2, "batch_size": 16, "timesteps": 3, "hidden": 16, "learning_rate": .001},
           "ctgan": {"epochs": 1, "batch_size": 500, "generator_dim": [16], "discriminator_dim": [16]},
           "classifier": {"max_iter": 3, "max_leaf_nodes": 5, "l2_candidates": [1.0]}}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(cfg))
    directory = tmp_path / "pilot"
    argv = ["run", "--config", str(config), "--run-dir", str(directory), "--validation-only"]
    monkeypatch.setattr(sys, "argv", argv)
    run.main()
    assert canonical.read_bytes() == b"original split must remain unchanged"
    assert (directory / "splits/train-indices.csv").exists()
    summary = json.loads((directory / "results/research.json").read_text())
    assert summary["metadata"]["status"] == "validation-only"
    assert summary["metadata"]["evaluation_partition"] == "validation"
    assert summary["metadata"]["classifier"]["parameters"]["random_state"] == 42
    assert summary["metadata"]["generator_training_seeds"] == [43]

    def no_retraining(*args, **kwargs):
        raise AssertionError("Completed model was retrained")

    monkeypatch.setattr(run.TabDDPM, "fit", no_retraining)
    monkeypatch.setattr(run.CTGAN, "fit", no_retraining)
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    run.main()
    state = json.loads((directory / "artifacts/training-state.json").read_text())
    assert set(state["models"]) == {"tabddpm", "ctgan"}
    (directory / "artifacts/tabddpm.pt").write_bytes(b"tampered")
    import pytest
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        run.main()


def test_nested_training_seed_aggregation_deduplicates_references():
    runs = []
    for seed, mean in zip((42, 43, 44), (.2, .5, .8)):
        rows = []
        for method, ratio in [("Real only", 0)] + [(m, r) for m in ("Random oversampling", "CTGAN", "TabDDPM") for r in (.5, 1.)]:
            for draw, offset in zip((42, 43, 44), (-.05, 0, .05)):
                if method == "Real only" and draw != 42:
                    continue
                score = .4 if method in ("Real only", "Random oversampling") else mean + offset
                rows.append({"method": method, "ratio": ratio, "seed": draw,
                             **{k: score for k in ("pr_auc", "f1", "precision", "recall")}})
        runs.append((seed, {"experiments": rows}))
    summary = aggregate(runs)
    assert len(summary["experiments"]) == 43
    diffusion = next(x for x in summary["conditions"] if x["method"] == "TabDDPM" and x["ratio"] == .5)
    assert diffusion["independent_units"] == 3 and diffusion["evaluations"] == 9
    assert math.isclose(diffusion["metrics"]["pr_auc"]["mean"], .5)
    assert math.isclose(diffusion["metrics"]["pr_auc"]["sd"], .3)
    baseline = summary["conditions"][0]
    assert baseline["evaluations"] == 1 and baseline["metrics"]["pr_auc"]["sd"] is None


def test_budget_selection_reads_validation_scores_only():
    rows = [{"method": method, "validation_pr_auc": .4, "pr_auc": 1.0}
            for method in ("CTGAN", "TabDDPM") for _ in range(6)]
    assert validation_score({"experiments": rows}) == .4


def test_completed_run_reuse_checks_source_fingerprint(tmp_path, monkeypatch):
    import platform

    import pytest

    from termdiff import campaign
    from termdiff.data import sha256

    monkeypatch.setattr(campaign, "ROOT", tmp_path)
    raw = tmp_path / "data/raw/bank-full.csv"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"data")
    source = tmp_path / "source.py"
    source.write_bytes(b"original scientific code")
    directory = tmp_path / "run"
    (directory / "artifacts").mkdir(parents=True)
    state = {"fingerprint": {"config": {}, "python": platform.python_version(), "packages": {},
                             "dataset_sha256": sha256(raw), "source_hashes": {"source.py": sha256(source)}}, "files": {}}
    (directory / "artifacts/training-state.json").write_text(json.dumps(state))
    campaign.verify_training_inputs(directory, {})
    source.write_bytes(b"changed code")
    with pytest.raises(AssertionError, match="source changed"):
        campaign.verify_training_inputs(directory, {})


def test_inference_rejects_artifacts_outside_workspace(tmp_path, monkeypatch):
    import pytest

    from termdiff import infer

    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(infer, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["infer", "generate", "--model", "ctgan", "--rows", "1",
                                     "--artifact-dir", str(tmp_path / "outside"), "--output", str(root / "example.csv")])
    with pytest.raises(SystemExit) as error:
        infer.main()
    assert error.value.code == 2
