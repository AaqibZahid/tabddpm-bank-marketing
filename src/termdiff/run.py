"""Run authentic experiments: python -m termdiff.run --config configs/research.json."""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    ROOT,
    MixedPreprocessor,
    load_bank,
    sha256,
    split_bank,
)
from .diffusion import TabDDPM
from .evaluation import (
    classifier_encoder,
    distributions,
    fidelity,
    invalid_rate,
    normalize_generated,
    select_threshold,
    utility,
)


def ctgan_positive(model, count, seed):
    model.set_random_state(seed)
    collected = []
    drawn = 0
    while sum(map(len, collected)) < count:
        batch = model.sample(max(500, count), condition_column="y", condition_value="yes")
        collected.append(batch.loc[batch.y.eq("yes")])
        drawn += len(batch)
        if sum(map(len, collected)) < count and drawn >= max(500, count) * 100:
            raise RuntimeError("CTGAN conditional target rejection exhausted")
    return pd.concat(collected, ignore_index=True).iloc[:count].copy(), drawn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.json")
    parser.add_argument("--reuse-diffusion", action="store_true", help="Reuse a hash-verified diffusion checkpoint with matching config, data, splits and listed Python/package versions")
    parser.add_argument("--run-dir", type=Path, help="Isolated experiment directory inside the repository")
    parser.add_argument("--resume", action="store_true", help="Reuse completed training stages after strict input/hash checks")
    parser.add_argument("--validation-only", action="store_true", help="Do not transform or evaluate test records")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    smoke = "smoke_rows" in cfg
    output = ROOT / ("experiments/smoke" if smoke else "results/summaries")
    artifact = ROOT / ("artifacts/smoke" if smoke else "artifacts/research")
    if args.run_dir:
        run_dir = args.run_dir.resolve()
        if not run_dir.is_relative_to(ROOT.resolve()) or run_dir == ROOT.resolve():
            parser.error("--run-dir must be a child of the repository root")
        output, artifact = run_dir / "results", run_dir / "artifacts"
    if args.resume and not args.run_dir:
        parser.error("--resume requires --run-dir")
    if args.reuse_diffusion and args.run_dir:
        parser.error("Use --resume for isolated experiments")
    output.mkdir(parents=True, exist_ok=True)
    artifact.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg["threads"])
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    frame = load_bank()
    if smoke:
        frame = frame.sample(cfg["smoke_rows"], random_state=seed)
    train, validation, test = split_bank(frame, cfg["split_seed"])
    state_path = artifact / "training-state.json"
    state = None
    if args.run_dir:
        fingerprint = {"config": cfg, "dataset_sha256": sha256(ROOT / "data/raw/bank-full.csv"),
                       "python": platform.python_version(),
                       "packages": {p: version(p) for p in ("torch", "ctgan", "numpy", "pandas", "scikit-learn")},
                       "source_hashes": {p: sha256(ROOT / p) for p in ("src/termdiff/run.py", "src/termdiff/diffusion.py", "src/termdiff/data.py", "src/termdiff/evaluation.py")}}
        state = {"fingerprint": fingerprint, "models": {}}
        if state_path.exists():
            if not args.resume:
                raise ValueError("Isolated training state already exists; use --resume")
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if state["fingerprint"] != fingerprint:
                raise ValueError("Resume requires identical configuration, data, code and package versions")
            for name, digest in state.get("files", {}).items():
                if sha256(artifact / name) != digest:
                    raise ValueError(f"Resume artifact hash mismatch: {name}")

    def save_stage(name, info):
        if state is None:
            return
        state["models"][name] = info
        state["files"] = {p.name: sha256(p) for p in artifact.iterdir()
                          if p.name in ("tabddpm.pt", "ctgan.pkl", "generator-preprocessor.joblib")}
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(state_path)
    split_path = ROOT / ("data/processed/smoke" if smoke else "data/processed/research")
    if args.run_dir:
        split_path = run_dir / "splits"
    split_path.mkdir(parents=True, exist_ok=True)
    reuse_metadata = None
    if args.reuse_diffusion:
        previous = json.loads((output / "research.json").read_text(encoding="utf-8"))
        previous_meta = previous["metadata"]
        if previous_meta["status"] != ("smoke" if smoke else "completed"):
            raise ValueError("Diffusion reuse requires a completed matching run")
        if previous_meta["config"] != cfg or previous_meta["dataset_sha256"] != sha256(ROOT / "data/raw/bank-full.csv"):
            raise ValueError("Diffusion reuse requires identical configuration and dataset hash")
        if previous_meta["packages"] != {p: version(p) for p in previous_meta["packages"]}:
            raise ValueError("Diffusion reuse requires the original package versions")
        if previous_meta["python"] != platform.python_version():
            raise ValueError("Diffusion reuse requires the original Python version")
        manifest = json.loads((output / "artifact-manifest.json").read_text())
        for checkpoint in (artifact / "tabddpm.pt", artifact / "generator-preprocessor.joblib"):
            item = next(x for x in manifest if x["path"] == checkpoint.relative_to(ROOT).as_posix())
            if sha256(checkpoint) != item["sha256"]:
                raise ValueError(f"Checkpoint hash mismatch: {checkpoint.name}")
        reuse_metadata = {"source_run_generated_at": previous_meta["generated_at"], "source_summary_sha256": sha256(output / "research.json"), "source_manifest_sha256": sha256(output / "artifact-manifest.json"), "checkpoint_sha256": sha256(artifact / "tabddpm.pt"), "preprocessor_sha256": sha256(artifact / "generator-preprocessor.joblib"), "note": "Unchanged diffusion checkpoint reused after strict config/data/split/Python/package-version/hash checks; original measured diffusion timing retained."}
    for name, subset in (("train", train), ("validation", validation), ("test", test)):
        indices_path = split_path / f"{name}-indices.csv"
        if args.reuse_diffusion:
            if not np.array_equal(pd.read_csv(indices_path).row_index.to_numpy(), subset.index.to_numpy()):
                raise ValueError(f"Diffusion reuse split mismatch: {name}")
        else:
            pd.DataFrame({"row_index": subset.index}).to_csv(indices_path, index=False)
    if args.reuse_diffusion or (state and state.get("files")):
        preprocessor = joblib.load(artifact / "generator-preprocessor.joblib")
        if not np.array_equal(preprocessor.fitted_index, train.index.to_numpy()):
            raise ValueError("Diffusion preprocessing fitted-index mismatch")
    else:
        preprocessor = MixedPreprocessor().fit(train)
        joblib.dump(preprocessor, artifact / "generator-preprocessor.joblib")
    nums, cats = preprocessor.transform(train)
    y = train.y.eq("yes").to_numpy(dtype=np.int64)
    n_positive = int(y.sum())
    print(f"Data ready: train={len(train)}, validation={len(validation)}, test={len(test)}, positive={n_positive}", flush=True)
    if state and "tabddpm" in state["models"]:
        model = TabDDPM.load(artifact / "tabddpm.pt")
        diffusion_info = state["models"]["tabddpm"]
        print("Resumed verified diffusion training stage", flush=True)
    elif args.reuse_diffusion:
        model = TabDDPM.load(artifact / "tabddpm.pt")
        old = previous["generators"]["tabddpm"]
        diffusion_info = {"seconds": old["training_seconds"], "steps": old["steps"], "history": old["history"]}
        print("Reusing unchanged, hash-verified diffusion checkpoint", flush=True)
    else:
        diffusion_config = cfg["diffusion"].copy()
        model = TabDDPM(len(NUMERIC), preprocessor.cardinalities,
                        timesteps=diffusion_config.pop("timesteps"), hidden=diffusion_config.pop("hidden"))
        diffusion_info = model.fit(nums, cats, y, seed=seed, **diffusion_config)
        model.save(artifact / "tabddpm.pt")
        save_stage("tabddpm", diffusion_info)
    restored = TabDDPM.load(artifact / "tabddpm.pt")
    assert all(torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items())
    print("Diffusion checkpoint verified", flush=True)
    ct_cfg = cfg["ctgan"]
    if state and "ctgan" in state["models"]:
        ctgan = CTGAN.load(artifact / "ctgan.pkl")
        ctgan_seconds = state["models"]["ctgan"]["seconds"]
        print("Resumed verified CTGAN training stage", flush=True)
    else:
        ctgan = CTGAN(epochs=ct_cfg["epochs"], batch_size=ct_cfg["batch_size"],
                      generator_dim=tuple(ct_cfg["generator_dim"]), discriminator_dim=tuple(ct_cfg["discriminator_dim"]),
                      enable_gpu=False, verbose=True, pac=10)
        ctgan.set_random_state(seed)
        start = time.perf_counter()
        # rdt swaps NumPy's global RNG state, so column transforms must not share threads.
        with joblib.parallel_config(backend="sequential"):
            ctgan.fit(train.reset_index(drop=True), discrete_columns=CATEGORICAL + ["y"])
        ctgan_seconds = time.perf_counter() - start
        ctgan.save(artifact / "ctgan.pkl")
        save_stage("ctgan", {"seconds": ctgan_seconds})
    restored_ctgan = CTGAN.load(artifact / "ctgan.pkl")
    assert len(restored_ctgan.sample(2)) == 2
    print(f"CTGAN checkpoint verified ({ctgan_seconds:.1f}s)", flush=True)
    encoder = classifier_encoder(train)
    x_train = encoder.transform(train)
    x_validation = encoder.transform(validation)
    x_evaluation = x_validation if args.validation_only else encoder.transform(test)
    y_validation = validation.y.eq("yes").to_numpy()
    y_evaluation = y_validation if args.validation_only else test.y.eq("yes").to_numpy()
    classifier_seed = cfg.get("classifier_seed", seed)
    classifier_cfg = cfg["classifier"].copy()
    candidates = classifier_cfg.pop("l2_candidates")
    selected_l2, selected_ap = None, -1
    for l2 in candidates:
        clf = HistGradientBoostingClassifier(**classifier_cfg, l2_regularization=l2, random_state=classifier_seed, early_stopping=False)
        clf.fit(x_train, y)
        score = utility(y_validation, clf.predict_proba(x_validation)[:, 1], 0.5)["pr_auc"]
        if score > selected_ap:
            selected_l2, selected_ap = l2, score
    classifier_cfg.update(l2_regularization=selected_l2, early_stopping=False, random_state=classifier_seed)
    experiments, synths, generator_info = [], {}, {}
    methods = [("Real only", 0)] + [(method, ratio) for method in ("Random oversampling", "CTGAN", "TabDDPM") for ratio in cfg["ratios"]]
    for sampling_seed in cfg["sampling_seeds"]:
        samples = {}
        for key in ("tabddpm", "ctgan"):
            start = time.perf_counter()
            drawn = n_positive
            if key == "tabddpm":
                sn, sc = model.sample(n_positive, label=1, seed=sampling_seed)
                raw = preprocessor.inverse(sn, sc).assign(y="yes")
            else:
                raw, drawn = ctgan_positive(ctgan, n_positive, sampling_seed)
            raw_invalid = invalid_rate(raw, train)
            samples[key] = normalize_generated(raw, train)
            elapsed = time.perf_counter() - start
            if sampling_seed == cfg["sampling_seeds"][0]:
                synths[key] = samples[key]
                generator_info[key] = {"training_seconds": diffusion_info["seconds"] if key == "tabddpm" else ctgan_seconds,
                                       "sampling_seconds": elapsed, "sample_count": n_positive, "raw_draws": drawn,
                                       "fidelity": fidelity(train, validation if args.validation_only else test, samples[key], raw_invalid)}
                if key == "tabddpm":
                    generator_info[key].update(steps=cfg["diffusion"]["steps"], timesteps=cfg["diffusion"]["timesteps"], history=diffusion_info["history"])
                else:
                    generator_info[key]["epochs"] = ct_cfg["epochs"]
                    generator_info[key]["history"] = ctgan.loss_values.to_dict("records")
                samples[key].to_csv(artifact / f"{key}-synthetic.csv", index=False)
                samples[key].head(200).to_csv(output / f"{key}-examples.csv", index=False)
        for method, ratio in methods:
            if method == "Real only" and sampling_seed != cfg["sampling_seeds"][0]:
                continue
            count = round(n_positive * ratio)
            if method == "Real only":
                augmented = train
            elif method == "Random oversampling":
                augmented = pd.concat([train, train.loc[train.y.eq("yes")].sample(count, replace=True, random_state=sampling_seed)])
            else:
                augmented = pd.concat([train, samples[method.lower()].iloc[:count]])
            clf = HistGradientBoostingClassifier(**classifier_cfg)
            start = time.perf_counter()
            clf.fit(encoder.transform(augmented), augmented.y.eq("yes"))
            elapsed = time.perf_counter() - start
            val_scores = clf.predict_proba(x_validation)[:, 1]
            threshold = select_threshold(y_validation, val_scores)
            scores = clf.predict_proba(x_evaluation)[:, 1]
            metrics = utility(y_evaluation, scores, threshold)
            entry = {"method": method, "ratio": ratio, "seed": sampling_seed, "synthetic_rows": count,
                     **metrics, "threshold": threshold, "train_seconds": elapsed,
                     "validation_pr_auc": utility(y_validation, val_scores, threshold)["pr_auc"]}
            experiments.append(entry)
            print(f"Evaluation {entry}", flush=True)
            if sampling_seed == cfg["sampling_seeds"][0]:
                joblib.dump({"classifier": clf, "encoder": encoder, "threshold": threshold, "features": FEATURES}, artifact / f"classifier-{method.lower().replace(' ', '-')}-{ratio}.joblib")
    limitations = [
        "CPU-budget research adaptation: one generator training seed; three sampling seeds quantify sampling variability, not independent training variability.",
        f"{cfg['diffusion']['timesteps']} diffusion timesteps and {cfg['diffusion']['steps']} optimization steps; CTGAN {ct_cfg['epochs']} epochs. Limited-budget adaptation, not the paper's tuned benchmark.",
        "Ratios 0.5 and 1.0 add 50% and 100% of the original training minority count; they do not balance the classes.",
        "Classifier PR-AUC is average precision. Thresholds maximize validation F1 independently for each augmentation condition; the held-out test is evaluation only.",
        "Integer rounding and training-range projection are applied to generated rows; pre-projection invalid rates are reported separately.",
        "Nearest-neighbour and exact-match diagnostics do not provide differential privacy or prove anonymity.",
        "Random stratification may overestimate temporal generalization; repeated contacts cannot be grouped because client identifiers are unavailable.",
        "Historical Portuguese marketing data is not representative of present-day banking or a basis for automated financial decisions.",
        "Synthetic data can retain bias or disclose training information; public example downloads are research demonstrations, not customer records for operational use.",
        "Public website uses precomputed authentic outputs. Model inference runs separately in the local Python environment.",
    ]
    if smoke:
        limitations.insert(0, "SMOKE TEST ONLY: subset and short training; not research results.")
    metadata = {"status": "smoke" if smoke else "validation-only" if args.validation_only else "completed", "generated_at": datetime.now(UTC).isoformat(),
                "evaluation_partition": "validation" if args.validation_only else "test",
                "run_id": cfg.get("run_id", "cpu-research-v1" if not smoke else "cpu-smoke"), "seed": seed, "split_seed": cfg["split_seed"], "device": "cpu",
                "generator_training_seeds": [seed], "sampling_seeds": cfg["sampling_seeds"],
                "classifier": {"name": "HistGradientBoostingClassifier", "parameters": classifier_cfg, "selection": "L2 selected on real-only validation average precision; shared across all methods"},
                "python": platform.python_version(), "packages": {p: version(p) for p in ("torch", "ctgan", "numpy", "pandas", "scikit-learn")},
                "ctgan_transform_backend": "sequential", "diffusion_checkpoint_reuse": reuse_metadata,
                "source_hashes": {p: sha256(ROOT / p) for p in ("uv.lock", "src/termdiff/diffusion.py", "src/termdiff/data.py")},
                "config": cfg, "dataset_sha256": sha256(ROOT / "data/raw/bank-full.csv"), "limitations": limitations}
    summary = {"metadata": metadata,
               "dataset": {"name": "bank-full.csv", "rows": len(frame), "features": len(FEATURES), "removed": ["duration"],
                           "splits": {name: {"rows": len(subset), "positive": int(subset.y.eq("yes").sum()), "negative": int(subset.y.eq("no").sum())} for name, subset in (("train", train), ("validation", validation), ("test", test))}},
               "experiments": experiments, "generators": generator_info,
               "distributions": distributions(train, synths),
               "correlations": {"features": NUMERIC, **{name: subset[NUMERIC].corr().fillna(0).to_numpy().tolist() for name, subset in {"real": train.loc[train.y.eq("yes")], **synths}.items()}},
               "records": {name: subset.head(50).to_dict(orient="records") for name, subset in {"real": train.loc[train.y.eq("yes")], **synths}.items()},
               "limitations": limitations,
               "references": [{"title": "TabDDPM (ICML 2023)", "url": "https://proceedings.mlr.press/v202/kotelnikov23a.html"},
                              {"title": "Official TabDDPM implementation", "url": "https://github.com/yandex-research/tab-ddpm"},
                              {"title": "CTGAN (NeurIPS 2019)", "url": "https://github.com/sdv-dev/CTGAN"},
                              {"title": "UCI Bank Marketing", "url": "https://archive.ics.uci.edu/dataset/222/bank+marketing"}]}
    (output / "research.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    pd.DataFrame(experiments).to_csv(output / "metrics.csv", index=False)
    manifest = [{"path": str(p.relative_to(ROOT)).replace('\\', '/'), "bytes": p.stat().st_size, "sha256": sha256(p)} for p in sorted(artifact.glob("*")) if p.is_file()]
    (output / "artifact-manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Completed: {output / 'research.json'}", flush=True)


if __name__ == "__main__":
    main()
