"""Verify each selected generator pair and saved classifier without refitting."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from termdiff.campaign import verify_training_inputs
from termdiff.data import sha256
from termdiff.infer import main

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
study = json.loads((ROOT / "results/summaries/extension.json").read_text(encoding="utf-8"))
assert study["metadata"]["status"] == "completed"
output = ROOT / "artifacts/verification/extension"
output.mkdir(parents=True, exist_ok=True)
classifiers = 0
sources = []
for source in study["metadata"]["sources"]:
    path = ROOT / source["path"]
    assert sha256(path) == source["sha256"]
    original = path == ROOT / "results/summaries/research.json"
    directory = ROOT / "artifacts/research" if original else path.parent.parent / "artifacts"
    summary = json.loads(path.read_text(encoding="utf-8"))
    if not original:
        verify_training_inputs(path.parent.parent, summary["metadata"]["config"])
    manifest = json.loads((path.parent / "artifact-manifest.json").read_text())
    for item in manifest:
        artifact = ROOT / item["path"]
        assert artifact.stat().st_size == item["bytes"] and sha256(artifact) == item["sha256"]
    for model in ("tabddpm", "ctgan"):
        generated = []
        for repeat in (1, 2):
            destination = output / f"seed-{source['training_seed']}-{model}-{repeat}.csv"
            sys.argv = ["infer", "generate", "--artifact-dir", str(directory), "--model", model,
                        "--rows", "1", "--seed", "123", "--output", str(destination)]
            main()
            generated.append(destination)
        assert generated[0].read_bytes() == generated[1].read_bytes()
        records = pd.read_csv(generated[0])
        assert len(records) == 1 and records.y.eq("yes").all() and "duration" not in records
    records = pd.read_csv(output / f"seed-{source['training_seed']}-tabddpm-1.csv")
    checkpoints = sorted(directory.glob("classifier-*.joblib"))
    assert len(checkpoints) == 7
    for checkpoint in checkpoints:
        bundle = joblib.load(checkpoint)
        assert bundle["classifier"].get_params()["random_state"] == 42
        scores = bundle["classifier"].predict_proba(bundle["encoder"].transform(records[bundle["features"]]))[:, 1]
        assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        classifiers += 1
    sources.append({"training_seed": source["training_seed"], "generator_pairs_verified": 1})
report = {"status": "passed", "selected_budget": study["metadata"]["selected_budget"],
          "sources": sources, "generator_checkpoints_loaded": 6, "classifiers_loaded": classifiers,
          "one_row_ctgan_cli": True, "deterministic_generation": True, "artifact_hashes": True}
(ROOT / "results/summaries/extension-model-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
