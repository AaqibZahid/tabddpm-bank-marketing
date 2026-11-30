"""Verify persisted weights, real CLI sampling and every saved classifier."""
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from termdiff.infer import main

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)
artifacts = ROOT / "artifacts/research"
output = ROOT / "artifacts/verification"
output.mkdir(parents=True, exist_ok=True)
manifest = json.loads((ROOT / "results/summaries/artifact-manifest.json").read_text())
for item in manifest:
    path = ROOT / item["path"]
    assert path.stat().st_size == item["bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"]
for model in ("tabddpm", "ctgan"):
    count = 1 if model == "ctgan" else 16
    for repeat in (1, 2):
        sys.argv = ["infer", "generate", "--model", model, "--rows", str(count), "--seed", "123",
                    "--output", str(output / f"{model}-{repeat}.csv")]
        main()
    first = output / f"{model}-1.csv"
    assert first.read_bytes() == (output / f"{model}-2.csv").read_bytes()
    frame = pd.read_csv(first)
    assert len(frame) == count and frame.y.eq("yes").all() and "duration" not in frame
sys.argv = ["infer", "predict", "--input", str(output / "tabddpm-1.csv"),
            "--output", str(output / "predictions.csv")]
main()
predictions = pd.read_csv(output / "predictions.csv")
assert predictions.subscription_probability.between(0, 1).all()
classifiers = sorted(artifacts.glob("classifier-*.joblib"))
assert len(classifiers) == 7
for path in classifiers:
    bundle = joblib.load(path)
    probabilities = bundle["classifier"].predict_proba(bundle["encoder"].transform(predictions[bundle["features"]]))
    assert np.isfinite(probabilities).all() and np.allclose(probabilities.sum(axis=1), 1)
report = {"status": "passed", "verified_artifacts": len(manifest), "classifiers_loaded": len(classifiers),
          "cli_generation": ["tabddpm", "ctgan"], "same_seed_csv_identity": True, "cli_prediction": True}
(ROOT / "results/summaries/model-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
