"""Offline generation or classifier inference from trusted local checkpoints."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from ctgan import CTGAN

from .data import ROOT
from .diffusion import TabDDPM
from .run import ctgan_positive


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("generate")
    generate.add_argument("--model", choices=["tabddpm", "ctgan"], required=True)
    generate.add_argument("--rows", type=int, default=100)
    generate.add_argument("--seed", type=int, default=123)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts/research",
                          help="Trusted generator/preprocessor directory inside the project")
    predict = sub.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts/research/classifier-real-only-0.joblib")
    args = parser.parse_args()
    root = ROOT.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root):
        parser.error("Outputs must stay inside the repository root")
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.command == "generate":
        artifact = args.artifact_dir.resolve()
        if not artifact.is_relative_to(root):
            parser.error("--artifact-dir must stay inside the repository root")
        if not 1 <= args.rows <= 100000:
            parser.error("--rows must be between 1 and 100000")
        if args.model == "tabddpm":
            model = TabDDPM.load(artifact / "tabddpm.pt")
            preprocessor = joblib.load(artifact / "generator-preprocessor.joblib")
            nums, cats = model.sample(args.rows, 1, args.seed)
            result = preprocessor.inverse(nums, cats).assign(y="yes")
        else:
            model = CTGAN.load(artifact / "ctgan.pkl")
            result, _ = ctgan_positive(model, args.rows, args.seed)
            preprocessor = joblib.load(artifact / "generator-preprocessor.joblib")
            for feature, (low, high) in preprocessor.bounds.items():
                result[feature] = np.rint(result[feature]).clip(low, high).astype(int)
            result.loc[result.pdays.lt(0), "pdays"] = -1
        result.to_csv(output, index=False)
    else:
        bundle = joblib.load(args.checkpoint)
        records = pd.read_csv(args.input)
        required = bundle["features"]
        if not set(required).issubset(records.columns):
            parser.error(f"Required features: {required}")
        probabilities = bundle["classifier"].predict_proba(bundle["encoder"].transform(records[required]))[:, 1]
        records["subscription_probability"] = probabilities
        records["predicted_subscription"] = probabilities >= bundle["threshold"]
        records.to_csv(output, index=False)
    print(output)


if __name__ == "__main__":
    main()
