"""Run a short terminal demonstration using verified, already trained models."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from datetime import UTC, datetime

from .data import ROOT
from .lab import GeneratorService


def comparison(summary):
    """Summarize authentic original experiments against their real-only reference."""
    experiments = summary["experiments"]
    baseline = next(row["pr_auc"] for row in experiments if row["method"] == "Real only")
    rows = []
    for method in ("Real only", "Random oversampling", "CTGAN", "TabDDPM"):
        for ratio in ((0,) if method == "Real only" else (0.5, 1.0)):
            selected = [row for row in experiments if row["method"] == method and row["ratio"] == ratio]
            if not selected:
                raise ValueError(f"Missing original experiment: {method}, ratio {ratio}")
            values = {key: statistics.mean(row[key] for row in selected)
                      for key in ("pr_auc", "precision", "recall", "f1")}
            rows.append({"method": method, "ratio": ratio, **values,
                         "ap_change_vs_real_only": values["pr_auc"] - baseline})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5, help="Fresh records per generator (1–100)")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--profile", default="original", help="original, or a restored extension profile")
    args = parser.parse_args(argv)
    if not 1 <= args.rows <= 100 or not 0 <= args.seed <= 2147483647:
        parser.error("Use 1–100 rows and a seed from 0 to 2147483647.")
    print("TermDiff: real saved-model execution; no training is started.", flush=True)
    print("Checking checkpoint hashes...", flush=True)
    try:
        service = GeneratorService(ROOT)
        if args.profile not in service.profiles:
            parser.error(f"Unavailable profile. Choose from: {', '.join(service.profiles)}")
        original = json.loads((ROOT / "results/summaries/research.json").read_text(encoding="utf-8"))
        if original["metadata"]["status"] != "completed":
            raise ValueError("The original research evidence is not completed.")
        scores = comparison(original)
        print("\nBEFORE / AFTER: original held-out real test results (saved evidence)")
        print(f"{'Training data':23} {'Added':>6} {'AP':>8} {'Change':>8} {'Prec.':>8} {'Recall':>8} {'F1':>8}")
        for row in scores:
            print(f"{row['method']:23} {row['ratio']:6.0%} {row['pr_auc']:8.4f} "
                  f"{row['ap_change_vs_real_only']:+8.4f} {row['precision']:8.4f} "
                  f"{row['recall']:8.4f} {row['f1']:8.4f}")
        extension_path = ROOT / "results/summaries/extension.json"
        if extension_path.exists():
            extension = json.loads(extension_path.read_text(encoding="utf-8"))
            if extension["metadata"].get("status") != "completed":
                raise ValueError("The extension evidence is incomplete.")
            print("\nTHREE-TRAINING-SEED EXTENSION (saved exploratory evidence)")
            for condition in extension["conditions"]:
                if condition["method"] in ("TabDDPM", "CTGAN"):
                    metric = condition["metrics"]["pr_auc"]
                    print(f"{condition['method']:8} +{condition['ratio']:.0%}: "
                          f"AP {metric['mean']:.4f}, SD across three training-seed means {metric['sd']:.4f}")
            print("Sampling draws are nested within training seeds; one split, no significance claim.")
        split_path = ROOT / "results/summaries/split-study.json"
        if split_path.exists():
            splits = json.loads(split_path.read_text(encoding="utf-8"))
            if splits["metadata"].get("status") != "completed":
                raise ValueError("The split-study evidence is incomplete.")
            print("\nTHREE DATA SPLITS (saved exploratory evidence; fresh generators per split)")
            for condition in splits["conditions"]:
                metric = condition["metrics"]["pr_auc"]
                print(f"{condition['method']:23} +{condition['ratio']:.0%}: mean AP {metric['mean']:.4f}, split SD {metric['sd']:.4f}")
            print("Average sampling draws within each split first. Random partitions overlap.")
        tuning_path = ROOT / "results/summaries/generator-tuning.json"
        if tuning_path.exists():
            tuning = json.loads(tuning_path.read_text(encoding="utf-8"))
            if tuning["metadata"].get("status") != "completed":
                raise ValueError("The individual-budget evidence is incomplete.")
            print("\nINDIVIDUAL GENERATOR BUDGETS (validation-selected; original split)")
            for condition in tuning["conditions"]:
                print(f"{condition['method']:8} {condition['budget']:4} budget, +{condition['ratio']:.0%}: "
                      f"AP {condition['metrics']['pr_auc']['mean']:.4f}, change from real-only {condition['delta_pr_auc_vs_real']:+.4f}")
        print("\nAdditional weighting, calibration and constraint checks: docs/research-improvements.md")
        print("\nFRESH GENERATION: new records from saved weights, then separate classifier scores")
        destination = ROOT / "artifacts/demo"
        destination.mkdir(parents=True, exist_ok=True)
        report = {"status": "passed", "verified_at": datetime.now(UTC).isoformat(),
                  "mode": "actual saved-model generation and classifier inference",
                  "training_started": False, "profile": args.profile, "seed": args.seed,
                  "original_comparison": scores, "models": {}}
        for model in ("tabddpm", "ctgan"):
            print(f"\nRunning {model.upper()} ({args.rows} rows, seed {args.seed})...", flush=True)
            started = time.perf_counter()
            result = service.generate(model=model, rows=args.rows, seed=args.seed, profile=args.profile)
            path = destination / f"{model}-{args.profile}-seed{args.seed}.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=result["columns"])
                writer.writeheader()
                writer.writerows(result["records"])
            print(f"{'Age':>4} {'Occupation':18} {'Balance':>9} {'Condition':>10} {'Score':>8} {'Prediction':>11}")
            for row in result["records"]:
                print(f"{row['age']:4} {row['job']:18} {row['balance']:9} {row['y']:>10} "
                      f"{row['subscription_probability']:8.3f} {row['predicted_subscription']:>11}")
            print(f"Generation {result['generation_seconds']:.2f}s; scoring {result['prediction_seconds']:.2f}s.")
            print(f"CSV with every field: {path}")
            report["models"][model] = {"rows": len(result["records"]), "csv": str(path.relative_to(ROOT)),
                                       "generation_seconds": result["generation_seconds"],
                                       "prediction_seconds": result["prediction_seconds"],
                                       "request_seconds": time.perf_counter() - started}
        print("\ny=yes is the requested generation condition, not a verified customer outcome.")
        print("Classifier scores are separate; decisions use a validation-selected threshold, not necessarily 50%.")
        print("A few generated rows demonstrate inference, not prediction improvement or anonymity.")
        report_path = ROOT / "results/summaries/terminal-demo-check.json"
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nDemo completed. Verification record: {report_path}")
        return report
    except (FileNotFoundError, ValueError, KeyError) as error:
        parser.exit(1, f"Cannot run the demo: {error}\nSee docs/terminal-demo.md for setup and checkpoint restoration.\n")


if __name__ == "__main__":
    main()
