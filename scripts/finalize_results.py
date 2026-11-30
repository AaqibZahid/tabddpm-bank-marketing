"""Finish the current run's report and diagnostics without refitting any model."""
import csv
import json
import statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
path = root / "results/summaries/research.json"
data = json.loads(path.read_text(encoding="utf-8"))
assert data["metadata"]["status"] == "completed"
assert data["metadata"].get("ctgan_transform_backend") == "sequential", "Only the corrected sequential-CTGAN run may be finalized"
for name in ("tabddpm", "ctgan"):
    with (root / f"artifacts/research/{name}-synthetic.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == data["generators"][name]["sample_count"]
    assert all(row["y"] == "yes" for row in rows)
    violation = sum((float(r["pdays"]) == -1) != (float(r["previous"]) == 0) for r in rows) / len(rows)
    stored = data["generators"][name]["fidelity"].get("semantic_contact_violation_rate")
    assert stored is None or abs(stored - violation) < 1e-12
    data["generators"][name]["fidelity"]["semantic_contact_violation_rate"] = violation
data["metadata"]["postprocessing_audits"] = [{
    "name": "contact_history_consistency",
    "constraint": "(pdays == -1) iff (previous == 0)",
    "source": "artifacts/research/{tabddpm,ctgan}-synthetic.csv from the completed primary-seed run",
    "records_modified": False,
    "note": "Diagnostic appended from original saved samples after training; no model refit or record repair."
}]
semantic_note = "Decoded synthetic records can violate the empirical contact-history constraint (pdays=-1 iff previous=0); this is reported separately from marginal-domain validity and is not silently repaired."
if semantic_note not in data["limitations"]:
    data["limitations"].append(semantic_note)
    data["metadata"]["limitations"].append(semantic_note)
path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")

lines = [
    "# TermDiff: Class-Conditional Diffusion for Bank Marketing Data",
    "## Abstract", "",
    "This project adapts TabDDPM's mixed Gaussian/multinomial diffusion to generate bank-marketing records conditioned on term-deposit subscription. We compare real-only training, random oversampling, CTGAN and a compact class-conditional TabDDPM adaptation on the original 45,211-row UCI Bank Marketing dataset. Call duration is excluded. Fixed stratified 70/15/15 splits, training-only preprocessing, matched minority augmentation and validation-only classifier selection protect the evaluation boundary. These are real CPU-trained models and measured held-out results, under a limited training budget.",
    "", "## Research question and contribution", "",
    "Can TabDDPM-generated minority-class records improve subscription prediction relative to CTGAN and random oversampling? TermDiff contributes an explicit sentinel-aware data pipeline, a compact implementation of the paper's mixed diffusion logic, matched augmentation experiments, transparent validity/privacy diagnostics, and an interactive research demonstration. It does not introduce a new generative architecture or claim to reproduce the full paper benchmark.",
    "", "## Experimental design", "",
    "The source is bank-full.csv from the UCI archive. Removing duration leaves 15 predictors. Unknown categories remain categories; negative balances are valid; pdays=-1 indicates no previous contact. Six numeric features use train-fitted Gaussian quantiles; nine source categorical features plus an internal contact-state indicator use multinomial diffusion. Numerical decoding rounds to integers. The target enters the denoiser through a binary embedding. CTGAN trains on the same real training rows and conditions on y=yes, with target rejection rather than relabeling. Both generators retain the original training split as their only fitting data.",
    "", f"Split counts: {data['dataset']['splits']}. Dataset SHA-256: `{data['metadata']['dataset_sha256']}`.",
    "", "The generative budgets are 2,500 TabDDPM optimizer steps with 100 cosine diffusion timesteps and a 128-wide MLP, and 30 CTGAN epochs with 128-wide generator/discriminator layers. These budgets were specified before viewing test results. There is one generator training seed and three sampling seeds, 42–44. Each pool supplies 1,851 or 3,702 added positive records for 50% or 100% ratios. Random oversampling uses exactly the same quantities. This augments the minority class without fully balancing it.",
    "", f"The fixed downstream estimator is HistGradientBoostingClassifier with shared parameters `{data['metadata']['classifier']['parameters']}`. L2 is selected once using real-only validation average precision. Each condition's threshold is selected using its own validation F1. PR-AUC below means average precision. The held-out test has no role in generator fitting, hyperparameter selection or threshold selection.",
    "", "## Held-out utility", "",
    "Metrics are mean ± sample standard deviation across three sampling/oversampling seeds. The real-only condition is deterministic under the fixed seed and is evaluated once. These standard deviations quantify sampling variation, not generator-training uncertainty or population confidence intervals.",
    "", "| Training condition | Added minority ratio | Precision | Recall | F1 | PR-AUC (AP) |", "|---|---:|---:|---:|---:|---:|"
]
groups = []
for method, ratio in [("Real only", 0)] + [(m, r) for m in ("Random oversampling", "CTGAN", "TabDDPM") for r in (.5, 1.)]:
    rows = [r for r in data["experiments"] if r["method"] == method and r["ratio"] == ratio]
    groups.append((method, ratio, rows))
    cells = []
    for metric in ("precision", "recall", "f1", "pr_auc"):
        vals = [r[metric] for r in rows]
        cells.append(f"{statistics.mean(vals):.4f}" + (f" ± {statistics.stdev(vals):.4f}" if len(vals)>1 else ""))
    lines.append(f"| {method} | {int(ratio*100)}% | " + " | ".join(cells) + " |")
baseline = next(r["pr_auc"] for r in data["experiments"] if r["method"] == "Real only")
lines += ["", "![Measured held-out utility](../results/summaries/utility.png)", "", "### Interpretation", ""]
for ratio in (.5, 1.):
    ap = {method: statistics.mean(r["pr_auc"] for r in data["experiments"] if r["method"] == method and r["ratio"] == ratio) for method in ("Random oversampling", "CTGAN", "TabDDPM")}
    delta = ap["TabDDPM"] - baseline
    lines.append(f"At {int(ratio*100)}% augmentation, mean TabDDPM average precision is {ap['TabDDPM']:.4f}, a {delta:+.4f} absolute difference from real-only ({baseline:.4f}); CTGAN is {ap['CTGAN']:.4f} and random oversampling is {ap['Random oversampling']:.4f}. This is a descriptive comparison under the fixed split and budget, not evidence of statistical significance.")
    lines.append("")
ddpm_means = [statistics.mean(r["pr_auc"] for r in data["experiments"] if r["method"] == "TabDDPM" and r["ratio"] == ratio) for ratio in (.5, 1.)]
if all(v <= baseline for v in ddpm_means):
    lines.append("Under this configuration, the experiment does not support an average-precision improvement from TabDDPM augmentation over real-only training. A negative result is useful: visually plausible or marginally similar records do not guarantee better predictive utility. Further work would require additional independent training seeds, validation-designed budget comparisons and temporal validation, rather than choosing settings using the test scores.")
else:
    lines.append("At least one TabDDPM augmentation condition exceeds the real-only average precision descriptively. The limited number of seeds, shared test set and single generator fit prevent a general superiority claim. Confirmatory work would require independent training seeds and a prespecified statistical comparison.")
lines += ["", "## Fidelity, semantic consistency and privacy", "",
          "Fidelity uses the primary sampling seed (42), while utility aggregates three draws. It compares generated positive rows against real positive training rows. KS summarizes numerical marginals, total variation summarizes categorical marginals, and correlation MAE uses off-diagonal numerical Pearson coefficients. Lower values indicate closer empirical agreement, not equivalence. Raw invalidity is measured after model-specific decoding (TabDDPM inverse quantiles already round) and before shared normalize_generated domain projection; final invalidity follows that shared projection. These are not invalidity rates of neural latent outputs. Contact-history inconsistency is separate: the source has zero violations of pdays=-1 iff previous=0, while synthetic rows are not silently repaired.", "",
          "| Generator | Mean numeric KS | Mean categorical TV | Correlation MAE | Raw invalid rows | Final invalid rows | Contact-history inconsistency | Exact training matches |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
for name in ("ctgan", "tabddpm"):
    f = data["generators"][name]["fidelity"]
    lines.append(f"| {name} | {f['mean_ks']:.4f} | {f['mean_categorical_tv']:.4f} | {f['correlation_mae']:.4f} | {f['raw_invalid_value_rate']:.2%} | {f['invalid_value_rate']:.2%} | {f['semantic_contact_violation_rate']:.2%} | {f['exact_train_match_count']} / 3,702 |")
lines += ["", "Nearest-neighbour diagnostics use 500 generated queries and up to 500 held-out-positive queries against 3,702 training-positive reference rows, with averaged train-range numerical differences and categorical mismatch. Exact-match checks compare all 15 features against all training rows. These are memorization indicators, not differential privacy or membership-inference guarantees.", ""]
for name in ("ctgan", "tabddpm"):
    nn = data["generators"][name]["fidelity"]["nearest_neighbor"]
    lines.append(f"- {name}: median synthetic-to-training distance {nn['synthetic_to_train_median']:.6f}; held-out-positive-to-training median {nn['holdout_to_train_median']:.6f}; synthetic 5th percentile {nn['synthetic_to_train_p05']:.6f}.")
lines += ["", "Domain projection and limited feature diagnostics can conceal distributional problems. Semantic inconsistencies demonstrate why zero marginal-domain invalidity is not sufficient evidence of realistic joint records. There is no claim of anonymity, fairness, causal validity or readiness for banking decisions.", "", "## Runtime and artifacts", ""]
for name in ("ctgan", "tabddpm"):
    g = data["generators"][name]
    lines.append(f"- {name}: training {g['training_seconds']:.2f} seconds; primary 3,702-row positive pool generation {g['sampling_seconds']:.2f} seconds; raw generator draws {g['raw_draws']:,}.")
lines += ["", f"Environment: Python {data['metadata']['python']}, CPU, packages `{data['metadata']['packages']}`. Numeric floating-point kernels can vary across platforms even with fixed seeds. Exact dependency resolution is in uv.lock; measured run configuration and versions are embedded in research.json.",
          "", "Checkpoints reside under `artifacts/research`. The diffusion checkpoint is reloaded with weights-only loading and exact state equality; CTGAN is reloaded and sampled. Classifiers and preprocessing are saved alongside the generators. `results/summaries/artifact-manifest.json` records byte sizes and SHA-256 hashes. Checkpoints and bulk data are deliberately ignored by Git; regenerate with the documented command and verify hashes for this saved run. Never load untrusted pickle/joblib checkpoints.",
          "", "## Responsible-AI and limitations", "",
          "The dataset is historical and geographically specific; a random row split cannot establish future-period or cross-bank generalization. Customer identifiers are unavailable, so repeated contacts cannot be grouped. Marketing labels reflect historical selection and outreach, not an unbiased measure of customer preferences. Age, occupation, education and marital status can carry social bias. Conditioning and oversampling can amplify these patterns; this project has not performed a subgroup fairness audit, assessed consent, or evaluated operational harms.",
          "", "Synthetic records are not automatically anonymous. Exact-match absence and neighbour distances do not establish resistance to membership inference, attribute disclosure or extraction. Unknown categories and structural sentinel values are retained honestly. Generated records should be used as inspectable research artifacts, not as real customer profiles, evidence about an individual, or inputs for credit/financial decisions.",
          "", "The public research website serves precomputed measured results and explicitly labelled synthetic examples. It has no public model-training endpoint and does not simulate live inference. Real model generation and classifier inference run through the local Python CLI. This keeps the university demonstration independent of laptop availability, service startup and GPU access.", ""]
lines += [f"- {item}" for item in data["limitations"]]
lines += ["", "## Reproducibility and references", "", "Follow [research-methodology.md](research-methodology.md) for exact preprocessing, experiment commands and metric definitions. See [research-attribution.md](research-attribution.md) for reused versus original work and licensing, including CTGAN's BUSL-1.1 restriction. Run `uv run pytest` for the meaningful automated checks; the smoke run is separate and is never used as research evidence.", ""]
lines += [f"- [{reference['title']}]({reference['url']})" for reference in data["references"]]
(root / "results/summaries/report-draft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(json.dumps({"experiments": len(data["experiments"]), "baseline_ap": baseline, "generator_diagnostics": data["generators"]}, indent=2))
