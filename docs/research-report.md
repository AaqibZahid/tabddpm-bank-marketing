# TermDiff: Class-Conditional Diffusion for Bank Marketing Data



## Abstract

This project adapts TabDDPM's mixed Gaussian/multinomial diffusion to generate bank-marketing records conditioned on term-deposit subscription. We compare real-only training, random oversampling, CTGAN and a compact class-conditional TabDDPM adaptation on the original 45,211-row UCI Bank Marketing dataset. Call duration is excluded. Fixed stratified 70/15/15 splits, training-only preprocessing, matched minority augmentation and validation-only classifier selection protect the evaluation boundary. These are real CPU-trained models and measured held-out results, under a limited training budget.

## Research question and contribution

Can TabDDPM-generated minority-class records improve subscription prediction relative to CTGAN and random oversampling? TermDiff contributes an explicit sentinel-aware data pipeline, a compact implementation of the paper's mixed diffusion logic, matched augmentation experiments, transparent validity/privacy diagnostics, and an interactive research demonstration. It does not introduce a new generative architecture or claim to reproduce the full paper benchmark.

## Experimental design

The source is bank-full.csv from the UCI archive. Removing duration leaves 15 predictors. Unknown categories remain categories; negative balances are valid; pdays=-1 indicates no previous contact. Six numeric features use train-fitted Gaussian quantiles; nine source categorical features plus an internal contact-state indicator use multinomial diffusion. Numerical decoding rounds to integers. The target enters the denoiser through a binary embedding. CTGAN trains on the same real training rows and conditions on y=yes, with target rejection rather than relabeling. Both generators retain the original training split as their only fitting data.

Split counts: {'train': {'rows': 31647, 'positive': 3702, 'negative': 27945}, 'validation': {'rows': 6782, 'positive': 794, 'negative': 5988}, 'test': {'rows': 6782, 'positive': 793, 'negative': 5989}}. Dataset SHA-256: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`.

The generative budgets are 2,500 TabDDPM optimizer steps with 100 cosine diffusion timesteps and a 128-wide MLP, and 30 CTGAN epochs with 128-wide generator/discriminator layers. These budgets were specified before viewing test results. There is one generator training seed and three sampling seeds, 42–44. Each pool supplies 1,851 or 3,702 added positive records for 50% or 100% ratios. Random oversampling uses exactly the same quantities. This augments the minority class without fully balancing it.

The fixed downstream estimator is HistGradientBoostingClassifier with shared parameters `{'max_iter': 120, 'max_leaf_nodes': 15, 'learning_rate': 0.08, 'l2_regularization': 1.0, 'early_stopping': False, 'random_state': 42}`. L2 is selected once using real-only validation average precision. Each condition's threshold is selected using its own validation F1. PR-AUC below means average precision. The held-out test has no role in generator fitting, hyperparameter selection or threshold selection.

## Held-out utility

Metrics are mean ± sample standard deviation across three sampling/oversampling seeds. The real-only condition is deterministic under the fixed seed and is evaluated once. These standard deviations quantify sampling variation, not generator-training uncertainty or population confidence intervals.

| Training condition | Added minority ratio | Precision | Recall | F1 | PR-AUC (AP) |
|---|---:|---:|---:|---:|---:|
| Real only | 0% | 0.4898 | 0.5145 | 0.5018 | 0.4708 |
| Random oversampling | 50% | 0.4817 ± 0.0084 | 0.5187 ± 0.0141 | 0.4994 ± 0.0035 | 0.4607 ± 0.0029 |
| Random oversampling | 100% | 0.4754 ± 0.0140 | 0.5149 ± 0.0057 | 0.4942 ± 0.0051 | 0.4628 ± 0.0028 |
| CTGAN | 50% | 0.4493 ± 0.0222 | 0.5233 ± 0.0252 | 0.4827 ± 0.0028 | 0.4429 ± 0.0005 |
| CTGAN | 100% | 0.4485 ± 0.0116 | 0.5166 ± 0.0062 | 0.4800 ± 0.0063 | 0.4312 ± 0.0059 |
| TabDDPM | 50% | 0.4720 ± 0.0147 | 0.5078 ± 0.0200 | 0.4888 ± 0.0039 | 0.4468 ± 0.0058 |
| TabDDPM | 100% | 0.4561 ± 0.0140 | 0.5170 ± 0.0139 | 0.4844 ± 0.0041 | 0.4446 ± 0.0015 |

![Measured held-out utility](../results/summaries/utility.png)

### Interpretation

At 50% augmentation, mean TabDDPM average precision is 0.4468, a -0.0239 absolute difference from real-only (0.4708); CTGAN is 0.4429 and random oversampling is 0.4607. This is a descriptive comparison under the fixed split and budget, not evidence of statistical significance.

At 100% augmentation, mean TabDDPM average precision is 0.4446, a -0.0262 absolute difference from real-only (0.4708); CTGAN is 0.4312 and random oversampling is 0.4628. This is a descriptive comparison under the fixed split and budget, not evidence of statistical significance.

Under this configuration, the experiment does not support an average-precision improvement from TabDDPM augmentation over real-only training. A negative result is useful: visually plausible or marginally similar records do not guarantee better predictive utility. Further work would require additional independent training seeds, validation-designed budget comparisons and temporal validation, rather than choosing settings using the test scores.

## Fidelity, semantic consistency and privacy

Fidelity uses the primary sampling seed (42), while utility aggregates three draws. It compares generated positive rows against real positive training rows. KS summarizes numerical marginals, total variation summarizes categorical marginals, and correlation MAE uses off-diagonal numerical Pearson coefficients. Lower values indicate closer empirical agreement, not equivalence. Raw invalidity is measured after model-specific decoding (TabDDPM inverse quantiles already round) and before shared normalize_generated domain projection; final invalidity follows that shared projection. These are not invalidity rates of neural latent outputs. Contact-history inconsistency is separate: the source has zero violations of pdays=-1 iff previous=0, while synthetic rows are not silently repaired.

| Generator | Mean numeric KS | Mean categorical TV | Correlation MAE | Raw invalid rows | Final invalid rows | Contact-history inconsistency | Exact training matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| ctgan | 0.1618 | 0.1156 | 0.0598 | 10.37% | 0.00% | 44.68% | 0 / 3,702 |
| tabddpm | 0.0767 | 0.0355 | 0.1392 | 0.00% | 0.00% | 4.84% | 1 / 3,702 |

Nearest-neighbour diagnostics use 500 generated queries and up to 500 held-out-positive queries against 3,702 training-positive reference rows, with averaged train-range numerical differences and categorical mismatch. Exact-match checks compare all 15 features against all training rows. These are memorization indicators, not differential privacy or membership-inference guarantees.

- ctgan: median synthetic-to-training distance 0.085050; held-out-positive-to-training median 0.037954; synthetic 5th percentile 0.017726.
- tabddpm: median synthetic-to-training distance 0.069062; held-out-positive-to-training median 0.037954; synthetic 5th percentile 0.007367.

Domain projection and limited feature diagnostics can conceal distributional problems. Semantic inconsistencies demonstrate why zero marginal-domain invalidity is not sufficient evidence of realistic joint records. There is no claim of anonymity, fairness, causal validity or readiness for banking decisions.

## Runtime and artifacts

- ctgan: training 547.01 seconds; primary 3,702-row positive pool generation 4.53 seconds; raw generator draws 22,212.
- tabddpm: training 268.55 seconds; primary 3,702-row positive pool generation 23.26 seconds; raw generator draws 3,702.

Environment: Python 3.13.13, CPU, packages `{'torch': '2.15.0+cpu', 'ctgan': '0.11.1', 'numpy': '2.5.4', 'pandas': '2.3.3', 'scikit-learn': '1.9.1'}`. Numeric floating-point kernels can vary across platforms even with fixed seeds. Exact dependency resolution is in uv.lock; measured run configuration and versions are embedded in research.json.

Checkpoints reside under `artifacts/research`. The diffusion checkpoint is reloaded with weights-only loading and exact state equality; CTGAN is reloaded and sampled. Classifiers and preprocessing are saved alongside the generators. `results/summaries/artifact-manifest.json` records byte sizes and SHA-256 hashes. Checkpoints and bulk data are deliberately ignored by Git; regenerate with the documented command and verify hashes for this saved run. Never load untrusted pickle/joblib checkpoints.

## Responsible-AI and limitations

The dataset is historical and geographically specific; a random row split cannot establish future-period or cross-bank generalization. Customer identifiers are unavailable, so repeated contacts cannot be grouped. Marketing labels reflect historical selection and outreach, not an unbiased measure of customer preferences. Age, occupation, education and marital status can carry social bias. Conditioning and oversampling can amplify these patterns; this project has not performed a subgroup fairness audit, assessed consent, or evaluated operational harms.

Synthetic records are not automatically anonymous. Exact-match absence and neighbour distances do not establish resistance to membership inference, attribute disclosure or extraction. Unknown categories and structural sentinel values are retained honestly. Generated records should be used as inspectable research artifacts, not as real customer profiles, evidence about an individual, or inputs for credit/financial decisions.

The public research website serves precomputed measured results and explicitly labelled synthetic examples. It has no public model-training endpoint and does not simulate live inference. Real model generation and classifier inference run through the local Python CLI. This keeps the university demonstration independent of laptop availability, service startup and GPU access.

- CPU-budget research adaptation: one generator training seed; three sampling seeds quantify sampling variability, not independent training variability.
- 100 diffusion timesteps and 2,500 optimization steps; CTGAN 30 epochs. These are limited-budget runs, not the paper's tuned benchmark configuration.
- Ratios 0.5 and 1.0 add 50% and 100% of the original training minority count; they do not balance the classes.
- Classifier PR-AUC is average precision. Thresholds maximize validation F1 independently for each augmentation condition; the held-out test is evaluation only.
- Integer rounding and training-range projection are applied to generated rows; pre-projection invalid rates are reported separately.
- Nearest-neighbour and exact-match diagnostics do not provide differential privacy or prove anonymity.
- Random stratification may overestimate temporal generalization; repeated contacts cannot be grouped because client identifiers are unavailable.
- Historical Portuguese marketing data is not representative of present-day banking or a basis for automated financial decisions.
- Synthetic data can retain bias or disclose training information; public example downloads are research demonstrations, not customer records for operational use.
- Public website uses precomputed authentic outputs. Model inference runs separately in the local Python environment.
- Decoded synthetic records can violate the empirical contact-history constraint (pdays=-1 iff previous=0); this is reported separately from marginal-domain validity and is not silently repaired.

## Reproducibility and references

Follow [research-methodology.md](research-methodology.md) for exact preprocessing, experiment commands and metric definitions. See [research-attribution.md](research-attribution.md) for reused versus original work and licensing, including CTGAN's BUSL-1.1 restriction. Run `uv run pytest` for the meaningful automated checks; the smoke run is separate and is never used as research evidence.

- [TabDDPM (ICML 2023)](https://proceedings.mlr.press/v202/kotelnikov23a.html)
- [Official TabDDPM implementation](https://github.com/yandex-research/tab-ddpm)
- [CTGAN (NeurIPS 2019)](https://github.com/sdv-dev/CTGAN)
- [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing)
