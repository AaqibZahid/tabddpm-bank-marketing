# Exploratory follow-up checks

These checks address known limitations without replacing the original study or the completed training-seed extension. They were designed after the original test results were observed, so they are exploratory. Settings are fixed before their own test evaluation; the test results do not select a winner, filter or calibration method.

```powershell
# Run from the repository root.
. .\scripts\environment.ps1
uv run python -m termdiff.improvements
```

The command verifies the original artifact hashes, writes the evaluation protocol to `artifacts/improvements/protocol.json` before fitting/evaluation, and saves an independent summary to `results/summaries/improvements.json`. New model bundles and filtered synthetic pools stay under the ignored `artifacts/improvements` directory. It never overwrites the original data, models or research summaries.

## Class weighting and split sensitivity

The conventional comparison uses split seeds 42, 43 and 44, each with stratified 70/15/15 partitions and training-only feature encoding. The conditions are real-only, balanced class weighting, and random oversampling at 50%/100% of the original minority count. Balanced weighting increases the loss attached to underrepresented-class records without adding synthetic examples. See the [official classifier documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

For each split, validation is stratified into equal selection and calibration halves. Real-only L2 regularization is chosen from 1 and 10 using selection-half average precision and shared across all conditions. Each condition chooses its prediction threshold using selection-half F1. The real test partition evaluates every condition. Mean and sample SD across the three split scores are descriptive: the partitions overlap and are not three independent datasets.

This file's multi-split check covers conventional baselines. It does **not** retrain generators on alternative splits and must not be described as generator split robustness. Generator training-seed variation on the original split is separately reported by the existing extension.

## Probability calibration

Each fitted conventional classifier is frozen and calibrated with the existing scikit-learn sigmoid implementation. Calibration uses only the calibration half of validation, which selected neither L2 settings nor prediction thresholds. The calibrated decision threshold is selected on the separate selection half; the test labels are used only to compute final metrics.

Both uncalibrated and calibrated results include precision, recall, F1, average precision, Brier loss, 10-bin expected calibration error and reliability-bin counts. The [official calibration guide](https://scikit-learn.org/stable/modules/calibration.html) explains that Brier loss combines reliability and discrimination; a lower Brier score alone is not proof of improved calibration. ECE depends on binning and sample size. Sigmoid calibration generally preserves ranking, so improved probability estimates need not improve average precision.

This is an assessment, not a replacement of the classifier used by the original public demo. A model's score remains an estimate, not a verified customer's subscription probability.

## Contact-history constraint

The previously reported relationship is `(pdays == -1) == (previous == 0)`: no previous contact implies the sentinel and zero prior contacts agree. The command first confirms that the rule holds on the original training records. It rejects violating generated rows without rewriting feature values. It keeps accepted rows in their original order and draws additional positive candidates from the same hash-verified generator using fixed seeds 2026 onward until the original minority count is available. A bounded replenishment failure raises an error rather than accepting bad rows or silently changing the experiment.

The filtered and unfiltered conditions add matched 50%/100% minority quantities, use the original shared classifier configuration, and select thresholds on the original validation partition. Unfiltered results reload the original classifiers; filtered classifiers are trained separately. This tests one explicit relationship on original generator seed 42. It does not establish comprehensive semantic correctness, better fidelity, privacy or improved prediction. Rejecting rows changes the output distribution and can worsen utility; all conditions are retained.

## Limited generator tuning already completed

The frozen extension pilot compared 2,500 versus 5,000 diffusion steps and 30 versus 60 CTGAN epochs using validation average precision. The longer budget reduced the pooled validation score from 0.45053 to 0.44723, so the original budget was retained. The exact frozen selection is included in the follow-up summary. This is limited validation-only budget selection, not an exhaustive architecture or per-generator hyperparameter search.

Generator retraining across data splits is a distinct experiment; it must not be implied by the conventional baseline checks above. The separate split study, when completed, reports that evidence independently.

## Separate per-generator budget selection

`uv run python -m termdiff.tuning` uses the same two already-trained candidates but makes a separate decision for each generator. It averages validation AP across both ratios and all three sampling draws, selecting the longer model only if that generator gains at least 0.001. It freezes this decision before new test evaluation, verifies the selected original/pilot checkpoint hashes, and evaluates actual generated records at both ratios with three sampling draws. The shared original classifier parameters and validation-threshold procedure remain fixed.

The decision is written separately to `results/summaries/generator-tuning.json`; its classifiers, sample pools and exact artifact hashes are under `artifacts/tuning`. It does not change the original study or the frozen pooled extension decision. The pooled pilot rejected a longer budget for both models together; this follow-up asks a different, explicitly exploratory question about choosing budgets separately. Both decisions and their results remain visible.

This is still two budget candidates with one split and one training seed, not an exhaustive hyperparameter or architecture search. Test scores never choose the budget. The saved validation pilot and its ignored local checkpoints are prerequisites for regenerating this follow-up; run the documented extension campaign to restore them if absent.

The separate selection retained longer TabDDPM training (validation AP gain 0.00204) and original CTGAN training (longer-budget validation loss of 0.00865). Across three actual sampling draws, the selected TabDDPM achieved test AP 0.4552 at 50% augmentation and 0.4447 at 100%; selected CTGAN remained 0.4429 and 0.4312. Longer TabDDPM improved the original one-seed 50% mean from 0.4468 to 0.4552, but still fell below real-only 0.4708. Sampling SD is not independent training uncertainty or evidence of statistical significance. All 12 classifier evaluations and artifact hashes are retained.

## Observed results

Across the three conventional splits, mean test AP was 0.4544 for real-only, 0.4499 for class weighting, 0.4504 for 50% oversampling and 0.4510 for 100% oversampling. Weighting did not improve mean ranking performance. Its mean Brier loss fell from 0.1611 to 0.0813 after calibration, while real-only was approximately 0.0810 before and after. These calibration scores do not prove real-world probability validity.

Filtering removed the specified contact-history violations: 4.84% to zero for the saved TabDDPM pool and 44.68% to zero for CTGAN. Nevertheless, test AP decreased at both matched ratios:

| Original generator seed 42 | Added minority | Unfiltered AP | Constraint-filtered AP |
| --- | ---: | ---: | ---: |
| TabDDPM | 50% | 0.4534 | 0.4515 |
| TabDDPM | 100% | 0.4458 | 0.4415 |
| CTGAN | 50% | 0.4434 | 0.4419 |
| CTGAN | 100% | 0.4248 | 0.4159 |

These are individual seed-42 comparisons, not the means in the separate three-training-seed extension. Correcting one consistency relationship did not improve downstream utility; the original generators and demo outputs were therefore preserved. This is an additional negative finding, not a reason to hide or retune against the test results.

## Separate generator split study

A further completed study actually retrains both generators on split seeds 43 and 44, reusing the original completed split 42. Its 57 evaluations are summarized in `results/summaries/split-study.json`; see `docs/split-study.md`. This differs from the conventional calibration-half study above. Across its three splits, mean AP is 0.4525 real-only, 0.4504/0.4509 oversampling, 0.4374/0.4268 CTGAN and 0.4407/0.4372 TabDDPM at 50%/100%. Random partitions overlap; no significance or temporal-generalization claim is made.
