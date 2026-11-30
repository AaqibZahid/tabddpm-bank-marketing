# Exploratory training seed extension

The original CPU study remains unchanged in `results/summaries/research.json`. Its test scores had already been observed before this extension was planned. The extension is therefore exploratory, not an independent blind confirmation of the original hypothesis.

## Frozen decisions

- Fixed data split seed: 42. Train, validation and test membership stays unchanged.
- Fixed classifier: the original selected HistGradientBoosting configuration, including random state 42 and L2 = 1.0.
- Candidate budgets: the original 2,500 diffusion steps / 30 CTGAN epochs, and fresh training for 5,000 diffusion steps / 60 CTGAN epochs. Other architecture and optimizer settings stay fixed.
- Pilot training seed: 42. Both generators, both augmentation ratios and sampling seeds 42, 43 and 44 contribute equally to the selection score.
- Budget criterion: mean validation average precision across those 12 augmented evaluations. Choose the longer budget only if its improvement is at least 0.001; otherwise keep the cheaper budget. This is a practical selection rule, not a significance threshold.
- The longer pilot does not transform or evaluate test records and does not use test records for nearest-neighbour diagnostics. The original run supplies its recorded validation scores for the shorter candidate.
- Write the selected budget and input hashes before final test evaluation. After selection, train/evaluate generator seeds 42, 43 and 44. The longer pilot weights can be reused exactly; the short checkpoint is never warm-started and described as a fresh long run.

The machine-readable protocol is saved before pilot execution. Selection and final results are separate files, so incomplete experiments cannot masquerade as completed evidence. Exact-byte Git attributes preserve hashes across checkouts.

## Statistical units

Three sampling draws from each trained generator are nested observations. Average them within training seed, then compute mean and sample SD across the three training-seed means. Do not treat nine draws as nine independent generator fits. Also report within-training sampling SD separately.

The real-only classifier is one fixed reference. The three random-oversampling draws are reused and deduplicated across generator runs. The combined extension has 43 unique downstream evaluations: one real-only reference, six oversampling evaluations and 36 generator-augmentation evaluations.

## Execute and resume

Resume checks require the runner source to match the saved run. For runs created before the repository-path cleanup, use commit `326bbe5` to resume the original run. For new training with the current source, use a fresh run directory.

```powershell
# Run from the repository root.
. .\scripts\environment.ps1
uv run python -m termdiff.campaign
```

Re-run the same command after an interruption. `results/runs/extension/status.json` records the active stage; each run has a `run.log`. Completed generator training is reused only after checking configuration, raw-data hash, Python/package versions, generator source hashes and checkpoint hashes. A partial training stage restarts; completed stages do not. Fitted models and logs stay inside the ignored `results/runs/extension` directory.

The original generators and public archive remain usable throughout. New validation/final summaries, training curves and models stay isolated. This extension does not add a paid service or require a GPU account.

## Scientific limits

Three training seeds still share one split and one dataset. They cannot establish temporal generalization, privacy, fairness or statistical superiority. A larger budget can perform worse. Both successful and negative findings must be retained.

The Gaussian sampler follows the official fixed-large reverse variance, with its learned posterior mean and no added noise at the final step. It should not be described as using posterior variance at every reverse step.
