# Generator sensitivity to the data split

This separate exploratory study uses stratified 70/15/15 split seeds 42, 43 and 44. It reuses the original completed split-42 study and trains fresh TabDDPM and CTGAN models for each other split. Every generator and preprocessing transform sees only its own training records. The generator training seed remains 42; each fitted generator has three sampling draws at both matched augmentation ratios.

The original budget is fixed: 2,500 diffusion steps and 30 CTGAN epochs. Each split selects shared classifier regularization from real-only validation AP and condition-specific thresholds from validation F1. Test records evaluate the fitted methods. These choices were frozen in `results/summaries/split-protocol.json` before the new runs reached test evaluation; the original test results had already been observed, so this remains exploratory.

```powershell
# Run from the repository root.
. .\scripts\environment.ps1
uv run python scripts/split_study.py
```

The command runs sequentially on CPU, writing isolated configurations, split indices, checkpoints, classifiers and logs under `results/runs/split-study`. Repeating it resumes verified completed stages. Completed runs are reused only after configuration, scientific source/environment and artifact hash checks. Nothing overwrites the original study. Training takes substantially longer than the terminal inference demo.

The completed summary is `results/summaries/split-study.json`: 57 classifier evaluations, seven method/ratio conditions and provenance for all three source studies. Average sampling draws within each split first, then calculate mean and sample SD across the three split means. The real-only reference has one fit per split; random oversampling has three draws per ratio per split. Do not call nine generator evaluations nine independent fitted generators.

Random partitions overlap, so SD is descriptive rather than a significance test. This is not temporal validation, group-aware validation or independent population replication. The separately reported class-weight/calibration follow-up uses a different validation-half protocol; its scores must not be mixed into this study's aggregates.
