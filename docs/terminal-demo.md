# Terminal demonstration

Use this for the evaluation when asked to run the project. Training and inference are separate: the short demo loads actual saved weights, generates fresh records from both models and runs the classifier. It also prints the measured before/after comparison. It does not rerun expensive training or calculate new performance claims from a handful of examples.

## One-command evaluation demo

Open PowerShell in your repository folder:

```powershell
. .\scripts\environment.ps1
uv run python -m termdiff.demo
```

The command verifies model hashes, prints the original before/after test AP, precision, recall and F1, then the completed training-seed extension, three-split study and individual generator-budget results when available. Those comparisons are labelled saved evidence. It then generates five new TabDDPM records and five new CTGAN records and prints their classifier scores. Full CSVs are written to `artifacts/demo`; the check record is `results/summaries/terminal-demo-check.json`.

For a quicker single-row run, use `uv run python -m termdiff.demo --rows 1 --seed 2026`. To show a restored extension checkpoint, use `--profile seed-43` or `--profile seed-44`. Generation requests positive-class records (`y=yes`); this is not an observed subscription. The classifier independently predicts yes/no at its saved validation-selected threshold. Scores are not calibrated real-world customer probabilities.

## First-time setup and checks

```powershell
. .\scripts\environment.ps1
uv sync --locked --extra dev
uv run pytest -q
uv run python scripts/verify_models.py
```

The existing project environment and saved models are required. The verification script checks original artifact hashes, repeats deterministic generation, runs prediction and reloads all seven original classifiers. `uv run python scripts/verify_extension.py` checks the restored three-seed study. Neither verification command starts training. Model artifacts stay local, outside Git; only load trusted project checkpoints.

## Individual generation and prediction commands

```powershell
. .\scripts\environment.ps1
uv run python -m termdiff.infer generate --model tabddpm --rows 5 --seed 2026 --output artifacts/demo/tabddpm.csv
uv run python -m termdiff.infer predict --input artifacts/demo/tabddpm.csv --output artifacts/demo/tabddpm-predictions.csv
uv run python -m termdiff.infer generate --model ctgan --rows 5 --seed 2026 --output artifacts/demo/ctgan.csv
uv run python -m termdiff.infer predict --input artifacts/demo/ctgan.csv --output artifacts/demo/ctgan-predictions.csv
Import-Csv artifacts/demo/tabddpm-predictions.csv | Format-Table age,job,balance,y,subscription_probability,predicted_subscription
Import-Csv artifacts/demo/ctgan-predictions.csv | Format-Table age,job,balance,y,subscription_probability,predicted_subscription
```

The individual CLI prints output paths; `Import-Csv` displays the files. The single demo command above displays both records and comparisons directly. The standalone prediction CLI writes Boolean decisions; the website/demo presents equivalent yes/no decisions.

## Notebook and website

Open `notebooks/termdiff_research_walkthrough.ipynb` using the project Python environment. Run All inspects the data, evidence and actual two-model sampling without starting training. See `notebooks/README.md` for evidence-only mode without weights.

For the same execution through the website, build with `npm run build --prefix web`, then run `uv run python -m termdiff.lab` and open `http://127.0.0.1:8000`. See `docs/local-demo.md`. The public HTTPS website uses labelled saved evidence and is independent of the laptop.

## Optional training — not part of the short demo

```powershell
. .\scripts\environment.ps1
uv run python -m termdiff.run --config configs/smoke.json --run-dir experiments/evaluator-smoke
```

This runs a small end-to-end training/evaluation smoke test in an isolated directory. It is not the full research experiment and must not replace the published results. If interrupted, repeat with `--resume`. For a full independent reproduction, use `configs/research.json` with a new isolated `--run-dir results/runs/reproduction`; it takes much longer. Avoid the default full-training command during the viva because it targets the original artifact locations.

If models are missing, restore the original checkpoint set with its matching manifest or perform a separate full reproduction before the evaluation. A fresh Git clone alone does not include model weights. Hash failures should be investigated rather than bypassed.
