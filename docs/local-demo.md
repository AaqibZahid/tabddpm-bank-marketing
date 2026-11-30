# Run the project locally

The public website serves authentic saved results. For new records through the same interface, start the local server with the saved checkpoints. Open PowerShell in your repository folder:

```powershell
. .\scripts\environment.ps1
uv sync --locked --extra dev
npm ci --prefix web
npm run build --prefix web
uv run python -m termdiff.lab
```

Open **http://127.0.0.1:8000**, select **Model demo → Run trained models locally**, choose a model, checkpoint, row count and seed, then **Generate and score**. Both generators sample actual weights; the real-only classifier scores the returned features. Download the actual rows as CSV. The same settings reproduce the same output. Generated `y=yes` is a condition; the classifier can separately predict `no`.

Keep the terminal running; stop with Ctrl+C. The server binds to loopback, accepts same-origin requests and has no training endpoint, upload or arbitrary model-path parameter. It verifies checkpoint hashes. Only load trusted project artifacts because pickle/joblib files can execute code.

The original profile needs `tabddpm.pt`, `ctgan.pkl`, `generator-preprocessor.joblib` and `classifier-real-only-0.joblib` under `artifacts/research`, matching `results/summaries/artifact-manifest.json`. Recreate missing weights with `uv run python -m termdiff.run --config configs/research.json` in the locked environment. Training takes substantially longer than starting this demo. Verified extension profiles appear when their completed local run directories exist; they are optional.

If port 8000 is occupied, use `-m termdiff.lab --port 8001`. The hosted site cannot connect to this server; open the local address to execute models.

The executed notebook offers the same two-model sampling and classifier demonstration. Run All never trains generators. Set `TERMDIFF_NOTEBOOK_INFERENCE=0` before starting its kernel for evidence-only execution without weights. See `notebooks/README.md`.

With an existing Playwright/Chromium installation and the server running, run `python scripts/browser_lab.py http://127.0.0.1:8000` from the repository folder. It checks actual generation, deterministic seeds, matching CSV downloads and responsive overflow. Endpoint validation and file-serving restrictions are covered by `tests/test_lab.py`.
