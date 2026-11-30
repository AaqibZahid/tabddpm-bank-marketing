# Static deployment

From the repository root, run `npm ci --prefix web` and `npm run build --prefix web`. Serve the resulting `web/out` folder on a static hosting service. The frontend reads the saved research data bundled in `web/public/data`. See [local model inference](local-demo.md) to generate new records.

Run `uv run python scripts/export_web.py` to refresh the site data after a completed experiment.
