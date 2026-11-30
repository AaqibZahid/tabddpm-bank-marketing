"""Exercise actual saved-model execution through the local website."""
import csv
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
errors = []
outputs = {}
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(reduced_motion="reduce", viewport={"width": 1440, "height": 1000})
    page.set_default_timeout(120000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="networkidle")
    page.get_by_role("button", name="Run trained models locally", exact=True).click()
    expect(page.get_by_role("button", name="Generate and score", exact=True)).to_be_enabled()
    health = page.request.get(url + "/api/health").json()
    assert [item["id"] for item in health["profiles"]] == ["original", "seed-43", "seed-44"]
    page.get_by_label("Rows to generate", exact=True).fill("1")
    page.get_by_label("Random seed", exact=True).fill("2026")
    for model in ("tabddpm", "ctgan"):
        page.get_by_label("Generative model", exact=True).select_option(model)
        values = []
        for _ in range(2):
            with page.expect_response(lambda r: r.url.endswith("/api/generate") and r.request.method == "POST") as response:
                page.get_by_role("button", name="Generate and score", exact=True).click()
            result = response.value.json()
            assert response.value.status == 200 and result["mode"] == "live"
            assert result["model"] == model and len(result["records"]) == 1
            expect(page.get_by_role("region", name="Live generated and scored records")).to_be_visible()
            values.append(result["records"])
        assert values[0] == values[1], "Same seed must reproduce the generated records and scores"
        with page.expect_download() as downloaded:
            page.get_by_role("button", name="Download newly generated rows", exact=True).click()
        exported = list(csv.DictReader(io.StringIO(Path(downloaded.value.path()).read_text(encoding="utf-8"))))
        assert len(exported) == 1
        assert {k: str(v) for k, v in values[0][0].items()} == exported[0]
        outputs[model] = {"rows": 1, "seed": 2026, "deterministic": True, "csv_matches_response": True}
    for width in (320, 390, 768, 1440):
        page.set_viewport_size({"width": width, "height": 1000})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    page.locator("#laboratory").scroll_into_view_if_needed()
    page.screenshot(path=str(ROOT / "docs/screenshots/local-model-demo.png"))
    browser.close()
assert not errors, errors
report = {"status": "passed", "url": url, "verified_at": datetime.now(UTC).isoformat(),
          "execution": "actual local checkpoints and classifier", "profiles": health["profiles"],
          "models": outputs, "console_errors": errors}
(ROOT / "results/summaries/local-lab-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
