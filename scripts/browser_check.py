"""Browser integration checks against a static preview or the public deployment.

Requires Playwright and its Chromium browser (reuse an existing installation).
Usage: python scripts/browser_check.py https://verified-hostname
"""
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
url = sys.argv[1].rstrip("/")
screenshots = ROOT / "docs/screenshots"
screenshots.mkdir(parents=True, exist_ok=True)
errors = []
with sync_playwright() as playwright:
    download_directory = ROOT / ".cache/browser-downloads"
    download_directory.mkdir(parents=True, exist_ok=True)
    browser = playwright.chromium.launch(headless=True, downloads_path=str(download_directory))
    context = browser.new_context(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(90000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    response = page.goto(url, wait_until="networkidle", timeout=120000)
    assert response and response.status == 200
    expect(page.locator("h1")).to_be_visible()
    expect(page.get_by_role("tab", name="Classifier results")).to_be_visible(timeout=30000)
    page.get_by_role("tab", name="Classifier results").click()
    snapshot_response = context.request.get(url + "/data/research.json")
    assert snapshot_response.status == 200
    snapshot_hash = hashlib.sha256(snapshot_response.body()).hexdigest()
    summary = snapshot_response.json()
    assert summary["metadata"]["status"] == "completed"
    expect(page.get_by_role("region", name="Classifier evaluation results")).to_contain_text("TabDDPM")
    page.get_by_role("group", name="Augmentation ratio").get_by_role("button", name="100%", exact=True).click()
    expect(page.get_by_role("group", name="Augmentation ratio").get_by_role("button", name="100%", exact=True)).to_have_attribute("aria-pressed", "true")
    page.get_by_role("combobox", name="Compare", exact=True).select_option("f1")
    page.get_by_role("tab", name="Data quality").click()
    page.get_by_role("combobox", name="Feature", exact=True).select_option("job")
    expect(page.get_by_role("region", name="Fidelity and privacy metrics")).to_contain_text("Invalid before projection")
    fidelity = summary["generators"]["tabddpm"]["fidelity"]
    expect(page.get_by_role("region", name="Fidelity and privacy metrics")).to_contain_text(
        f"{fidelity['exact_train_match_count']} ({fidelity['exact_train_match_rate'] * 100:.3f}%)")
    page.get_by_label("Correlation population").select_option("ctgan")
    expect(page.get_by_role("region", name="Numerical correlation matrix")).to_be_visible()
    page.get_by_role("tab", name="Generated records").click()
    expect(page.get_by_role("region", name="tabddpm sample records")).to_be_visible()
    page.get_by_role("button", name="Next records").click()
    page.get_by_role("searchbox", name="Search records").fill("no_such_record_zzzz")
    expect(page.get_by_role("heading", name="No matching records.")).to_be_visible()
    page.get_by_role("searchbox", name="Search records").fill("")
    with page.expect_download() as download_info:
        page.get_by_role("link", name="Download examples").click()
    download = download_info.value
    assert not download.failure()
    csv_text = Path(download.path()).read_text(encoding="utf-8")
    records = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(records) == 200 and all(row["y"] == "yes" for row in records)
    assert "duration" not in records[0]
    page.get_by_role("group", name="Record source").get_by_role("button", name="CTGAN", exact=True).click()
    expect(page.get_by_role("region", name="ctgan sample records")).to_be_visible()
    page.get_by_role("tab", name="Experiment details").click()
    expect(page.get_by_text(summary["metadata"]["run_id"], exact=True)).to_be_visible()
    page.screenshot(path=str(screenshots / "laboratory.png"), full_page=True)
    page.evaluate("window.scrollTo(0, 0)")
    assert page.get_by_role("button", name="Present", exact=True).count() == 0
    page.get_by_role("tab", name="Model demo", exact=True).click()
    expect(page.get_by_role("region", name="Saved synthetic examples")).to_be_visible()
    page.get_by_role("group", name="Project execution mode").get_by_role("button", name="Run trained models locally").click()
    expect(page.get_by_role("button", name="Generate and score", exact=True)).to_be_disabled()
    expect(page.get_by_text("This hosted website has no model server.", exact=False)).to_be_visible()
    page.get_by_role("group", name="Project execution mode").get_by_role("button", name="Saved outputs", exact=True).click()
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=str(screenshots / "desktop-hero.png"))
    page.screenshot(path=str(screenshots / "desktop.png"), full_page=True)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    context.close()
    mobile = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, device_scale_factor=1, reduced_motion="reduce")
    page = mobile.new_page()
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="networkidle", timeout=120000)
    expect(page.get_by_role("tab", name="Classifier results")).to_be_visible(timeout=30000)
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "Mobile document overflows"
    page.screenshot(path=str(screenshots / "mobile-hero.png"))
    page.screenshot(path=str(screenshots / "mobile.png"), full_page=True)
    browser.close()
assert not errors, errors
report = {"url": url, "status": "passed", "verified_at": datetime.now(timezone.utc).isoformat(),
          "research_snapshot_sha256": snapshot_hash, "run_generated_at": summary["metadata"]["generated_at"],
          "browser": "Chromium", "viewports": ["1440x1000", "390x844"],
          "checks": ["public HTTPS/HTTP response", "authentic result archive", "ratio and metric controls", "categorical distribution", "correlation matrix", "record search/pagination", "200-row synthetic CSV download", "experiment metadata", "slides separated from website", "hosted/live mode distinction", "no document overflow", "no uncaught page errors"]}
(ROOT / "results/summaries/browser-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
