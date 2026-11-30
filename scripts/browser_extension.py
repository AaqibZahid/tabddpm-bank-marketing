"""Verify authentic independent-training evidence in the deployed laboratory."""
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
url = sys.argv[1].rstrip("/")
errors = []
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1440, "height": 1000}, reduced_motion="reduce", color_scheme="light")
    page = context.new_page()
    page.set_default_timeout(30000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(url, wait_until="networkidle", timeout=120000)
    response = context.request.get(url + "/data/extension.json")
    assert response.status == 200
    study = response.json()
    assert study["metadata"]["status"] == "completed" and len(study["experiments"]) == 43
    selection = context.request.get(url + "/data/extension-selection.json").json()
    protocol = context.request.get(url + "/data/extension-protocol.json").body()
    pilot = context.request.get(url + "/data/extension-pilot-validation.json")
    assert hashlib.sha256(protocol).hexdigest() == selection["protocol_sha256"]
    assert hashlib.sha256(pilot.body()).hexdigest() == selection["pilot_summary_sha256"]
    assert pilot.json()["metadata"]["evaluation_partition"] == "validation"
    assert all(row["pr_auc"] == row["validation_pr_auc"] for row in pilot.json()["experiments"])
    original_hash = hashlib.sha256(context.request.get(url + "/data/research.json").body()).hexdigest()
    assert original_hash == "185d7a476ac4ba642970ecce4cce1b9734c28b2eda7b63f07212a5d137bfeab5"
    page.get_by_role("tab", name="Training variability", exact=True).click()
    comparison = page.get_by_role("region", name="Independent training-seed comparison", exact=True)
    expect(comparison).to_be_visible(timeout=30000)
    expected = next(row for row in study["conditions"] if row["method"] == "TabDDPM" and row["ratio"] == .5)
    row = comparison.get_by_role("row").filter(has=page.get_by_role("rowheader", name="TabDDPM", exact=True))
    expect(row).to_contain_text(f"{expected['metrics']['pr_auc']['mean']:.4f}")
    expect(row).to_contain_text("3 training-seed means")
    reference = comparison.get_by_role("row").filter(has=page.get_by_role("rowheader", name="Real only", exact=True))
    expect(reference).to_contain_text("Not estimated")
    expect(reference).to_contain_text("1 fixed reference")
    ratio = page.get_by_role("group", name="Training variability augmentation ratio", exact=True)
    ratio.get_by_role("button", name="100%", exact=True).click()
    page.get_by_role("combobox", name="Training variability metric", exact=True).select_option("recall")
    expected = next(item for item in study["conditions"] if item["method"] == "TabDDPM" and item["ratio"] == 1)
    expect(row).to_contain_text(f"{expected['metrics']['recall']['mean']:.4f}")
    page.get_by_text("Inspect the independent values and budget selection", exact=True).click()
    expect(page.get_by_role("region", name="Independent unit values", exact=True)).to_be_visible()
    expect(page.get_by_text("Selection did not use test scores.", exact=False)).to_be_visible()
    with page.expect_download() as download:
        page.get_by_role("link", name="Download training-seed results", exact=False).click()
    exported = json.loads(Path(download.value.path()).read_text(encoding="utf-8"))
    assert exported == study
    page.get_by_text("Inspect the independent values and budget selection", exact=True).click()
    for theme in ("light", "dark"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.get_by_role("button", name=f"Switch to {theme} mode", exact=True).click()
        for width in (320, 390, 768, 1440):
            page.set_viewport_size({"width": width, "height": 844 if width < 768 else 1000})
            page.wait_for_function("document.documentElement.scrollWidth <= innerWidth")
        page.locator("#laboratory").scroll_into_view_if_needed()
        page.screenshot(path=str(ROOT / f"docs/screenshots/training-variability-{theme}.png"))
    # Partial evidence is rejected instead of being shown as a finished experiment.
    retry = browser.new_page(reduced_motion="reduce")
    retry.route("**/data/extension.json", lambda route: route.fulfill(status=200, content_type="application/json", body='{"metadata":{"status":"training"}}'))
    retry.goto(url, wait_until="networkidle", timeout=120000)
    retry.get_by_role("tab", name="Training variability", exact=True).click()
    expect(retry.locator('.empty-state[role="alert"]')).to_contain_text("incomplete")
    retry.unroute("**/data/extension.json")
    retry.get_by_role("button", name="Retry training-seed study", exact=True).click()
    expect(retry.get_by_role("region", name="Independent training-seed comparison", exact=True)).to_be_visible()
    browser.close()
assert not errors, errors
report = {"status": "passed", "url": url, "verified_at": datetime.now(UTC).isoformat(),
          "selected_budget": study["metadata"]["selected_budget"], "unique_evaluations": 43,
          "original_archive_unchanged": True, "exact_provenance_hashes": True,
          "authentic_metrics": True, "nested_uncertainty_labels": True, "download": True,
          "partial_archive_rejection_and_retry": True, "themes": ["light", "dark"],
          "viewports": [320, 390, 768, 1440], "console_errors": errors}
(ROOT / "results/summaries/extension-browser-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
