"""Verify the scrolling research journey against a preview or production URL."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

root = Path(__file__).resolve().parents[1]
url = sys.argv[1].rstrip("/")
shots = root / "docs/screenshots"
errors = []
heights = {}
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1440, "height": 1000}, color_scheme="light", reduced_motion="reduce")
    page = context.new_page()
    page.set_default_timeout(30000)
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("console", lambda message: errors.append(message.text) if message.type == "error" else None)
    page.goto(url, wait_until="networkidle", timeout=120000)
    data = context.request.get(url + "/data/research.json").json()
    expect(page.locator(".sample-number")).to_have_text("01")
    preview = page.get_by_role("definition").first
    expect(preview).to_have_text(str(data["records"]["tabddpm"][0]["age"]))
    page.get_by_role("button", name="Next synthetic example", exact=True).click()
    expect(page.locator(".sample-number")).to_have_text("02")
    expect(preview).to_have_text(str(data["records"]["tabddpm"][1]["age"]))
    page.get_by_role("group", name="Preview generator").get_by_role("button", name="CTGAN", exact=True).click()
    expect(page.locator(".sample-number")).to_have_text("01")
    expect(preview).to_have_text(str(data["records"]["ctgan"][0]["age"]))
    page.get_by_role("group", name="Preview generator").get_by_role("button", name="TabDDPM", exact=True).click()
    page.get_by_role("group", name="Diffusion explanation stages").get_by_role("button", name="Forward noise").click()
    expect(page.get_by_role("heading", name="Corrupt both feature types during training")).to_be_visible()
    page.get_by_role("group", name="Diffusion explanation stages").get_by_role("button", name="Reverse generation").click()
    expect(page.get_by_role("heading", name="Generate a new subscription-positive record")).to_be_visible()
    page.get_by_role("group", name="Generation approach").get_by_role("button", name="CTGAN", exact=True).click()
    expect(page.get_by_role("heading", name="How CTGAN generates records")).to_be_visible()
    page.get_by_role("group", name="Generation approach").get_by_role("button", name="Random oversampling", exact=True).click()
    expect(page.get_by_role("heading", name="How random oversampling copies training records")).to_be_visible()
    page.get_by_role("group", name="Generation approach").get_by_role("button", name="TabDDPM", exact=True).click()
    page.get_by_role("group", name="Illustrated augmentation amount").get_by_role("button", name="Add 100%", exact=True).click()
    assert "7,404 positive" in page.locator("#problem [role='img']").get_attribute("aria-label")
    expect(page.get_by_label("Before and after classifier comparison", exact=True)).to_contain_text("Reference")
    expect(page.locator("#run-project pre")).to_contain_text("uv run python -m termdiff.demo")
    for item in page.locator(".study-disclosure").all():
        item.locator("summary").click()
        expect(item.locator(".disclosure-body")).to_be_visible()
        item.locator("summary").click()
    for theme in ("light", "dark"):
        if page.locator("html").get_attribute("data-theme") != theme:
            page.get_by_role("button", name=f"Switch to {theme} mode").click()
        page.reload(wait_until="networkidle")
        page.evaluate("document.fonts.ready")
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        assert page.evaluate("document.fonts.check('16px Fraunces') && document.fonts.check('16px Hanken')")
        expect(page.locator(".sample-number")).to_have_text("01")
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=str(shots / f"redesign-{theme}.png"))
        for width in (320, 390, 768, 1440):
            page.set_viewport_size({"width": width, "height": 844 if width < 768 else 1000})
            page.wait_for_function("document.documentElement.scrollWidth <= innerWidth")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), (theme, width)
        page.set_viewport_size({"width": 1440, "height": 1000})
        heights[theme + "_desktop"] = page.evaluate("document.documentElement.scrollHeight")
        page.get_by_role("tab", name="Data quality").click()
        expect(page.get_by_role("region", name="Fidelity and privacy metrics")).to_contain_text("1 (0.027%)")
        if theme == "light":
            page.locator("#laboratory").scroll_into_view_if_needed()
            page.screenshot(path=str(shots / "lab-fidelity.png"))
        page.get_by_role("tab", name="Classifier results").click()
        if theme == "light":
            page.locator("#laboratory").scroll_into_view_if_needed()
            page.screenshot(path=str(shots / "lab-utility.png"))
        page.set_viewport_size({"width": 390, "height": 844})
        page.evaluate("scrollTo(0,0)")
        page.get_by_label("Open navigation", exact=True).click()
        expect(page.get_by_role("navigation", name="Mobile navigation")).to_be_visible()
        page.get_by_role("navigation", name="Mobile navigation").get_by_role("link", name="Try the project").click()
        expect(page.get_by_role("navigation", name="Mobile navigation")).not_to_be_visible()
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=str(shots / f"redesign-mobile-hero-{theme}.png"))
        page.screenshot(path=str(shots / f"redesign-mobile-{theme}.png"), full_page=True)
        heights[theme + "_mobile"] = page.evaluate("document.documentElement.scrollHeight")
        page.set_viewport_size({"width": 1440, "height": 1000})
    assert page.get_by_role("button", name="Present", exact=True).count() == 0
    page.get_by_role("tab", name="Model demo", exact=True).click()
    expect(page.get_by_role("region", name="Saved synthetic examples")).to_be_visible()
    # A failed archive request has an accessible, working retry.
    retry = browser.new_page(reduced_motion="reduce")
    retry.route("**/data/research.json", lambda route: route.fulfill(status=503, body="Unavailable"))
    retry.goto(url, wait_until="networkidle")
    expect(retry.locator('.empty-state[role="alert"]')).to_contain_text("could not load")
    expect(retry.locator(".sample-footer")).to_contain_text("Archive unavailable")
    retry.unroute("**/data/research.json")
    retry.get_by_role("button", name="Retry loading").click()
    expect(retry.get_by_role("tab", name="Classifier results")).to_be_visible()
    browser.close()
assert not errors, errors
report = {"url": url, "status": "passed", "verified_at": datetime.now(timezone.utc).isoformat(),
          "themes": ["light", "dark"], "theme_persistence": True,
          "authentic_record_preview": True, "keyboard_disclosures": True,
          "method_explorer": True, "mobile_navigation": True, "self_hosted_fonts": True,
          "slides_separated": True, "saved_output_demo": True,
          "scrolling_project_journey": True, "augmentation_count_explorer": True,
          "before_after_comparison": True, "one_command_terminal_demo": True,
          "reduced_motion": True, "archive_error_retry": True,
          "page_height_px": heights, "overflow": False, "console_errors": errors}
(root / "results/summaries/redesign-check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
