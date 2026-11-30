"""Check completed follow-up evidence, interactive comparisons and downloads."""
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
url = sys.argv[1].rstrip('/')
errors = []
with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={'width': 1440, 'height': 1000}, reduced_motion='reduce')
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.goto(url, wait_until='networkidle', timeout=120000)
    evidence = {}
    for name in ('improvements', 'split-study', 'generator-tuning'):
        response = page.request.get(f'{url}/data/{name}.json')
        assert response.status == 200
        evidence[name] = response.json()
        assert evidence[name]['metadata']['status'] == 'completed'
    follow = evidence['improvements']
    split_study = evidence['split-study']
    assert len(split_study['experiments']) == 57
    frozen = page.request.get(url + '/data/split-protocol.json').body()
    assert hashlib.sha256(frozen).hexdigest() == split_study['metadata']['protocol_sha256']
    table = page.get_by_role('region', name='Weighting and calibration results', exact=True)
    expect(table).to_be_visible()
    for seed in (42, 43, 44):
        page.get_by_label('Follow-up split', exact=True).select_option(str(seed))
        expected = next(row for row in follow['baselines']['experiments'] if row['split_seed'] == seed and row['method'] == 'Class weighted')
        row = table.get_by_role('row').filter(has=page.get_by_role('rowheader', name='Class weighted', exact=True))
        expect(row).to_contain_text(f"{expected['uncalibrated']['pr_auc']:.4f}")
        expect(row).to_contain_text(f"{expected['sigmoid_calibrated']['brier']:.4f}")
    page.get_by_text('Did filtering inconsistent generated rows improve prediction?', exact=True).click()
    page.get_by_text('Would a different training budget help each generator?', exact=True).click()
    page.get_by_text('Do the results depend on the train/test split?', exact=True).click()
    for ratio in (.5, 1):
        page.get_by_role('group', name='Follow-up augmentation ratio', exact=True).get_by_role('button', name=f'{ratio * 100:.0f}% added', exact=True).click()
        for method in ('TabDDPM', 'CTGAN'):
            expected = next(row for row in follow['constraints']['experiments'] if row['method'] == method and row['ratio'] == ratio and row['filtered'])
            region = page.get_by_role('region', name='Constraint filtering results', exact=True)
            row = region.get_by_role('row').filter(has=page.get_by_role('rowheader', name=method, exact=True))
            expect(row).to_contain_text(f"{expected['pr_auc']:.4f}")
            expect(row).to_contain_text('0%')
        expect(page.get_by_role('region', name='Generator split sensitivity', exact=True)).to_contain_text('Random oversampling')
        expect(page.get_by_role('region', name='Per-generator budget selection', exact=True)).to_contain_text('5,000 steps')
    for label, key in [('Download follow-up evidence', 'improvements'), ('Download split-study evidence', 'split-study'), ('Download tuning evidence', 'generator-tuning')]:
        with page.expect_download() as download:
            page.get_by_role('link', name=label, exact=True).click()
        assert json.loads(Path(download.value.path()).read_text()) == evidence[key]
    for theme in ('light', 'dark'):
        if page.locator('html').get_attribute('data-theme') != theme:
            page.get_by_role('button', name=f'Switch to {theme} mode', exact=True).click()
        for width in (320, 390, 768, 1440):
            page.set_viewport_size({'width': width, 'height': 1000})
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), (theme, width)
        page.locator('#further-checks').scroll_into_view_if_needed()
        page.screenshot(path=str(ROOT / f'.cache/follow-up-{theme}.png'))
    browser.close()
assert not errors, errors
report = {'status': 'passed', 'url': url, 'verified_at': datetime.now(UTC).isoformat(),
          'actual_evidence': True, 'split_evaluations': 57, 'weighting_calibration': True,
          'constraint_filtering': True, 'per_model_budget_selection': True,
          'downloads': True, 'themes': ['light', 'dark'], 'overflow': False, 'console_errors': errors}
(ROOT / 'results/summaries/followup-browser-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
