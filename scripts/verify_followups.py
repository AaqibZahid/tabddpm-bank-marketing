"""Reload follow-up models, verify hashes and sample the new split checkpoints."""
import json
import sys
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch

from termdiff.data import FEATURES, ROOT, load_bank, sha256
from termdiff.infer import main as infer

torch.set_num_threads(4)
rows = load_bank().iloc[:3][FEATURES]
files, classifiers = set(), set()
for name in ('improvements', 'generator-tuning'):
    summary = json.loads((ROOT / f'results/summaries/{name}.json').read_text())
    assert summary['metadata']['status'] == 'completed'
    for item in summary['artifact_manifest']:
        path = ROOT / item['path']
        assert path.is_relative_to(ROOT) and path.stat().st_size == item['bytes']
        assert sha256(path) == item['sha256']
        files.add(item['path'])
        if path.suffix == '.joblib':
            bundle = joblib.load(path)
            values = bundle['encoder'].transform(rows[bundle['features']])
            for key in ('classifier', 'calibrated_classifier'):
                if key in bundle:
                    scores = bundle[key].predict_proba(values)
                    assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1)
            classifiers.add(item['path'])
destination = ROOT / 'artifacts/verification/followups'
destination.mkdir(parents=True, exist_ok=True)
split_study = json.loads((ROOT / 'results/summaries/split-study.json').read_text())
for source in split_study['metadata']['sources']:
    assert sha256(ROOT / source['path']) == source['sha256']
    if source['split_seed'] == 42:
        continue
    directory = ROOT / f"results/runs/split-study/split-{source['split_seed']}"
    for item in json.loads((directory / 'results/artifact-manifest.json').read_text()):
        assert sha256(ROOT / item['path']) == item['sha256']
        files.add(item['path'])
    for path in (directory / 'artifacts').glob('classifier-*.joblib'):
        bundle = joblib.load(path)
        scores = bundle['classifier'].predict_proba(bundle['encoder'].transform(rows[bundle['features']]))
        assert np.isfinite(scores).all() and np.allclose(scores.sum(axis=1), 1)
        classifiers.add(path.relative_to(ROOT).as_posix())
    for model in ('tabddpm', 'ctgan'):
        paths = [destination / f"split{source['split_seed']}-{model}-{repeat}.csv" for repeat in (1, 2)]
        for path in paths:
            sys.argv = ['infer', 'generate', '--model', model, '--rows', '1', '--seed', '2026',
                        '--artifact-dir', str(directory / 'artifacts'), '--output', str(path)]
            infer()
        assert paths[0].read_bytes() == paths[1].read_bytes()
        assert pd.read_csv(paths[0]).y.eq('yes').all()
report = {'status': 'passed', 'verified_at': datetime.now(UTC).isoformat(), 'verified_files': len(files),
          'classifier_bundles_loaded': len(classifiers), 'fresh_split_generators_loaded': 4,
          'same_seed_generation': True, 'original_evidence_unchanged': True}
assert sha256(ROOT / 'web/public/data/research.json') == '185d7a476ac4ba642970ecce4cce1b9734c28b2eda7b63f07212a5d137bfeab5'
(ROOT / 'results/summaries/followup-model-check.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(report, indent=2))
