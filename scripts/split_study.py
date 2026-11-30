"""Retrain both generators on isolated splits; preserve every original artifact."""
import json
import statistics
import subprocess
import sys
from datetime import UTC, datetime

from termdiff.campaign import verify_training_inputs
from termdiff.data import ROOT, sha256


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8', newline='\n')
    temporary.replace(path)


def main():
    original_path = ROOT / 'results/summaries/research.json'
    original = json.loads(original_path.read_text(encoding='utf-8'))
    config = json.loads((ROOT / 'configs/research.json').read_text())
    assert original['metadata']['config'] == config
    for item in json.loads((ROOT / 'results/summaries/artifact-manifest.json').read_text()):
        assert sha256(ROOT / item['path']) == item['sha256']
    protocol = {
        'study': 'exploratory-generator-split-sensitivity', 'split_seeds': [42, 43, 44],
        'generator_seed': 42, 'sampling_seeds': [42, 43, 44], 'base_config': config,
        'original_sha256': sha256(original_path),
        'selection': 'Original budget unchanged; L2 chosen on each split validation AP using real-only, shared across all methods; per-condition thresholds from validation F1.',
        'test_policy': 'Evaluation only. All methods and settings fixed before these new runs. Original tests were previously observed; this is exploratory.',
        'aggregation': 'Average sampling draws within split, then mean and sample SD across three split means. Splits overlap and are not independent population replications.',
    }
    frozen = ROOT / 'results/summaries/split-protocol.json'
    if frozen.exists():
        assert json.loads(frozen.read_text()) == protocol, 'Frozen split protocol changed'
    else:
        write(frozen, protocol)
    sources = [(42, original_path, original)]
    base = ROOT / 'results/runs/split-study'
    for seed in (43, 44):
        directory = base / f'split-{seed}'
        selected = json.loads(json.dumps(config))
        selected.update(split_seed=seed, classifier_seed=42, run_id=f'exploratory-split-{seed}')
        config_path = directory / 'config.json'
        write(config_path, selected)
        path = directory / 'results/research.json'
        if path.exists():
            result = json.loads(path.read_text(encoding='utf-8'))
            assert result['metadata']['status'] == 'completed'
            assert result['metadata']['config'] == selected
            verify_training_inputs(directory, selected)
        else:
            write(base / 'status.json', {'status': 'training', 'split_seed': seed, 'started_at': datetime.now(UTC).isoformat()})
            print(f'Training fresh TabDDPM and CTGAN on split {seed}; log {directory / "run.log"}', flush=True)
            with (directory / 'run.log').open('a', encoding='utf-8') as stream:
                subprocess.run([sys.executable, '-m', 'termdiff.run', '--config', str(config_path),
                                '--run-dir', str(directory), '--resume'], cwd=ROOT,
                               stdout=stream, stderr=subprocess.STDOUT, check=True)
            result = json.loads(path.read_text(encoding='utf-8'))
        for item in json.loads((directory / 'results/artifact-manifest.json').read_text()):
            assert sha256(ROOT / item['path']) == item['sha256']
        sources.append((seed, path, result))
    experiments = [{**row, 'split_seed': seed} for seed, _, result in sources for row in result['experiments']]
    assert len(experiments) == 57
    conditions = []
    for method in ('Real only', 'Random oversampling', 'CTGAN', 'TabDDPM'):
        for ratio in ((0,) if method == 'Real only' else (.5, 1.0)):
            metrics = {}
            for metric in ('pr_auc', 'precision', 'recall', 'f1'):
                means = [statistics.mean(row[metric] for row in experiments if row['method'] == method
                         and row['ratio'] == ratio and row['split_seed'] == seed) for seed in (42, 43, 44)]
                metrics[metric] = {'mean': statistics.mean(means), 'sd': statistics.stdev(means), 'split_means': means}
            conditions.append({'method': method, 'ratio': ratio, 'metrics': metrics})
    summary = {'metadata': {'status': 'completed', 'study': protocol['study'], 'generated_at': datetime.now(UTC).isoformat(),
                            'protocol_sha256': sha256(frozen), 'split_seeds': [42, 43, 44],
                            'sources': [{'split_seed': seed, 'path': str(path.relative_to(ROOT)).replace('\\', '/'), 'sha256': sha256(path)} for seed, path, _ in sources]},
               'conditions': conditions, 'experiments': experiments,
               'limitations': ['Exploratory after original test inspection.', 'Random partitions overlap; SD is descriptive, not a significance test.',
                               'One generator training seed per split; limited CPU budget unchanged.', 'Not a temporal or subgroup-fairness evaluation.']}
    write(ROOT / 'results/summaries/split-study.json', summary)
    write(base / 'status.json', {'status': 'completed', 'completed_at': datetime.now(UTC).isoformat()})
    print('Completed 57 evaluations across three independently fitted data splits.', flush=True)


if __name__ == '__main__':
    main()
