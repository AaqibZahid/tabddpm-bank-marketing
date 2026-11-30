'use client';

import { useEffect, useId, useState } from 'react';
import styles from './training-variability.module.css';

type Metric = 'pr_auc' | 'f1' | 'precision' | 'recall';
type Method = 'Real only' | 'Random oversampling' | 'CTGAN' | 'TabDDPM';
type Measurement = { mean: number; sd: number | null; unit_means: number[]; mean_within_training_sd: number | null };
type Condition = {
  method: Method;
  ratio: number;
  training_seeds: number[];
  evaluations: number;
  independent_units: number;
  sd_unit: string;
  metrics: Record<Metric, Measurement>;
};
export type ExtensionStudy = {
  metadata: {
    status: 'completed';
    study: string;
    generated_at: string;
    training_seeds: number[];
    sampling_seeds: number[];
    split_seed: number;
    classifier_seed: number;
    selected_budget: 'base' | 'long';
    original_test_previously_observed: boolean;
    selection: { base_validation_ap: number; long_validation_ap: number; validation_gain: number; selected_budget: 'base' | 'long'; selection_uses_test: boolean };
  };
  conditions: Condition[];
  limitations: string[];
};

const metricNames: Record<Metric, string> = { pr_auc: 'PR-AUC', f1: 'F1', precision: 'Precision', recall: 'Recall' };
const methods: Method[] = ['Real only', 'Random oversampling', 'CTGAN', 'TabDDPM'];
const metrics = Object.keys(metricNames) as Metric[];
const score = (value: number) => value.toFixed(4);
const probability = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const threeSeeds = (value: unknown): value is number[] => Array.isArray(value) && value.length === 3 && new Set(value).size === 3 && value.every(Number.isInteger);

// Only a completed, full comparison can enter the UI; partial training is not evidence.
export function isExtensionStudy(value: unknown): value is ExtensionStudy {
  if (!record(value) || !record(value.metadata) || !Array.isArray(value.conditions) || !Array.isArray(value.limitations)) return false;
  const meta = value.metadata;
  if (meta.status !== 'completed' || meta.study !== 'exploratory-training-seed-extension' || !threeSeeds(meta.training_seeds) || !threeSeeds(meta.sampling_seeds)) return false;
  if (meta.split_seed !== 42 || meta.classifier_seed !== 42 || meta.original_test_previously_observed !== true || typeof meta.generated_at !== 'string' || !Number.isFinite(Date.parse(meta.generated_at))) return false;
  if (!['base', 'long'].includes(String(meta.selected_budget)) || !record(meta.selection) || meta.selection.selected_budget !== meta.selected_budget || meta.selection.selection_uses_test !== false) return false;
  if (!probability(meta.selection.base_validation_ap) || !probability(meta.selection.long_validation_ap) || typeof meta.selection.validation_gain !== 'number' || !Number.isFinite(meta.selection.validation_gain)) return false;
  if (value.conditions.length !== 7 || !value.limitations.every(item => typeof item === 'string')) return false;
  const seen = new Set<string>();
  for (const condition of value.conditions) {
    if (!record(condition) || !methods.includes(condition.method as Method) || !record(condition.metrics) || !Array.isArray(condition.training_seeds)) return false;
    const generator = condition.method === 'CTGAN' || condition.method === 'TabDDPM';
    const reference = condition.method === 'Real only';
    if (reference ? condition.ratio !== 0 : condition.ratio !== .5 && condition.ratio !== 1) return false;
    const key = `${condition.method}-${condition.ratio}`;
    if (seen.has(key)) return false;
    seen.add(key);
    const units = reference ? 1 : 3;
    if (condition.independent_units !== units || condition.evaluations !== (generator ? 9 : units)) return false;
    if (generator ? !threeSeeds(condition.training_seeds) || !condition.training_seeds.every(seed => (meta.training_seeds as number[]).includes(seed)) : condition.training_seeds.length !== 0) return false;
    for (const metric of metrics) {
      const measurement = condition.metrics[metric];
      if (!record(measurement) || !probability(measurement.mean) || !Array.isArray(measurement.unit_means) || measurement.unit_means.length !== units || !measurement.unit_means.every(probability)) return false;
      if (reference ? measurement.sd !== null : !probability(measurement.sd)) return false;
      if (generator ? !probability(measurement.mean_within_training_sd) : measurement.mean_within_training_sd !== null) return false;
    }
  }
  return true;
}

function UnitPlot({ conditions, metric }: { conditions: Condition[]; metric: Metric }) {
  const titleId = useId();
  const x = (value: number) => 175 + value * 450;
  return <figure className={styles.plot} tabIndex={0} aria-label={`${metricNames[metric]} comparison plot. On narrow screens, scroll horizontally to inspect the full scale.`}>
    <svg viewBox="0 0 660 224" role="img" aria-labelledby={titleId}>
      <title id={titleId}>{metricNames[metric]} from independent units. Circles show generator training-seed means or oversampling draws. A diamond shows each method’s mean. Exact values follow in the table.</title>
      {[0, .25, .5, .75, 1].map(value => <g key={value}><line x1={x(value)} x2={x(value)} y1="20" y2="193" stroke="var(--line)"/><text x={x(value)} y="215" textAnchor="middle" fill="var(--silver)" fontSize="10">{value}</text></g>)}
      {conditions.map((condition, index) => {
        const measurement = condition.metrics[metric];
        const y = 40 + index * 46;
        const color = condition.method === 'Real only' ? 'var(--chart-real)' : condition.method === 'TabDDPM' ? 'var(--chart-diffusion)' : 'var(--chart-gan)';
        const lower = x(Math.max(0, measurement.mean - (measurement.sd ?? 0)));
        const upper = x(Math.min(1, measurement.mean + (measurement.sd ?? 0)));
        return <g key={condition.method}>
          <text x="0" y={y + 4} fill="var(--paper)" fontSize="12">{condition.method}</text>
          {measurement.sd !== null && <><line x1={lower} x2={upper} y1={y} y2={y} stroke={color} strokeWidth="2"/><path d={`M${lower} ${y - 5}v10M${upper} ${y - 5}v10`} stroke={color}/></>}
          {measurement.unit_means.map((value, unit) => <circle key={unit} cx={x(value)} cy={y + (unit - (measurement.unit_means.length - 1) / 2) * 9} r="4" fill="var(--raised)" stroke={color} strokeWidth="1.8"/>)}
          <path d={`M${x(measurement.mean)} ${y - 5}l5 5-5 5-5-5Z`} fill={color}/>
        </g>;
      })}
    </svg>
    <figcaption>Circles: independent units. Diamond: mean. Whiskers: ±1 sample SD, not a confidence interval. Scale: 0 to 1.</figcaption>
  </figure>;
}

export default function TrainingVariability() {
  const [study, setStudy] = useState<ExtensionStudy | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [ratio, setRatio] = useState(.5);
  const [metric, setMetric] = useState<Metric>('pr_auc');
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    setStudy(null);
    fetch('/data/extension.json', { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error('The completed extension archive is unavailable.');
      const value: unknown = await response.json();
      if (!isExtensionStudy(value)) throw new Error('The extension archive is incomplete or has an unsupported format.');
      setStudy(value);
    }).catch(error => { if (error.name !== 'AbortError') setError(error.message); });
    return () => controller.abort();
  }, [attempt]);
  if (!study) return <div className="empty-state" role={error ? 'alert' : 'status'}><h3>{error ? 'The training-seed study could not load.' : 'Loading the training-seed study.'}</h3><p>{error || 'Fetching completed experiments and their validation-selected configuration.'}</p>{error && <button className="button secondary" onClick={() => setAttempt(value => value + 1)}>Retry training-seed study</button>}</div>;
  const conditions = methods.map(method => study.conditions.find(condition => condition.method === method && (method === 'Real only' || condition.ratio === ratio))!);
  const selection = study.metadata.selection;
  return <div className={styles.panel}>
    <div className={styles.intro}><h3>Does the finding survive retraining?</h3><p>Three separately trained generators per method. Three sampling draws per trained model. The split and classifier stay fixed.</p></div>
    <div className="control-row"><div className="segmented" role="group" aria-label="Training variability augmentation ratio"><span>Added minority rows</span>{[.5, 1].map(value => <button key={value} aria-pressed={ratio === value} onClick={() => setRatio(value)}>{value * 100}%</button>)}</div><label className="select-control">Training variability metric <select value={metric} onChange={event => setMetric(event.target.value as Metric)}>{metrics.map(key => <option key={key} value={key}>{metricNames[key]}</option>)}</select></label></div>
    <UnitPlot conditions={conditions} metric={metric}/>
    <div className="table-scroll" role="region" tabIndex={0} aria-label="Independent training-seed comparison"><table><thead><tr><th>Training population</th><th>Mean {metricNames[metric]}</th><th>SD across units</th><th>Independent units</th><th>Evaluations</th></tr></thead><tbody>{conditions.map(condition => <tr key={condition.method}><th>{condition.method}</th><td className="emphasis">{score(condition.metrics[metric].mean)}</td><td>{condition.metrics[metric].sd === null ? 'Not estimated' : score(condition.metrics[metric].sd)}</td><td>{condition.training_seeds.length ? '3 training-seed means' : condition.method === 'Real only' ? '1 fixed reference' : '3 oversampling draws'}</td><td>{condition.evaluations}</td></tr>)}</tbody></table></div>
    <p className="result-finding">Generator SD is calculated across three training-seed means. Nine nested sampling evaluations are not nine independent generator fits. Real-only and oversampling references are counted once across the study.</p>
    <details className={styles.details}><summary>Inspect the independent values and budget selection</summary><div className={styles.detailBody}>
      <div className="table-scroll" role="region" tabIndex={0} aria-label="Independent unit values"><table><thead><tr><th>Training population</th>{study.metadata.training_seeds.map(seed => <th key={seed}>Seed {seed}</th>)}<th>Mean sampling SD</th></tr></thead><tbody>{conditions.map(condition => <tr key={condition.method}><th>{condition.method}</th>{study.metadata.training_seeds.map((seed, index) => { const value = condition.metrics[metric].unit_means[condition.training_seeds.length ? condition.training_seeds.indexOf(seed) : index]; return <td key={seed}>{value === undefined ? '—' : score(value)}</td>; })}<td>{condition.metrics[metric].mean_within_training_sd === null ? 'Not applicable' : score(condition.metrics[metric].mean_within_training_sd)}</td></tr>)}</tbody></table></div>
      <p className="micro">For generators, each seed value averages three sampling draws. Oversampling columns are draw seeds; real-only has one fixed reference.</p>
      <p><strong>{study.metadata.selected_budget === 'long' ? 'Longer budget selected:' : 'Original budget retained:'}</strong> {study.metadata.selected_budget === 'long' ? '5,000 diffusion steps and 60 CTGAN epochs.' : '2,500 diffusion steps and 30 CTGAN epochs.'} Mean validation AP was {score(selection.base_validation_ap)} for the original budget and {score(selection.long_validation_ap)} for the longer budget ({selection.validation_gain >= 0 ? '+' : ''}{score(selection.validation_gain)}).</p>
      <p className="micro">The longer budget required at least 0.001 validation AP improvement across both generators, both ratios and three draws at training seed 42. Otherwise the cheaper budget was retained. Selection did not use test scores. Split seed {study.metadata.split_seed}; classifier seed {study.metadata.classifier_seed}.</p>
      <p className="micro">Exploratory extension: the original test results had already been observed. One split and three training seeds do not establish temporal generalization or statistical significance.</p>
      <ul className={styles.limitations}>{study.limitations.map((limitation, index) => <li key={index}>{limitation}</li>)}</ul>
    </div></details>
    <div className={styles.footer}><span className="micro">Authentic, precomputed experiments</span><a className="text-link" href="/data/extension.json" download>Download training-seed results <span aria-hidden="true">↓</span></a></div>
  </div>;
}
