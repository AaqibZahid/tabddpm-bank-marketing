'use client';

import { useEffect, useState } from 'react';
import styles from './research-updates.module.css';

type Metrics = { pr_auc: number; precision: number; recall: number; f1: number; brier: number; ece: number };
type FollowUp = {
  metadata: { status: string; study: string };
  baselines: { experiments: { method: string; ratio: number; split_seed: number; uncalibrated: Metrics; sigmoid_calibrated: Metrics }[] };
  constraints: { pools: Record<string, { original_violation_rate: number; filtered_violation_rate: number }>; experiments: (Metrics & { method: string; ratio: number; filtered: boolean })[] };
};
type SplitStudy = {
  metadata: { status: string; study: string; split_seeds: number[] };
  conditions: { method: string; ratio: number; metrics: { pr_auc: { mean: number; sd: number; split_means: number[] } } }[];
};
type BudgetStudy = {
  metadata: { status: string; study: string; protocol: { selection_uses_test: boolean } };
  selection: { model: string; base_validation_ap: number; long_validation_ap: number; validation_gain: number; selected_budget: string }[];
  conditions: { model: string; ratio: number; metrics: { pr_auc: { mean: number; sd: number } }; delta_pr_auc_vs_real: number }[];
};
const score = (value: number) => value.toFixed(4);
const change = (value: number) => `${value >= 0 ? '+' : ''}${score(value)}`;
const probability = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;

function validFollowUp(value: FollowUp) {
  return value?.metadata?.status === 'completed' && value.metadata.study === 'exploratory-quality-and-baseline-checks'
    && value.baselines?.experiments?.length === 12 && value.constraints?.experiments?.length === 8
    && value.baselines.experiments.every(row => [42, 43, 44].includes(row.split_seed)
      && ['uncalibrated', 'sigmoid_calibrated'].every(key => Object.values(row[key as 'uncalibrated' | 'sigmoid_calibrated']).filter(v => typeof v === 'number').every(probability)))
    && ['tabddpm', 'ctgan'].every(key => probability(value.constraints.pools?.[key]?.original_violation_rate) && value.constraints.pools[key].filtered_violation_rate === 0);
}

export default function ResearchUpdates() {
  const [data, setData] = useState<FollowUp | null>(null);
  const [splits, setSplits] = useState<SplitStudy | null>(null);
  const [tuning, setTuning] = useState<BudgetStudy | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const [split, setSplit] = useState(42);
  const [ratio, setRatio] = useState(.5);
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    Promise.all(['/data/improvements.json', '/data/split-study.json', '/data/generator-tuning.json'].map(async path => {
      const response = await fetch(path, { signal: controller.signal });
      if (!response.ok) throw new Error('The completed follow-up evidence could not load.');
      return response.json();
    })).then(values => {
      const [followUp, splitStudy, budgetStudy] = values as [FollowUp, SplitStudy, BudgetStudy];
      if (!validFollowUp(followUp) || splitStudy?.metadata?.status !== 'completed' || splitStudy.metadata.study !== 'exploratory-generator-split-sensitivity'
        || splitStudy.conditions?.length !== 7 || splitStudy.metadata.split_seeds.join(',') !== '42,43,44'
        || !splitStudy.conditions.every(row => probability(row.metrics?.pr_auc?.mean) && row.metrics.pr_auc.split_means.length === 3)
        || budgetStudy?.metadata?.status !== 'completed' || budgetStudy.metadata.study !== 'exploratory-per-generator-budget-selection'
        || budgetStudy.metadata.protocol?.selection_uses_test !== false || budgetStudy.selection?.length !== 2 || budgetStudy.conditions?.length !== 4) throw new Error('The follow-up evidence is incomplete.');
      setData(followUp); setSplits(splitStudy); setTuning(budgetStudy);
    }).catch(error => { if (error.name !== 'AbortError') setError(error.message); });
    return () => controller.abort();
  }, [attempt]);
  const rows = data?.baselines.experiments.filter(row => row.split_seed === split && (row.ratio === 0 || row.ratio === ratio)) ?? [];
  const baseline = rows.find(row => row.method === 'Real only')?.uncalibrated.pr_auc ?? 0;
  return <section id="further-checks" className={styles.section} aria-labelledby="follow-up-title">
    <div className={styles.heading}><h2 id="follow-up-title">Follow-up experiments</h2><p>We added a simpler imbalance baseline, checked probability calibration, filtered one inconsistent feature relationship, and retrained the generators on different splits.</p></div>
    <p className={styles.caveat}>These are exploratory follow-ups after seeing the original results. Their methods were fixed before the new evaluations. They add evidence; they do not replace the original study or establish statistical significance.</p>
    {!data || !splits || !tuning ? <div className="empty-state" role={error ? 'alert' : 'status'}><p>{error || 'Loading the completed follow-up checks…'}</p>{error && <button className="button secondary" onClick={() => setAttempt(value => value + 1)}>Retry follow-up evidence</button>}</div> : <>
      <div className={styles.controls}><label>Follow-up split<select aria-label="Follow-up split" value={split} onChange={event => setSplit(Number(event.target.value))}>{[42, 43, 44].map(seed => <option key={seed} value={seed}>Split seed {seed}</option>)}</select></label><div className="segmented" role="group" aria-label="Follow-up augmentation ratio">{[.5, 1].map(value => <button key={value} aria-pressed={ratio === value} onClick={() => setRatio(value)}>{value * 100}% added</button>)}</div></div>
      <h3>Class weighting and probability calibration</h3><p><strong>Class weighting</strong> makes errors on subscribers more costly during training. It creates no records. <strong>Calibration</strong> adjusts the classifier’s scores using a separate half of the validation data. The other half selects settings and decision thresholds; test data only measures the result.</p>
      <div className="table-scroll" role="region" tabIndex={0} aria-label="Weighting and calibration results"><table><thead><tr><th>Training method</th><th>AP before calibration</th><th>Change from real-only</th><th>Brier before</th><th>Brier after calibration</th></tr></thead><tbody>{rows.map(row => <tr key={row.method}><th>{row.method}{row.ratio > 0 ? ` +${row.ratio * 100}%` : ''}</th><td>{score(row.uncalibrated.pr_auc)}</td><td>{row.method === 'Real only' ? 'Reference' : change(row.uncalibrated.pr_auc - baseline)}</td><td>{score(row.uncalibrated.brier)}</td><td>{score(row.sigmoid_calibrated.brier)}</td></tr>)}</tbody></table></div>
      <p className="micro">AP is higher-is-better; Brier loss is lower-is-better. Calibration can improve probability estimates without improving ranking. This follow-up uses a different validation partition from the original study, so compare methods within this table. Scores remain historical model estimates, not verified customer probabilities.</p>
      <details className={styles.details}><summary>Would a different training budget help each generator?</summary><div><p>The earlier extension selected one shared budget using pooled validation scores. Here, each generator separately compares the same two training budgets. The longer budget must improve its mean validation AP by at least 0.001; otherwise we keep the cheaper option. Only after that choice do we evaluate the selected model on the original real test set.</p><div className="table-scroll" role="region" tabIndex={0} aria-label="Per-generator budget selection"><table><thead><tr><th>Generator</th><th>Base validation AP</th><th>Long validation AP</th><th>Selected budget</th><th>Selected test AP</th><th>Change from real-only</th></tr></thead><tbody>{tuning.selection.map(item => { const result = tuning.conditions.find(row => row.model === item.model && row.ratio === ratio)!; return <tr key={item.model}><th>{item.model === 'tabddpm' ? 'TabDDPM' : 'CTGAN'}</th><td>{score(item.base_validation_ap)}</td><td>{score(item.long_validation_ap)}</td><td>{item.model === 'tabddpm' ? item.selected_budget === 'long' ? '5,000 steps' : '2,500 steps' : item.selected_budget === 'long' ? '60 epochs' : '30 epochs'}</td><td>{score(result.metrics.pr_auc.mean)}</td><td>{change(result.delta_pr_auc_vs_real)}</td></tr>; })}</tbody></table></div><p className="micro">Original split, generator seed 42 and three sampling draws. Two budget candidates are limited tuning, not an exhaustive search or proof of the best possible generator. The earlier frozen extension decision remains unchanged.</p></div></details>
      <details className={styles.details}><summary>Did filtering inconsistent generated rows improve prediction?</summary><div><p>In the real training data, no previous contact means both <code>pdays = −1</code> and <code>previous = 0</code>. We keep only generated rows that satisfy this relationship, then draw additional rows from the same saved generator to preserve the matched augmentation count. This fixes one measured inconsistency, not every possible data-quality problem.</p>
        <div className="table-scroll" role="region" tabIndex={0} aria-label="Constraint filtering results"><table><thead><tr><th>Generator</th><th>Inconsistent before</th><th>After filtering</th><th>AP unfiltered</th><th>AP filtered</th><th>Change</th></tr></thead><tbody>{(['tabddpm', 'ctgan'] as const).map(key => { const name = key === 'tabddpm' ? 'TabDDPM' : 'CTGAN'; const before = data.constraints.experiments.find(row => row.method === name && row.ratio === ratio && !row.filtered)!; const after = data.constraints.experiments.find(row => row.method === name && row.ratio === ratio && row.filtered)!; return <tr key={key}><th>{name}</th><td>{(data.constraints.pools[key].original_violation_rate * 100).toFixed(2)}%</td><td>0%</td><td>{score(before.pr_auc)}</td><td>{score(after.pr_auc)}</td><td>{change(after.pr_auc - before.pr_auc)}</td></tr>; })}</tbody></table></div><p className="micro">Original split and generator seed 42 only. Better consistency does not automatically imply better prediction, realism or privacy.</p></div></details>
      <details className={styles.details}><summary>Do the results depend on the train/test split?</summary><div><p>Both generators were fitted afresh for each split, using only that split’s training records. Each split has three sampling draws per generator and matched classifier comparisons. The table averages those draws within each split, then summarizes the three split means.</p><div className="table-scroll" role="region" tabIndex={0} aria-label="Generator split sensitivity"><table><thead><tr><th>Training method</th>{[42, 43, 44].map(seed => <th key={seed}>Split {seed} AP</th>)}<th>Mean AP</th><th>SD</th></tr></thead><tbody>{splits.conditions.filter(row => row.ratio === 0 || row.ratio === ratio).map(row => <tr key={row.method}><th>{row.method}</th>{row.metrics.pr_auc.split_means.map((value, i) => <td key={i}>{score(value)}</td>)}<td>{score(row.metrics.pr_auc.mean)}</td><td>{score(row.metrics.pr_auc.sd)}</td></tr>)}</tbody></table></div><p className="micro">57 classifier evaluations across three random splits. Partitions overlap, so these are not independent population replications. One generator training seed per split; the original budget is unchanged. This is not a temporal evaluation.</p></div></details>
      <div className={styles.downloads}><a className="text-link" href="/data/improvements.json" download>Download follow-up evidence</a><a className="text-link" href="/data/split-study.json" download>Download split-study evidence</a><a className="text-link" href="/data/generator-tuning.json" download>Download tuning evidence</a></div>
    </>}
  </section>;
}
