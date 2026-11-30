'use client';

import { useEffect, useState } from 'react';
import { MotionConfig, motion, useReducedMotion } from 'motion/react';
import * as Tabs from '@radix-ui/react-tabs';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend, Cell } from 'recharts';

import SampleNotebook from './sample-notebook';
import ProjectJourney, { ExecutionGuide } from './project-journey';
import TrainingVariability from './training-variability';
import RunProject from './run-project';
import ResearchUpdates from './research-updates';
import { MobileNavigation, ReadingProgress, ThemeToggle, useTheme } from './experience';

type Row = Record<string, string | number>;
type Experiment = { method: string; ratio: number; seed: number; synthetic_rows: number; precision: number; recall: number; f1: number; pr_auc: number; threshold: number; train_seconds: number; validation_pr_auc: number };
type Fidelity = { mean_ks: number; mean_categorical_tv: number; correlation_mae: number; raw_invalid_value_rate: number; invalid_value_rate: number; semantic_contact_violation_rate: number; exact_train_match_count: number; exact_train_match_rate: number; nearest_neighbor: { synthetic_to_train_median: number; holdout_to_train_median: number } };
type Generator = { training_seconds: number; sampling_seconds: number; steps?: number; epochs?: number; fidelity: Fidelity };
type Bins = { feature: string; bins: { label: string; real: number; tabddpm: number; ctgan: number }[] };
type Research = {
  metadata: { status: string; generated_at: string; seed: number; split_seed: number; device: string; run_id: string; generator_training_seeds: number[]; sampling_seeds: number[]; classifier: { name: string; parameters: Record<string, unknown> } };
  dataset: { name: string; rows: number; features: number; removed: string[]; splits: Record<string, { rows: number; positive: number; negative: number }> };
  experiments: Experiment[];
  generators: Record<'tabddpm' | 'ctgan', Generator>;
  distributions: { numeric: Bins[]; categorical: Bins[] };
  correlations: { features: string[]; real: number[][]; tabddpm: number[][]; ctgan: number[][] };
  records: Record<'real' | 'tabddpm' | 'ctgan', Row[]>;
  limitations: string[];
  references: { title: string; url: string }[];
};
type Metric = 'pr_auc' | 'f1' | 'precision' | 'recall';
const metricNames: Record<Metric, string> = { pr_auc: 'PR-AUC', f1: 'F1', precision: 'Precision', recall: 'Recall' };
const pct = (n: number) => `${(n * 100).toFixed(1)}%`;
const decimal = (n: number) => n.toFixed(3);
const number = (n: number) => n.toLocaleString('en-US');
const fidelityValue = (fidelity: Fidelity, key: Exclude<keyof Fidelity, 'nearest_neighbor'>) => key === 'exact_train_match_rate'
  ? `${fidelity.exact_train_match_count} (${(fidelity[key] * 100).toFixed(3)}%)`
  : key.endsWith('_rate') ? `${(fidelity[key] * 100).toFixed(2)}%` : decimal(fidelity[key]);

function Icon({ name, size = 19 }: { name: 'arrow' | 'play' | 'download' | 'close' | 'previous' | 'next' | 'expand'; size?: number }) {
  const paths = { arrow: 'M4 12h16M14 6l6 6-6 6', play: 'm8 5 11 7-11 7V5Z', download: 'M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5', close: 'm5 5 14 14M19 5 5 19', previous: 'm15 5-7 7 7 7', next: 'm9 5 7 7-7 7', expand: 'M9 3H3v6m12-6h6v6M3 15v6h6m6 0h6v-6' };
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true"><path d={paths[name]} /></svg>;
}

function MethodTick({ x = 0, y = 0, payload }: { x?: number | string; y?: number | string; payload?: { value: string } }) {
  const lines = payload?.value === 'Random oversampling' ? ['Random', 'oversampling'] : [payload?.value ?? ''];
  return <text x={x} y={Number(y) + 13} textAnchor="middle" fill="var(--silver)" fontSize={11}>{lines.map((line, index) => <tspan key={line} x={x} dy={index ? 14 : 0}>{line}</tspan>)}</text>;
}

function ResultsChart({ data, ratio, metric }: { data: Research; ratio: number; metric: Metric }) {
  const values = summarize(data.experiments, ratio);
  const reduced = useReducedMotion();
  return <div className="chart" role="img" aria-label={`${metricNames[metric]} by training method at ${ratio * 100}% augmentation. Exact values are available in the table below.`}>
    <ResponsiveContainer width="100%" height="100%"><BarChart data={values} margin={{ top: 18, right: 10, bottom: 5, left: -20 }} barSize={48}>
      <CartesianGrid vertical={false} stroke="var(--line)"/><XAxis dataKey="method" tick={<MethodTick/>} height={46} tickLine={false} axisLine={false} interval={0}/><YAxis domain={[0, 1]} tick={{ fill: 'var(--silver)', fontSize: 12 }} tickLine={false} axisLine={false}/>
      <Tooltip cursor={{ fill: 'var(--hover)' }} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', color: 'var(--paper)', borderRadius: 8 }} formatter={(value) => [Number(value).toFixed(4), metricNames[metric]]}/><Bar dataKey={metric} radius={[5, 5, 0, 0]} isAnimationActive={!reduced} animationDuration={650}>{values.map(value => <Cell key={value.method} fill={value.method === 'Real only' ? 'var(--chart-real)' : value.method === 'TabDDPM' ? 'var(--chart-diffusion)' : 'var(--chart-gan)'}/>)}</Bar>
    </BarChart></ResponsiveContainer>
  </div>;
}

function summarize(experiments: Experiment[], ratio: number) {
  return ['Real only', 'Random oversampling', 'CTGAN', 'TabDDPM'].flatMap(method => {
    const rows = experiments.filter(e => e.method === method && (method === 'Real only' || e.ratio === ratio));
    if (!rows.length) return [];
    const avg = (key: Metric) => rows.reduce((s, e) => s + e[key], 0) / rows.length;
    return [{ method, precision: avg('precision'), recall: avg('recall'), f1: avg('f1'), pr_auc: avg('pr_auc'), count: rows.length, pr_min: Math.min(...rows.map(e => e.pr_auc)), pr_max: Math.max(...rows.map(e => e.pr_auc)), synthetic_rows: rows[0].synthetic_rows }];
  });
}

function EvidenceTable({ data, ratio }: { data: Research; ratio: number }) {
  return <div className="table-scroll" role="region" tabIndex={0} aria-label="Classifier evaluation results"><table><thead><tr><th>Training population</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th><th>PR-AUC range</th><th>Runs</th></tr></thead><tbody>{summarize(data.experiments, ratio).map(r => <tr key={r.method}><th>{r.method}</th><td>{decimal(r.precision)}</td><td>{decimal(r.recall)}</td><td>{decimal(r.f1)}</td><td className="emphasis">{decimal(r.pr_auc)}</td><td>{decimal(r.pr_min)}–{decimal(r.pr_max)}</td><td>{r.count}</td></tr>)}</tbody></table></div>;
}

function Laboratory({ data, error, reload }: { data: Research | null; error: string; reload: () => void }) {
  const [activeTab, setActiveTab] = useState('demo');
  const [ratio, setRatio] = useState(.5);
  const [metric, setMetric] = useState<Metric>('pr_auc');
  const [source, setSource] = useState<'real' | 'tabddpm' | 'ctgan'>('tabddpm');
  const [feature, setFeature] = useState('age');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(0);
  const [correlation, setCorrelation] = useState<'real' | 'tabddpm' | 'ctgan'>('tabddpm');
  const means = data ? summarize(data.experiments, ratio) : [];
  const realResult = means.find(row => row.method === 'Real only');
  const diffusionResult = means.find(row => row.method === 'TabDDPM');
  const distributions = data ? [...data.distributions.numeric, ...data.distributions.categorical] : [];
  const distribution = distributions.find(d => d.feature === feature) ?? distributions[0];
  const records = (data?.records[source] ?? []).filter(row => Object.values(row).join(' ').toLowerCase().includes(search.toLowerCase()));
  const columns = records[0] ? Object.keys(records[0]) : [];
  return <section id="laboratory" className="laboratory section-shell">
    <span className="journey-lab-step">6 / Explore the evidence</span>
    <div className="section-heading"><div><h2>Experiment results and model demo</h2><p>Generate new records in the local lab, or inspect the saved outputs and completed experiments here.</p></div><span className="data-label"><span className="status-dot"/>{data ? activeTab === 'training' ? 'Independent training-seed extension' : activeTab === 'demo' ? 'Saved outputs or local execution' : 'Original run · precomputed evidence' : 'Experiment archive'}</span></div>
    {!data ? <div className="empty-state" role={error ? 'alert' : 'status'}><h3>{error ? 'The experiment archive could not load.' : 'Loading the experiment archive.'}</h3><p>{error || 'Fetching the published measurements and generated examples.'}</p>{error && <button className="button secondary" onClick={reload}>Retry loading</button>}</div> : <Tabs.Root defaultValue="demo" onValueChange={setActiveTab} className="lab-tabs">
      <Tabs.List className="tab-list" aria-label="Research tools"><Tabs.Trigger value="demo">Model demo{activeTab === 'demo' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger><Tabs.Trigger value="utility">Classifier results{activeTab === 'utility' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger><Tabs.Trigger value="training">Training variability{activeTab === 'training' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger><Tabs.Trigger value="fidelity">Data quality{activeTab === 'fidelity' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger><Tabs.Trigger value="records">Generated records{activeTab === 'records' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger><Tabs.Trigger value="provenance">Experiment details{activeTab === 'provenance' && <motion.i layoutId="laboratory-active"/>}</Tabs.Trigger></Tabs.List>
      <Tabs.Content value="demo" className="tab-panel"><RunProject records={data.records}/></Tabs.Content>
      <Tabs.Content value="training" className="tab-panel"><TrainingVariability/></Tabs.Content>
      <Tabs.Content value="utility" className="tab-panel">
        <div className="control-row"><div className="segmented" role="group" aria-label="Augmentation ratio"><span>Added minority rows</span>{[.5, 1].map(r => <button key={r} aria-pressed={ratio === r} onClick={() => setRatio(r)}>{r * 100}%</button>)}</div><label className="select-control">Compare <select value={metric} onChange={e => setMetric(e.target.value as Metric)}>{Object.entries(metricNames).map(([key, title]) => <option key={key} value={key}>{title}</option>)}</select></label></div>
        <div className="utility-layout"><div><h3>How changing the training data affects prediction</h3><p>The held-out test population is fixed. Only the training population changes. Values below average the available sampling runs.</p><p className="micro">{data.metadata.classifier.name} · split seed {data.metadata.split_seed}<br/>{number(data.dataset.splits.test.rows)} untouched test records</p></div><ResultsChart data={data} ratio={ratio} metric={metric}/></div>
        <EvidenceTable data={data} ratio={ratio}/>{realResult && diffusionResult && <p className="result-finding">At {ratio * 100}% augmentation, TabDDPM changes mean test PR-AUC from {decimal(realResult.pr_auc)} to {decimal(diffusionResult.pr_auc)} ({diffusionResult.pr_auc - realResult.pr_auc >= 0 ? "+" : ""}{decimal(diffusionResult.pr_auc - realResult.pr_auc)} absolute). This is descriptive evidence, not a significance claim.</p>}<p className="micro footnote">PR-AUC is average precision. Thresholds are chosen on validation data only. Sampling repeats share a trained generator; they do not measure training-seed uncertainty. Augmentation adds {number(Math.round(data.dataset.splits.train.positive * ratio))} minority rows per method.</p>
      </Tabs.Content>
      <Tabs.Content value="fidelity" className="tab-panel">
        <div className="control-row"><div><h3>Compare generated and real feature distributions</h3><p>Minority-class training records versus generated minority records.</p></div><label className="select-control">Feature <select value={feature} onChange={e => setFeature(e.target.value)}>{distributions.map(d => <option key={d.feature}>{d.feature}</option>)}</select></label></div>
        <div className="distribution-chart" role="img" aria-label={`Distribution proportions for ${distribution?.feature}`}><ResponsiveContainer width="100%" height="100%"><BarChart data={distribution?.bins} margin={{ top: 14, right: 5, left: -10, bottom: 16 }}><CartesianGrid stroke="var(--line)" vertical={false}/><XAxis dataKey="label" tick={{ fill: 'var(--silver)', fontSize: 11 }} axisLine={false} tickLine={false}/><YAxis tickFormatter={v => `${Math.round(v * 100)}%`} tick={{ fill: 'var(--silver)', fontSize: 12 }} axisLine={false} tickLine={false}/><Tooltip cursor={{ fill: 'var(--hover)' }} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--line)', color: 'var(--paper)' }} formatter={v => pct(Number(v))}/><Legend formatter={(value) => <span style={{ color: "var(--silver)" }}>{value}</span>}/><Bar name="Real minority" dataKey="real" fill="var(--chart-real)" isAnimationActive={false}/><Bar name="TabDDPM" dataKey="tabddpm" fill="var(--chart-diffusion)" isAnimationActive={false}/><Bar name="CTGAN" dataKey="ctgan" fill="var(--chart-gan)" isAnimationActive={false}/></BarChart></ResponsiveContainer></div>
        <div className="fidelity-layout"><div><h3>Measure data quality and possible memorization</h3><div className="table-scroll" role="region" tabIndex={0} aria-label="Fidelity and privacy metrics"><table><thead><tr><th>Indicator</th><th>TabDDPM</th><th>CTGAN</th></tr></thead><tbody>{([['Numerical KS ↓', 'mean_ks'], ['Categorical TV ↓', 'mean_categorical_tv'], ['Correlation MAE ↓', 'correlation_mae'], ['Invalid before projection ↓', 'raw_invalid_value_rate'], ['Invalid after projection ↓', 'invalid_value_rate'], ['Contact-history inconsistencies ↓', 'semantic_contact_violation_rate'], ['Exact train matches ↓', 'exact_train_match_rate']] as const).map(([label, key]) => <tr key={key}><th>{label}</th><td>{fidelityValue(data.generators.tabddpm.fidelity, key)}</td><td>{fidelityValue(data.generators.ctgan.fidelity, key)}</td></tr>)}<tr><th>Synthetic → train NN median</th><td>{decimal(data.generators.tabddpm.fidelity.nearest_neighbor.synthetic_to_train_median)}</td><td>{decimal(data.generators.ctgan.fidelity.nearest_neighbor.synthetic_to_train_median)}</td></tr><tr><th>Holdout → train NN median</th><td>{decimal(data.generators.tabddpm.fidelity.nearest_neighbor.holdout_to_train_median)}</td><td>{decimal(data.generators.ctgan.fidelity.nearest_neighbor.holdout_to_train_median)}</td></tr></tbody></table></div><p className="micro">KS and total variation compare marginal distributions. Lower is better. Correlations use numerical features. Raw validity is measured after model decoding, before the shared domain projection; final validity is measured after projection. Contact-history inconsistency checks whether pdays = −1 agrees with previous = 0; it is reported separately from domain validity. Nearest-neighbour distances compare synthetic and held-out records to training records in the same encoded feature space. Lower distances may indicate memorization; these checks do not establish privacy.</p></div><div><div className="correlation-header"><h3>Correlation structure</h3><label className="sr-only" htmlFor="correlation-source">Correlation population</label><select id="correlation-source" value={correlation} onChange={e => setCorrelation(e.target.value as typeof correlation)}><option value="tabddpm">TabDDPM</option><option value="ctgan">CTGAN</option><option value="real">Real minority</option></select></div><div className="heatmap" role="region" tabIndex={0} aria-label="Numerical correlation matrix"><table><thead><tr><th/><>{data.correlations.features.map(f => <th key={f}>{f}</th>)}</></tr></thead><tbody>{data.correlations[correlation].map((row, i) => <tr key={i}><th>{data.correlations.features[i]}</th>{row.map((value, j) => <td key={j} style={{ background: `rgba(180,180,180,${.04 + Math.abs(value) * .70})`, color: Math.abs(value) > .68 ? '#101113' : 'var(--chart-real)' }} title={`${data.correlations.features[i]} / ${data.correlations.features[j]}`}>{value.toFixed(2)}</td>)}</tr>)}</tbody></table></div><p className="micro">Pearson correlation · −1 to +1. Select a population to compare structure.</p></div></div>
      </Tabs.Content>
      <Tabs.Content value="records" className="tab-panel">
        <div className="control-row"><div className="segmented" role="group" aria-label="Record source">{(['tabddpm', 'ctgan', 'real'] as const).map(s => <button key={s} onClick={() => { setSource(s); setPage(0); }} aria-pressed={source === s}>{s === 'real' ? 'Real training minority' : s === 'tabddpm' ? 'TabDDPM' : 'CTGAN'}</button>)}</div>{source !== 'real' && <a className="button secondary" href={`/data/${source}-examples.csv`} download><Icon name="download"/>Download examples</a>}</div>
        <div className="record-intro"><p>{source === 'real' ? 'A small sample of real minority-class training records. Held-out records are never shown here.' : 'Generated examples from the saved model, sampled before publication. These are synthetic records, not real customers.'}</p><label className="search"><span className="sr-only">Search records</span><input type="search" placeholder="Search these records" value={search} onChange={e => { setSearch(e.target.value); setPage(0); }}/></label></div>
        {records.length ? <div className="table-scroll records-table" role="region" tabIndex={0} aria-label={`${source} sample records`}><table><thead><tr>{columns.map(c => <th key={c}>{c}</th>)}</tr></thead><tbody>{records.slice(page * 8, page * 8 + 8).map((r, i) => <tr key={i}>{columns.map(c => <td key={c}>{String(r[c])}</td>)}</tr>)}</tbody></table></div> : <div className="empty-state"><h3>No matching records.</h3><p>Clear the search or choose another population.</p></div>}
        <div className="pagination"><span className="micro">{records.length ? `${page * 8 + 1}–${Math.min(page * 8 + 8, records.length)} of ${records.length} example records` : '0 records'}</span><div><button aria-label="Previous records" disabled={page === 0} onClick={() => setPage(p => p - 1)}><Icon name="previous"/></button><button aria-label="Next records" disabled={(page + 1) * 8 >= records.length} onClick={() => setPage(p => p + 1)}><Icon name="next"/></button></div></div>
      </Tabs.Content>
      <Tabs.Content value="provenance" className="tab-panel">
        <div className="notes-grid"><div><h3>Original experiment configuration</h3><dl className="metadata-list"><div><dt>Dataset</dt><dd>{data.dataset.name} · {number(data.dataset.rows)} records</dd></div><div><dt>Run</dt><dd>{data.metadata.run_id}</dd></div><div><dt>Exported</dt><dd>{new Date(data.metadata.generated_at).toLocaleString('en-GB', { timeZone: 'Asia/Karachi' })} PKT</dd></div><div><dt>Compute</dt><dd>{data.metadata.device}</dd></div><div><dt>Generator seeds</dt><dd>{data.metadata.generator_training_seeds.join(', ')}</dd></div><div><dt>Sampling seeds</dt><dd>{data.metadata.sampling_seeds.join(', ')}</dd></div><div><dt>Classifier</dt><dd>{data.metadata.classifier.name}</dd></div></dl><a className="text-link" href="/data/research.json" download>Download experiment JSON <Icon name="download"/></a></div><div><h3>Training and sampling time</h3><div className="table-scroll"><table><thead><tr><th>Model</th><th>Training</th><th>Sampling</th></tr></thead><tbody>{(['tabddpm', 'ctgan'] as const).map(g => <tr key={g}><th>{g === 'tabddpm' ? 'TabDDPM' : 'CTGAN'}</th><td>{data.generators[g].training_seconds.toFixed(1)} s</td><td>{data.generators[g].sampling_seconds.toFixed(1)} s</td></tr>)}</tbody></table></div><p className="micro">TabDDPM: {data.generators.tabddpm.steps ?? 'See configuration'} training steps. CTGAN: {data.generators.ctgan.epochs ?? 'See configuration'} epochs. Saved original experiment timings. Use Model demo on the local server for actual generation.</p><details><summary>Classifier parameters</summary><pre>{JSON.stringify(data.metadata.classifier.parameters, null, 2)}</pre></details><h4>What these measurements cannot prove</h4><ul className="limitations-list">{data.limitations.map((text, i) => <li key={i}>{text}</li>)}</ul></div></div>
      </Tabs.Content>
    </Tabs.Root>}
  </section>;
}

export default function Home() {
  const { theme, toggle } = useTheme();
  const [activeSection, setActiveSection] = useState('research');
  const [data, setData] = useState<Research | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  const reduced = useReducedMotion();
  useEffect(() => {
    const controller = new AbortController();
    setError('');
    fetch('/data/research.json', { signal: controller.signal }).then(r => { if (!r.ok) throw new Error(`Archive request returned ${r.status}.`); return r.json(); }).then((json: Research) => {
      if (json.metadata?.status !== 'completed' || !Array.isArray(json.experiments) || !json.dataset?.splits || !json.generators?.tabddpm || !json.records) throw new Error('The archive is incomplete or has an unsupported format.');
      setData(json);
    }).catch(e => { if (e.name !== 'AbortError') setError('The published results file is unavailable. Retry loading; the research narrative remains available.'); });
    return () => controller.abort();
  }, [attempt]);
  useEffect(() => {
    const groups: Record<string, string> = { problem: 'research', method: 'architecture', evaluation: 'architecture', 'further-checks': 'findings', 'run-project': 'laboratory', 'limitations-and-sources': 'laboratory' };
    const observer = new IntersectionObserver(entries => entries.forEach(entry => { if (entry.isIntersecting) setActiveSection(groups[entry.target.id] ?? entry.target.id); }), { rootMargin: '-15% 0px -55% 0px' });
    document.querySelectorAll('main section[id]').forEach(section => observer.observe(section));
    return () => observer.disconnect();
  }, []);
  const positive = data ? data.dataset.splits.train.positive + data.dataset.splits.validation.positive + data.dataset.splits.test.positive : 5289;
  return <MotionConfig reducedMotion="user">
    <ReadingProgress/>
    <a href="#main" className="skip-link">Skip to research</a>
    <header className="site-header section-shell">
      <a href="#research" className="wordmark" aria-label="TermDiff home"><span className="brand-flower" aria-hidden="true">✳</span>TermDiff<span className="brand-period">.</span></a>
      <nav aria-label="Main navigation">{[['research','The question'],['architecture','How it works'],['findings','The findings'],['laboratory','Try the project']].map(([id,label]) => <a key={id} href={`#${id}`} aria-current={activeSection === id ? 'location' : undefined}>{label}{activeSection === id && <motion.span layoutId="navigation-active"/>}</a>)}</nav>
      <div className="header-actions"><MobileNavigation/><ThemeToggle theme={theme} toggle={toggle}/></div>
    </header>
    <main id="main" className="section-shell">
      <section className="overview" id="research">
        <div className="overview-top"><span className="research-badge"><i/>Synthetic data for an imbalanced classification problem</span><span className="overview-edition">UCI Bank Marketing</span></div>
        <div className="overview-grid">
          <motion.div className="hero-copy" initial={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : 12 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: .65, ease: [.22,1,.36,1] }}>
            <h1>Can synthetic data improve bank subscription prediction?</h1>
            <p>TermDiff trains TabDDPM and CTGAN to generate extra examples of bank customers who subscribed to a term deposit. It adds those synthetic examples to a classifier’s training data, then checks whether predictions improve on real campaign records that were kept out of training.</p>
            <div className="hero-actions"><a href="#laboratory" className="button">Try the model demo<Icon name="arrow" size={17}/></a><a href="#problem" className="text-link">Follow the project</a></div>
            <div className="study-facts"><div><strong>45,211</strong><span>source records</span></div><div><strong>{pct(positive / 45211)}</strong><span>subscribed</span></div><div><strong>{data?.experiments.length ?? '—'}</strong><span>original evaluations</span></div></div>
          </motion.div>
          <SampleNotebook records={data?.records} unavailable={!!error}/>
        </div>

      </section>
      <ProjectJourney data={data}/>
      <ResearchUpdates/>
      <Laboratory data={data} error={error} reload={() => setAttempt(a => a + 1)}/>
      <ExecutionGuide/>
      <section className="study-notes" id="limitations-and-sources">
        <div className="section-heading"><div><h2>Study limitations and sources</h2><p>The limitations and published research behind the implementation.</p></div><span className="notes-aside">Class-conditional diffusion<br/>for bank marketing data</span></div>
        <details className="study-disclosure" id="limitations"><summary><span>Limitations, privacy &amp; responsible use</span><span className="disclosure-plus" aria-hidden="true">+</span></summary><div className="disclosure-body"><p>The original run uses one generator training seed; the exploratory extension uses three. Both share one historical Portuguese dataset and one fixed split. These experiments do not establish general superiority or reproduce the papers’ full benchmarks.</p><p>Synthetic records can reproduce bias and memorize training examples. Exact matches and nearest-neighbour distances are indicators, not privacy guarantees. No differential privacy was used. These records are for research, not financial decisions.</p><p className="micro">The hosted website displays authentic saved outputs. The local lab can load the trained checkpoints and generate new records. Both interfaces label their mode. See Experiment details for the original run and Training variability for the exploratory extension.</p></div></details>
        <details className="study-disclosure" id="references"><summary><span>Sources &amp; acknowledgements</span><span className="disclosure-plus" aria-hidden="true">+</span></summary><div className="disclosure-body reference-links">{(data?.references ?? [{ title: 'Kotelnikov et al. — TabDDPM, ICML 2023', url: 'https://proceedings.mlr.press/v202/kotelnikov23a.html' }, { title: 'Official TabDDPM implementation', url: 'https://github.com/yandex-research/tab-ddpm' }, { title: 'Xu et al. — CTGAN, NeurIPS 2019', url: 'https://github.com/sdv-dev/CTGAN' }, { title: 'UCI Bank Marketing dataset', url: 'https://archive.ics.uci.edu/dataset/222/bank+marketing' }]).map(r => <a href={r.url} key={r.url} target="_blank" rel="noreferrer">{r.title}<Icon name="arrow" size={16}/></a>)}<p className="micro">Original work: dataset adaptation, experiment protocol, mixed-type diffusion implementation, comparative evaluation and this experience. Reused research code and licences are attributed in the private repository.</p></div></details>
      </section>
    </main>
    <footer className="site-footer section-shell"><a href="#research" className="wordmark">TermDiff<span className="brand-period">.</span></a><span>Research code and measured results.<br/>Synthetic records are for research use.</span><a href="#research" className="text-link">Back to top<Icon name="arrow" size={16}/></a></footer>
  </MotionConfig>;
}
