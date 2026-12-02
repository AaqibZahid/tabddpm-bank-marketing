'use client';

import { useState } from 'react';
import { motion, useReducedMotion } from 'motion/react';
import { MethodExplorer } from './experience';
import styles from './project-journey.module.css';

type Experiment = { method: string; ratio: number; pr_auc: number; precision: number; recall: number; f1: number };
type Study = { experiments: Experiment[]; dataset: { splits: Record<string, { rows: number; positive: number; negative: number }> } };
const names = ['Real only', 'Random oversampling', 'CTGAN', 'TabDDPM'];
const metrics = { pr_auc: 'Average precision', precision: 'Precision', recall: 'Recall', f1: 'F1' };
type Metric = keyof typeof metrics;
const count = (value: number) => value.toLocaleString('en-US');

export default function ProjectJourney({ data }: { data: Study | null }) {
  const [ratio, setRatio] = useState(0);
  const [method, setMethod] = useState<'tabddpm' | 'ctgan' | 'oversampling'>('tabddpm');
  const [resultRatio, setResultRatio] = useState(.5);
  const [metric, setMetric] = useState<Metric>('pr_auc');
  const reduced = useReducedMotion();
  const trainPositive = data?.dataset.splits.train.positive ?? 3702;
  const trainNegative = data?.dataset.splits.train.negative ?? 27945;
  const added = Math.round(trainPositive * ratio);
  const positiveShare = (trainPositive + added) / (trainPositive + trainNegative + added);
  const rows = data ? names.map(name => {
    const experiments = data.experiments.filter(row => row.method === name && (name === 'Real only' || row.ratio === resultRatio));
    return { name, value: experiments.reduce((total, row) => total + row[metric], 0) / experiments.length };
  }) : [];
  const baseline = rows[0]?.value ?? 0;
  return <div className={styles.journey}>
    <section id="problem" className={styles.chapter} aria-labelledby="problem-title">
      <div className={styles.chapterHeading}><span className={styles.step}>1 / The problem</span><h2 id="problem-title">Class imbalance in bank subscription data</h2><p>A term deposit keeps money in a bank for a fixed period to earn interest. We use historical marketing records to study which customers subscribed.</p></div>
      <div className={styles.chapterContent}>
        <p>Each record contains customer and campaign features, such as age, occupation, account balance and previous contact history. After removing call duration, the model uses 15 predictors: six numerical and nine categorical features.</p>
        <p>Only <strong>11.7% of the 45,211 records</strong> have a subscription. A classifier that always predicts “no” would already be about 88.3% accurate, while finding no subscribers at all. That is why accuracy alone is not enough.</p>
        <div className={styles.balanceFigure}>
          <div className={styles.figureHeading}><h3>What adding positive examples changes</h3><span>Training partition only</span></div>
          <div className="segmented" role="group" aria-label="Illustrated augmentation amount">{[0, .5, 1].map(value => <button key={value} aria-pressed={ratio === value} onClick={() => setRatio(value)}>{value === 0 ? 'Before augmentation' : `Add ${value * 100}%`}</button>)}</div>
          <div className={styles.populationBar} role="img" aria-label={`${count(trainNegative)} negative records and ${count(trainPositive + added)} positive records after adding ${count(added)} examples`}><motion.span className={styles.positiveBar} animate={{ width: `${positiveShare * 100}%` }} transition={{ duration: reduced ? 0 : .5 }}/></div>
          <div className={styles.populationLegend}><span><i/>{count(trainNegative)} no</span><span><i/>{count(trainPositive + added)} yes {added > 0 && <small>({count(added)} added)</small>}</span></div>
          <p className="micro">The real training set contains 3,702 positive records. “100% added” doubles that positive count; it does not fully balance the classes. The same counts apply to all three augmentation methods.</p>
        </div>
        <p className={styles.keyPoint}>The question is not just whether we can create more rows. It is whether those rows help a classifier predict better on real, unseen records.</p>
      </div>
    </section>

    <section id="architecture" className={`${styles.chapter} ${styles.architectureChapter}`} aria-labelledby="architecture-title">
      <div className={styles.chapterHeading}><span className={styles.step}>2 / The architecture</span><h2 id="architecture-title">From training data to test results</h2><p>TabDDPM and CTGAN create extra training examples labeled as subscriptions. A separate classifier learns from those examples and predicts whether people in the real test data subscribed.</p></div>
      <div className={styles.chapterContent}>
        <div className={styles.pipeline} aria-label="Project pipeline">
          <div className={styles.pipelineNode}><span>Real bank records</span><small>Remove call duration</small></div><span className={styles.flowArrow} aria-hidden="true">↓</span>
          <div className={styles.pipelineNode}><span>Split and preprocess</span><small>Fit transforms on training data only</small></div><span className={styles.flowArrow} aria-hidden="true">↓</span>
          <div className={styles.branches}><div><strong>Keep real data</strong><small>Original baseline</small></div><div><strong>Copy positive rows</strong><small>Random oversampling</small></div><div><strong>Generate positive rows</strong><small>TabDDPM or CTGAN</small></div></div><span className={styles.flowArrow} aria-hidden="true">↓</span>
          <div className={styles.pipelineNode}><span>Train the same classifier configuration</span><small>A separate fitted classifier for each condition</small></div><span className={styles.flowArrow} aria-hidden="true">↓</span>
          <div className={`${styles.pipelineNode} ${styles.pipelineEnd}`}><span>Compare on the same real test set</span><small>Precision, recall, F1 and average precision</small></div>
        </div>
        <div className={styles.stackLine}><span><strong>Python + PyTorch</strong>Generator training</span><span><strong>Scikit-learn</strong>Prediction and evaluation</span><span><strong>Next.js + React</strong>This research website</span></div>
      </div>
    </section>

    <section id="method" className={styles.chapter} aria-labelledby="method-title">
      <div className={styles.chapterHeading}><span className={styles.step}>3 / The three approaches</span><h2 id="method-title">Three ways to add positive training examples</h2><p>These are competing approaches, not three stages of a single generator. We compare each one with real-only training.</p></div>
      <div className={styles.chapterContent}>
        <div className={styles.methodPicker} role="group" aria-label="Generation approach">{([['tabddpm', 'TabDDPM'], ['ctgan', 'CTGAN'], ['oversampling', 'Random oversampling']] as const).map(([value, label]) => <button key={value} aria-pressed={method === value} onClick={() => setMethod(value)}>{label}</button>)}</div>
        {method === 'tabddpm' ? <div className={styles.methodBody}><h3>How TabDDPM generates records</h3><p>During training, we corrupt numbers with Gaussian noise and change categories using multinomial transitions. A class-conditioned neural network learns to undo this corruption. To generate a record, it starts from noise and works backwards, requesting the subscription-positive class.</p><MethodExplorer/></div> : method === 'ctgan' ? <div className={styles.methodBody}><h3>How CTGAN generates records</h3><p>A generator creates synthetic records. A discriminator tries to distinguish generated records from real ones. Training this competition teaches the generator to model mixed numerical and categorical data.</p><div className={styles.competition} aria-label="CTGAN generator and discriminator"><div><strong>Generator</strong><span>Creates candidate records</span></div><span aria-hidden="true">⇄</span><div><strong>Discriminator</strong><span>Provides a learning signal</span></div></div><p className="micro">We use the CTGAN library as an independent baseline. Positive-class sampling requests y=yes and retains rows with that generated label. It does not guarantee that every feature combination is realistic.</p></div> : <div className={styles.methodBody}><h3>How random oversampling copies training records</h3><p>We randomly select existing subscription-positive training records and add copies. There is no neural generator and no new customer pattern. This simple baseline asks whether sophisticated generation offers more value than duplication.</p><div className={styles.copyDiagram} aria-label="An existing positive record is copied"><span>Existing positive row</span><span aria-hidden="true">→</span><div><span>Copy</span><span>Copy</span><span>Copy</span></div></div><p className="micro">All methods add matched numbers of positive records. Held-out records are never copied into training.</p></div>}
        <p className={styles.methodAttribution}>TermDiff adapts the published TabDDPM method and uses CTGAN as a library baseline. The original work is the dataset adaptation, implementation, experiment design, evaluation and application—not a new diffusion architecture.</p>
      </div>
    </section>

    <section id="evaluation" className={styles.chapter} aria-labelledby="evaluation-title">
      <div className={styles.chapterHeading}><span className={styles.step}>4 / A fair comparison</span><h2 id="evaluation-title">How we compare classifiers fairly</h2><p>We train one classifier on real records and another for each way of adding examples. They share the same model settings. Validation records help set the cutoff for predicting yes, and the same real test records are used to score every classifier.</p></div>
      <div className={styles.chapterContent}>
        <div className={styles.splitFigure} role="img" aria-label="70 percent training, 15 percent validation, 15 percent test"><div><strong>70%</strong><span>Train the models</span><small>31,647 records</small></div><div><strong>15%</strong><span>Select settings</span><small>6,782 records</small></div><div><strong>15%</strong><span>Measure results</span><small>6,782 records</small></div></div>
        <p>We remove <strong>duration</strong> because call length is known only after a call. Using it for a pre-call prediction would provide information the system would not yet have. Unknown categories are retained, and the special value <code>pdays = −1</code> means no previous contact.</p>
        <div className={styles.metricDefinitions}><p><strong>Precision</strong>When the classifier predicts yes, how often is it right?</p><p><strong>Recall</strong>How many actual subscribers does it find?</p><p><strong>F1</strong>A balance between precision and recall.</p><p><strong>Average precision</strong>How well does it rank subscribers across decision thresholds?</p></div>
        <p className="micro">The original experiment uses one trained generator pair with three sampling draws. The extension uses three independently trained pairs and three nested draws per pair. All share one fixed split, so the results do not establish temporal generalization.</p>
      </div>
    </section>

    <section id="findings" className={`${styles.chapter} ${styles.resultsChapter}`} aria-labelledby="findings-title">
      <div className={styles.chapterHeading}><span className={styles.step}>5 / Before and after</span><h2 id="findings-title">Classifier results before and after augmentation</h2><p>Real-only training had the highest average precision at both augmentation ratios in the original experiment. Average precision rewards finding more actual subscribers while keeping false positives low. The change column shows how far each score moved from the real-only result.</p></div>
      <div className={styles.chapterContent}>
        <div className={styles.resultControls}><div className="segmented" role="group" aria-label="Before and after augmentation ratio">{[.5, 1].map(value => <button key={value} aria-pressed={resultRatio === value} onClick={() => setResultRatio(value)}>{value * 100}% added positives</button>)}</div><label>Measure<select aria-label="Before and after metric" value={metric} onChange={event => setMetric(event.target.value as Metric)}>{Object.entries(metrics).map(([key, label]) => <option key={key} value={key}>{label}</option>)}</select></label></div>
        {data ? <><div className={styles.beforeAfter} role="region" aria-label="Before and after classifier comparison">{rows.map((row, index) => <div className={styles.scoreRow} key={row.name}><div><strong>{row.name}</strong><span>{index === 0 ? 'Before: real training data' : 'After: real + extra positive rows'}</span></div><div className={styles.scoreTrack}><motion.i animate={{ width: `${row.value * 100}%` }} transition={{ duration: reduced ? 0 : .55 }} style={{ background: index === 0 ? 'var(--chart-real)' : row.name === 'TabDDPM' ? 'var(--chart-diffusion)' : 'var(--chart-gan)' }}/></div><strong>{row.value.toFixed(4)}</strong><span className={styles.delta}>{index === 0 ? 'Reference' : `${row.value >= baseline ? '+' : ''}${(row.value - baseline).toFixed(4)}`}</span></div>)}</div><p className="micro">Original study: mean test {metrics[metric].toLowerCase()}, scale 0–1. The final column is the absolute change from real-only. Higher is better. These are scores, not accuracy percentages.</p></> : <p className={styles.archivePending}>Measured comparisons appear when the experiment archive loads. No placeholder scores are shown.</p>}
        <div className={styles.extensionNote}><h3>Results across three training seeds</h3><p>The completed three-training-seed extension also found no improvement over real-only or oversampling. CTGAN has the higher mean there, reversing the original TabDDPM/CTGAN ordering. That reversal is a reason to report variability rather than select one favourable run.</p><p className="micro">The longer shared training budget did not improve pooled validation AP, so the extension retained the original budget. This is exploratory evidence: the original test results had already been observed. Inspect exact values and seed means in the laboratory below.</p></div>
      </div>
    </section>
  </div>;
}

export function ExecutionGuide() {
  const [copied, setCopied] = useState('');
  const commands = '. .\\scripts\\environment.ps1\nuv run python -m termdiff.demo';
  async function copyCommands() {
    try { await navigator.clipboard.writeText(commands); setCopied('Commands copied.'); }
    catch { setCopied('Select the commands below and copy them manually.'); }
  }
  return <section id="run-project" className={`${styles.chapter} ${styles.execution}`} aria-labelledby="run-title"><div className={styles.chapterHeading}><span className={styles.step}>7 / Run it yourself</span><h2 id="run-title">How to run the project</h2><p>Choose a terminal, notebook or the local website. Each can use the same trained checkpoints; none needs to retrain them for a short demonstration.</p></div><div className={styles.chapterContent}><div className={styles.executionOptions}><div><strong>Terminal</strong><p>Generate fresh rows, score them, then inspect the actual CSV output.</p></div><div><strong>Python notebook</strong><p>Walk through data, plots and both-model inference with visible outputs.</p></div><div><strong>Local website</strong><p>Use the model controls above after starting the local model server.</p></div></div><div className={styles.commandHeader}><span>PowerShell from the repository folder · saved checkpoints required</span><button className="text-link" onClick={copyCommands}>Copy commands</button></div><pre>{commands}</pre><p className="micro" role="status">{copied || 'This prints the real before-and-after results, generates five fresh records from each model, scores them and saves CSV files. The locked environment and saved weights must already be available.'}</p><p className={styles.setupLinks}>For a full command-by-command walkthrough, see the <a href="https://github.com/AaqibZahid/tabddpm-bank-marketing/blob/main/docs/terminal-demo.md" target="_blank" rel="noreferrer">terminal demo guide</a>. For setup, training and model restoration, use the <a href="https://github.com/AaqibZahid/tabddpm-bank-marketing#run-the-project" target="_blank" rel="noreferrer">repository instructions</a>. The <a href="https://github.com/AaqibZahid/tabddpm-bank-marketing/blob/main/notebooks/termdiff_research_walkthrough.ipynb" target="_blank" rel="noreferrer">executed notebook</a> includes evidence-only and actual inference modes.</p></div></section>;
}
