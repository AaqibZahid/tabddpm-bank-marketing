'use client';

import { useEffect, useId, useRef, useState } from 'react';
import styles from './run-project.module.css';

type Model = 'tabddpm' | 'ctgan';
type Row = Record<string, string | number>;
type Health = { status: 'ready'; profiles: { id: string; label: string }[]; models: Model[]; max_rows: number };
type RequestSettings = { model: Model; rows: number; seed: number; profile: string };
export type LiveResult = RequestSettings & {
  mode: 'live';
  columns: string[];
  records: Row[];
  generation_seconds: number;
  prediction_seconds: number;
  classifier: 'real-only';
};

const modelNames: Record<Model, string> = { tabddpm: 'TabDDPM', ctgan: 'CTGAN' };
const fieldNames: Record<string, string> = { age: 'Age', job: 'Occupation', balance: 'Balance (€)', education: 'Education', y: 'Generated y', subscription_probability: 'Classifier probability', predicted_subscription: 'Classifier prediction' };
const previewFields = Object.keys(fieldNames);
const numericFields = ['age', 'balance', 'day', 'campaign', 'pdays', 'previous'];
const categoricalFields = ['job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome'];
const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === 'object' && !Array.isArray(value);
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value);
const scalar = (value: unknown): value is string | number => typeof value === 'string' || finite(value);

export function isLabHealth(value: unknown): value is Health {
  if (!record(value) || value.status !== 'ready' || !Array.isArray(value.profiles) || !value.profiles.length || !Array.isArray(value.models)) return false;
  if (!Number.isInteger(value.max_rows) || Number(value.max_rows) < 1 || Number(value.max_rows) > 100) return false;
  if (value.models.length !== 2 || new Set(value.models).size !== 2 || !value.models.every(model => model === 'tabddpm' || model === 'ctgan')) return false;
  return value.profiles.every(profile => record(profile) && typeof profile.id === 'string' && !!profile.id && typeof profile.label === 'string' && !!profile.label)
    && new Set(value.profiles.map(profile => profile.id)).size === value.profiles.length;
}

export function isLiveResult(value: unknown, requested: RequestSettings): value is LiveResult {
  if (!record(value) || value.mode !== 'live' || value.classifier !== 'real-only') return false;
  if (value.model !== requested.model || value.profile !== requested.profile || value.seed !== requested.seed || value.rows !== requested.rows) return false;
  if (!finite(value.generation_seconds) || value.generation_seconds < 0 || !finite(value.prediction_seconds) || value.prediction_seconds < 0) return false;
  if (!Array.isArray(value.columns) || !value.columns.length || !value.columns.every(column => typeof column === 'string' && !!column) || new Set(value.columns).size !== value.columns.length) return false;
  const columns = value.columns as string[];
  const required = [...numericFields, ...categoricalFields, 'y', 'subscription_probability', 'predicted_subscription'];
  if (columns.length !== required.length || !required.every(column => columns.includes(column))) return false;
  return Array.isArray(value.records) && value.records.length === requested.rows && value.records.every(row => record(row)
    && columns.every(column => scalar(row[column])) && Object.keys(row).every(column => columns.includes(column))
    && numericFields.every(column => finite(row[column]) && Number.isInteger(row[column]))
    && categoricalFields.every(column => typeof row[column] === 'string')
    && row.y === 'yes' && finite(row.subscription_probability) && row.subscription_probability >= 0 && row.subscription_probability <= 1
    && (row.predicted_subscription === 'yes' || row.predicted_subscription === 'no'));
}

function downloadCsv(rows: Row[], columns: string[], name: string) {
  const quote = (value: string | number) => `"${String(value).replaceAll('"', '""')}"`;
  const csv = [columns.map(quote).join(','), ...rows.map(row => columns.map(column => quote(row[column])).join(','))].join('\r\n') + '\r\n';
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function RecordTable({ rows, live }: { rows: Row[]; live: boolean }) {
  const columns = previewFields.filter(column => Object.hasOwn(rows[0] ?? {}, column));
  return <div className="table-scroll" role="region" tabIndex={0} aria-label={live ? 'Live generated and scored records' : 'Saved synthetic examples'}><table><thead><tr>{columns.map(column => <th key={column}>{fieldNames[column]}</th>)}</tr></thead><tbody>{rows.map((row, index) => <tr key={index}>{columns.map(column => <td key={column}>{column === 'subscription_probability' ? `${(Number(row[column]) * 100).toFixed(1)}%` : String(row[column])}</td>)}</tr>)}</tbody></table></div>;
}

export default function RunProject({ records }: { records?: Record<Model, Row[]> }) {
  const [mode, setMode] = useState<'saved' | 'local'>('saved');
  const [model, setModel] = useState<Model>('tabddpm');
  const [profile, setProfile] = useState('original');
  const [rowCount, setRowCount] = useState('5');
  const [seed, setSeed] = useState('42');
  const [localLab, setLocalLab] = useState(false);
  const [health, setHealth] = useState<Health | null>(null);
  const [healthError, setHealthError] = useState('');
  const [healthAttempt, setHealthAttempt] = useState(0);
  const [result, setResult] = useState<LiveResult | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const startedAt = useRef(0);
  const request = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const helpId = useId();

  useEffect(() => {
    mounted.current = true;
    return () => { mounted.current = false; request.current?.abort(); };
  }, []);

  useEffect(() => {
    if (document.documentElement.dataset.localLab !== 'true') return;
    const controller = new AbortController();
    setLocalLab(true);
    setHealth(null);
    setHealthError('');
    fetch('/api/health', { signal: controller.signal, cache: 'no-store' }).then(async response => {
      if (!response.ok) throw new Error('The local model service could not be reached.');
      const value: unknown = await response.json();
      if (!isLabHealth(value)) throw new Error('The local service did not return a ready model configuration.');
      if (controller.signal.aborted) return;
      setHealth(value);
      setProfile(current => value.profiles.some(item => item.id === current) ? current : value.profiles[0].id);
    }).catch(error => { if (!controller.signal.aborted) setHealthError(error.message); });
    return () => controller.abort();
  }, [healthAttempt]);

  useEffect(() => {
    if (!busy) return;
    const timer = setInterval(() => setElapsed((performance.now() - startedAt.current) / 1000), 250);
    return () => clearInterval(timer);
  }, [busy]);

  async function generate(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy || !localLab || !health) return;
    const rows = Number(rowCount);
    const randomSeed = Number(seed);
    if (!/^\d+$/.test(rowCount) || !Number.isInteger(rows) || rows < 1 || rows > health.max_rows || !/^\d+$/.test(seed) || !Number.isInteger(randomSeed) || randomSeed < 0 || randomSeed > 2147483647 || !health.profiles.some(item => item.id === profile)) {
      setError(`Choose 1–${health.max_rows} rows, a valid checkpoint, and an integer seed from 0 to 2147483647.`);
      return;
    }
    const requested = { model, rows, seed: randomSeed, profile };
    const controller = new AbortController();
    request.current = controller;
    const timeout = setTimeout(() => controller.abort(), 120000);
    startedAt.current = performance.now();
    setElapsed(0);
    setBusy(true);
    setError('');
    setResult(null);
    try {
      const response = await fetch('/api/generate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(requested), signal: controller.signal });
      const value: unknown = await response.json().catch(() => null);
      if (!response.ok) throw new Error(record(value) && typeof value.error === 'string' ? value.error : 'The local model request failed. Check the terminal and try again.');
      if (!isLiveResult(value, requested)) throw new Error('The model response was incomplete or did not match the requested settings. No rows were accepted.');
      if (mounted.current) setResult(value);
    } catch (error) {
      if (mounted.current) setError(controller.signal.aborted ? 'The request timed out after two minutes. Check the local server before trying again.' : error instanceof Error ? error.message : 'The local model request failed.');
    } finally {
      clearTimeout(timeout);
      request.current = null;
      if (mounted.current) { setElapsed((performance.now() - startedAt.current) / 1000); setBusy(false); }
    }
  }

  const savedRows = (records?.[model] ?? []).slice(0, 5);
  const savedColumns = Object.keys(savedRows[0] ?? {});
  const modelControl = <label>Generative model<select aria-label="Generative model" value={model} onChange={event => { setModel(event.target.value as Model); setResult(null); setError(''); }}><option value="tabddpm">TabDDPM</option><option value="ctgan">CTGAN</option></select></label>;
  return <section className={styles.panel} aria-label="Run the project">
    <div className={styles.intro}><h3>Explore saved outputs or run the trained models</h3><p>The public website shows saved experimental outputs. The local laboratory can generate new synthetic records from saved weights and score them with the real-only classifier.</p></div>
    <div className="segmented" role="group" aria-label="Project execution mode"><button aria-pressed={mode === 'saved'} disabled={busy} onClick={() => setMode('saved')}>Saved outputs</button><button aria-pressed={mode === 'local'} disabled={busy} onClick={() => setMode('local')}>Run trained models locally</button></div>
    {mode === 'saved' ? <div className={styles.modeBody}>
      <div className={styles.savedControls}>{modelControl}<span className="micro">Precomputed examples. No model runs when you change this setting.</span></div>
      {savedRows.length ? <><RecordTable rows={savedRows} live={false}/><div className={styles.resultFooter}><p className="micro">Showing {savedRows.length} saved {modelNames[model]} examples. The CSV includes all fields in these rows.</p><button className="button secondary" onClick={() => downloadCsv(savedRows, savedColumns, `termdiff-${model}-saved-examples.csv`)}>Download shown saved rows</button></div></> : <p className={styles.notice} role="status">Saved examples will appear after the experiment archive loads.</p>}
    </div> : <div className={styles.modeBody}>
      <p id={helpId} className={styles.notice} role={healthError ? 'alert' : 'status'}>{health ? 'The local model service is ready. Generate and score runs the selected saved checkpoint; it does not train a new model.' : healthError ? `${healthError} Check the terminal, then retry the connection.` : localLab ? 'Checking the local model service…' : 'This hosted website has no model server. Start the local laboratory below to run the trained weights.'}{healthError && <button className="text-link" onClick={() => setHealthAttempt(value => value + 1)}>Retry local connection</button>}</p>
      <form onSubmit={generate}>
        <fieldset disabled={busy || !health} className={styles.settings}><legend className="sr-only">Local model execution settings</legend>
          {modelControl}
          <label>Trained checkpoint<select value={profile} onChange={event => { setProfile(event.target.value); setResult(null); }}>{health?.profiles.map(item => <option key={item.id} value={item.id}>{item.label}</option>) ?? <option value="original">Saved checkpoints unavailable</option>}</select></label>
          <label>Rows to generate<input type="number" min="1" max={health?.max_rows ?? 100} step="1" required value={rowCount} onChange={event => setRowCount(event.target.value)}/></label>
          <label>Random seed<input type="number" min="0" max="2147483647" step="1" required value={seed} onChange={event => setSeed(event.target.value)}/></label>
        </fieldset>
        <div className={styles.runActions}><button type="submit" className="button" disabled={busy || !health} aria-describedby={helpId}>{busy ? 'Generating and scoring…' : 'Generate and score'}</button>{busy && <span className="micro" role="status">{elapsed.toFixed(1)} seconds elapsed. Waiting for the model response.</span>}</div>
      </form>
      {error && <p className={styles.error} role="alert">{error} You can submit the request again once the local service is ready.</p>}
      {result && <div className={styles.result} aria-live="polite"><h4>New {modelNames[result.model]} records, scored locally</h4><p className="micro">Checkpoint {health?.profiles.find(item => item.id === result.profile)?.label ?? result.profile}; seed {result.seed}. Generation: {result.generation_seconds.toFixed(2)} s. Classifier scoring: {result.prediction_seconds.toFixed(2)} s. Total request: {elapsed.toFixed(2)} s.</p><RecordTable rows={result.records} live/><div className={styles.resultFooter}><p className="micro">{result.rows} new rows. The preview shows selected fields; the CSV contains every returned column.</p><button className="button secondary" onClick={() => downloadCsv(result.records, result.columns, `termdiff-${result.model}-${result.profile}-seed${result.seed}-live.csv`)}>Download newly generated rows</button></div></div>}
    </div>}
    <p className={styles.explanation}>The generators are conditioned on <code>y = yes</code>. This is a generation setting, not an actual customer outcome. The classifier scores the generated features separately and may predict no. It uses a validation-selected decision threshold, which can differ from 50%. These scores are not verified customer propensities. Synthetic rows are for research, not financial decisions.</p>
    <details className={styles.instructions}><summary>How to start the local laboratory</summary><div><p>You need a checkout of the repository, Node.js, uv, and the project checkpoints. Open PowerShell in the repository folder:</p><pre>{'. .\\scripts\\environment.ps1\nuv sync --locked --extra dev\nnpm ci --prefix web\nnpm run build --prefix web\nuv run python -m termdiff.lab'}</pre><p>Then open <a className="text-link" href="http://127.0.0.1:8000" target="_blank" rel="noreferrer">http://127.0.0.1:8000</a> and select <strong>Run trained models locally</strong>. Keep the terminal running. The public deployment stays independent of this computer and continues to serve saved results.</p><p className="micro">The local server uses saved model weights; these startup commands do not start training. If checkpoints or dependencies are missing, see the <a className="text-link" href="https://github.com/AaqibZahid/tabddpm-bank-marketing/blob/main/docs/local-demo.md" target="_blank" rel="noreferrer">local setup guide</a>.</p></div></details>
    <div className={styles.notebook}><a className="text-link" href="https://github.com/AaqibZahid/tabddpm-bank-marketing/blob/main/notebooks/termdiff_research_walkthrough.ipynb" target="_blank" rel="noreferrer">Open the Python notebook</a></div>
  </section>;
}
