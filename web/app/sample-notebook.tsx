'use client';

import { AnimatePresence, motion, useReducedMotion } from 'motion/react';
import { useState } from 'react';

type Row = Record<string, string | number>;

export default function SampleNotebook({ records, unavailable = false }: { records?: Record<'tabddpm' | 'ctgan', Row[]>; unavailable?: boolean }) {
  const [source, setSource] = useState<'tabddpm' | 'ctgan'>('tabddpm');
  const [index, setIndex] = useState(0);
  const reduced = useReducedMotion();
  const rows = records?.[source] ?? [];
  const row = rows[index];
  return <div className="sample-notebook">
    <div className="notebook-orbit" aria-hidden="true"><svg viewBox="0 0 180 180">{Array.from({ length: 28 }, (_, i) => <ellipse key={i} cx="90" cy="90" rx="23" ry="75" transform={`rotate(${i * 180 / 28} 90 90)`}/>)}</svg></div>
    <div className="notebook-back notebook-back-one" aria-hidden="true"/>
    <div className="notebook-back notebook-back-two" aria-hidden="true"/>
    <div className="sample-sheet">
      <div className="sample-heading"><span className="sample-star" aria-hidden="true">✳</span><span>Synthetic bank record<br/><strong>Saved model output</strong></span><span className="sample-number">{row ? String(index + 1).padStart(2, '0') : '…'}</span></div>
      <div className="sample-switch" role="group" aria-label="Preview generator">{(['tabddpm', 'ctgan'] as const).map(model => <button key={model} aria-pressed={model === source} onClick={() => { setSource(model); setIndex(0); }}>{model === source && <motion.span layoutId="sample-model" transition={{ type: 'spring', stiffness: 400, damping: 32 }}/>}<span>{model === 'tabddpm' ? 'TabDDPM' : 'CTGAN'}</span></button>)}</div>
      <AnimatePresence mode="wait" initial={false}><motion.dl className="sample-fields" key={`${source}-${index}-${!!row}`} initial={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : 6 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : -6 }} transition={{ duration: .15 }} aria-live="polite" aria-label="Synthetic record preview">{[['age', 'Age'], ['job', 'Occupation'], ['balance', 'Balance (€)'], ['marital', 'Marital status'], ['education', 'Education'], ['y', 'Subscription']].map(([key, label]) => <div key={key}><dt>{label}</dt><dd>{row ? String(row[key]) : unavailable ? 'Unavailable' : 'Loading…'}</dd></div>)}</motion.dl></AnimatePresence>
      <div className="sample-footer"><span><i/>{row ? 'Original synthetic example' : unavailable ? 'Archive unavailable' : 'Loading examples'}<br/><small>Precomputed, not live inference</small></span><button disabled={!rows.length} onClick={() => setIndex(i => (i + 1) % rows.length)} aria-label="Next synthetic example"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true"><path d="M4 12h16m-6-6 6 6-6 6"/></svg></button></div>
    </div>
    <p className="notebook-caption">Browse saved examples. These are not real customers.</p>
  </div>;
}
