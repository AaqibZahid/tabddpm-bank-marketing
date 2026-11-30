'use client';

import { AnimatePresence, motion, useReducedMotion, useScroll, useSpring } from 'motion/react';
import { useEffect, useState } from 'react';

export type Theme = 'light' | 'dark';

export function useTheme() {
  const [theme, setTheme] = useState<Theme>('dark');
  useEffect(() => {
    const media = matchMedia('(prefers-color-scheme: dark)');
    const sync = () => {
      let saved: string | null = null;
      try { saved = localStorage.getItem('termdiff-theme'); } catch { /* Private browsing can disable storage. */ }
      const value = saved === 'light' || saved === 'dark' ? saved : media.matches ? 'dark' : 'light';
      document.documentElement.dataset.theme = value;
      setTheme(value);
    };
    sync();
    media.addEventListener('change', sync);
    return () => media.removeEventListener('change', sync);
  }, []);
  const toggle = () => {
    const value = theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = value;
    try { localStorage.setItem('termdiff-theme', value); } catch { /* Theme still works without persistence. */ }
    setTheme(value);
  };
  return { theme, toggle };
}

export function ThemeToggle({ theme, toggle }: { theme: Theme; toggle: () => void }) {
  return <button className="theme-toggle" onClick={toggle} aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`} title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
    <motion.span key={theme} initial={{ rotate: -60, scale: .65 }} animate={{ rotate: 0, scale: 1 }} transition={{ type: 'spring', stiffness: 240, damping: 20 }}>
      <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true">{theme === 'dark' ? <><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></> : <path d="M20.5 14A8.6 8.6 0 0 1 10 3.5 8.6 8.6 0 1 0 20.5 14Z"/>}</svg>
    </motion.span>
  </button>;
}

export function ReadingProgress() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, { stiffness: 130, damping: 30, restDelta: .001 });
  return <motion.div className="reading-progress" style={{ scaleX }} aria-hidden="true"/>;
}

export function MobileNavigation() {
  return <details className="mobile-menu" onKeyDown={event => { if (event.key === 'Escape') { event.currentTarget.removeAttribute('open'); event.currentTarget.querySelector('summary')?.focus(); } }}><summary aria-label="Open navigation"><svg width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M4 7h16M4 12h16M4 17h16"/></svg></summary><nav aria-label="Mobile navigation">{[['research','The question'],['architecture','How it works'],['findings','The findings'],['laboratory','Try the project'],['run-project','Run from Python']].map(([id,label]) => <a key={id} href={`#${id}`} onClick={event => event.currentTarget.closest('details')?.removeAttribute('open')}>{label}<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" aria-hidden="true"><path d="M5 19 19 5M5 5h14v14"/></svg></a>)}</nav></details>;
}

const stages = [
  { name: 'Training data', title: 'Represent the numerical and categorical features', body: 'Numerical values and discrete categories describe one historical campaign. Training records teach the model; held-out records stay untouched.', formula: 'x₀ = [ age, balance, job, … ]' },
  { name: 'Forward noise', title: 'Corrupt both feature types during training', body: 'Gaussian noise corrupts numerical features. Multinomial transitions replace categories. The denoiser learns both processes, conditioned on subscription outcome.', formula: 'q(xₜ | x₀) · Gaussian + multinomial' },
  { name: 'Reverse generation', title: 'Generate a new subscription-positive record', body: 'Reverse sampling reconstructs a mixed-type record from noise. Generate positive-class examples, augment training, then measure utility on untouched real test records.', formula: 'pθ(xₜ₋₁ | xₜ, y = yes)' },
];

export function MethodExplorer() {
  const [stage, setStage] = useState(0);
  const reduced = useReducedMotion();
  return <div className="method-theatre">
    <div className="method-controls" role="group" aria-label="Diffusion explanation stages">{stages.map((item, index) => <button key={item.name} aria-pressed={stage === index} onClick={() => setStage(index)}><span className="stage-number">{index + 1}</span>{item.name}{stage === index && <motion.i layoutId="method-selection" transition={{ type: 'spring', stiffness: 300, damping: 30 }}/>}</button>)}</div>
    <div className="method-stage">
      <div className={`record-art record-stage-${stage}`} aria-hidden="true">{Array.from({ length: 48 }, (_, index) => <motion.i key={index} animate={{ height: stage === 1 ? 10 + (index * 17) % 70 : 14 + (index % 6) * 9, opacity: stage === 1 ? .18 + (index % 4) * .18 : .4 + (index % 3) * .2, rotate: stage === 1 ? (index % 3 - 1) * 9 : 0 }} transition={{ duration: reduced ? 0 : .8, delay: reduced ? 0 : (index % 8) * .025, ease: [.22, 1, .36, 1] }}/>)}</div>
      <AnimatePresence initial={false} mode="wait"><motion.div key={stage} className="method-explanation" initial={{ opacity: reduced ? 1 : 0, y: reduced ? 0 : 12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: reduced ? 0 : -8 }} transition={{ duration: .22 }} aria-live="polite"><h3>{stages[stage].title}</h3><p>{stages[stage].body}</p><code>{stages[stage].formula}</code></motion.div></AnimatePresence>
    </div>
    <p className="method-note">These bars illustrate the method, not a model output. Use the model demo to inspect saved records or generate new ones locally.</p>
  </div>;
}
