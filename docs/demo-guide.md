# Research walkthrough

Open https://termdiff.vercel.app to explore the saved results.

| Time | Explain | Evidence |
| --- | --- | --- |
| 0:00–1:00 | Research question and minority imbalance | UCI class counts and dataset scope |
| 1:00–2:00 | Leakage prevention | Duration excluded; fixed stratified split |
| 2:00–3:30 | Forward/reverse diffusion | Gaussian numerical noise, multinomial categorical transitions, class conditioning |
| 3:30–4:30 | Comparison and matched augmentation | CTGAN, random oversampling, real-only; 50% and 100% minority ratios |
| 4:30–6:00 | Utility | Same classifier and held-out test metrics; no claim of guaranteed improvement |
| 6:00–7:00 | Inspect generated records | Laboratory sample table and working CSV download |
| 7:00–8:00 | Fidelity and privacy | Distribution/correlation views, exact matches and nearest neighbours |
| 8:00–9:00 | Research limitations | Small compute budget, historical data, no differential privacy or fairness guarantee |
| 9:00–10:00 | Reproducibility and conclusion | Configs, seeds, checkpoints, hashes and original-paper attribution |

## Questions to be ready for

- **What did you implement?** The dataset-specific mixed preprocessing, compact class-conditional denoiser and diffusion training/reverse process, matched evaluation, artifact export and research website. The Gaussian/multinomial method is adapted from TabDDPM, not a new architecture. CTGAN is a reused library baseline.
- **Why remove duration?** It is only known after the telephone call, so it is inappropriate for a pre-call prediction study. This reduces comparability to studies retaining it.
- **What does 100% mean?** Additional minority samples equal the original minority training count. It does not mean fully balanced classes.
- **Is this live AI?** The public site displays genuine saved samples and measurements. The local website can generate fresh records and score them with the saved classifier; see [local demo instructions](local-demo.md). The executed notebook offers the same two-model demonstration. Neither medium retrains during Run All or model execution.
- **Are synthetic rows anonymous?** No. Exact-match and nearest-neighbour checks are limited diagnostics; the model has no formal privacy guarantee.
- **Does it work better?** Neither synthetic method improved over real-only or random oversampling. TabDDPM exceeded CTGAN in the original one-seed study, but CTGAN has the higher mean in the exploratory three-seed extension. The reversal shows why retraining matters. One split and three training seeds do not establish statistical superiority.

## Compact website navigation

The overview explains the question and lets you browse saved examples. **Model demo** provides saved outputs and local execution settings. **Classifier results** shows the original metrics. **Training variability** shows the completed three-seed extension with nested uncertainty. **Data quality**, **Generated records** and **Experiment details** provide inspection and downloads. **How the project works** explains the method, fair comparison, limitations and sources. The theme persists between visits.

## Before presenting

Open the public URL signed out, change theme and augmentation ratio, inspect a distribution and download a CSV. Start the local server in advance for live sampling and test both models. Keep the executed notebook and `web/out` as local backups.
