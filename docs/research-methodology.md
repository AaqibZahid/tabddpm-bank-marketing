# TermDiff: experimental protocol

Research question: can generated minority-class records improve term-deposit subscription prediction relative to real-only training, random oversampling and CTGAN? This is a course research adaptation, not a new diffusion architecture or a reproduction of the paper's full benchmark.

Run commands from the repository root. The attributed source dataset, fixed split indices, aggregate results and explicitly synthetic examples are versioned. Checkpoints, environments and caches are ignored by Git.

## Data and leakage boundary

The UCI Bank Marketing archive contains several datasets. TermDiff selects the nested `bank.zip/bank-full.csv`, **45,211 rows**, not the newer 41,188-row bank-additional dataset. Download bytes, CSV SHA-256 and original row indices identify the data and split. UCI lists this dataset under CC BY 4.0; retain attribution to Moro, Cortez and Rita and the [UCI source](https://archive.ics.uci.edu/dataset/222/bank+marketing).

`duration` is unavailable before the call ends and is removed before splitting. Target `y` is never part of classifier features. The split is `train_test_split(test_size=.30, stratify=y, random_state=42)`, followed by equal stratified validation/test division with the same seed. This yields 31,647 / 6,782 / 6,782 records. Persisted row-index files permit independent overlap audits. Unknown categories remain literal categories, negative balances remain valid, and `pdays=-1` means no previous contact rather than a negative elapsed time.

All learned transforms fit training records only. For diffusion, six numerical features (age, balance, day, campaign, pdays, previous) receive training empirical-quantile transforms to a Gaussian marginal. Nine original categorical features are enumerated from training data. A tenth internal categorical indicator preserves the structural `pdays=-1` state; continuous pdays uses zero for that state, and inverse transformation restores the sentinel from the indicator. Numerical inversion rounds to integers. The classifier has a separate train-fitted numeric min-max/one-hot transformer and tolerates unseen held-out categories without updating its vocabulary.

Random stratification is required by the project but does not establish future-period performance. Client identifiers are absent; repeated customer contacts cannot be grouped, and rows must not be interpreted as independent people. Other contact-history fields are retained under the benchmark definition and may be unavailable at an earlier decision point.

## Mixed class-conditional diffusion

The implementation studies and adapts [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html) and its [official code](https://github.com/yandex-research/tab-ddpm), especially Gaussian forward/reverse diffusion, uniform multinomial corruption, the categorical `x0` posterior, and the stochastic variational-bound loss. Numerical noise prediction and categorical predictions share a compact MLP. A learned binary target embedding is added alongside a sinusoidal timestep embedding. Target conditioning is an input, not a feature to reconstruct. Training samples uniformly from real training rows; generation fixes the condition to subscription=yes.

For numerical features, `q(x_t|x_0)=N(sqrt(alpha_bar_t)*x_0,(1-alpha_bar_t)I)`. The network predicts Gaussian epsilon and minimizes mean squared error. A cosine schedule and the usual Gaussian reverse posterior produce numerical samples; reverse variance follows the official fixed-large beta convention.

For each K-category feature, `q(x_t|x_0)=alpha_bar_t*x_0+(1-alpha_bar_t)/K`. A categorical sample (not Gaussian noise added to category IDs) is supplied to the denoiser. Logits predict a distribution over clean categories. The reverse distribution uses Bayes' rule: normalize `[alpha_bar_(t-1)*predicted_x0+(1-alpha_bar_(t-1))/K] * [alpha_t*observed_xt+(1-alpha_t)/K]`. Training uses the true versus predicted posterior KL at nonzero timesteps and decoder negative log-likelihood at the last denoising step, scaled by the number of uniformly sampled timesteps and averaged over categorical features. The terminal prior KL is omitted from optimization because it has no model parameters. Sampling starts with independent standard normals and uniform categories, then runs all reverse steps.

Differences from the reference implementation are deliberate and recorded: a smaller 128-wide two-layer MLP; 0/1 one-hot rather than log-one-hot denoiser inputs; 100 diffusion timesteps; 2,500 optimizer steps; no importance timestep sampler, EMA or paper-wide hyperparameter search; CPU training. These runs therefore test a compact TabDDPM adaptation under a fixed laptop budget. They cannot establish a state-of-the-art comparison.

## CTGAN and matched augmentation

The unmodified `ctgan==0.11.1` package trains a conditional GAN on training data only, with numeric mode normalization and discrete conditioning provided by the upstream implementation. The joblib backend for column transformation is explicitly sequential: rdt temporarily swaps NumPy's global RNG state, making threaded transforms inappropriate for seeded reproducibility. This also avoids spawning a full ML runtime per column on Windows. The target is a discrete column. Sampling requests `y=yes`; because CTGAN's condition guides sampling without guaranteeing output-target equality, generated rows are filtered by their generated target until the required positive count is obtained. Raw draw counts and inference time are recorded. This avoids relabeling generated negative examples as positive.

Both generators produce one training-minority-sized pool for each sampling seed. Ratios 0.5 and 1.0 use the first round(0.5 × N_positive) and N_positive rows. Random oversampling adds exactly the same counts through sampling training-positive records with replacement. These are incremental augmentation ratios, not attempts to reach 50/50 class balance. A real-only condition has no added rows.

All generated numeric records receive explicit integer and training-range projection. Raw row-level invalidity is measured **after model-specific decoding** (TabDDPM inverse quantiles already round to integers) and **before the shared `normalize_generated` domain projection**. Final invalidity is measured after that shared projection. These are not invalidity rates of neural latent outputs. This postprocessing can mask generative errors, so fidelity must be read alongside the raw decoded-row invalid rate. Training bounds are practical validity bounds, not universal banking-domain constraints. Cross-feature consistency is measured separately: all source records obey `(pdays == -1) iff (previous == 0)`, and `semantic_contact_violation_rate` reports violations among decoded synthetic rows. They are retained and disclosed rather than silently repaired. Other cross-feature constraints are not comprehensively audited.

## Downstream utility and selection

Every condition uses the same scikit-learn HistGradientBoostingClassifier configuration. A small L2 grid `{1,10}` is selected once on real-only validation average precision and held fixed for all methods. Other classifier parameters are predefined in `configs/research.json`; early stopping is disabled to avoid an implicit varying validation subset. Each condition's classification threshold maximizes its own validation F1. The test set is touched only after generator fitting and for final utility/privacy diagnostics; test results never select generator settings, classifier hyperparameters or thresholds.

Report positive-class precision, recall, F1 and **average precision** (called PR-AUC in the interface; it is not trapezoidal PR area). Record validation average precision, threshold, augmentation count, training time and seed. Three synthetic sampling seeds (42,43,44) share one fitted generator. Variability across these runs is sampling variability, not independent generator-training uncertainty. Real-only is evaluated once because identical repeated fitting would add no information.

## Fidelity and privacy

Fidelity compares positive synthetic rows against **positive real training rows**: per-numerical-feature two-sample KS, per-categorical-feature total variation, and off-diagonal numerical Pearson-correlation MAE. Interface histograms use train-positive quantile bins and proportions. They are descriptions, not tests proving distributional equivalence. Small empirical distances can hide joint-distribution failures.

Exact match checks hash all 15 features against all real training rows. Nearest-neighbour diagnostics use up to 500 deterministic queries per source and all training-positive rows as reference. Distances average train-range-normalized numerical absolute differences and categorical mismatch across the 15 original features. Compare synthetic-to-training-positive against held-out-positive-to-training-positive distances. The latter is a diagnostic reference after model selection, not generator training input. Neither metric is a membership-inference attack, a formal privacy guarantee or proof of anonymization. No differential privacy is implemented.

## Commands and persistence

```powershell
# Run from the repository root.
. .\scripts\environment.ps1
uv sync --locked --extra dev
uv run pytest
uv run python -m termdiff.run --config configs/smoke.json
uv run python -m termdiff.run --config configs/research.json
uv run python -m termdiff.infer generate --model tabddpm --rows 100 --output artifacts/generated.csv
uv run python -m termdiff.infer predict --input artifacts/generated.csv --output artifacts/predictions.csv
```

The smoke run writes under `experiments/smoke` and `artifacts/smoke`; it never replaces research outputs. Research outputs include `results/summaries/research.json`, a metric CSV, a checkpoint manifest with sizes and SHA-256 hashes, synthetic-example CSVs, fitted generators, generator preprocessing, all primary-seed classifiers and processed split indices. Models are reloaded immediately after saving; tests verify diffusion deterministic reload sampling. Pickle/joblib artifacts are only safe to load from this trusted project run.

When CTGAN needs refitting but the diffusion artifact is already valid, append `--reuse-diffusion` to the research run command. Reuse requires an existing completed summary and manifest, identical configuration and dataset hash, matching stored row-index splits and fitted preprocessing indices, the same listed Python/package versions, and verified diffusion/preprocessor hashes. The original measured diffusion training time is retained, and the source-summary/manifest hashes establish provenance. This flag never silently accepts different hyperparameters, data or checkpoints. Source hashes for `uv.lock`, `diffusion.py` and `data.py` are included in final metadata; they record the current run source rather than asserting that all project files are unchanged.

The public website serves validated precomputed outputs. It runs without Python, laptop connectivity or model startup latency. Offline Python generation and classifier inference are real separate commands; the website never presents a timed animation as live inference.
