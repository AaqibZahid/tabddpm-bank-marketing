# TabDDPM for Bank Marketing Data

TermDiff adapts [TabDDPM](https://proceedings.mlr.press/v202/kotelnikov23a.html), a diffusion model for tables, to answer one question. Can synthetic examples of people who subscribed to a term deposit help a classifier find more subscribers?

The [UCI Bank Marketing dataset](https://doi.org/10.24432/C5K306) has 45,211 records, and only 11.7% are subscriptions. We remove call duration because it is known only after the call. We split the data into 70% training, 15% validation and 15% test. Preprocessing and generators learn from training data, validation selects settings, and the real test records measure performance.

TabDDPM learns to reverse noise in both numbers and categories. We use a smaller, CPU-friendly implementation and ask it to generate records for the subscription class. We compare it with CTGAN, random oversampling (copying existing positive rows), and training on real data alone. Every comparison uses the same classifier settings and test records. The 50% and 100% settings add half or all of the original positive training count.

## Experiment workflow

```mermaid
flowchart TD
    D["UCI Bank Marketing data"] --> S["Stratified 70 / 15 / 15 split"]
    S --> T["Training: fit preprocessing and build four training sets"]
    T --> A["Real only"]
    T --> B["Real + copied positive rows"]
    T --> C["Real + CTGAN positive rows"]
    T --> G["Real + TabDDPM positive rows"]
    A & B & C & G --> M["Fit the same type of classifier for each condition"]
    S --> V["Validation: select settings and thresholds"]
    M --> V
    V --> E["Compare performance on held-out real records"]
    S --> H["Test: untouched real records"]
    H --> E
```

| Training data | Test AP at 50% added | Test AP at 100% added |
| --- | ---: | ---: |
| Real only | 0.4708 | 0.4708 |
| Random oversampling | 0.4607 | 0.4628 |
| CTGAN | 0.4429 | 0.4312 |
| TabDDPM | 0.4468 | 0.4446 |

These are original test results. Average precision (AP) measures how well the classifier ranks subscribers. Higher is better. Real-only training also had the highest mean AP across three data splits. Longer TabDDPM training raised its original-split 50% result to 0.4552. These results apply to this dataset and the settings tested. The paper used different benchmarks and training settings, so its scores are not directly comparable.

## Run the project

From PowerShell at the repository root:

```powershell
. .\scripts\environment.ps1
uv sync --locked --extra dev
uv run python -m termdiff.demo
```

The final command prints saved comparisons, generates fresh rows with both trained models, scores them and saves CSV files. It requires local checkpoints. See the [terminal guide](docs/terminal-demo.md) for restoration and training, or open the [executed notebook](notebooks/termdiff_research_walkthrough.ipynb) to inspect the results without model weights.

- [Dataset and attribution](data/README.md)
- [Research paper](papers/tabddpm-icml2023.pdf)
- [Method and implementation details](docs/research-methodology.md)
- [Follow-up experiments](docs/research-improvements.md)
- [Code and library credits](docs/research-attribution.md)

The paper and its [official implementation](https://github.com/yandex-research/tab-ddpm) informed the diffusion code. This project implements the bank-data preparation, smaller diffusion model and evaluation pipeline. It uses the CTGAN library as a baseline.

