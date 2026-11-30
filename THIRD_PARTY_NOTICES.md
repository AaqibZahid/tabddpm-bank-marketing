# Third-party attribution and licenses

TermDiff's original implementation is MIT licensed. This does not relicense dependencies or source data.

| Component | Source and license | Reuse |
| --- | --- | --- |
| TabDDPM | [yandex-research/tab-ddpm](https://github.com/yandex-research/tab-ddpm), MIT; see `docs/TABDDPM-LICENSE.txt` | Gaussian and multinomial transition, posterior, loss and class-conditioning method adapted in a compact CPU implementation; detailed attribution in `docs/research-attribution.md` |
| CTGAN 0.11.1 | [sdv-dev/CTGAN](https://github.com/sdv-dev/CTGAN), Business Source License 1.1 with Additional Use Grant; see `docs/CTGAN-LICENSE.txt` | Installed library, trained locally, public precomputed research outputs; not offered as a commercial Synthetic Data Creation Service |
| Bank Marketing | [UCI](https://doi.org/10.24432/C5K306), CC BY 4.0 | Original 45,211-record `bank-full.csv`; duration removed, splits/transforms documented. Credit: Moro, Rita and Cortez (2014). Data and outputs are not covered by the source-code MIT license |
| PyTorch | [pytorch/pytorch](https://github.com/pytorch/pytorch), BSD-style | CPU tensor/autodiff/neural-network dependency |
| scikit-learn | [scikit-learn/scikit-learn](https://github.com/scikit-learn/scikit-learn), BSD-3-Clause | Preprocessing, gradient-boosted classifier and metrics |
| pandas / NumPy / SciPy | Respective upstream BSD licenses | Dataframes, arrays and statistical diagnostics |
| Next.js / React / Tailwind / GSAP / Motion / Recharts | Respective upstream licenses retained in npm-installed packages | Website framework, styling, movement and charts; exact versions locked in `web/package-lock.json` |

CTGAN's BUSL license is not an OSI open-source license. Its Additional Use Grant restricts commercial synthetic-data services; do not repurpose this academic demo as one without reviewing the upstream terms. No dependency license is represented as a grant from TermDiff. Font notices are included alongside the website's chosen font packages.
