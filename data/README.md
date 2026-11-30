# UCI Bank Marketing data

`raw/bank-full.csv` is an unchanged copy of the original 45,211-row UCI file. It has 16 predictors plus `y`; `duration` is retained only in the source copy and is always removed by `load_bank()` before modeling. The study uses 15 predictors. The larger, newer bank-additional dataset is not used.

Source: Moro, S., Rita, P., and Cortez, P. (2014). Bank Marketing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

Dataset page: https://archive.ics.uci.edu/dataset/222/bank+marketing

Licence: Creative Commons Attribution 4.0 International, https://creativecommons.org/licenses/by/4.0/. This copy is attributed to its creators and is not relicensed under TermDiff's MIT licence. No source records have been edited.

SHA-256 of bank-full.csv: `d1513ec63b385506f7cfce9f2c5caa9fe99e7ba4e8c3fa264b3aaf0f849ed32d`.

`processed/research/*-indices.csv` records the immutable seed-42 stratified split by zero-based source row index. Preprocessing is fit on training rows only. Archives, smoke subsets, fitted preprocessing and model artifacts remain ignored. Repository distribution of this small attributed source file follows the course submission requirement.
