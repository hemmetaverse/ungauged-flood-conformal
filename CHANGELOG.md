# Changelog

## Version 2 (revision, December 2026)

Version 2 replaces the evaluation design of version 1 and adds baselines, analyses and a second base
model. The results of version 1 are kept unchanged in `results_v1/` so that the two can be compared.

### Corrected

- **Nested design.** In version 1 the donors of a group were scored with that group's own model, and
  that model had been trained on the discharge of the target group. Target discharge therefore
  influenced the calibration scores indirectly. In version 2, for a target group *G*, donors in group
  *H* are scored by a calibration model trained on basins in neither *G* nor *H*. No model that affects
  a target, directly or through donor scores, has seen discharge from the target's group.
  `conformal.py --design naive` still reproduces the version 1 design, and
  `metrics_*_a10_naive.csv` holds its results for seeds 0 and 1 so that the effect can be measured.
- **Neighbourhood size.** *k* is chosen from {25, 50, 100, 200, all donors} on 60 pseudo-targets drawn
  from the donors, with donor scores from the nested design. A size for which no finite threshold
  exists at the nominal level (25 at the 98% level) is not admissible.
- **Unbounded intervals are reported.** When too few of the selected donors have a score in a regime,
  the finite-sample level reaches 1 and the interval has no finite bound. Version 2 counts these
  cases instead of averaging over the remaining basins without saying so
  (`diagnose_unbounded.py`, `results/summary/unbounded_a10.csv`).

### Added

- **SCP-log**, a simple baseline that needs the same information as the other methods: a split
  conformal interval on the logarithmic scale.
- **A second base model**, gradient-boosted quantile trees (`train_gbt.py`, `results/gbt_s0/`).
- **A third training seed** for the LSTM (`results/lstm_s2/`).
- **Flood-event metrics**: share of events whose peak is covered, whose peak lies above the upper
  bound, whose peak is covered allowing a one-day timing error, and in which every event day is
  covered; the same for major events (peak above the 99th percentile).
- **Uncertainty of the comparisons**: bootstrap confidence intervals over basins (10,000 resamples,
  within regions for regional holdout), paired differences and Wilcoxon signed-rank tests (`stats.py`).
- **Fixed-*k* sensitivity** for the donor-weighted methods (`ksens_*.csv`).
- **Donor-proximity and aridity breakdowns**, which show where donor weighting helps.
- **Forcing stress test**: saved models are run again with perturbed precipitation and temperature,
  with calibration scores from clean or from equally perturbed forcing (`forcing_stress.py`).
- **Basin lists and groups** (`results/summary/basin_groups.csv`) and a description of every output
  file (`docs/DATA_DICTIONARY.md`).
- **Every table of the article** as Markdown and CSV (`results/summary/tables/`, written by
  `export_tables.py`).
- **Model weights** of all LSTM runs (`results/lstm_s*/models/`), so that predictions can be
  regenerated without training.

### Changed

- Results are stored per base model and seed (`results/lstm_s0`, `results/lstm_s1`, `results/lstm_s2`,
  `results/gbt_s0`) and file names carry the scheme, the nominal level and the design, for example
  `metrics_region_a10_nested.csv`.
- `run_all.sh` takes a stage argument (`train`, `calibrate` or `all`) and trains 36 models per seed:
  11 final models and 25 calibration models.
- The seven figures are redrawn from the nested results; Figures 3 to 5 show means and ranges over seeds.

## Version 1 (first submission, October 2026)

Regional quantile LSTM, seven interval methods, random five-fold and regional holdout, two seeds.
Results in `results_v1/`.
