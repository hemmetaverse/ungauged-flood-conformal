# Data dictionary

Every file under `results/` is described here. Basin identifiers are eight-digit U.S. Geological
Survey gauge numbers and must be read as text, because many begin with a zero.

## Layout

| Path | Content |
|---|---|
| `results/lstm_s0`, `lstm_s1`, `lstm_s2` | LSTM base model, training seeds 0, 1 and 2 |
| `results/gbt_s0` | Gradient-boosted quantile trees, one run |
| `results/stress/lstm_s2_p50_matched`, `..._mismatched` | Forcing stress test on the seed-2 LSTM |
| `results/summary` | Basin groups, figures, tables of the article, diagnostics |
| `results_v1` | Results of the first submission (earlier, non-nested design) |

File names carry three tags: the **scheme** (`pub` = random five-group holdout, `region` = six
hydrological regions withheld in turn), the **nominal level** (`a10` = 90%, `a02` = 98%) and the
**design** (`nested` = the design of the article, `naive` = the design of the first submission).

Periods: training and calibration use 1 October 1999 to 30 September 2008; all evaluation uses
1 October 1989 to 30 September 1999. Days with missing discharge are left out everywhere.

## `metrics_<scheme>_<level>_<design>.csv`

One row per target basin and method (558 basins × 8 methods = 4,464 rows).

| Column | Meaning |
|---|---|
| `basin` | Gauge number of the target basin |
| `fold` | Held-out group of the basin (`F1`–`F5` or a region name) |
| `nse`, `kge` | Nash–Sutcliffe and Kling–Gupta efficiency of the predicted median in the evaluation period (the same for every method) |
| `d1` | Distance in standardized attribute space to the nearest donor basin |
| `d25` | Mean distance to the 25 nearest donor basins |
| `method` | `QR`, `SCP`, `SCP-log`, `CQR`, `CQR-r`, `RC-CQR`, `DW-CQR` or `DRC-CQR` |
| `n_days` | Evaluation days with observed discharge |
| `cov` | Share of days with the observation inside the interval |
| `relwidth` | Mean interval width divided by the basin's mean observed flow; `inf` when the interval is unbounded on at least one day |
| `winkler` | Mean Winkler (interval) score divided by the basin's mean observed flow; `inf` as above |
| `cov_q95`, `cov_q99` | Coverage on days with observed flow at or above the basin's 95th or 99th percentile |
| `relwidth_q95` | Relative width on the days at or above the 95th percentile |
| `under_q95`, `under_q99` | Share of those days with the observation above the upper bound |
| `cov_reg0` … `cov_reg4` | Coverage within each simulated-flow regime: below the 50th percentile, 50–80, 80–95, 95–99 and above the 99th percentile of the basin's own simulated flow |
| `n_reg0` … `n_reg4` | Evaluation days in each regime |
| `ev_n` | Number of flood events: runs of days at or above the 95th percentile, with runs fewer than seven days apart merged |
| `ev_peak_cov` | Share of events whose peak day is inside the interval |
| `ev_peak_above` | Share of events whose peak lies above the upper bound |
| `ev_peak_cov_pm1` | Share of events whose peak lies between the lowest lower bound and the highest upper bound of the three days centred on the peak |
| `ev_all_cov` | Share of events in which every day at or above the threshold is covered |
| `ev_frac_cov` | Mean share of covered days within an event |
| `ev_dur` | Mean number of days at or above the threshold per event |
| `ev99_n`, `ev99_peak_cov`, `ev99_peak_above` | As above for major events, whose peak is at or above the 99th percentile |

Empty cells mean that the quantity does not exist for the basin (for example a regime with no day).

## `ksens_<scheme>_<level>_nested.csv`

Donor-weighted methods evaluated with a fixed neighbourhood size instead of the selected one.
One row per target basin, method (`DW-CQR`, `DRC-CQR`) and `k` (25, 50, 100, 200 or `all`).
Columns `cov`, `cov_q95`, `cov_q99`, `relwidth` and `winkler` are defined as above.

## `calibration_<scheme>_<level>_<design>.json`

One entry per target group.

| Key | Meaning |
|---|---|
| `n_targets`, `n_donors` | Basins in the target group and outside it |
| `k` | Selected neighbourhood size (`null` = all donors) |
| `tuning_error` | Selection criterion for each admissible candidate `k`, computed on 60 pseudo-targets drawn from the donors |
| `donor_days` | Calibration scores available (donor basin-days with observed discharge) |
| `donor_days_by_regime` | The same, split by the five simulated-flow regimes |
| `donors_with_scores_by_regime` | Donor basins with at least one score in each regime |
| `thresholds` | Calibrated thresholds of the pooled methods (five values for `RC-CQR`, one per regime) |
| `threshold_cqr_r` | Threshold of `CQR-r` |

## `preds/<run>.json` and `models/<run>.pt`

`<run>` is `<scheme>_<group>_s<seed>` for a final model and `<scheme>_cal_<G>+<H>_s<seed>` for the
calibration model trained without groups *G* and *H*. The JSON file records the settings, the number
of training basins and the training-loss log; the `.pt` file holds the LSTM weights. Predictions
(`.npz`) are not stored in the repository; `train.py` regenerates them, and skips runs whose
predictions already exist.

## `results/summary`

| File | Content |
|---|---|
| `basin_groups.csv` | The 558 basins: gauge number, name, two-digit hydrologic unit, latitude, longitude, area, random group (`F1`–`F5`) and region (`R1`–`R6`) |
| `unbounded_a10.csv` | For each basin, seed and scheme in which `DRC-CQR` was unbounded at the 90% level: selected `k`, how many selected donors were simulated as dry on more than half of the days, and, for each regime, the number of selected donors with a score (`n_reg*`) and the threshold (`q_reg*`) |
| `hydrograph_event.json` | Daily observation, median and interval bounds of four methods for the flood event of Figure 7 |
| `stress.json` | Noise levels of the forcing stress test |
| `figures/` | The seven figures of the article (PNG) |
| `tables/` | Every table of the article as Markdown and CSV, and `headline.json` with the main numbers |

## Stress test

`results/stress/lstm_s2_p50_mismatched` evaluates targets driven by perturbed forcing with
calibration scores from clean forcing; `..._matched` perturbs the donors' forcing in the same way.
Both folders contain `metrics_*` and `calibration_*` files with the columns described above.
