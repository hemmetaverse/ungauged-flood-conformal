# Gauge-free conformal calibration for ungauged flood forecasting

Code and results for the manuscript *"Transferable Uncertainty for Flood-Relevant Streamflow Prediction in Ungauged Basins: Gauge-Free Conformal Calibration of Regional LSTMs"* by Hemant Palivela (manuscript under review; this is the revised version).

![Forecast ranges for a river with no gauge: calibration is borrowed from the most similar gauged basins](docs/concept_overview.png)

*The setting in one picture. The illustration was generated with Gamma and labelled afterwards; it is not part of the manuscript. An unlabelled copy is in `docs/concept_illustration.png`.*

The question the code answers: can a regional streamflow model produce prediction intervals for **ungauged** basins that stay calibrated, especially on flood days, when **no discharge from the target basin** is available at any step, and the target may differ from the training basins?

## What changed in the revision

The first version scored the donors of a group with a model that had been trained on the target group's discharge. The revised pipeline is **nested**, so that no model that affects a target, directly or through donor scores, has seen discharge from the target's group. Every result reported here comes from the nested design. The results of the first version are kept in `results_v1/` for comparison.

## Method in brief

1. **Base models.** A regional quantile LSTM (128 units; 365 days of Daymet forcing plus 27 static CAMELS attributes; 11 quantiles; basin-weighted pinball loss), and, as a second model of a different kind, gradient-boosted quantile regression trees on engineered forcing features.
2. **Nested design.** Basins are split into groups. For a target group *G*:
   - the **final model** is trained on all basins outside *G* and predicts the targets;
   - for each donor group *H*, a **calibration model** is trained on the basins in neither *G* nor *H* and gives out-of-sample predictions for the donors in *H*, from which their calibration scores are computed.

   A scheme with *m* groups needs *m* final and *m*(*m* − 1)/2 calibration models: 5 + 10 for random holdout and 6 + 15 for regional holdout, i.e. 36 models per seed.
3. **Basin-balanced calibration.** Each donor basin carries equal weight, spread over its scores. The threshold is the weighted empirical quantile at level (1 − α)(1 + 1/n_eff), with no interpolation. The procedure is conformal in construction, but no finite-sample guarantee is claimed for it.
4. **Eight interval methods.**

| Method | Score | Conditioning |
|---|---|---|
| QR | none (raw quantiles) | none |
| SCP | \|y − median\| / simulated mean flow | none |
| SCP-log | \|log((y + δ) / (median + δ))\| | none |
| CQR | max(l − y, y − h) | none |
| CQR-r | max(l − y, y − h) / (h − l + δ) | none |
| RC-CQR | as CQR-r | five simulated-flow regimes |
| DW-CQR | as CQR-r | k nearest donors in attribute space |
| **DRC-CQR** (proposed) | as CQR-r | regimes and donor neighbourhood |

The regime and the donor neighbourhood are computed **without target discharge**. Attribute distances are standardized with donor statistics only. The neighbourhood size k is chosen on pseudo-targets drawn from the donors.

## Evaluation

- `pub`: five random groups of basins (prediction in ungauged basins).
- `region`: six macro-regions built from HUC-02 units, each withheld in turn (geographic shift).
- Training and calibration period 1999-10-01 to 2008-09-30; evaluation period 1989-10-01 to 1999-09-30.
- Nominal levels 90% and 98%.
- Day-level metrics (coverage overall and above the observed 95th and 99th percentiles, regime coverage, relative width, Winkler score), **flood-event** metrics (peak covered, peak covered within ±1 day, all event days covered), bootstrap confidence intervals over basins for paired differences, a fixed-k sensitivity analysis, and a synthetic forcing-error stress test.

## Repository layout

| Path | Purpose |
|---|---|
| `download_data.sh`, `prepare_data.py` | Download CAMELS-US from Zenodo, select 558 basins and write `camels_sel.npz` |
| `train.py` | Train one quantile LSTM (final model, or calibration model with `--inner`) |
| `train_gbt.py` | The same for the gradient-boosted trees |
| `conformal.py` | Gauge-free calibration (all eight methods), k selection, day and event metrics; `--design nested` or `naive` |
| `forcing_stress.py` | Re-run saved models with perturbed forcing (matched and mismatched calibration) |
| `diagnose_unbounded.py` | For basins where DRC-CQR returns an unbounded interval: contributing donors and threshold by regime |
| `stats.py` | Seed means, bootstrap confidence intervals and all tables |
| `export_tables.py` | Write every results table of the article as Markdown and CSV |
| `figures.py` | Figures 1 to 7 |
| `run_all.sh` | Train all models and run all calibrations |
| `results/lstm_s0`, `lstm_s1`, `lstm_s2` | LSTM runs for three seeds: basin-level metrics, calibration details, training logs and model weights |
| `results/gbt_s0` | Gradient-boosted trees |
| `results/stress/` | Forcing-error stress test |
| `results/summary/basin_groups.csv` | Basin identifiers with their random group and region |
| `results/summary/figures/` | Figures |
| `results/summary/tables/` | Every results table of the article (Markdown and CSV) and `headline.json` |
| `results/summary/unbounded_a10.csv` | Basins in which DRC-CQR was unbounded at the 90% level, with the cause |
| `results_v1/` | Results of the first (non-nested) version |
| `docs/DATA_DICTIONARY.md` | Every output file and column explained |
| `CHANGELOG.md` | What changed between the first version and the revision |

Machine-readable outputs in each run directory:

- `metrics_{scheme}_a{10|02}_{design}.csv`: one row per basin and method with every metric.
- `ksens_*.csv`: the two donor-weighted methods at every fixed k.
- `calibration_*.json`: selected k, tuning errors, donor-days and contributing donors by regime, and thresholds, for every target group.
- `preds/*.json`: settings and training log of every model.
- `models/*.pt`: weights of every LSTM.

All columns are explained in `docs/DATA_DICTIONARY.md`. Model predictions (`preds/*.npz`, about 1.5 GB per seed) are not tracked; `run_all.sh` regenerates them.

## Reproducing the results

```bash
pip install -r requirements.txt
./download_data.sh data/camels_us
python3 prepare_data.py data/camels_us
CAMELS_DIR=data/camels_us ./run_all.sh
python3 forcing_stress.py --run results/lstm_s2 --out results/stress/lstm_s2_p50 --sigma_p 0.5 --sigma_t 1.5
python3 export_tables.py
python3 figures.py
```

Training uses CUDA or Apple-silicon MPS when available. On an Apple M5, one LSTM (12,000 iterations, batch 256) takes about 9 to 15 minutes, so the 108 LSTMs of three seeds take about 14 hours with two running at a time. The 36 tree models take about 2 hours on the CPU. Calibration takes 2 to 5 minutes per scheme and level.

## Main results (LSTM, mean over three seeds, 90% nominal level)

| Method | Random holdout: all days | Random holdout: days above Q95 | Random holdout: event peaks | Regional holdout: all days | Regional holdout: days above Q95 | Regional holdout: event peaks |
|---|---|---|---|---|---|---|
| QR | 0.653 | 0.621 | 0.596 | 0.582 | 0.564 | 0.523 |
| SCP | 0.876 | 0.239 | 0.170 | 0.878 | 0.266 | 0.188 |
| SCP-log | 0.906 | 0.921 | 0.883 | 0.908 | 0.933 | 0.902 |
| CQR | 0.888 | 0.672 | 0.633 | 0.896 | 0.651 | 0.592 |
| CQR-r | 0.890 | 0.810 | 0.777 | 0.889 | 0.808 | 0.766 |
| RC-CQR | 0.888 | 0.777 | 0.740 | 0.880 | 0.755 | 0.706 |
| DW-CQR | 0.906 | 0.824 | 0.792 | 0.912 | 0.850 | 0.813 |
| DRC-CQR | 0.904 | 0.786 | 0.749 | 0.907 | 0.796 | 0.752 |

- Raw quantiles are strongly overconfident in unseen basins (58–65% coverage). Calibration on donors alone brings mean coverage to 88–91%.
- Width-normalized scores raise flood-day coverage from 24–27% (split conformal) to about 81%, not to 90%.
- Regime conditioning evens out coverage across simulated-flow regimes and narrows the intervals, at the price of lower coverage of observed flood days. This is a trade-off, not a solution for the flood tail.
- A log-scale baseline covers about 90% of flood days, with intervals two to three times as wide.
- Donor weighting raises flood-day coverage mainly in arid basins. With regime conditioning (DRC-CQR) it gives the lowest Winkler score under random holdout but a worse one than regime conditioning alone under regional holdout, and it breaks down at the 98% level. At the 90% level, DRC-CQR returned an interval with no finite bound on some days for 7 of the 558 basins in one of the three seeds under regional holdout, all in R5 South-Central and Southwest.
- Compared with the first version, the nested design changes coverage by up to 1.7 percentage points; the ranking of the methods is unchanged.

## Data

CAMELS-US: Newman, A. (2014), *A large-sample watershed-scale hydrometeorological dataset for the contiguous USA*, UCAR/NCAR, https://doi.org/10.5065/D6MW2F4D (CC-BY-4.0). Please also cite Newman et al. (2015, *HESS* 19, 209–223) and Addor et al. (2017, *HESS* 21, 5293–5313). The data are not redistributed here.

## Citation

If you use this code, please cite the repository and, once it is published, the article:

```
Palivela, H. (2026). Gauge-free conformal calibration for ungauged flood forecasting [Computer software].
https://github.com/hemmetaverse/ungauged-flood-conformal
```

## License

MIT; see [LICENSE](LICENSE).
