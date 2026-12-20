"""Gauge-free, basin-balanced conformal-style calibration of quantile intervals for ungauged basins.

For a target group g (a random fold or a held-out region):
  * targets are predicted by the FINAL model of g (trained on all basins outside g);
  * every donor basin (in a group h != g) is predicted by the CALIBRATION model of the pair (g, h),
    which was trained without g and without h ("nested" design). Donor scores are therefore
    out-of-sample for the donor and never depend, even indirectly, on discharge from the target group.
  * `--design naive` reproduces the original submission, in which a donor in h was predicted by the
    final model of h, a model that had been trained on the target group's 1999-2008 discharge.

Calibration uses donor observations from 1 Oct 1999 to 30 Sep 2008. Target discharge is used only to
score the intervals in the 1 Oct 1989 to 30 Sep 1999 evaluation period.

Methods
  QR        raw quantile interval (no calibration)
  SCP       split-conformal-style interval on |y - median| scaled by the simulated mean flow
  SCP-log   the same on the log scale, |log((y + e) / (median + e))|: a simple flow-proportional
            baseline that needs only the median, not the predicted quantiles
  CQR       conformalized quantile regression, additive score (Romano et al., 2019)
  CQR-r     CQR with width-normalised (multiplicative) score
  RC-CQR    CQR-r, thresholds computed separately in five simulated-flow regimes
  DW-CQR    CQR-r, calibrated on the k donors nearest in catchment-attribute space
  DRC-CQR   proposed: donor-weighted and regime-conditional CQR-r
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

CAL = ("1999-10-01", "2008-09-30")
TEST = ("1989-10-01", "1999-09-30")
REGIME_EDGES = np.array([0.0, 0.5, 0.8, 0.95, 0.99, 1.0 + 1e-9])  # percentiles of simulated flow
REGIME_NAMES = ["<P50", "P50-80", "P80-95", "P95-99", ">P99"]
METHODS = ["QR", "SCP", "SCP-log", "CQR", "CQR-r", "RC-CQR", "DW-CQR", "DRC-CQR"]
K_GRID = [25, 50, 100, 200, None]  # None = all donors
MU_FLOOR = 1e-3  # mm/day, keeps the simulated mean flow strictly positive
EVENT_GAP = 7    # days without exceedance that separate two independent flood events


# ----------------------------------------------------------------------------------------------
def scan_run(run_dir, scheme):
    """Index the prediction files of one run: final models by group, calibration models by pair."""
    final, cal = {}, {}
    for f in sorted(glob.glob(os.path.join(run_dir, "preds", f"{scheme}_*.npz"))):
        name = os.path.basename(f)[len(scheme) + 1:].rsplit("_s", 1)[0]
        if name.startswith("cal_"):
            a, b = name[4:].split("+")
            cal[frozenset((a, b))] = f
        else:
            final[name] = f
    return final, cal


def load_final(final, nb):
    pred, labels, dates, qs = None, np.empty(nb, dtype=object), None, None
    for name, f in final.items():
        z = np.load(f, allow_pickle=True)
        if pred is None:
            pred = np.zeros((nb,) + z["pred"].shape[1:], dtype=np.float32)
            dates, qs = z["dates"].astype("datetime64[D]"), z["quantiles"]
        pred[z["basins"]] = z["pred"]
        labels[z["basins"]] = name
    assert all(l is not None for l in labels), "some basins lack a final-model prediction"
    return pred, labels, dates, qs


def assemble(final_pred, labels, g, cal, design):
    """Predictions used when the target group is g: final model for targets, and for donors either
    the pair calibration model (nested) or the donor group's own final model (naive)."""
    if design == "naive":
        return final_pred
    pred = final_pred.copy()
    for h in sorted(set(labels)):
        if h == g:
            continue
        z = np.load(cal[frozenset((g, h))], allow_pickle=True)
        rows = labels[z["basins"]] == h
        pred[z["basins"][rows]] = z["pred"][rows]
    return pred


def weighted_quantile(values, weights, level):
    """Inverted-CDF weighted quantile: the smallest score whose cumulative normalised weight reaches
    `level` (no interpolation). Returns +inf when level >= 1, i.e. an unbounded interval."""
    if level >= 1.0 or len(values) == 0:
        return np.inf
    o = np.argsort(values, kind="stable")
    v, w = values[o], weights[o]
    c = np.cumsum(w) / w.sum()
    k = np.searchsorted(c, level, side="left")
    return v[min(k, len(v) - 1)]


def conformal_level(alpha, w_basin):
    """Finite-sample corrected level (1 - alpha)(1 + 1/n_eff) with basins as the unit and the Kish
    effective number of contributing donor basins n_eff = (sum w)^2 / sum w^2."""
    n_eff = w_basin.sum() ** 2 / (w_basin ** 2).sum()
    return min(1.0, (1 - alpha) * (1 + 1 / n_eff))


# ----------------------------------------------------------------------------------------------
class Calibrator:
    def __init__(self, pred, Q, dates, quantiles, S, alpha, donors):
        self.alpha = alpha
        qs = list(np.round(quantiles, 4))
        lo_i, hi_i, md_i = qs.index(round(alpha / 2, 4)), qs.index(round(1 - alpha / 2, 4)), qs.index(0.5)
        self.cal = (dates >= np.datetime64(CAL[0])) & (dates <= np.datetime64(CAL[1]))
        self.tst = (dates >= np.datetime64(TEST[0])) & (dates <= np.datetime64(TEST[1]))
        self.Q = Q
        lo, hi, md = pred[..., lo_i], pred[..., hi_i], pred[..., md_i]
        self.lo, self.hi, self.md = lo, hi, md
        # Gauge-free scale and regime: both derived from the *simulated* median in the cal period.
        self.sim_mean = md[:, self.cal].mean(1) + MU_FLOOR
        self.delta = 0.01 * self.sim_mean[:, None]  # width floor for the multiplicative score
        sim_sorted = np.sort(md[:, self.cal], axis=1)
        # Percentile = share of the basin's calibration-period simulated flows <= the value (ties high).
        self.pct = np.stack([np.searchsorted(sim_sorted[b], md[b], side="right") / sim_sorted.shape[1]
                             for b in range(md.shape[0])])
        self.regime = np.clip(np.searchsorted(REGIME_EDGES, self.pct, side="right") - 1, 0, 4).astype(np.int8)
        # Attribute distances: standardised with DONOR statistics only (inductive; needs target
        # attributes but no target discharge).
        Sz = (S - S[donors].mean(0)) / (S[donors].std(0) + 1e-9)
        self.D = np.sqrt(((Sz[:, None, :] - Sz[None, :, :]) ** 2).sum(-1))
        # Conformity scores (each donor's are out-of-sample for that donor).
        with np.errstate(invalid="ignore"):
            self.s_abs = np.abs(Q - md) / self.sim_mean[:, None]
            self.s_log = np.abs(np.log((Q + self.delta) / (md + self.delta)))
            self.s_add = np.maximum(lo - Q, Q - hi)
            self.s_mul = np.maximum(lo - Q, Q - hi) / (hi - lo + self.delta)
        self.donors = np.asarray(donors)
        self._cache = {}

    def donor_weights(self, target, donors, k):
        if k is None or k >= len(donors):
            return np.ones(len(donors))
        order = np.argsort(self.D[target, donors], kind="stable")
        w = np.zeros(len(donors))
        w[order[:k]] = 1.0
        return w

    def _sorted(self, name, regime):
        """Calibration-period scores of all donors on days with observed discharge (optionally one
        regime), pooled and sorted once: values, owning basin, and 1/n for that basin."""
        key = (name, regime)
        if key not in self._cache:
            m = self.cal[None, :] & ~np.isnan(self.Q[self.donors])
            if regime is not None:
                m = m & (self.regime[self.donors] == regime)
            n = m.sum(1)
            owner = np.repeat(self.donors, n)
            vals = getattr(self, name)[self.donors][m]
            o = np.argsort(vals, kind="stable")
            counts = np.zeros(self.Q.shape[0])
            counts[self.donors] = n
            self._cache[key] = (vals[o], owner[o], 1.0 / np.maximum(counts[owner[o]], 1), counts)
        return self._cache[key]

    def threshold(self, name, donors, w_basin, regime=None):
        """Weighted quantile of pooled donor scores. A donor with n valid scores (in the regime) puts
        weight w/n on each, so every donor counts once; donors without a valid score are skipped.
        Inverted-CDF convention: the smallest score whose cumulative normalised weight reaches the
        level (no interpolation); +inf (an unbounded interval) when the level reaches 1."""
        vals, owner, invn, counts = self._sorted(name, regime)
        wfull = np.zeros(self.Q.shape[0])
        wfull[donors] = w_basin
        used = wfull[(wfull > 0) & (counts > 0)]
        if len(used) == 0 or len(vals) == 0:
            return np.inf
        level = conformal_level(self.alpha, used)
        if level >= 1.0:
            return np.inf
        cw = np.cumsum(wfull[owner] * invn)
        k = np.searchsorted(cw, level * cw[-1] * (1 - 1e-12), side="left")
        return vals[min(k, len(vals) - 1)]

    def intervals(self, target, donors, method, k=None):
        lo, hi, md = self.lo[target], self.hi[target], self.md[target]
        if method == "QR":
            return lo, hi
        if method == "SCP":
            qhat = self.threshold("s_abs", donors, np.ones(len(donors)))
            r = qhat * self.sim_mean[target]
            return np.maximum(md - r, 0), md + r
        if method == "SCP-log":
            qhat = self.threshold("s_log", donors, np.ones(len(donors)))
            e = self.delta[target]
            return np.maximum((md + e) * np.exp(-qhat) - e, 0), (md + e) * np.exp(qhat) - e
        if method == "CQR":
            qhat = self.threshold("s_add", donors, np.ones(len(donors)))
            return np.maximum(lo - qhat, 0), hi + qhat
        w = self.donor_weights(target, donors, k if method in ("DW-CQR", "DRC-CQR") else None)
        width = hi - lo + self.delta[target]
        if method in ("CQR-r", "DW-CQR"):
            qhat = self.threshold("s_mul", donors, w)
            return np.maximum(lo - qhat * width, 0), hi + qhat * width
        # Regime-conditional variants.
        qreg = np.array([self.threshold("s_mul", donors, w, r) for r in range(5)])
        qhat = qreg[self.regime[target]]
        return np.maximum(lo - qhat * width, 0), hi + qhat * width


# ----------------------------------------------------------------------------------------------
def nse(y, p):
    m = ~np.isnan(y)
    return 1 - np.sum((y[m] - p[m]) ** 2) / np.sum((y[m] - y[m].mean()) ** 2)


def kge(y, p):
    m = ~np.isnan(y)
    y, p = y[m], p[m]
    r = np.corrcoef(y, p)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (p.std() / y.std() - 1) ** 2 + (p.mean() / y.mean() - 1) ** 2)


def flood_events(y, thr, gap=EVENT_GAP):
    """Independent flood events: runs of days with y >= thr; two runs separated by fewer than `gap`
    days below the threshold are merged. Returns (first day, last day) index pairs."""
    ex = np.where(np.nan_to_num(y, nan=-np.inf) >= thr)[0]
    if len(ex) == 0:
        return []
    events, start, prev = [], ex[0], ex[0]
    for i in ex[1:]:
        if i - prev - 1 >= gap:
            events.append((start, prev))
            start = i
        prev = i
    events.append((start, prev))
    return events


def event_metrics(y, lo, hi, thr, thr_major, events=None):
    """Event-level reliability. Each event counts once, whatever its duration."""
    rows = []
    for s, e in (flood_events(y, thr) if events is None else events):
        seg = np.arange(s, e + 1)
        ys = y[seg]
        ex = seg[np.nan_to_num(ys, nan=-np.inf) >= thr]
        p = seg[np.nanargmax(ys)]
        w0, w1 = max(p - 1, 0), min(p + 2, len(y))
        covered = (y[ex] >= lo[ex]) & (y[ex] <= hi[ex])
        rows.append((lo[p] <= y[p] <= hi[p], y[p] > hi[p],
                     (y[p] <= hi[w0:w1].max()) and (y[p] >= lo[w0:w1].min()),
                     covered.all(), covered.mean(), y[p] >= thr_major, len(ex)))
    if not rows:
        return dict(ev_n=0, ev_peak_cov=np.nan, ev_peak_above=np.nan, ev_peak_cov_pm1=np.nan,
                    ev_all_cov=np.nan, ev_frac_cov=np.nan, ev_dur=np.nan, ev99_n=0, ev99_peak_cov=np.nan,
                    ev99_peak_above=np.nan)
    r = np.array(rows, dtype=float)
    major = r[:, 5] > 0
    return dict(ev_n=len(r), ev_peak_cov=r[:, 0].mean(), ev_peak_above=r[:, 1].mean(),
                ev_peak_cov_pm1=r[:, 2].mean(), ev_all_cov=r[:, 3].mean(), ev_frac_cov=r[:, 4].mean(),
                ev_dur=r[:, 6].mean(), ev99_n=int(major.sum()),
                ev99_peak_cov=r[major, 0].mean() if major.any() else np.nan,
                ev99_peak_above=r[major, 1].mean() if major.any() else np.nan)


def interval_metrics(y, lo, hi, alpha, regime, events=True, ev=None):
    """Per-basin interval metrics in the evaluation period. Days with missing discharge are dropped."""
    m = ~np.isnan(y)
    yv, lov, hiv, regv = y[m], lo[m], hi[m], regime[m]
    ybar = yv.mean() + 1e-6
    cov = (yv >= lov) & (yv <= hiv)
    width = hiv - lov
    wink = width + (2 / alpha) * (np.where(yv < lov, lov - yv, 0) + np.where(yv > hiv, yv - hiv, 0))
    q95, q99 = np.quantile(yv, 0.95), np.quantile(yv, 0.99)
    peak, top = yv >= q95, yv >= q99
    out = dict(n_days=int(m.sum()), cov=cov.mean(), relwidth=width.mean() / ybar, winkler=wink.mean() / ybar,
               cov_q95=cov[peak].mean(), cov_q99=cov[top].mean(), relwidth_q95=width[peak].mean() / ybar,
               under_q95=(yv[peak] > hiv[peak]).mean(), under_q99=(yv[top] > hiv[top]).mean())
    for r in range(5):
        sel = regv == r
        out[f"cov_reg{r}"] = cov[sel].mean() if sel.any() else np.nan
        out[f"n_reg{r}"] = int(sel.sum())
    if events:
        out.update(event_metrics(y, lo, hi, q95, q99, ev))
    return out


def tune_k(cal, donors, alpha, n_probe=60):
    """Choice of the donor-neighbourhood size from donors only (no target information). `n_probe`
    donors are drawn at random; each is treated as a pseudo-target and calibrated on the remaining
    donors. The chosen k minimises the mean of |coverage - nominal| over all days plus the same error
    on days in the two highest simulated regimes, on the pseudo-targets' calibration-period data.
    The pseudo-targets stay in the donor pool for the final calibration."""
    rng = np.random.RandomState(0)
    probe = rng.choice(donors, size=min(n_probe, len(donors)), replace=False)
    best, scores = None, {}
    for k in K_GRID:
        kk = len(donors) - 1 if k is None else k
        # Neighbourhoods too small to give a finite threshold at this alpha are inadmissible.
        if kk > len(donors) - 1 or conformal_level(alpha, np.ones(kk)) >= 1.0:
            continue
        err = []
        for t in probe:
            others = donors[donors != t]
            lo, hi = cal.intervals(t, others, "DRC-CQR", k=kk)
            y = cal.Q[t]
            m = cal.cal & ~np.isnan(y)
            c = (y[m] >= lo[m]) & (y[m] <= hi[m])
            hiflow = cal.regime[t][m] >= 3
            err.append(abs(c.mean() - (1 - alpha)) + (abs(c[hiflow].mean() - (1 - alpha)) if hiflow.any() else 0))
        key = "all" if k is None else str(k)
        scores[key] = float(np.mean(err))
        if best is None or scores[key] < scores[best]:
            best = key
    return (None if best == "all" else int(best)), scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--run", required=True, help="run directory containing preds/, e.g. results/lstm_s0")
    ap.add_argument("--scheme", required=True, choices=["pub", "region"])
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--design", default="nested", choices=["nested", "naive"])
    ap.add_argument("--no-ksens", action="store_true", help="skip the fixed-k sensitivity analysis")
    a = ap.parse_args()

    d = dict(np.load(a.data, allow_pickle=True))
    nb = len(d["gauges"])
    final, calf = scan_run(a.run, a.scheme)
    final_pred, labels, dates, quantiles = load_final(final, nb)
    alld = d["dates"].astype("datetime64[D]")
    Q = d["Q"][:, np.searchsorted(alld, dates[0]):np.searchsorted(alld, dates[-1]) + 1]

    rows, sens, info = [], [], {}
    for g in sorted(set(labels)):
        targets = np.where(labels == g)[0]
        donors = np.where(labels != g)[0]
        pred = assemble(final_pred, labels, g, calf, a.design)
        cal = Calibrator(pred, Q, dates, quantiles, d["S"], a.alpha, donors)
        k, kscores = tune_k(cal, donors, a.alpha)
        valid = cal.cal[None, :] & ~np.isnan(Q[donors])
        info[g] = dict(n_targets=int(len(targets)), n_donors=int(len(donors)),
                       k=("all" if k is None else int(k)), tuning_error=kscores,
                       donor_days=int(valid.sum()),
                       donor_days_by_regime=[int((valid & (cal.regime[donors] == r)).sum()) for r in range(5)],
                       donors_with_scores_by_regime=[int(((valid & (cal.regime[donors] == r)).sum(1) > 0).sum())
                                                     for r in range(5)],
                       thresholds={m: [float(cal.threshold("s_mul", donors, np.ones(len(donors)), r)) for r in range(5)]
                                   for m in ["RC-CQR"]},
                       threshold_cqr_r=float(cal.threshold("s_mul", donors, np.ones(len(donors)))))
        print(a.run, a.scheme, a.design, g, "targets", len(targets), "donors", len(donors), "k*", k, flush=True)
        ts = cal.tst
        for t in targets:
            y = Q[t]
            dsort = np.sort(cal.D[t, donors])
            base = dict(basin=d["gauges"][t], fold=g, nse=nse(y[ts], cal.md[t, ts]), kge=kge(y[ts], cal.md[t, ts]),
                        d1=float(dsort[0]), d25=float(dsort[:25].mean()))
            ev = flood_events(y[ts], np.nanquantile(y[ts], 0.95))
            for meth in METHODS:
                lo, hi = cal.intervals(t, donors, meth, k=k)
                rows.append(dict(base, method=meth, **interval_metrics(y[ts], lo[ts], hi[ts], a.alpha,
                                                                       cal.regime[t, ts], ev=ev)))
            if not a.no_ksens:
                for kk in K_GRID:
                    for meth in ("DW-CQR", "DRC-CQR"):
                        lo, hi = cal.intervals(t, donors, meth, k=kk)
                        r = interval_metrics(y[ts], lo[ts], hi[ts], a.alpha, cal.regime[t, ts], events=False)
                        sens.append(dict(basin=d["gauges"][t], fold=g, method=meth, k=("all" if kk is None else kk),
                                         **{c: r[c] for c in ["cov", "cov_q95", "cov_q99", "relwidth", "winkler"]}))
    tag = f"{a.scheme}_a{int(round(a.alpha * 100)):02d}_{a.design}"
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.run, f"metrics_{tag}.csv"), index=False)
    if sens:
        pd.DataFrame(sens).to_csv(os.path.join(a.run, f"ksens_{tag}.csv"), index=False)
    with open(os.path.join(a.run, f"calibration_{tag}.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    summ = df.groupby("method")[["cov", "cov_q95", "cov_q99", "ev_peak_cov", "relwidth", "winkler"]].mean()
    print(summ.loc[METHODS].round(3).to_string(), flush=True)


if __name__ == "__main__":
    main()
