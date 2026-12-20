"""Aggregate per-basin metrics over seeds, with basin-bootstrap confidence intervals and paired tests.

Conventions
  * A "run" is results/<arch>_s<seed>/ (arch = lstm or gbt). Seeds are averaged at the basin level
    before any across-basin statistic that needs pairing (bootstrap CIs, Wilcoxon tests).
  * Reported values are means over seeds of the across-basin statistic; ranges are min-max over seeds.
  * Confidence intervals: 95% percentile bootstrap over basins (10,000 resamples; resampling within
    region for the regional-holdout scheme).
"""
import functools
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
METHODS = ["QR", "SCP", "SCP-log", "CQR", "CQR-r", "RC-CQR", "DW-CQR", "DRC-CQR"]
CALIBRATED = METHODS[1:]
REGIMES = ["<P50", "P50-80", "P80-95", "P95-99", ">P99"]
REGION_NAMES = {"R1_Northeast": "R1 Northeast", "R2_Southeast": "R2 Southeast",
                "R3_GreatLakes_Ohio_Tennessee": "R3 Great Lakes–Ohio–Tennessee",
                "R4_Mississippi_Missouri": "R4 Mississippi–Missouri",
                "R5_SouthCentral_Southwest": "R5 South-Central and Southwest",
                "R6_PacificNW_California": "R6 Pacific Northwest–California"}
N_BOOT = 10000


def tag(scheme, alpha, design):
    return f"{scheme}_a{int(round(alpha * 100)):02d}_{design}"


@functools.lru_cache(maxsize=None)
def seeds(arch="lstm", scheme="pub", alpha=0.1, design="nested"):
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, f"{arch}_s*"))):
        if os.path.exists(os.path.join(d, f"metrics_{tag(scheme, alpha, design)}.csv")):
            out.append(int(d.rsplit("_s", 1)[1]))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def load(arch, seed, scheme, alpha=0.1, design="nested"):
    return pd.read_csv(os.path.join(ROOT, f"{arch}_s{seed}", f"metrics_{tag(scheme, alpha, design)}.csv"),
                       dtype={"basin": str})


@functools.lru_cache(maxsize=None)
def calinfo(arch, seed, scheme, alpha=0.1, design="nested"):
    with open(os.path.join(ROOT, f"{arch}_s{seed}", f"calibration_{tag(scheme, alpha, design)}.json")) as fh:
        return json.load(fh)


@functools.lru_cache(maxsize=None)
def basin_table(scheme, metric, alpha=0.1, arch="lstm", design="nested", seed=None):
    """basin x method table of a metric; averaged over seeds unless one seed is given."""
    ss = seeds(arch, scheme, alpha, design) if seed is None else (seed,)
    tabs = [load(arch, s, scheme, alpha, design).pivot(index="basin", columns="method", values=metric) for s in ss]
    out = sum(tabs) / len(tabs) if len(tabs) > 1 else tabs[0]
    # A basin whose interval is unbounded in any seed has no finite width or Winkler score. It is left
    # out of bootstrap means and paired differences; n_unbounded() and paired_excluded() count such basins.
    return out.replace([np.inf, -np.inf], np.nan)


@functools.lru_cache(maxsize=None)
def folds(scheme, arch="lstm"):
    s = seeds(arch, scheme)[0]
    return load(arch, s, scheme).drop_duplicates("basin").set_index("basin")["fold"]


def _agg(df, metric, agg, alpha):
    """Across-basin statistic for each method from one seed's long table."""
    g = df.groupby("method")
    if agg == "mean":   # over the basins with a finite value (unbounded intervals are counted by n_unbounded)
        return g[metric].apply(lambda x: x[np.isfinite(x)].mean())
    if agg == "median":
        return g[metric].median()
    if agg == "under":  # % of basins whose coverage is more than 5 points below nominal
        return g["cov"].apply(lambda x: 100 * (x < (1 - alpha) - 0.05).mean())
    if agg == "gap":    # range over the five regimes of mean regime coverage
        reg = pd.concat([g[f"cov_reg{r}"].mean() for r in range(5)], axis=1)
        return reg.max(axis=1) - reg.min(axis=1)
    raise ValueError(agg)


@functools.lru_cache(maxsize=None)
def per_seed(scheme, metric, agg="mean", alpha=0.1, arch="lstm", design="nested"):
    """seed x method table of an across-basin statistic."""
    return pd.DataFrame({s: _agg(load(arch, s, scheme, alpha, design), metric, agg, alpha)
                         for s in seeds(arch, scheme, alpha, design)}).T


def val(scheme, method, metric, agg="mean", alpha=0.1, arch="lstm", design="nested"):
    return float(per_seed(scheme, metric, agg, alpha, arch, design)[method].mean())


def rng(scheme, method, metric, agg="mean", alpha=0.1, arch="lstm", design="nested"):
    c = per_seed(scheme, metric, agg, alpha, arch, design)[method]
    return float(c.min()), float(c.max())


def _boot_idx(scheme, index, arch):
    r = np.random.RandomState(12345)
    n = len(index)
    if scheme == "region":  # resample basins within each held-out region
        f = folds(scheme, arch).reindex(index).values
        idx = np.empty((N_BOOT, n), dtype=np.int32)
        for g in np.unique(f):
            pos = np.where(f == g)[0]
            idx[:, pos] = pos[r.randint(0, len(pos), (N_BOOT, len(pos)))]
        return idx
    return r.randint(0, n, (N_BOOT, n)).astype(np.int32)


def _boot_mean(x, idx):
    v = x[idx]
    return np.nanmean(v, axis=1)


@functools.lru_cache(maxsize=None)
def ci(scheme, method, metric, alpha=0.1, arch="lstm", design="nested"):
    """95% bootstrap CI of the across-basin mean of the seed-averaged metric."""
    t = basin_table(scheme, metric, alpha, arch, design)
    b = _boot_mean(t[method].values, _boot_idx(scheme, t.index, arch))
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


@functools.lru_cache(maxsize=None)
def diff(scheme, m1, m2, metric, alpha=0.1, arch="lstm", design="nested", lower_is_better=None):
    """Paired comparison m1 - m2 on seed-averaged basin values: mean difference, 95% bootstrap CI,
    Wilcoxon signed-rank p, % of basins in which m1 is better, and per-seed mean differences."""
    if lower_is_better is None:
        lower_is_better = metric in ("winkler", "relwidth", "relwidth_q95", "under_q95", "under_q99", "ev_peak_above")
    t = basin_table(scheme, metric, alpha, arch, design)
    x = (t[m1] - t[m2]).values
    ok = ~np.isnan(x)
    b = _boot_mean(x, _boot_idx(scheme, t.index, arch))
    per = [float((basin_table(scheme, metric, alpha, arch, design, s)[m1]
                  - basin_table(scheme, metric, alpha, arch, design, s)[m2]).mean())
           for s in seeds(arch, scheme, alpha, design)]
    try:
        p = float(wilcoxon(x[ok]).pvalue)
    except ValueError:
        p = float("nan")
    better = (x[ok] < 0) if lower_is_better else (x[ok] > 0)
    return dict(mean=float(np.nanmean(x)), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)),
                p=p, better=float(100 * better.mean()), tie=float(100 * (x[ok] == 0).mean()), per_seed=per,
                same_sign=bool(all(v > 0 for v in per) or all(v < 0 for v in per)),
                sig=bool(np.percentile(b, 2.5) > 0 or np.percentile(b, 97.5) < 0))


@functools.lru_cache(maxsize=None)
def diff_design(scheme, method, metric, alpha=0.1, arch="lstm"):
    """Nested minus naive (original) design for one method, on the seeds that have both."""
    ss = [s for s in seeds(arch, scheme, alpha, "naive") if s in seeds(arch, scheme, alpha, "nested")]
    a = sum(basin_table(scheme, metric, alpha, arch, "nested", s)[method] for s in ss) / len(ss)
    b0 = sum(basin_table(scheme, metric, alpha, arch, "naive", s)[method] for s in ss) / len(ss)
    x = (a - b0).values
    b = _boot_mean(x, _boot_idx(scheme, a.index, arch))
    return dict(nested=float(a.mean()), naive=float(b0.mean()), mean=float(np.nanmean(x)),
                lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), seeds=ss)


def regime_cov(scheme, method, r, alpha=0.1, arch="lstm", design="nested"):
    return val(scheme, method, f"cov_reg{r}", "mean", alpha, arch, design)


# ----------------------------------------------------------------------------------------------
# Formatting helpers used by the manuscript template.
def pct(x, nd=1):
    return f"{100 * x:.{nd}f}%"


def pts(x, nd=1):
    """Difference between two proportions, in percentage points (unsigned)."""
    return f"{abs(100 * x):.{nd}f}"


def f(x, nd=2):
    return f"{x:.{nd}f}"


def pval(p):
    if np.isnan(p):
        return "n/a"
    if p >= 0.001:
        return f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    e = int(np.floor(np.log10(p)))
    m = p / 10 ** e
    return f"{m:.1f} × 10^{{−{abs(e)}}}"


def plt_(p):
    """'p = 0.03' or 'p < 0.001'."""
    return "p < 0.001" if p < 0.001 else f"p = {pval(p)}"


def span(a, b, fmt=pct, nd=1):
    """'87.1–89.3%' style range; collapses when both ends print the same."""
    lo, hi = fmt(min(a, b), nd), fmt(max(a, b), nd)
    if lo == hi:
        return hi
    if fmt is pct:
        return f"{lo[:-1]}–{hi}"
    return f"{lo}–{hi}"


def cistr(c, fmt=pct, nd=1):
    lo, hi = fmt(c[0], nd), fmt(c[1], nd)
    if fmt is pct:
        return f"{lo[:-1]} to {hi}"
    return f"{lo} to {hi}"


def dstr(dd, scale=100, nd=1, unit=" points"):
    """'−4.3 points (95% CI −5.1 to −3.6)' for a paired difference."""
    s = lambda v: f"{'−' if v < 0 else '+'}{abs(scale * v):.{nd}f}"
    return f"{s(dd['mean'])}{unit} (95% CI {s(dd['lo'])} to {s(dd['hi'])})"


def comma(n):
    return f"{int(n):,}"


def n_seeds(arch="lstm", scheme="pub"):
    return len(seeds(arch, scheme))


def words(n):
    w = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"]
    return w[n] if n < len(w) else str(n)


# Short forms for use in running text.
def P(scheme, method, metric="cov", nd=1, agg="mean", alpha=0.1, arch="lstm", design="nested"):
    """Seed-mean value as a percentage string."""
    return pct(val(scheme, method, metric, agg, alpha, arch, design), nd)


def F(scheme, method, metric, nd=2, agg="mean", alpha=0.1, arch="lstm", design="nested"):
    return f(val(scheme, method, metric, agg, alpha, arch, design), nd)


def span_m(schemes, methods, metric="cov", nd=1, agg="mean", fmt=pct, alpha=0.1, arch="lstm", design="nested"):
    """Range of the seed-mean value over the given schemes and methods."""
    schemes = [schemes] if isinstance(schemes, str) else schemes
    methods = [methods] if isinstance(methods, str) else methods
    v = [val(s, m, metric, agg, alpha, arch, design) for s in schemes for m in methods]
    return span(min(v), max(v), fmt, nd)


def span_seed(schemes, methods, metric="cov", nd=1, agg="mean", fmt=pct, alpha=0.1, arch="lstm", design="nested"):
    """Range over seeds (and the given schemes and methods) of the per-seed value."""
    schemes = [schemes] if isinstance(schemes, str) else schemes
    methods = [methods] if isinstance(methods, str) else methods
    v = [x for s in schemes for m in methods for x in rng(s, m, metric, agg, alpha, arch, design)]
    return span(min(v), max(v), fmt, nd)


def D(scheme, m1, m2, metric, scale=100, nd=1, unit=" points", alpha=0.1, arch="lstm"):
    return dstr(diff(scheme, m1, m2, metric, alpha, arch), scale, nd, unit)


def share(scheme, m1, m2, metric, alpha=0.1, arch="lstm"):
    """% of basins in which m1 is better than m2."""
    return f"{diff(scheme, m1, m2, metric, alpha, arch)['better']:.0f}%"


def best(scheme, metric, agg="mean", lower=True, methods=None, alpha=0.1, arch="lstm"):
    methods = CALIBRATED if methods is None else methods
    v = [val(scheme, m, metric, agg, alpha, arch) for m in methods]
    if agg == "mean" and metric in WIDTH_METRICS:   # a mean over bounded basins only is not comparable
        v = [np.nan if has_unbounded(scheme, m, alpha, arch) else x for m, x in zip(methods, v)]
    return methods[int(np.nanargmin(v) if lower else np.nanargmax(v))]


def ratio(scheme, m1, m2, metric, agg="median", nd=1, alpha=0.1, arch="lstm"):
    return f"{val(scheme, m1, metric, agg, alpha, arch) / val(scheme, m2, metric, agg, alpha, arch):.{nd}f}"


def times(m1, m2, metric="relwidth", agg="median", alpha=0.1, arch="lstm"):
    """'two to three times' (random and regional holdout) for the ratio of a metric between two methods."""
    r = sorted(int(round(val(sc, m1, metric, agg, alpha, arch) / val(sc, m2, metric, agg, alpha, arch))) for sc in ("pub", "region"))
    return f"about {words(r[0])} times" if r[0] == r[1] else f"{words(r[0])} to {words(r[1])} times"


def compare(scheme, m1, m2, metric, alpha=0.1, arch="lstm"):
    """'lower than', 'higher than' or 'not significantly different from' for a paired difference m1 - m2."""
    d = diff(scheme, m1, m2, metric, alpha, arch)
    return "not significantly different from" if not d["sig"] else ("lower than" if d["mean"] < 0 else "higher than")


def compare_both(m1, m2, metric, noun="that", alpha=0.1, arch="lstm"):
    """One clause comparing m1 with m2 in both schemes, e.g. 'higher than that of CQR-r in both schemes'."""
    a, b = compare("pub", m1, m2, metric, alpha, arch), compare("region", m1, m2, metric, alpha, arch)
    if a == b:
        return f"{a} {noun} of {m2} in both schemes"
    return f"{a} {noun} of {m2} under random holdout and {b} it under regional holdout"


def sign_stability(m1, m2, metric, alpha=0.1, arch="lstm"):
    """Sentence fragment on whether the sign of a paired difference is the same in every seed, by scheme."""
    a, b = (diff(sc, m1, m2, metric, alpha, arch) for sc in ("pub", "region"))
    w = lambda d: "had the same sign in every seed" if d["same_sign"] else "changed sign between seeds"
    ci = lambda d: f"{'−' if d['lo'] < 0 else '+'}{abs(d['lo']):.2f} to {'−' if d['hi'] < 0 else '+'}{abs(d['hi']):.2f}"
    z = lambda d: "excluded zero" if d["sig"] else "included zero"
    lower = metric in WIDTH_METRICS       # lower is better: a negative difference favours m1
    fav = lambda d: (f", in favour of {m1 if (d['mean'] < 0) == lower else m2}" if d["sig"] else "")
    if a["same_sign"] == b["same_sign"]:
        return (f"{w(a)} in both schemes; its 95% confidence interval {z(a)} under random holdout ({ci(a)}{fav(a)}) "
                f"and {z(b)} under regional holdout ({ci(b)}{fav(b)})")
    return (f"{w(a)} under random holdout (95% confidence interval {ci(a)}) and {w(b)} under regional holdout ({ci(b)})")


STABILITY = [("CQR-r", "CQR", "cov_q95", "the gain of CQR-r over CQR in Q95+ coverage"),
             ("RC-CQR", "CQR-r", "cov_q95", "the loss of Q95+ coverage from regime conditioning"),
             ("RC-CQR", "CQR-r", "relwidth", "the narrower intervals of RC-CQR relative to CQR-r"),
             ("DW-CQR", "CQR-r", "cov", "the higher coverage of DW-CQR relative to CQR-r"),
             ("DW-CQR", "CQR-r", "relwidth", "the wider intervals of DW-CQR relative to CQR-r"),
             ("DW-CQR", "CQR-r", "winkler", "the Winkler score of DW-CQR relative to CQR-r"),
             ("DRC-CQR", "RC-CQR", "winkler", "the Winkler score of DRC-CQR relative to RC-CQR"),
             ("DRC-CQR", "CQR-r", "winkler", "the Winkler score of DRC-CQR relative to CQR-r")]


def join_list(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def seed_stability(alpha=0.1, arch="lstm"):
    """Two sentences: which paired differences keep their sign in every seed in both schemes, and which do not."""
    st, un = [], []
    for m1, m2, metric, label in STABILITY:
        ok = all(diff(sc, m1, m2, metric, alpha, arch)["same_sign"] for sc in ("pub", "region"))
        (st if ok else un).append(label)
    out = "The sign of the paired difference was the same in every seed, in both schemes, for " + join_list(st) + "."
    if un:
        out += " It differed between seeds in at least one scheme for " + join_list(un) + "."
    return out


def seed_spread(scheme, metric, agg="mean", alpha=0.1, arch="lstm"):
    """Range over seeds (max - min) of an across-basin statistic, for each calibrated method."""
    ps = per_seed(scheme, metric, agg, alpha, arch)[CALIBRATED]
    return ps.max() - ps.min()


def unstable_methods(alpha=0.1, arch="lstm"):
    """Methods whose mean Winkler score under regional holdout varies between seeds by more than twice the median range."""
    wr = seed_spread("region", "winkler", "mean", alpha, arch)
    return wr[wr > 2 * wr.median()].sort_values(ascending=False)


def seed_spread_sentence(alpha=0.1, arch="lstm"):
    cov = max(seed_spread(sc, "cov", "mean", alpha, arch).max() for sc in ("pub", "region"))
    wp, wr = seed_spread("pub", "winkler", "mean", alpha, arch), seed_spread("region", "winkler", "mean", alpha, arch)
    big = unstable_methods(alpha, arch)
    out = (f"Between seeds, the mean coverage of a calibrated method differed by at most {100 * cov:.1f} percentage points, "
           f"and its mean Winkler score under random holdout by at most {wp.max():.2f}.")
    if len(big):
        items = join_list(f"{m} ({v:.2f})" for m, v in big.items())
        out += (f" Under regional holdout the mean Winkler score varied more between seeds for {items} "
                f"than for the other methods (at most {wr.drop(big.index).max():.2f}).")
        if "DW-CQR" in big.index:
            out += " Donor weighting without regime conditioning was thus among the least stable results across seeds."
    else:
        out += f" Under regional holdout it differed by at most {wr.max():.2f}."
    return out


def proximity_sentence(alpha=0.1, arch="lstm"):
    """What Table 10 shows; fails if the pattern it describes is not in the data."""
    pairs = (("DW-CQR", "CQR-r"), ("DRC-CQR", "RC-CQR"))
    g = lambda sc, tc, metric: [proximity(sc, a, b, tc, metric, alpha, arch) for a, b in pairs]
    close, far = [100 * v for v in g("pub", 0, "cov_q95")], [100 * v for v in g("pub", 2, "cov_q95")]
    rc = [100 * v for tc in range(3) for v in g("region", tc, "cov_q95")]
    rw = [v for tc in range(3) for v in g("region", tc, "winkler")]
    assert max(close) < 0 < min(far) and min(rc) > 0 and min(rw) > 0, "donor-proximity pattern changed: revise the text"
    return (f"Under random holdout, donor weighting lowered Q95+ coverage in the third of basins whose nearest donors were closest "
            f"(by {abs(close[0]):.1f} points for DW-CQR against CQR-r and {abs(close[1]):.1f} points for DRC-CQR against RC-CQR) "
            f"and raised it in the third whose nearest donors were farthest (by {far[0]:.1f} and {far[1]:.1f} points). "
            f"The gain thus came where the target was least like its donors. Under regional holdout, donor weighting raised Q95+ coverage "
            f"in every third (by {min(rc):.1f} to {max(rc):.1f} points) but made the Winkler score worse in every third "
            f"(by {min(rw):.2f} to {max(rw):.2f}).")


def stress_partial(scheme="pub", method="CQR-r", alpha=0.1):
    """True when matched calibration restores overall coverage (within 1 point) but not Q95+ coverage (more than 2 points short)."""
    c = lambda cond, metric: stress(cond, scheme, method, metric, "mean", alpha)
    return bool(c("matched", "cov") >= c("clean", "cov") - 0.01 and c("matched", "cov_q95") < c("clean", "cov_q95") - 0.02
                and c("matched", "cov_q95") > c("mismatched", "cov_q95"))


def regional_worse(alpha=0.1, arch="lstm"):
    """True when DRC-CQR has a significantly higher (worse) Winkler score than RC-CQR under regional holdout
    and the best mean Winkler score under random holdout."""
    return compare("region", "DRC-CQR", "RC-CQR", "winkler", alpha, arch) == "higher than" and best("pub", "winkler", alpha=alpha, arch=arch) == "DRC-CQR"


def no_regional_claim(alpha=0.1, arch="lstm"):
    """True when DRC-CQR is not significantly better than both CQR-r and RC-CQR in Winkler score under regional holdout."""
    d1, d2 = diff("region", "DRC-CQR", "CQR-r", "winkler", alpha, arch), diff("region", "DRC-CQR", "RC-CQR", "winkler", alpha, arch)
    return not (d1["sig"] and d1["mean"] < 0 and d2["sig"] and d2["mean"] < 0)


def region_spread(method="CQR-r", metric="cov", alpha=0.1, arch="lstm"):
    v = [region_val(g, method, metric, alpha, arch) for g in ("R1", "R2", "R3", "R4", "R5", "R6")]
    return min(v), max(v)


def n_events(scheme="pub", col="ev_n", arch="lstm"):
    """Total number of flood events over all targets (seed-independent: defined from observations)."""
    d = load(arch, seeds(arch, scheme)[0], scheme)
    return int(d[d.method == "QR"][col].sum())


def events_per_basin(scheme="pub", arch="lstm"):
    d = load(arch, seeds(arch, scheme)[0], scheme)
    return float(d[d.method == "QR"]["ev_n"].median())


def event_duration(scheme="pub", arch="lstm"):
    d = load(arch, seeds(arch, scheme)[0], scheme)
    return float(d[d.method == "QR"]["ev_dur"].mean())


def table_diffs_both(alpha=0.1, arch="lstm"):
    lines = ["| Scheme | Comparison | " + " | ".join(c[0] for c in DIFF_METRICS) + " |", "|---" * (len(DIFF_METRICS) + 2) + "|"]
    for scheme, lab in (("pub", "PUB"), ("region", "Regional")):
        for m1, m2 in PAIRS:
            cells = []
            for _, metric, scale, nd in DIFF_METRICS:
                dd = diff(scheme, m1, m2, metric, alpha, arch)
                s = lambda v: f"{'−' if v < 0 else '+'}{abs(scale * v):.{nd}f}"
                cells.append(f"{s(dd['mean'])} [{s(dd['lo'])}, {s(dd['hi'])}]" + ("" if dd["sig"] else " n.s."))
            lines.append(f"| {lab} | {m1} − {m2} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# Tables (markdown rows; the caption line is written in the template).
def _bold_best(vals, best="max", target=None):
    """Index of the best calibrated method for a column."""
    v = np.array(vals, dtype=float)
    if target is not None:
        return int(np.nanargmin(np.abs(v - target)))
    return int(np.nanargmax(v) if best == "max" else np.nanargmin(v))


def table_main(scheme, alpha=0.1, arch="lstm", design="nested"):
    cols = [("Coverage", "cov", "mean", 3, ("target", 1 - alpha)), ("Coverage Q95+", "cov_q95", "mean", 3, ("max",)),
            ("Coverage Q99+", "cov_q99", "mean", 3, ("max",)), ("Missed above Q95+", "under_q95", "mean", 3, ("min",)),
            ("Regime gap", None, "gap", 3, ("min",)), ("Relative width", "relwidth", "median", 2, ("min",)),
            ("Winkler (median)", "winkler", "median", 2, ("min",)), ("Winkler (mean)", "winkler", "mean", 2, ("min",)),
            ("Under-covered basins (%)", None, "under", 1, ("min",))]
    data = {c[0]: [val(scheme, m, c[1], c[2], alpha, arch, design) for m in METHODS] for c in cols}
    lines = ["| Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    best = {}
    for c in cols:
        marked = [c[2] == "mean" and c[1] in WIDTH_METRICS and has_unbounded(scheme, m, alpha, arch) for m in METHODS]
        v = [np.nan if k else x for x, k in zip(data[c[0]], marked)][1:]
        best[c[0]] = 1 + (_bold_best(v, target=c[4][1]) if c[4][0] == "target" else _bold_best(v, c[4][0]))
    for i, m in enumerate(METHODS):
        cells = []
        for c in cols:
            s = f"{data[c[0]][i]:.{c[3]}f}"
            if c[2] == "mean" and c[1] in WIDTH_METRICS and has_unbounded(scheme, m, alpha, arch):
                s += "^{a}"
            cells.append(f"**{s}**" if best[c[0]] == i else s)
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_events(alpha=0.1, arch="lstm"):
    cols = [("Peak covered", "ev_peak_cov"), ("Peak above upper bound", "ev_peak_above"),
            ("Peak covered within ±1 day", "ev_peak_cov_pm1"), ("All event days covered", "ev_all_cov"),
            ("Major-event peak covered", "ev99_peak_cov")]
    lines = ["| Scheme | Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for m in METHODS:
            cells = [f"{val(s, m, c[1], 'mean', alpha, arch):.3f}" for c in cols]
            lines.append(f"| {lab} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_regions(alpha=0.1, arch="lstm"):
    ms = ["CQR", "CQR-r", "RC-CQR", "DW-CQR", "DRC-CQR"]
    lines = ["| Held-out region | " + " | ".join(ms) + " | " + " | ".join(m + " (Q95+)" for m in ms) + " |", "|---" * 11 + "|"]
    ss = seeds(arch, "region", alpha)
    for g, name in REGION_NAMES.items():
        cells = []
        for metric in ("cov", "cov_q95"):
            for m in ms:
                v = np.mean([load(arch, s, "region", alpha).query("fold == @g and method == @m")[metric].mean() for s in ss])
                cells.append(f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def region_val(g, method, metric, alpha=0.1, arch="lstm"):
    key = [k for k in REGION_NAMES if k.startswith(g)][0]
    return float(np.mean([load(arch, s, "region", alpha).query("fold == @key and method == @method")[metric].mean()
                          for s in seeds(arch, "region", alpha)]))


def unbounded(scheme, method, alpha=0.02, arch="lstm"):
    """Share of target basins with an unbounded interval on at least one day (seed mean)."""
    return float(np.mean([(~np.isfinite(load(arch, s, scheme, alpha).query("method == @method")["relwidth"])).mean()
                          for s in seeds(arch, scheme, alpha)]))


WIDTH_METRICS = ("relwidth", "winkler", "relwidth_q95")
SCHEME_NAMES = (("pub", "random holdout"), ("region", "regional holdout"))


def unbounded_span(scheme, method, alpha=0.02, arch="lstm"):
    """'15.4%' or '14.7% to 35.1%': share of basins with an unbounded interval, range over seeds."""
    v = [(~np.isfinite(load(arch, s, scheme, alpha).query("method == @method")["relwidth"])).mean()
         for s in seeds(arch, scheme, alpha)]
    lo, hi = f"{100 * min(v):.1f}%", f"{100 * max(v):.1f}%"
    return lo if lo == hi else f"{lo} to {hi}"


def n_unbounded(scheme, method, alpha=0.1, arch="lstm"):
    """Number of target basins with an unbounded interval on at least one day, by seed."""
    return [int((~np.isfinite(load(arch, s, scheme, alpha).query("method == @method")["relwidth"])).sum())
            for s in seeds(arch, scheme, alpha)]


def has_unbounded(scheme, method, alpha=0.1, arch="lstm"):
    return sum(n_unbounded(scheme, method, alpha, arch)) > 0


def any_unbounded(alpha=0.1, arch="lstm", schemes=("pub", "region")):
    return any(has_unbounded(sc, m, alpha, arch) for sc in schemes for m in CALIBRATED)


def unbounded_cases(alpha=0.1, arch="lstm"):
    """[(scheme, method, counts by seed, groups)] for every method and scheme with an unbounded interval."""
    out = []
    for sc, _ in SCHEME_NAMES:
        for m in CALIBRATED:
            c = n_unbounded(sc, m, alpha, arch)
            if sum(c):
                grp = set()
                for s in seeds(arch, sc, alpha):
                    d = load(arch, s, sc, alpha).query("method == @m")
                    grp |= set(d.loc[~np.isfinite(d["relwidth"]), "fold"])
                out.append((sc, m, c, sorted(grp)))
    return out


def _seed_phrase(counts):
    """'for 7 of the 558 basins in one of the three seeds'; counts are listed in seed order."""
    hit, n = [c for c in counts if c], len(counts)
    seq = [str(c) for c in hit]
    num = seq[0] if len(set(seq)) == 1 else (", ".join(seq[:-1]) + " and " + seq[-1])
    resp = ", respectively" if len(set(seq)) > 1 else ""
    if n == 1:
        return f"for {num} of the 558 basins"
    if len(hit) == n:
        each = "each of " if len(set(seq)) == 1 else ""
        return f"for {num} of the 558 basins in {each}the {words(n)} seeds{resp}"
    return f"for {num} of the 558 basins in {words(len(hit))} of the {words(n)} seeds{resp}"


def unbounded_report(alpha=0.1, arch="lstm"):
    """One sentence on unbounded intervals at a level; says so plainly when there were none."""
    lvl = f"{round(100 * (1 - alpha))}%"
    cases = unbounded_cases(alpha, arch)
    if not cases:
        return f"No method returned an unbounded interval at the {lvl} level."
    names = dict(SCHEME_NAMES)
    parts = []
    for sc, m, c, grp in cases:
        where = f", all in {join_list(REGION_NAMES[g] for g in grp)}" if sc == "region" else ""
        sp = _seed_phrase(c)
        sp += "," if sp.endswith("respectively") else ""
        parts.append(f"{m} returned an interval with no finite bound on some days {sp} under {names[sc]}{where}")
    return f"At the {lvl} level, " + "; ".join(parts) + "."


def unbounded_note(scheme=None, alpha=0.1, arch="lstm"):
    """Sentence for a table note explaining the marker ^{a}; empty when nothing is marked."""
    cases = [x for x in unbounded_cases(alpha, arch) if scheme is None or x[0] == scheme]
    if not cases:
        return ""
    names = dict(SCHEME_NAMES)
    parts = [f"{m} {_seed_phrase(c)}" + (f" under {names[sc]}" if scheme is None else "") for sc, m, c, _ in cases]
    return (" ^{a}Mean over the basins with bounded intervals; the interval was unbounded on some days " + "; ".join(
        p.split(" ", 1)[1] + f" ({p.split(' ', 1)[0]})" for p in parts) + ".")


def unbounded_detail(alpha=0.1, arch="lstm"):
    """Output of diagnose_unbounded.py: contributing donors and thresholds by regime for each unbounded basin."""
    name = f"unbounded_a{int(round(alpha * 100)):02d}{'' if arch == 'lstm' else '_' + arch}.csv"
    return pd.read_csv(os.path.join(ROOT, "summary", name), dtype={"basin": str})


def unbounded_paragraph(alpha=0.1, arch="lstm"):
    """Paragraph on unbounded intervals at a level: what happened, why, and how the tables treat it."""
    cases = unbounded_cases(alpha, arch)
    if not cases:
        return unbounded_report(alpha, arch)
    u = unbounded_detail(alpha, arch)
    # The wording below is for DRC-CQR and is checked against the diagnostic file.
    assert all(m == "DRC-CQR" for _, m, _, _ in cases), "unbounded intervals for another method: revise the text"
    assert len(u) == sum(sum(c) for _, _, c, _ in cases), "re-run diagnose_unbounded.py"
    inf_regs = [r for r in range(5) if np.isinf(u[f"q_reg{r}"]).any()]
    assert inf_regs == [0] and np.isinf(u["q_reg0"]).all(), "a regime other than the lowest is unbounded: revise the text"
    need = int(round((1 - alpha) / alpha)) + 1          # smallest n with (1 - alpha)(1 + 1/n) < 1
    assert u["n_reg0"].max() < need
    span_ = lambda c: str(c.min()) if c.min() == c.max() else f"{c.min()} {'or' if c.max() - c.min() == 1 else 'to'} {c.max()}"
    ks = sorted(set(u["k"]))
    main = [{"pub": "5", "region": "6"}[sc] for sc, _, _, _ in cases]
    tabs = f"Tables {', '.join(main)} and 17"
    return (f"{unbounded_report(alpha, arch)} In each case the regime concerned was the lowest one. Only {span_(u['n_reg0'])} of the "
            f"{listing(ks, 'or')} selected donors had any day in that regime, and at least {words(need)} are needed for a finite threshold "
            f"at this level (λ < 1 in Equation 4). The reason is that {span_(u['donors_dry_over_half'])} of the selected donors were streams "
            f"whose simulated flow was zero on more than half of the days. Because tied values share the highest percentile, such a stream "
            f"has no day in the lowest regime. The thresholds of the other four regimes were finite in every one of these basins. "
            f"An unbounded interval covers the observation trivially and has no finite width or Winkler score. These basins are therefore "
            f"kept in all coverage statistics and in the medians, but they are left out of the mean Winkler score of DRC-CQR in the seed concerned "
            f"(marked in {tabs}) and out of the paired differences in width and Winkler score that involve DRC-CQR (Table 8). "
            f"The same mechanism affected many more basins at the 98% level, which is treated in a separate section below.")


def fig4_note(alpha=0.1, arch="lstm"):
    """Caption sentence for the width-against-Winkler figure when a plotted mean leaves out unbounded basins."""
    cases = unbounded_cases(alpha, arch)
    if not cases:
        return ""
    names = dict(SCHEME_NAMES)
    who = join_list(f"{m} under {names[sc]}" for sc, m, _, _ in cases)
    return f" For {who}, the mean Winkler score is over the basins with bounded intervals (see text)."


def paired_excluded(scheme, m1, m2, metric="winkler", alpha=0.1, arch="lstm"):
    """Number of basins left out of a paired width or Winkler comparison because an interval was unbounded."""
    t = basin_table(scheme, metric, alpha, arch)
    return int((t[m1] - t[m2]).isna().sum())


def paired_note(alpha=0.1, arch="lstm"):
    """Sentence for the note of the paired-difference table; empty when no basin is left out."""
    names = dict(SCHEME_NAMES)
    parts = []
    for sc, _ in SCHEME_NAMES:
        ms = [m for m in CALIBRATED if has_unbounded(sc, m, alpha, arch)]
        for m in ms:
            other = "CQR-r" if m != "CQR-r" else "CQR"
            parts.append(f"{paired_excluded(sc, m, other, 'winkler', alpha, arch)} basins in comparisons that involve {m} under {names[sc]}")
    if not parts:
        return ""
    return (" Basins for which a method returned an unbounded interval in any seed are left out of the width and Winkler "
            "comparisons that involve that method (" + "; ".join(parts) + ").")


def table_98(arch="lstm"):
    cols = [("Coverage", "cov", "mean", 3), ("Coverage Q95+", "cov_q95", "mean", 3),
            ("Relative width", "relwidth", "median", 2), ("Winkler (median)", "winkler", "median", 2)]
    lines = ["| Scheme | Method | " + " | ".join(c[0] for c in cols) + " | Basins with unbounded intervals (%) |", "|---" * 7 + "|"]
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for m in METHODS:
            cells = []
            for c in cols:
                v = val(s, m, c[1], c[2], 0.02, arch)
                cells.append("unbounded" if not np.isfinite(v) else f"{v:.{c[3]}f}")
            cells.append(f"{100 * unbounded(s, m, 0.02, arch):.1f}")
            lines.append(f"| {lab} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def listing(vals, conj="and"):
    """'50 and 100' from a collection of numbers or labels."""
    v = sorted(set(vals), key=lambda x: (isinstance(x, str), x))
    v = [str(x) for x in v]
    return v[0] if len(v) == 1 else ", ".join(v[:-1]) + f" {conj} " + v[-1]


def point_skill(scheme, arch="lstm", fold=None):
    """Seed-mean of median NSE, median KGE and % basins with NSE < 0 (QR rows carry the point metrics)."""
    out = []
    for s in seeds(arch, scheme):
        d = load(arch, s, scheme)
        d = d[d.method == "QR"]
        if fold is not None:
            d = d[d.fold.str.startswith(fold)]
        out.append((d.nse.median(), d.kge.median(), 100 * (d.nse < 0).mean(), len(d)))
    a = np.array(out)
    return dict(nse=a[:, 0].mean(), kge=a[:, 1].mean(), neg=a[:, 2].mean(), n=int(a[0, 3]),
                nse_rng=(a[:, 0].min(), a[:, 0].max()), kge_rng=(a[:, 1].min(), a[:, 1].max()))


def table_point():
    lines = ["| Base model and evaluation scheme | Basins | Median NSE | Median KGE | Basins with NSE < 0 (%) |", "|---|---|---|---|---|"]
    for label, scheme, arch in [("LSTM, random basin holdout (PUB)", "pub", "lstm"), ("LSTM, regional holdout (all regions)", "region", "lstm")]:
        p = point_skill(scheme, arch)
        lines.append(f"| {label} | {p['n']} | {p['nse']:.3f} | {p['kge']:.3f} | {p['neg']:.1f} |")
    for g, name in REGION_NAMES.items():
        p = point_skill("region", "lstm", g[:2])
        lines.append(f"| LSTM, {name} | {p['n']} | {p['nse']:.3f} | {p['kge']:.3f} | {p['neg']:.1f} |")
    if seeds("gbt", "pub"):
        for label, scheme in [("Boosted trees, random basin holdout (PUB)", "pub"), ("Boosted trees, regional holdout (all regions)", "region")]:
            p = point_skill(scheme, "gbt")
            lines.append(f"| {label} | {p['n']} | {p['nse']:.3f} | {p['kge']:.3f} | {p['neg']:.1f} |")
    return "\n".join(lines)


def table_gbt(alpha=0.1):
    cols = [("Coverage", "cov", "mean", 3), ("Coverage Q95+", "cov_q95", "mean", 3), ("Event peak covered", "ev_peak_cov", "mean", 3),
            ("Regime gap", None, "gap", 3), ("Relative width", "relwidth", "median", 2), ("Winkler (mean)", "winkler", "mean", 2)]
    lines = ["| Scheme | Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for m in METHODS:
            cells = [f"{val(s, m, c[1], c[2], alpha, 'gbt'):.{c[3]}f}"
                     + ("^{a}" if c[2] == "mean" and c[1] in WIDTH_METRICS and has_unbounded(s, m, alpha, 'gbt') else "") for c in cols]
            lines.append(f"| {lab} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_design(alpha=0.1):
    """Simpler (non-nested) design versus the nested design, on the seeds that have both."""
    lines = ["| Scheme | Method | Coverage, simpler design | Coverage, nested design | Difference [95% CI] | "
             "Coverage Q95+, simpler design | Coverage Q95+, nested design | Difference [95% CI] |", "|---" * 8 + "|"]
    sg = lambda v: f"{'−' if v < 0 else '+'}{abs(v):.3f}"
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for m in CALIBRATED:
            c, q = diff_design(s, m, "cov", alpha), diff_design(s, m, "cov_q95", alpha)
            lines.append(f"| {lab} | {m} | {c['naive']:.3f} | {c['nested']:.3f} | {sg(c['mean'])} [{sg(c['lo'])}, {sg(c['hi'])}] | "
                         f"{q['naive']:.3f} | {q['nested']:.3f} | {sg(q['mean'])} [{sg(q['lo'])}, {sg(q['hi'])}] |")
    return "\n".join(lines)


STRESS_PREFIX = "lstm_s2_p50"
STRESS_METHODS = ["QR", "CQR-r", "RC-CQR", "DRC-CQR"]


@functools.lru_cache(maxsize=None)
def _stress_df(cond, scheme, alpha=0.1):
    """cond: 'clean' (the unperturbed run), 'mismatched' or 'matched'."""
    arch_seed = STRESS_PREFIX.rsplit("_", 1)[0]
    d = os.path.join(ROOT, arch_seed) if cond == "clean" else os.path.join(ROOT, "stress", f"{STRESS_PREFIX}_{cond}")
    return pd.read_csv(os.path.join(d, f"metrics_{tag(scheme, alpha, 'nested')}.csv"), dtype={"basin": str})


def stress(cond, scheme, method, metric, agg="mean", alpha=0.1):
    return float(_agg(_stress_df(cond, scheme, alpha), metric, agg, alpha)[method])


def stress_nse(cond, scheme):
    d = _stress_df(cond, scheme)
    return float(d[d.method == "QR"].nse.median())


def table_stress(alpha=0.1):
    cols = [("Coverage", "cov", "mean", 3), ("Coverage Q95+", "cov_q95", "mean", 3), ("Event peak covered", "ev_peak_cov", "mean", 3),
            ("Relative width", "relwidth", "median", 2), ("Winkler (mean)", "winkler", "mean", 2)]
    names = {"clean": "Clean forcing (reference)", "mismatched": "Noisy targets, clean calibration", "matched": "Noisy targets, noisy calibration"}
    lines = ["| Scheme | Configuration | Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 3) + "|"]
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for cond in ("clean", "mismatched", "matched"):
            for m in STRESS_METHODS:
                cells = [f"{stress(cond, s, m, c[1], c[2], alpha):.{c[3]}f}" for c in cols]
                lines.append(f"| {lab} | {names[cond]} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


PAIRS = [("CQR-r", "CQR"), ("SCP-log", "CQR-r"), ("RC-CQR", "CQR-r"), ("DW-CQR", "CQR-r"), ("DRC-CQR", "RC-CQR"), ("DRC-CQR", "CQR-r")]
DIFF_METRICS = [("Coverage", "cov", 100, 1), ("Coverage Q95+", "cov_q95", 100, 1), ("Event peak covered", "ev_peak_cov", 100, 1),
                ("Relative width", "relwidth", 1, 2), ("Winkler score", "winkler", 1, 2)]


def table_diffs(scheme, alpha=0.1, arch="lstm"):
    lines = ["| Comparison | " + " | ".join(c[0] for c in DIFF_METRICS) + " |", "|---" * (len(DIFF_METRICS) + 1) + "|"]
    for m1, m2 in PAIRS:
        cells = []
        for _, metric, scale, nd in DIFF_METRICS:
            dd = diff(scheme, m1, m2, metric, alpha, arch)
            s = lambda v: f"{'−' if v < 0 else '+'}{abs(scale * v):.{nd}f}"
            star = "" if dd["sig"] else " (n.s.)"
            cells.append(f"{s(dd['mean'])} [{s(dd['lo'])}, {s(dd['hi'])}]{star}")
        lines.append(f"| {m1} − {m2} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_seeds(alpha=0.1, arch="lstm"):
    """Per-seed values of the headline metrics."""
    cols = [("Coverage", "cov", "mean", 3), ("Coverage Q95+", "cov_q95", "mean", 3), ("Event peak covered", "ev_peak_cov", "mean", 3),
            ("Regime gap", None, "gap", 3), ("Winkler (mean)", "winkler", "mean", 2)]
    lines = ["| Scheme | Seed | Method | " + " | ".join(c[0] for c in cols) + " |", "|---" * (len(cols) + 3) + "|"]
    for scheme, lab in (("pub", "PUB"), ("region", "Regional")):
        for s in seeds(arch, scheme, alpha):
            for m in METHODS:
                nu = dict(zip(seeds(arch, scheme, alpha), n_unbounded(scheme, m, alpha, arch)))[s]
                cells = [f"{per_seed(scheme, c[1], c[2], alpha, arch).loc[s, m]:.{c[3]}f}"
                         + ("^{a}" if nu and c[2] == "mean" and c[1] in WIDTH_METRICS else "") for c in cols]
                lines.append(f"| {lab} | {s} | {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_k():
    """Selected neighbourhood size k by target group, seed and nominal level (same k for DW-CQR and DRC-CQR)."""
    runs = [("lstm", s) for s in seeds("lstm", "pub")] + [("gbt", s) for s in seeds("gbt", "pub")]
    head = "| Target group | " + " | ".join(f"{'LSTM' if a == 'lstm' else 'Trees'} seed {s}, 90% | {'LSTM' if a == 'lstm' else 'Trees'} seed {s}, 98%" for a, s in runs) + " |"
    lines = [head, "|---" * (2 * len(runs) + 1) + "|"]
    for scheme in ("pub", "region"):
        groups = list(calinfo(runs[0][0], runs[0][1], scheme).keys())
        for g in groups:
            cells = []
            for a, s in runs:
                for al in (0.1, 0.02):
                    try:
                        cells.append(str(calinfo(a, s, scheme, al)[g]["k"]))
                    except FileNotFoundError:
                        cells.append("–")
            name = REGION_NAMES.get(g, f"PUB fold {g[1:]}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def k_values(scheme, alpha=0.1, arch="lstm"):
    out = []
    for s in seeds(arch, scheme, alpha):
        out += [v["k"] for v in calinfo(arch, s, scheme, alpha).values()]
    return out


def table_regime_n(alpha=0.1, arch="lstm"):
    """Sample sizes by simulated-flow regime: donor-days available for calibration (per target group,
    min-max over groups and seeds) and evaluation basin-days (total over the 558 targets, seed mean)."""
    lines = ["| Scheme | Quantity | " + " | ".join(REGIMES) + " |", "|---" * 7 + "|"]
    for scheme, lab in (("pub", "PUB"), ("region", "Regional")):
        dd = np.array([v["donor_days_by_regime"] for s in seeds(arch, scheme, alpha) for v in calinfo(arch, s, scheme, alpha).values()])
        nd = np.array([v["donors_with_scores_by_regime"] for s in seeds(arch, scheme, alpha) for v in calinfo(arch, s, scheme, alpha).values()])
        ev = np.mean([[load(arch, s, scheme, alpha).query("method == 'QR'")[f"n_reg{r}"].sum() for r in range(5)]
                      for s in seeds(arch, scheme, alpha)], axis=0)
        lines.append(f"| {lab} | Calibration donor-days per target group | " + " | ".join(f"{a:,}–{b:,}" for a, b in zip(dd.min(0), dd.max(0))) + " |")
        lines.append(f"| {lab} | Donor basins contributing per target group | " + " | ".join(f"{a}–{b}" for a, b in zip(nd.min(0), nd.max(0))) + " |")
        lines.append(f"| {lab} | Evaluation basin-days (all targets) | " + " | ".join(f"{int(round(v)):,}" for v in ev) + " |")
    return "\n".join(lines)


@functools.lru_cache(maxsize=None)
def ksens(scheme, alpha=0.1, arch="lstm"):
    """method x k table (seed mean of across-basin means) for the fixed-k sensitivity analysis."""
    tabs = []
    for s in seeds(arch, scheme, alpha):
        d = pd.read_csv(os.path.join(ROOT, f"{arch}_s{s}", f"ksens_{tag(scheme, alpha, 'nested')}.csv"), dtype={"k": str})
        d = d.replace([np.inf, -np.inf], np.nan)
        g = d.groupby(["method", "k"])
        t = pd.DataFrame({"cov": g["cov"].mean(), "cov_q95": g["cov_q95"].mean(), "relwidth": g["relwidth"].median(),
                          "winkler": g["winkler"].mean(), "unbounded": g["relwidth"].apply(lambda x: x.isna().mean())})
        tabs.append(t)
    return sum(tabs) / len(tabs)


def table_ksens(arch="lstm"):
    ks = ["25", "50", "100", "200", "all"]
    lines = ["| Scheme and level | Method | Metric | " + " | ".join("k = " + k for k in ks) + " |", "|---" * 8 + "|"]
    for scheme, lab in (("pub", "PUB"), ("region", "Regional")):
        for alpha in (0.1, 0.02):
            t = ksens(scheme, alpha, arch)
            for m in ("DW-CQR", "DRC-CQR"):
                for name, col, nd in (("Coverage", "cov", 3), ("Coverage Q95+", "cov_q95", 3), ("Relative width", "relwidth", 2), ("Winkler (mean)", "winkler", 2)):
                    cells = []
                    for k in ks:
                        r = t.loc[(m, k)]
                        cells.append("unbounded" if r["unbounded"] > 0.5 or not np.isfinite(r[col]) else f"{r[col]:.{nd}f}")
                    lines.append(f"| {lab}, {int(round(100 * (1 - alpha)))}% | {m} | {name} | " + " | ".join(cells) + " |")
                if t["unbounded"].max() > 0:
                    cells = [f"{100 * t.loc[(m, k), 'unbounded']:.1f}" for k in ks]
                    lines.append(f"| {lab}, {int(round(100 * (1 - alpha)))}% | {m} | Unbounded basins (%) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def proximity(scheme, m1, m2, tercile, metric="cov_q95", alpha=0.1, arch="lstm"):
    """Mean paired difference m1 - m2 among targets in a tercile of donor proximity (0 = nearest donors
    closest in attribute space, 2 = farthest), where proximity is the mean standardised attribute
    distance to the 25 nearest donors."""
    t = basin_table(scheme, metric, alpha, arch)
    d25 = load(arch, seeds(arch, scheme, alpha)[0], scheme, alpha).drop_duplicates("basin").set_index("basin")["d25"].reindex(t.index)
    grp = pd.qcut(d25, 3, labels=False)
    return float((t[m1] - t[m2])[grp == tercile].mean())


def proximity_mean(scheme, tercile=None, alpha=0.1, arch="lstm"):
    d25 = load(arch, seeds(arch, scheme, alpha)[0], scheme, alpha).drop_duplicates("basin").set_index("basin")["d25"]
    if tercile is None:
        return float(d25.mean())
    return float(d25[pd.qcut(d25, 3, labels=False) == tercile].mean())


def table_proximity(alpha=0.1, arch="lstm"):
    lines = ["| Scheme | Donor proximity | Mean distance to 25 nearest donors | DW-CQR − CQR-r, coverage Q95+ | DW-CQR − CQR-r, Winkler | "
             "DRC-CQR − RC-CQR, coverage Q95+ | DRC-CQR − RC-CQR, Winkler |", "|---" * 7 + "|"]
    sg = lambda v, nd: f"{'−' if v < 0 else '+'}{abs(v):.{nd}f}"
    for s, lab in (("pub", "PUB"), ("region", "Regional")):
        for tc, name in enumerate(["Closest third", "Middle third", "Farthest third"]):
            lines.append(f"| {lab} | {name} | {proximity_mean(s, tc, alpha, arch):.2f} | "
                         f"{sg(proximity(s, 'DW-CQR', 'CQR-r', tc, 'cov_q95', alpha, arch), 3)} | {sg(proximity(s, 'DW-CQR', 'CQR-r', tc, 'winkler', alpha, arch), 2)} | "
                         f"{sg(proximity(s, 'DRC-CQR', 'RC-CQR', tc, 'cov_q95', alpha, arch), 3)} | {sg(proximity(s, 'DRC-CQR', 'RC-CQR', tc, 'winkler', alpha, arch), 2)} |")
    return "\n".join(lines)


def aridity(scheme, method, tercile, metric="cov_q95", alpha=0.1, arch="lstm"):
    """Seed-mean of the across-basin mean within an aridity tercile (0 humid, 1 intermediate, 2 arid)."""
    meta = pd.read_csv(os.path.join(os.path.dirname(ROOT), "data", "camels_us", "camels_sel_meta.csv"),
                       dtype={"gauge_id": str}).set_index("gauge_id")
    t = basin_table(scheme, metric, alpha, arch)
    grp = pd.qcut(meta["aridity"].reindex(t.index), 3, labels=False)
    return float(t[method][grp == tercile].mean())


if __name__ == "__main__":
    for arch in ("lstm", "gbt"):
        for scheme in ("pub", "region"):
            for alpha in (0.1, 0.02):
                ss = seeds(arch, scheme, alpha)
                if ss:
                    print(f"\n== {arch} {scheme} alpha={alpha} seeds={ss}")
                    print(table_main(scheme, alpha, arch))
    if seeds("lstm", "pub"):
        print("\n== events\n" + table_events())
        for scheme in ("pub", "region"):
            if seeds("lstm", scheme):
                print(f"\n== paired differences {scheme}\n" + table_diffs(scheme))
