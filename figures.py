"""Figures for the manuscript (seed-averaged; bars/whiskers show the min-max range over seeds)."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

import conformal as C
import stats as S
import train

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
COL = {"QR": "#9e9e9e", "SCP": "#bcaaa4", "SCP-log": "#8d6e63", "CQR": "#64b5f6", "CQR-r": "#1e88e5",
       "RC-CQR": "#7cb342", "DW-CQR": "#ffb300", "DRC-CQR": "#d81b60"}
SCHEME = {"pub": "Random basin holdout (PUB)", "region": "Regional holdout"}


def fig_framework(path):
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.axis("off")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(0, 1)
    boxes = [
        (0.00, 0.60, 0.19, 0.34, "Donor basins\n(gauged)\nforcing, attributes,\ndischarge", "#e3f2fd"),
        (0.00, 0.06, 0.19, 0.34, "Target group g\n(ungauged)\nforcing, attributes;\nno discharge used", "#fce4ec"),
        (0.25, 0.60, 0.21, 0.34, "Calibration models\none per donor group h,\ntrained without\ng and without h", "#ede7f6"),
        (0.25, 0.06, 0.21, 0.34, "Final model\ntrained on all donors\n(every basin\noutside g)", "#ede7f6"),
        (0.52, 0.60, 0.21, 0.34, "Out-of-sample donor\nscores, 1999–2008\n(width-normalised\nquantile residuals)", "#fff8e1"),
        (0.52, 0.06, 0.21, 0.34, "Target quantiles and\ndischarge-free context:\nsimulated-flow regime,\nnearest donors", "#f1f8e9"),
        (0.79, 0.31, 0.21, 0.38, "Calibrated interval\nfor the target:\nbasin-balanced quantile\nof donor scores", "#fde0dc"),
    ]
    for x, y, w, h, txt, c in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008", fc=c, ec="#455a64", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.6)
    arr = dict(arrowstyle="-|>", color="#455a64", lw=0.9)
    for (x0, y0), (x1, y1) in [((0.19, 0.77), (0.25, 0.77)), ((0.46, 0.77), (0.52, 0.77)),
                               ((0.19, 0.23), (0.25, 0.23)), ((0.46, 0.23), (0.52, 0.23)),
                               ((0.095, 0.60), (0.30, 0.40)), ((0.73, 0.77), (0.84, 0.69)),
                               ((0.73, 0.23), (0.84, 0.31))]:
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=arr)
    for x, y, txt in [(0.22, 0.81, "train"), (0.215, 0.515, "train"), (0.22, 0.27, "predict"), (0.49, 0.81, "predict"),
                      (0.49, 0.27, "predict")]:
        ax.text(x, y, txt, ha="center", va="center", fontsize=5.8, style="italic", color="#455a64")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_map(data, path):
    d = np.load(data, allow_pickle=True)
    huc = d["huc"]
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    cmap = plt.get_cmap("tab10")
    for i, (name, v) in enumerate(train.REGIONS.items()):
        m = np.isin(huc, v)
        ax.scatter(d["lon"][m], d["lat"][m], s=9, color=cmap(i), label=f"{S.REGION_NAMES[name]} (n = {m.sum()})")
    ax.set_xlabel("Longitude (°)")
    ax.set_ylabel("Latitude (°)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, markerscale=1.5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_regime(path, alpha=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    x = np.arange(5)
    for ax, sch in zip(axes, ["pub", "region"]):
        for m in ["QR", "CQR", "CQR-r", "RC-CQR", "DRC-CQR"]:
            per = np.array([S.per_seed(sch, f"cov_reg{r}", "mean", alpha)[m].values for r in range(5)])  # (5, seeds)
            v = per.mean(1)
            ax.errorbar(x, v, yerr=[v - per.min(1), per.max(1) - v], fmt="-o", ms=3, lw=1.2, capsize=2,
                        color=COL[m], label=m)
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.8)
        ax.set_xticks(x, C.REGIME_NAMES)
        ax.set_xlabel("Simulated-flow regime (percentile)")
        ax.set_title(SCHEME[sch], fontsize=9)
    axes[0].set_ylabel("Mean basin coverage")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_tradeoff(path, alpha=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, sch in zip(axes, ["pub", "region"]):
        for m in C.METHODS:
            w, k = S.val(sch, m, "relwidth", "median", alpha), S.val(sch, m, "winkler", "mean", alpha)
            (w0, w1), (k0, k1) = S.rng(sch, m, "relwidth", "median", alpha), S.rng(sch, m, "winkler", "mean", alpha)
            ax.errorbar(w, k, xerr=[[w - w0], [w1 - w]], yerr=[[k - k0], [k1 - k]], fmt="o", ms=5, color=COL[m],
                        mec="k", mew=0.4, capsize=2, lw=0.8, label=m)
        ax.set_xlabel("Median relative interval width")
        ax.set_title(SCHEME[sch], fontsize=9)
    axes[0].set_ylabel("Mean relative Winkler score\n(lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=8, bbox_to_anchor=(0.5, -0.1),
               columnspacing=1.0, handletextpad=0.2)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_events(path, alpha=0.1):
    cols = [("ev_peak_cov", "Peak covered"), ("ev_peak_cov_pm1", "Peak covered within ±1 day"),
            ("ev_all_cov", "All event days covered")]
    ms = C.METHODS
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    w = 0.26
    hatch = ["", "//", ".."]
    for ax, sch in zip(axes, ["pub", "region"]):
        for j, (c, lab) in enumerate(cols):
            v = np.array([S.val(sch, m, c, "mean", alpha) for m in ms])
            r = np.array([S.rng(sch, m, c, "mean", alpha) for m in ms])
            ax.bar(np.arange(len(ms)) + (j - 1) * w, v, w, color=[COL[m] for m in ms], edgecolor="k", lw=0.4,
                   hatch=hatch[j], yerr=[v - r[:, 0], r[:, 1] - v], error_kw=dict(lw=0.7, capsize=1.5),
                   label=lab if sch == "pub" else None)
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(ms)), ms, rotation=35, fontsize=7)
        ax.set_title(SCHEME[sch], fontsize=9)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Share of flood events")
    handles = [plt.Rectangle((0, 0), 1, 1, fc="white", ec="k", lw=0.4, hatch=h) for h in hatch]
    fig.legend(handles, [c[1] for c in cols], fontsize=7, frameon=False, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.17))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_aridity(path, alpha=0.1):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    ms = ["QR", "CQR-r", "RC-CQR", "DW-CQR", "DRC-CQR"]
    w = 0.16
    for ax, sch in zip(axes, ["pub", "region"]):
        for j, m in enumerate(ms):
            v = [S.aridity(sch, m, t, "cov_q95", alpha) for t in range(3)]
            ax.bar(np.arange(3) + (j - 2) * w, v, w, color=COL[m], label=m)
        ax.axhline(1 - alpha, color="k", ls="--", lw=0.8)
        ax.set_xticks(range(3), ["Humid", "Intermediate", "Arid"])
        ax.set_xlabel("Aridity tercile (PET/P)")
        ax.set_title(SCHEME[sch], fontsize=9)
    axes[0].set_ylabel("Mean coverage, days ≥ Q95")
    axes[0].set_ylim(0, 1.05)
    axes[1].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(-0.1, -0.2), ncol=5)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_hydrograph(data, run, scheme, alpha, path, gauge):
    """90% intervals around one flood event, from the nested design of one run."""
    d = dict(np.load(data, allow_pickle=True))
    nb = len(d["gauges"])
    final, calf = C.scan_run(run, scheme)
    final_pred, labels, dates, quantiles = C.load_final(final, nb)
    alld = d["dates"].astype("datetime64[D]")
    Q = d["Q"][:, np.searchsorted(alld, dates[0]):np.searchsorted(alld, dates[-1]) + 1]
    t = int(np.where(d["gauges"] == gauge)[0][0])
    g = labels[t]
    donors = np.where(labels != g)[0]
    cal = C.Calibrator(C.assemble(final_pred, labels, g, calf, "nested"), Q, dates, quantiles, d["S"], alpha, donors)
    k, _ = C.tune_k(cal, donors, alpha)
    tst = np.where(cal.tst)[0]
    pk = tst[np.nanargmax(Q[t, tst])]
    win = np.arange(max(pk - 60, tst[0]), min(pk + 60, tst[-1]))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    vals = {}
    for ax, m in zip(axes, ["QR", "CQR-r", "DRC-CQR"]):
        lo, hi = cal.intervals(t, donors, m, k=k)
        vals[m] = [(str(dates[i]), float(Q[t, i]), float(cal.md[t, i]), float(lo[i]), float(hi[i])) for i in range(pk - 1, pk + 3)]
        ax.fill_between(dates[win], lo[win], hi[win], color=COL[m], alpha=0.35, lw=0, label=f"{int((1 - alpha) * 100)}% interval")
        ax.plot(dates[win], cal.md[t, win], color=COL[m], lw=0.9, label="median")
        ax.plot(dates[win], Q[t, win], "k.", ms=1.8, label="observed")
        ax.set_title(m, fontsize=9)
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        ax.tick_params(axis="x", labelrotation=35, labelsize=6.5)
    axes[0].set_ylabel("Streamflow (mm/day)")
    axes[0].legend(fontsize=6.5, frameon=False, loc="upper right", bbox_to_anchor=(1.02, 0.9))
    fig.suptitle(f"USGS {gauge}, {SCHEME[scheme].split(' (')[0].lower()}", fontsize=8.5, y=1.02)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return dict(gauge=gauge, group=g, k=k, nse=float(C.nse(Q[t, tst], cal.md[t, tst])), days=vals)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/camels_us/camels_sel.npz")
    ap.add_argument("--out", default="results/summary/figures")
    ap.add_argument("--hydro-run", default="results/lstm_s0")
    ap.add_argument("--gauge", default="06903400")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_framework(os.path.join(a.out, "fig1_framework.png"))
    fig_map(a.data, os.path.join(a.out, "fig2_map.png"))
    fig_regime(os.path.join(a.out, "fig3_regime_coverage.png"))
    fig_tradeoff(os.path.join(a.out, "fig4_tradeoff.png"))
    fig_events(os.path.join(a.out, "fig5_events.png"))
    fig_aridity(os.path.join(a.out, "fig6_aridity.png"))
    info = fig_hydrograph(a.data, a.hydro_run, "region", 0.1, os.path.join(a.out, "fig7_hydrograph.png"), a.gauge)
    import json
    with open(os.path.join(os.path.dirname(a.out), "hydrograph_event.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
