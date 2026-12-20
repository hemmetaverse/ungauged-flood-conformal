"""Why did a regime-conditional, donor-weighted interval (DRC-CQR) come out unbounded?

For every target basin whose DRC-CQR interval is unbounded in a metrics file, this script recomputes
the threshold of each simulated-flow regime and counts how many of the selected donors contributed a
score to it. A finite threshold needs (1 - alpha)(1 + 1/n) < 1, i.e. n >= 10 contributing donors at
the 90% level and n >= 50 at the 98% level.

    python3 diagnose_unbounded.py --data data/camels_us/camels_sel.npz --alpha 0.1

Writes results/summary/unbounded_a10.csv (one row per basin, seed and scheme; empty if there are none).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import conformal as C

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--arch", default="lstm")
ap.add_argument("--out", default="results/summary")
a = ap.parse_args()

tag = f"a{int(round(a.alpha * 100)):02d}"
d = dict(np.load(a.data, allow_pickle=True))
gid = [str(x) for x in d["gauges"]]
nb = len(gid)
alld = d["dates"].astype("datetime64[D]")
rows = []
for run in sorted(glob.glob(f"results/{a.arch}_s*")):
    seed = int(run.rsplit("_s", 1)[1])
    for scheme in ("pub", "region"):
        f = os.path.join(run, f"metrics_{scheme}_{tag}_nested.csv")
        if not os.path.exists(f):
            continue
        m = pd.read_csv(f, dtype={"basin": str})
        bad = m[(m.method == "DRC-CQR") & ~np.isfinite(m.relwidth)]
        if bad.empty:
            continue
        ks = {g: v["k"] for g, v in json.load(open(os.path.join(run, f"calibration_{scheme}_{tag}_nested.json"))).items()}
        final, calf = C.scan_run(run, scheme)
        fp, labels, dates, qs = C.load_final(final, nb)
        Q = d["Q"][:, np.searchsorted(alld, dates[0]):np.searchsorted(alld, dates[-1]) + 1]
        for g in sorted(set(bad.fold)):
            donors = np.where(labels != g)[0]
            cal = C.Calibrator(C.assemble(fp, labels, g, calf, "nested"), Q, dates, qs, d["S"], a.alpha, donors)
            sim = cal.md[:, cal.cal]
            dry = (sim <= 0).mean(1)                       # share of calibration days with zero simulated flow
            counts = [cal._sorted("s_mul", r)[3] for r in range(5)]
            for b in bad.basin[bad.fold == g]:
                t = gid.index(b)
                w = cal.donor_weights(t, donors, ks[g])
                sel = donors[w > 0]
                row = dict(arch=a.arch, seed=seed, scheme=scheme, group=g, basin=b, k=len(sel),
                           donors_dry_over_half=int((dry[sel] > 0.5).sum()))
                for r in range(5):
                    row[f"n_reg{r}"] = int((counts[r][sel] > 0).sum())
                    row[f"q_reg{r}"] = float(cal.threshold("s_mul", donors, w, r))
                rows.append(row)
cols = (["arch", "seed", "scheme", "group", "basin", "k", "donors_dry_over_half"]
        + [f"{p}_reg{r}" for r in range(5) for p in ("n", "q")])
out = pd.DataFrame(rows, columns=cols)
os.makedirs(a.out, exist_ok=True)
path = os.path.join(a.out, f"unbounded_{tag}{'' if a.arch == 'lstm' else '_' + a.arch}.csv")
out.to_csv(path, index=False)
print(f"{len(out)} basin-seed-scheme rows -> {path}")
if len(out):
    print(out.to_string(index=False))
