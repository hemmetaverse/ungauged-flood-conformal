"""Second base model: gradient-boosted quantile regression trees on engineered forcing features.

A non-neural, non-sequential alternative to the quantile LSTM, used to check that the calibration
layer does not depend on the base model. One histogram gradient-boosting model is fitted per quantile
(0.01, 0.05, 0.5, 0.95, 0.99) with the pinball loss. All inputs are forcings and static attributes, so
the model can be applied to an ungauged basin. Group handling (--fold / --inner) is identical to
train.py, and the output files have the same layout.
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from train import EVAL0, TRAIN, make_folds, run_tag

QUANTILES = [0.01, 0.05, 0.5, 0.95, 0.99]
P_WINDOWS = [1, 2, 3, 5, 7, 14, 30, 60, 90, 180, 365]


def trailing(a, w, mean=False):
    """Trailing w-day sum (or mean) including the current day; NaN until w days are available."""
    c = np.cumsum(np.concatenate([np.zeros((a.shape[0], 1)), a.astype(np.float64)], 1), 1)
    out = np.full(a.shape, np.nan, dtype=np.float32)
    out[:, w - 1:] = c[:, w:] - c[:, :-w]
    return out / w if mean else out


def dynamic_features(X, dates):
    """(basins, days, 28) features built from forcings only. X columns: prcp, srad, tmax, tmin, vp."""
    p, srad, tmax, tmin, vp = (X[..., i] for i in range(5))
    tmean = (tmax + tmin) / 2
    cold_p = np.where(tmean < 0, p, 0.0)      # precipitation on freezing days (snow accumulation proxy)
    pdd = np.maximum(tmean, 0.0)              # positive degree-days (melt proxy)
    doy = (dates - dates.astype("datetime64[Y]")).astype(int)
    feats, names = [], []
    for w in P_WINDOWS:
        feats.append(trailing(p, w)); names.append(f"prcp_sum{w}")
    for w in (1, 7, 30, 90):
        feats.append(trailing(tmean, w, True)); names.append(f"tmean_avg{w}")
    feats += [tmax, tmin]; names += ["tmax", "tmin"]
    for nm, v in (("srad", srad), ("vp", vp)):
        feats += [v, trailing(v, 30, True)]; names += [nm, f"{nm}_avg30"]
    for w in (30, 90, 180):
        feats.append(trailing(cold_p, w)); names.append(f"coldprcp_sum{w}")
    for w in (7, 30):
        feats.append(trailing(pdd, w)); names.append(f"pdd_sum{w}")
    ang = 2 * np.pi * doy / 365.25
    feats += [np.broadcast_to(np.sin(ang), p.shape), np.broadcast_to(np.cos(ang), p.shape)]
    names += ["doy_sin", "doy_cos"]
    return np.stack(feats, axis=-1).astype(np.float32), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scheme", choices=["pub", "region"], required=True)
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--inner", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=600000)
    ap.add_argument("--max_iter", type=int, default=300)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    d = dict(np.load(a.data, allow_pickle=True))
    dates = d["dates"].astype("datetime64[D]")
    folds, names = make_folds(d, a.scheme)
    tag = run_tag(a.scheme, names, a.fold, a.inner, a.seed)
    pred_dir = os.path.join(a.out, "preds")
    os.makedirs(pred_dir, exist_ok=True)
    if os.path.exists(os.path.join(pred_dir, f"{tag}.npz")):
        print("exists", tag)
        return

    start = time.time()
    excluded = [a.fold] if a.inner is None else sorted([a.fold, a.inner])
    held_idx = np.sort(np.concatenate([folds[i] for i in excluded]))
    train_idx = np.setdiff1d(np.arange(len(d["gauges"])), held_idx)
    t0 = np.searchsorted(dates, np.datetime64(TRAIN[0]))
    t1 = np.searchsorted(dates, np.datetime64(TRAIN[1])) + 1
    e0 = int(np.searchsorted(dates, np.datetime64(EVAL0)))
    X, Q, S = d["X"], d["Q"], d["S"]
    F, fnames = dynamic_features(X, dates)

    def design(basins, lo, hi):
        f = F[basins, lo:hi]                                             # (b, t, 28)
        s = np.broadcast_to(S[basins][:, None, :], f.shape[:2] + (S.shape[1],))
        return np.concatenate([f, s], axis=-1).reshape(-1, f.shape[-1] + S.shape[1])

    Xtr = design(train_idx, t0, t1)
    ytr = Q[train_idx, t0:t1].reshape(-1)
    qs = np.nanstd(Q[train_idx, t0:t1])
    w_basin = 1.0 / (np.nanstd(Q[train_idx, t0:t1], axis=1) / qs + 0.1)  # same basin weighting as the LSTM
    wtr = np.repeat(w_basin, t1 - t0)
    keep = np.where(~np.isnan(ytr))[0]                                    # missing discharge dropped
    rng = np.random.RandomState(a.seed * 1000 + a.fold * 10 + (0 if a.inner is None else a.inner + 1))
    if len(keep) > a.max_rows:
        keep = rng.choice(keep, a.max_rows, replace=False)
    Xtr, ytr, wtr = Xtr[keep], ytr[keep], wtr[keep]

    Xte = design(held_idx, e0, len(dates))
    out = np.zeros((Xte.shape[0], len(QUANTILES)), dtype=np.float32)
    for j, tau in enumerate(QUANTILES):
        m = HistGradientBoostingRegressor(loss="quantile", quantile=tau, learning_rate=0.1, max_iter=a.max_iter,
                                          max_leaf_nodes=63, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=False, random_state=a.seed)
        m.fit(Xtr, ytr, sample_weight=wtr)
        out[:, j] = m.predict(Xte)
        print(f"{tag} tau {tau} {time.time() - start:.0f}s", flush=True)
    out = np.maximum(np.sort(out, axis=1), 0.0).reshape(len(held_idx), len(dates) - e0, len(QUANTILES))

    tmp = os.path.join(pred_dir, f"{tag}.tmp.npz")
    np.savez_compressed(tmp, pred=out, basins=held_idx, dates=dates[e0:], quantiles=np.array(QUANTILES),
                        excluded=np.array([names[i] for i in excluded]))
    os.replace(tmp, os.path.join(pred_dir, f"{tag}.npz"))
    with open(os.path.join(pred_dir, f"{tag}.json"), "w") as fh:
        json.dump(dict(vars(a), data=os.path.basename(a.data), excluded=[names[i] for i in excluded],
                       n_train=len(train_idx), n_held=len(held_idx), n_rows=int(len(keep)),
                       features=fnames + list(d["static_names"]), seconds=time.time() - start), fh, indent=1)
    print("done", tag, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
