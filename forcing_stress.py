"""Forcing-error stress test (synthetic).

Operational forecasts and satellite or reanalysis products are noisier than the gauge-based Daymet
forcing used for training. This script re-runs trained models with perturbed forcing:
  precipitation  x exp(sigma_p * e - sigma_p^2 / 2),  e ~ N(0, 1) independent by basin and day (mean 1)
  temperature    + N(0, sigma_t^2), the same shift for tmax and tmin on a given day
and writes two run directories that conformal.py can read:
  <out>_matched     final AND calibration models both see perturbed forcing (calibration matches deployment)
  <out>_mismatched  only the final (target) models see perturbed forcing; donor scores come from clean forcing
It needs the model weights saved by train.py (runs trained for the revision).
"""
import argparse
import glob
import os

import numpy as np
import torch

from train import EVAL0, QUANTILES, QLSTM, pick_device, predict_basins


def perturb(X, sigma_p, sigma_t, seed=2026):
    rng = np.random.RandomState(seed)
    Xp = X.copy()
    e = rng.standard_normal(X.shape[:2]).astype(np.float32)
    Xp[..., 0] = X[..., 0] * np.exp(sigma_p * e - 0.5 * sigma_p ** 2)
    dt = (sigma_t * rng.standard_normal(X.shape[:2])).astype(np.float32)
    Xp[..., 2] += dt
    Xp[..., 3] += dt
    return Xp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/camels_us/camels_sel.npz")
    ap.add_argument("--run", required=True, help="clean run with models/, e.g. results/lstm_s2")
    ap.add_argument("--out", required=True, help="output prefix, e.g. results/stress/lstm_s2_p50")
    ap.add_argument("--sigma_p", type=float, default=0.5)
    ap.add_argument("--sigma_t", type=float, default=1.5)
    a = ap.parse_args()

    d = dict(np.load(a.data, allow_pickle=True))
    dates = d["dates"].astype("datetime64[D]")
    e0 = int(np.searchsorted(dates, np.datetime64(EVAL0)))
    Xp = perturb(d["X"], a.sigma_p, a.sigma_t)
    dev = pick_device()
    matched, mismatched = os.path.join(a.out + "_matched", "preds"), os.path.join(a.out + "_mismatched", "preds")
    os.makedirs(matched, exist_ok=True)
    os.makedirs(mismatched, exist_ok=True)
    for f in sorted(glob.glob(os.path.join(a.run, "models", "*.pt"))):
        tag = os.path.basename(f)[:-3]
        dst = os.path.join(matched, tag + ".npz")
        if not os.path.exists(dst):
            ck = torch.load(f, map_location=dev, weights_only=False)
            model = QLSTM(d["X"].shape[2] + d["S"].shape[1], ck["hidden"], len(QUANTILES), ck["dropout"]).to(dev)
            model.load_state_dict(ck["state"])
            Xn = torch.tensor((Xp - ck["xm"]) / ck["xs"], dtype=torch.float32, device=dev)
            Sn = torch.tensor((d["S"] - ck["sm"]) / ck["ss"], dtype=torch.float32, device=dev)
            out = predict_basins(model, Xn, Sn, ck["held"], len(dates), e0, ck["qs"], ck["qm"], dev)
            np.savez_compressed(dst, pred=out, basins=ck["held"], dates=dates[e0:], quantiles=np.array(QUANTILES),
                                excluded=np.array(ck["excluded"]))
            print("predicted", tag, flush=True)
        # Mismatched condition: perturbed final models, clean calibration models.
        src = dst if "_cal_" not in tag else os.path.join(os.path.abspath(a.run), "preds", tag + ".npz")
        link = os.path.join(mismatched, tag + ".npz")
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(src), link)


if __name__ == "__main__":
    main()
