"""Train a regional quantile LSTM on donor basins and predict held-out (pseudo-ungauged) basins.

Schemes
  pub    : 5 random groups of basins (prediction in ungauged basins, PUB)
  region : 6 HUC-02 macro-regions (geographic distribution shift)

Two kinds of model are trained for a target group g (see README, "Nested design"):

  final model        --fold g            trained on every basin outside g; predicts the targets in g.
  calibration model  --fold g --inner h  trained on every basin outside g AND outside h; predicts the
                                         basins of h (donors for targets in g) and of g (donors for
                                         targets in h). One model therefore serves both (g, h) and (h, g).

A donor score used for a target in g always comes from a calibration model that excluded g, so no
discharge from the target group enters any fit, normalisation statistic or calibration score.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

QUANTILES = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975, 0.99]
SEQ = 365
PRED_LAST = 60  # each window supervises its last 60 days (look-back 306-365 d)
TRAIN = ("1999-10-01", "2008-09-30")
EVAL0 = "1989-10-01"

# HUC-02 macro-regions for the regional-holdout experiment.
REGIONS = {
    "R1_Northeast": [1, 2],
    "R2_Southeast": [3],
    "R3_GreatLakes_Ohio_Tennessee": [4, 5, 6],
    "R4_Mississippi_Missouri": [7, 8, 9, 10],
    "R5_SouthCentral_Southwest": [11, 12, 13, 14, 15, 16],
    "R6_PacificNW_California": [17, 18],
}


def make_folds(d, scheme, n_folds=5, seed=0):
    """Group assignment is fixed (independent of the training seed)."""
    nb = len(d["gauges"])
    if scheme == "pub":
        perm = np.random.RandomState(seed).permutation(nb)
        return [np.sort(perm[k::n_folds]) for k in range(n_folds)], [f"F{k+1}" for k in range(n_folds)]
    huc = d["huc"]
    folds = [np.where(np.isin(huc, v))[0] for v in REGIONS.values()]
    return folds, list(REGIONS)


def run_tag(scheme, names, g, h, seed):
    if h is None:
        return f"{scheme}_{names[g]}_s{seed}"
    a, b = sorted([g, h])
    return f"{scheme}_cal_{names[a]}+{names[b]}_s{seed}"


class QLSTM(nn.Module):
    def __init__(self, n_in, hidden, n_q, dropout):
        super().__init__()
        self.lstm = nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, n_q)
        with torch.no_grad():  # LSTM forget-gate bias init (Kratzert et al., 2019)
            self.lstm.bias_hh_l0[hidden:2 * hidden].fill_(3.0)

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(self.drop(h[:, -PRED_LAST:]))  # (batch, PRED_LAST, n_q)


def pinball(pred, y, w, taus):
    """Quantile loss; days with missing discharge are masked out."""
    mask = ~torch.isnan(y)
    e = torch.nan_to_num(y)[..., None] - pred
    loss = torch.maximum(taus * e, (taus - 1) * e).mean(-1) * w[:, None]
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def predict_basins(model, Xn, Sn, basins, n_days, e0, qs, qm, dev):
    """Quantile predictions (mm/day) for `basins` on days e0..n_days-1, from non-overlapping windows
    that each emit PRED_LAST consecutive days (same look-back as in training)."""
    ar = torch.arange(-SEQ + 1, 1, device=dev)
    days = np.arange(e0, n_days)
    out = np.zeros((len(basins), len(days), len(QUANTILES)), dtype=np.float32)
    win_end = np.arange(e0 + PRED_LAST - 1, n_days + PRED_LAST - 1, PRED_LAST)
    win_end = np.minimum(win_end, n_days - 1)
    day_idx = win_end[:, None] + np.arange(-PRED_LAST + 1, 1)[None, :]
    model.eval()
    with torch.no_grad():
        for k, b in enumerate(basins):
            t = torch.tensor(win_end, device=dev)
            idx = t[:, None] + ar[None, :]
            x = torch.cat([Xn[int(b)][idx], Sn[int(b)][None, None, :].expand(len(t), SEQ, -1)], dim=2)
            p = model(x).cpu().numpy() * qs + qm  # (n_win, PRED_LAST, n_q)
            out[k, day_idx.ravel() - e0] = p.reshape(-1, p.shape[-1])
    return np.maximum(np.sort(out, axis=2), 0.0)  # remove quantile crossing, enforce non-negativity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--scheme", choices=["pub", "region"], required=True)
    ap.add_argument("--fold", type=int, required=True, help="target group g")
    ap.add_argument("--inner", type=int, default=None, help="donor group h: train a calibration model without g and h")
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="run directory, e.g. results/lstm_s0")
    a = ap.parse_args()

    d = dict(np.load(a.data, allow_pickle=True))
    dates = d["dates"].astype("datetime64[D]")
    folds, names = make_folds(d, a.scheme)
    tag = run_tag(a.scheme, names, a.fold, a.inner, a.seed)
    pred_dir, model_dir = os.path.join(a.out, "preds"), os.path.join(a.out, "models")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    if os.path.exists(os.path.join(pred_dir, f"{tag}.npz")):
        print("exists", tag)
        return

    torch.manual_seed(a.seed * 1000 + a.fold * 10 + (0 if a.inner is None else a.inner + 1))
    dev = pick_device()
    excluded = [a.fold] if a.inner is None else sorted([a.fold, a.inner])
    held_idx = np.sort(np.concatenate([folds[i] for i in excluded]))
    train_idx = np.setdiff1d(np.arange(len(d["gauges"])), held_idx)

    t0 = np.searchsorted(dates, np.datetime64(TRAIN[0]))
    t1 = np.searchsorted(dates, np.datetime64(TRAIN[1])) + 1
    X, Q, S = d["X"], d["Q"], d["S"]

    # Every normalisation statistic comes from the training basins and the training period only.
    xm = X[train_idx, t0:t1].reshape(-1, X.shape[2]).mean(0)
    xs = X[train_idx, t0:t1].reshape(-1, X.shape[2]).std(0)
    sm, ss = S[train_idx].mean(0), S[train_idx].std(0) + 1e-6
    qtr = Q[train_idx, t0:t1]
    qm, qs = float(np.nanmean(qtr)), float(np.nanstd(qtr))

    Xn = torch.tensor((X - xm) / xs, dtype=torch.float32, device=dev)
    Sn = torch.tensor((S - sm) / ss, dtype=torch.float32, device=dev)
    Qn = torch.tensor((Q - qm) / qs, dtype=torch.float32, device=dev)
    # Basin weight 1/(sigma_b + 0.1): sigma_b is the std of the basin's own normalised training-period
    # discharge. It is only ever read for training basins.
    sd = np.full(len(d["gauges"]), np.nan, dtype=np.float32)
    sd[train_idx] = np.nanstd(Q[train_idx, t0:t1], axis=1) / qs
    w_basin = 1.0 / (torch.tensor(sd, device=dev) + 0.1)
    taus = torch.tensor(QUANTILES, device=dev)

    # Training windows: (basin, end day) such that all supervised days lie in the training period
    # and at least one target is observed.
    ends = np.arange(t0 + PRED_LAST - 1, t1)
    obs = ~np.isnan(Q[train_idx, t0:t1])
    cnt = np.concatenate([np.zeros((len(train_idx), 1)), np.cumsum(obs, 1)], 1)
    n_obs = cnt[:, ends - t0 + 1] - cnt[:, ends - t0 + 1 - PRED_LAST]
    bi, ei = np.nonzero(n_obs > 0)
    samp_b = torch.tensor(train_idx[bi], device=dev)
    samp_t = torch.tensor(ends[ei], device=dev)
    ar = torch.arange(-SEQ + 1, 1, device=dev)
    ar_y = torch.arange(-PRED_LAST + 1, 1, device=dev)

    def batch_inputs(b, t):
        idx = t[:, None] + ar[None, :]
        xd = Xn[b[:, None], idx]
        xs_ = Sn[b][:, None, :].expand(-1, SEQ, -1)
        return torch.cat([xd, xs_], dim=2)

    model = QLSTM(X.shape[2] + S.shape[1], a.hidden, len(QUANTILES), a.dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(a.iters * 0.6), int(a.iters * 0.85)], 0.2)

    start = time.time()
    log = []
    model.train()
    for it in range(1, a.iters + 1):
        j = torch.randint(0, len(samp_b), (a.batch,), device=dev)
        b, t = samp_b[j], samp_t[j]
        pred = model(batch_inputs(b, t))
        y = Qn[b[:, None], t[:, None] + ar_y[None, :]]
        loss = pinball(pred, y, w_basin[b], taus)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if dev.type == "mps" and it % 10 == 0:
            torch.mps.synchronize()  # stop the CPU from queueing unbounded MPS work (memory growth)
        if it % 500 == 0:
            log.append((it, float(loss), time.time() - start))
            print(f"{tag} it {it} loss {float(loss):.4f} {time.time() - start:.0f}s", flush=True)

    e0 = int(np.searchsorted(dates, np.datetime64(EVAL0)))
    out = predict_basins(model, Xn, Sn, held_idx, len(dates), e0, qs, qm, dev)

    torch.save(dict(state=model.state_dict(), xm=xm, xs=xs, sm=sm, ss=ss, qm=qm, qs=qs, hidden=a.hidden,
                    dropout=a.dropout, held=held_idx, excluded=[names[i] for i in excluded]),
               os.path.join(model_dir, f"{tag}.pt"))
    tmp = os.path.join(pred_dir, f"{tag}.tmp.npz")
    np.savez_compressed(tmp, pred=out, basins=held_idx, dates=dates[e0:], quantiles=np.array(QUANTILES),
                        excluded=np.array([names[i] for i in excluded]))
    os.replace(tmp, os.path.join(pred_dir, f"{tag}.npz"))
    cfg = dict(vars(a), data=os.path.basename(a.data))
    with open(os.path.join(pred_dir, f"{tag}.json"), "w") as fh:
        json.dump(dict(cfg, excluded=[names[i] for i in excluded], n_train=len(train_idx),
                       n_held=len(held_idx), log=log, seconds=time.time() - start), fh, indent=1)
    print("done", tag, f"{time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
