"""
Are the belief states a planner visits inside the distribution the policies were trained on?

    python analysis/state_shift_check.py --root results/overnight

Training states: every belief (mean map, variance map, pose) in HIGHOPT_DATASET_NAIP_141026.pt, i.e. what the learned policies were
shown at replanning time. Inference states: the belief at every replan of every flight (map_<M>_replan_states.npz, written by sim/flight.py),
for every planner in stages B (150 s, held-out maps), C (equal steps) and D (four-corner map).

Each state is reduced to ten summary features (log total variance, explored fraction, mean and spread of the mean map, x, y, z,
variance-weighted centroid, share of cells whose lower confidence bound is below 0.3). Training states from maps 0, 5, 10, ... are held
out, a Gaussian is fitted to the rest, and for every state:

  mahalanobis^2       distance to the training Gaussian (features standardized)
  outside 95%         share of a planner's states beyond the 95th percentile of the HELD-OUT training states (about 5% is expected in distribution)
  KL                  KL( N(planner states) || N(training states) ) in nats, both Gaussians fitted on the same standardized features

A planner whose states are far from the training states (large share outside, large KL) is being asked to act where it was never taught,
which is the covariate-shift explanation for the weaker learned policies on the four-corner map and at changed execution horizons.
The per-feature mean z-scores show which aspect of the state moved.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SIGMA2 = 0.0079            # prior variance of the NAIP kernel
BETA, THRESH = 1.0, 0.3
FEATURES = ["log_total_variance", "explored_fraction", "mean_of_mean_map", "std_of_mean_map", "x", "y", "z", "var_centroid_x", "var_centroid_y", "important_belief_fraction"]
COLORS = {"diffusion": "#eb6834", "cmaes_expert": "#2a78d6", "cmaes_200": "#4a3aa7", "imitatetrans": "#1baf7a", "mdn": "#e87ba4", "mdn_sample": "#e87ba4",
          "mdn_argmax": "#b05c85", "lawnmower": "#eda100", "greedy": "#7f7f7f"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})
XS = np.arange(0.0, 101.0, 2.0)
GX, GY = np.meshgrid(XS, XS)


def features(mu, var, pose):
    """mu, var: [N, 2601] (row-major, y rows); pose: [N, 3] -> [N, 10]"""
    mu, var, pose = np.asarray(mu, float), np.asarray(var, float), np.asarray(pose, float)
    total = var.sum(1)
    w = var / np.maximum(total[:, None], 1e-12)
    cx = (w * GX.ravel()[None, :]).sum(1)
    cy = (w * GY.ravel()[None, :]).sum(1)
    imp = (mu - BETA * np.sqrt(np.maximum(var, 0))) <= THRESH
    return np.column_stack([np.log(np.maximum(total, 1e-9)), (var < 0.5 * SIGMA2).mean(1), mu.mean(1), mu.std(1), pose[:, 0], pose[:, 1], pose[:, 2], cx, cy, imp.mean(1)])


def fit(z, ridge=1e-3):
    m = z.mean(0)
    c = np.cov(z, rowvar=False) + ridge * np.eye(z.shape[1])
    return m, c


def mahal2(z, m, c):
    d = z - m
    return np.einsum("ij,jk,ik->i", d, np.linalg.inv(c), d)


def kl_gauss(m1, c1, m0, c0):
    """KL( N(m1, c1) || N(m0, c0) )"""
    k = len(m1)
    c0i = np.linalg.inv(c0)
    d = m0 - m1
    return 0.5 * (np.trace(c0i @ c1) + d @ c0i @ d - k + np.log(np.linalg.det(c0) / np.linalg.det(c1)))


def load_training(path):
    data = torch.load(path, map_location="cpu", weights_only=False)
    mu = data["current_mean"].numpy().reshape(len(data["map_id"]), -1)
    var = data["current_var"].numpy().reshape(len(data["map_id"]), -1)
    return features(mu, var, data["current_position"].numpy()), data["map_id"].numpy()


def load_flights(root, stage):
    out = {}
    base = root / stage
    if not base.exists():
        return out
    for d in sorted(base.glob("*_map_NAIP_*_viz_*")):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s\d+$", d.name)
        f = d / f"map_{m.group(1)}_replan_states.npz" if m else None
        if f is None or not f.exists():
            continue
        z = np.load(f)
        out.setdefault(m.group(2), []).append(features(z["mu"], z["var"], z["pose"]))
    return {k: np.concatenate(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "overnight")
    ap.add_argument("--dataset", type=Path, default=ROOT / "HIGHOPT_DATASET_NAIP_141026.pt")
    ap.add_argument("--min-states", type=int, default=8)
    ap.add_argument("--horizon", type=float, default=150.0)            # accepted so overnight.py can call every analysis the same way
    ap.add_argument("--corner-horizon", type=float, default=600.0)
    args = ap.parse_args()
    rep = args.root / "report"
    rep.mkdir(parents=True, exist_ok=True)

    f_train, maps = load_training(args.dataset)
    held = maps % 5 == 0
    mean_t, std_t = f_train[~held].mean(0), f_train[~held].std(0) + 1e-9
    z_fit = (f_train[~held] - mean_t) / std_t
    z_held = (f_train[held] - mean_t) / std_t
    m0, c0 = fit(z_fit)
    d_held = mahal2(z_held, m0, c0)
    cut = float(np.percentile(d_held, 95))
    print(f"training states: {len(f_train)} ({held.sum()} held out from maps {sorted(set(maps[held].tolist()))}); 95th percentile of held-out d2 = {cut:.1f}")

    rows, zrows = [], []
    rows.append({"stage": "training (held-out maps)", "planner": "reference", "states": int(held.sum()), "median_d2": float(np.median(d_held)),
                 "outside_95pct": 5.0, "kl_to_training": float(kl_gauss(*fit(z_held), m0, c0))})
    for stage, name in (("B", "main comparison"), ("C", "equal steps"), ("D", "four-corner map")):
        flights = load_flights(args.root, stage)
        for lab, f in sorted(flights.items()):
            if len(f) < args.min_states:
                continue
            z = (f - mean_t) / std_t
            d2 = mahal2(z, m0, c0)
            rows.append({"stage": name, "planner": lab, "states": len(f), "median_d2": float(np.median(d2)), "outside_95pct": 100 * float(np.mean(d2 > cut)),
                         "kl_to_training": float(kl_gauss(*fit(z), m0, c0))})
            zrows.append({"stage": name, "planner": lab, **{ft: float(v) for ft, v in zip(FEATURES, z.mean(0))}})
    df = pd.DataFrame(rows)
    df.to_csv(rep / "state_shift.csv", index=False)
    pd.DataFrame(zrows).to_csv(rep / "state_shift_feature_zscores.csv", index=False)
    try:
        (rep / "state_shift.md").write_text(df.round(2).to_markdown(index=False))
    except ImportError:
        (rep / "state_shift.md").write_text(df.round(2).to_string(index=False))
    print(df.round(2).to_string(index=False))

    stages = [s for s in ("main comparison", "equal steps", "four-corner map") if (df["stage"] == s).any()]
    if stages:
        fig, axes = plt.subplots(1, len(stages), figsize=(5.6 * len(stages), 4.4), constrained_layout=True, squeeze=False)
        for ax, st in zip(axes[0], stages):
            sub = df[df["stage"] == st].sort_values("outside_95pct")
            ax.barh(range(len(sub)), sub["outside_95pct"], color=[COLORS.get(p, "#999999") for p in sub["planner"]], height=0.6)
            ax.axvline(5, color=INK2, lw=1, ls="--")
            ax.set_yticks(range(len(sub))); ax.set_yticklabels(sub["planner"])
            for i, v in enumerate(sub["outside_95pct"]):
                ax.text(v + 1, i, f"{v:.0f}%", va="center", fontsize=9)
            ax.set_title(st, loc="left", fontsize=11, fontweight="bold")
            ax.set_xlabel("states outside the training 95% region (%)")
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        fig.savefig(rep / "state_shift.png", dpi=150)
        plt.close(fig)
    print("report written to", rep)


if __name__ == "__main__":
    main()
