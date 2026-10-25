"""
Do the diffusion and MDN policies reproduce the several expert modes, on situations from their own training set?

    python analysis/multimodal_modes_experiment.py                  # 5 showcase beliefs + statistics over 60 multimodal beliefs
    python analysis/multimodal_modes_experiment.py --limit 3        # quick check

HIGHOPT_DATASET_NAIP_141026.pt holds, for every belief (mean map + variance map + position), one to five CMA-ES trajectories found
with different seeds. A belief is multimodal when those trajectories fall into at least two clusters (single linkage, trajectories closer
than --threshold metres belong together; the distance between two trajectories is the RMS xy distance of their 8 waypoints).

For each such belief the script draws --samples plans from
  * diffusion: DDIM from different initial noise (the planner's own settings: eta 0, clip_x0)
  * the MDN: a component drawn with probability pi (what the planner does with MDN_SELECT=sample); its K component means are also shown
and compares them with the expert trajectories: how many of the expert modes does each policy reach (a mode is reached when one of its
samples lies within --threshold of an expert trajectory of that mode), how many distinct plans does it produce, and how close are they
to some expert trajectory. The network inputs are built by the planners' own `conditioning`, from the dataset's maps.
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
import contextlib
import csv
import hashlib
import io
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from planners.diffusion.planner import DiffusionPlanner
from planners.mdn.planner import MDNPlanner
from sim.flight import GRID

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "HIGHOPT_DATASET_NAIP_141026.pt"
OUT_DIR = ROOT / "Vizualization" / "multimodality"
COLORS = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E69F00"]


class DatasetBelief:
    """The two accessors the planners' conditioning needs."""
    def __init__(self, mean, var):
        self._mean, self._var = mean, var

    def mean_map(self):
        return self._mean

    def var_map(self):
        return self._var


def pairwise_rms_xy(a, b):
    """a [n,3,8], b [m,3,8] (world) -> [n,m] RMS xy distance over the waypoints, in metres."""
    diff = a[:, None, :2, :] - b[None, :, :2, :]
    return np.sqrt((diff ** 2).sum(axis=2).mean(axis=2))


def cluster(waypoints, threshold):
    if len(waypoints) == 1:
        return np.array([1])
    d = pairwise_rms_xy(waypoints, waypoints)
    np.fill_diagonal(d, 0.0)
    return fcluster(linkage(squareform(d, checks=False), "single"), t=threshold, criterion="distance")


def load_beliefs(threshold):
    data = torch.load(DATASET, map_location="cpu", weights_only=True, mmap=True)
    mean = data["current_mean"].numpy(); var = data["current_var"].numpy()
    position = data["current_position"].numpy(); waypoints = data["control_waypoints"].numpy()
    key = [hashlib.blake2b(mean[i].tobytes() + position[i].tobytes(), digest_size=8).hexdigest() for i in range(len(mean))]   # stable across runs, unlike hash()
    _, inverse = np.unique(key, return_inverse=True)
    beliefs = []
    for b in range(inverse.max() + 1):
        rows = np.where(inverse == b)[0]
        if len(rows) < 2:
            continue
        labels = cluster(waypoints[rows], threshold)
        if labels.max() < 2:
            continue
        sizes = np.bincount(labels)[1:]
        d = pairwise_rms_xy(waypoints[rows], waypoints[rows])
        beliefs.append({"rows": rows, "labels": labels, "map_id": int(data["map_id"][rows[0]]), "timestep": int(data["timestep"][rows[0]]),
                        "mean": mean[rows[0]], "var": var[rows[0]], "position": position[rows[0]], "expert": waypoints[rows],
                        "modes": int(labels.max()), "separation": float(d.max()), "min_mode_size": int(sizes.min())})
    return beliefs


@torch.no_grad()
def diffusion_samples(planner, belief, n):
    d = planner.m
    maps, position_model, total_variance, _ = planner.conditioning(DatasetBelief(belief["mean"], belief["var"]), belief["position"])
    noise = torch.randn((n, *d.TARGET_SHAPE), device=d.device)
    with contextlib.redirect_stdout(io.StringIO()):                    # ddim_sample prints a debug tensor at every call
        sample, _, _ = d.ddim_sample(noise, maps.expand(n, -1, -1, -1), current_position=position_model.expand(n, -1),
                                     total_variance_condition=total_variance.expand(n, -1), num_steps=planner.num_steps,
                                     clip_x0=planner.clip_x0, eta=planner.eta)
    return d.extract_control_waypoints(sample).cpu().numpy()


@torch.no_grad()
def mdn_samples(planner, belief, n):
    maps, position_model, total_variance, _ = planner.conditioning(DatasetBelief(belief["mean"], belief["var"]), belief["position"])
    logits, means, _ = planner.model(maps, position_model, total_variance)
    pi = torch.softmax(logits, dim=1)[0]
    components = planner.m.extract_control_waypoints(means[0]).cpu().numpy()            # [K,3,8]
    chosen = torch.multinomial(pi, n, replacement=True).cpu().numpy()                      # what MDN_SELECT=sample does at every replan
    return components[chosen], components, pi.cpu().numpy()


def score(samples, belief, threshold):
    """Mode coverage and sample statistics of a set of plans against the expert trajectories of one belief."""
    d = pairwise_rms_xy(samples, belief["expert"])                    # [n, rows]
    nearest = d.argmin(axis=1)
    near = d.min(axis=1) <= threshold
    sample_mode = np.where(near, belief["labels"][nearest], 0)        # expert mode of the closest expert trajectory, 0 = none within threshold
    modes_reached = len({m for m in sample_mode if m > 0})
    own = cluster(samples, threshold)
    return {"modes_reached": modes_reached, "share_near_expert": float(near.mean()), "distinct_plans": int(own.max()),
            "median_distance_to_expert": float(np.median(d.min(axis=1))), "sample_mode": sample_mode,
            "mode_shares": [float((sample_mode == m).mean()) for m in range(1, belief["modes"] + 1)]}


def path(position, waypoints):
    return np.vstack([position[:2], waypoints[:2].T])


def draw_belief(ax, belief, title):
    ax.imshow(belief["mean"], origin="lower", extent=(-1, 101, -1, 101), cmap="gray_r", vmin=0.0, vmax=1.7, interpolation="nearest")
    ax.plot(*belief["position"][:2], marker="*", color="white", markeredgecolor="black", markersize=13, linestyle="none", zorder=5)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal"); ax.set_xticks([0, 50, 100]); ax.set_yticks([0, 50, 100])
    ax.set_title(title, fontsize=9)


def make_figure(showcase, path_out, threshold, n):
    fig, axes = plt.subplots(len(showcase), 3, figsize=(12.6, 4.15 * len(showcase)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    for row, item in enumerate(showcase):
        b, dif, mdn = item["belief"], item["diffusion"], item["mdn"]
        position = b["position"]
        ax = axes[row, 0]
        draw_belief(ax, b, f"{'EXPERT (CMA-ES)' + chr(10) if row == 0 else ''}map {b['map_id']}, t={b['timestep']}: {len(b['rows'])} expert plans, {b['modes']} modes")
        for wp, lab in zip(b["expert"], b["labels"]):
            xy = path(position, wp)
            ax.plot(xy[:, 0], xy[:, 1], color=COLORS[(lab - 1) % 5], linewidth=2.2, alpha=0.9, zorder=3)
            ax.plot(*xy[-1], marker="o", color=COLORS[(lab - 1) % 5], markeredgecolor="black", markersize=6, zorder=4)
        for col, (name, res, samples) in enumerate((("DIFFUSION", dif, dif["plans"]), ("MDN (sampled)", mdn, mdn["plans"])), start=1):
            ax = axes[row, col]
            s = res["score"]
            lead = f"{name}: {n} draws\n" if row == 0 else ""
            draw_belief(ax, b, f"{lead}expert modes reached: {s['modes_reached']}/{b['modes']}\n{s['distinct_plans']} distinct plans, {100 * s['share_near_expert']:.0f}% within {threshold:g} m of an expert plan")
            for wp, mode in zip(samples, s["sample_mode"]):
                xy = path(position, wp)
                colour = COLORS[(mode - 1) % 5] if mode > 0 else "#888888"
                ax.plot(xy[:, 0], xy[:, 1], color=colour, linewidth=1.0, alpha=0.28, zorder=3)
            if name.startswith("MDN"):
                for k, (wp, p) in enumerate(zip(mdn["components"], mdn["pi"])):
                    xy = path(position, wp)
                    ax.plot(xy[:, 0], xy[:, 1], color="black", linewidth=0.6 + 4.5 * p, alpha=0.75, zorder=4)
                    ax.annotate(f"{p:.2f}", xy[-1], xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold",
                                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.8), zorder=6)
    fig.suptitle("Training-set situations with several expert plans (star = drone, path = 8 waypoints)\n"
                 f"Samples are coloured by the expert mode they match (within {threshold:g} m), grey = no match.  "
                 "MDN: thick black = the 4 component means, line width and label = pi", fontsize=10)
    fig.savefig(path_out, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--threshold", type=float, default=20.0, help="metres: trajectories closer than this are one mode / a match")
    ap.add_argument("--showcase", type=int, default=5)
    ap.add_argument("--stats", type=int, default=60, help="number of multimodal beliefs for the statistics")
    ap.add_argument("--limit", type=int, default=0, help="quick check: only this many beliefs in total")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--diffusion-checkpoint", type=Path, default=None, help="default: the diffusion planner's own (new_1200.pth)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    beliefs = load_beliefs(args.threshold)
    print(f"{len(beliefs)} beliefs with at least two expert modes (threshold {args.threshold:g} m); "
          f"modes per belief: {dict(zip(*np.unique([b['modes'] for b in beliefs], return_counts=True)))}")

    # showcase: clear separation, at least two expert plans per mode where possible, different maps
    ranked = sorted(beliefs, key=lambda b: (min(b["min_mode_size"], 2), b["modes"] >= 2, b["separation"]), reverse=True)
    showcase_beliefs, used_maps = [], set()
    for b in ranked:
        if b["map_id"] not in used_maps and 45 <= b["separation"] <= 110:
            showcase_beliefs.append(b); used_maps.add(b["map_id"])
        if len(showcase_beliefs) == args.showcase:
            break
    others = [b for b in beliefs if not any(b is s for s in showcase_beliefs)]
    stat_beliefs = showcase_beliefs + [others[i] for i in rng.permutation(len(others))[:max(args.stats - len(showcase_beliefs), 0)]]
    if args.limit:
        showcase_beliefs, stat_beliefs = showcase_beliefs[:args.limit], stat_beliefs[:args.limit]

    diffusion = DiffusionPlanner(GRID, checkpoint_path=args.diffusion_checkpoint)
    print(f"diffusion checkpoint: {args.diffusion_checkpoint or 'default'}")
    mdn = MDNPlanner(GRID, select="sample")
    print(f"MDN has {mdn.num_components} components")

    rows, showcase = [], []
    for i, b in enumerate(stat_beliefs):
        started = time.time()
        d_plans = diffusion_samples(diffusion, b, args.samples)
        m_plans, components, pi = mdn_samples(mdn, b, args.samples)
        ds, ms = score(d_plans, b, args.threshold), score(m_plans, b, args.threshold)
        k_dist = pairwise_rms_xy(components, components)[np.triu_indices(len(components), 1)]
        effective = float(np.exp(-(pi * np.log(np.clip(pi, 1e-12, None))).sum()))
        rows.append({"map_id": b["map_id"], "timestep": b["timestep"], "expert_plans": len(b["rows"]), "expert_modes": b["modes"],
                     "expert_separation_m": round(b["separation"], 1), "min_expert_mode_size": b["min_mode_size"],
                     "diffusion_modes_reached": ds["modes_reached"], "diffusion_distinct_plans": ds["distinct_plans"],
                     "diffusion_share_near_expert": round(ds["share_near_expert"], 3), "diffusion_median_dist_m": round(ds["median_distance_to_expert"], 1),
                     "mdn_modes_reached": ms["modes_reached"], "mdn_distinct_plans": ms["distinct_plans"],
                     "mdn_share_near_expert": round(ms["share_near_expert"], 3), "mdn_median_dist_m": round(ms["median_distance_to_expert"], 1),
                     "mdn_effective_components": round(effective, 2), "mdn_max_component_gap_m": round(float(k_dist.max()), 1),
                     "mdn_pi": " ".join(f"{p:.2f}" for p in pi)})
        if any(b is s for s in showcase_beliefs):
            showcase.append({"belief": b, "diffusion": {"plans": d_plans, "score": ds},
                             "mdn": {"plans": m_plans, "components": components, "pi": pi, "score": ms}})
        print(f"[{i + 1}/{len(stat_beliefs)}] map {b['map_id']} t={b['timestep']}: expert modes {b['modes']} | diffusion reaches {ds['modes_reached']}, "
              f"{ds['distinct_plans']} distinct | mdn reaches {ms['modes_reached']}, {ms['distinct_plans']} distinct, pi {np.round(pi, 2)} ({time.time() - started:.1f} s)", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""
    with (OUT_DIR / f"multimodal_modes_summary{suffix}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)
    if showcase:
        make_figure(showcase, OUT_DIR / f"multimodal_modes_showcase{suffix}.png", args.threshold, args.samples)

    def avg(key):
        return float(np.mean([r[key] for r in rows]))

    full = [r for r in rows if r["expert_modes"] >= 2]
    print(f"\n{len(full)} multimodal beliefs, {args.samples} draws each, mode = expert trajectories within {args.threshold:g} m")
    print(f"{'':<12}{'expert modes':>13}{'modes reached':>15}{'all modes reached':>19}{'distinct plans':>16}{'near an expert plan':>21}{'median dist (m)':>17}")
    for name, key in (("diffusion", "diffusion"), ("mdn", "mdn")):
        every = np.mean([r[f"{key}_modes_reached"] >= r["expert_modes"] for r in rows])
        print(f"{name:<12}{avg('expert_modes'):>13.2f}{avg(f'{key}_modes_reached'):>15.2f}{100 * every:>18.0f}%{avg(f'{key}_distinct_plans'):>16.2f}"
              f"{100 * avg(f'{key}_share_near_expert'):>20.0f}%{avg(f'{key}_median_dist_m'):>17.1f}")
    print(f"MDN: effective number of components (exp entropy of pi) {avg('mdn_effective_components'):.2f} of {mdn.num_components}; "
          f"largest gap between component means {avg('mdn_max_component_gap_m'):.1f} m on average")
    print(f"\nsummary: {OUT_DIR / f'multimodal_modes_summary{suffix}.csv'}\nfigure : {OUT_DIR / f'multimodal_modes_showcase{suffix}.png'}")


if __name__ == "__main__":
    main()
