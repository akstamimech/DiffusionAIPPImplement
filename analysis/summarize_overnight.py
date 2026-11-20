"""
Tables and figures for the overnight experiments (stages A to D of experiments/overnight.py).

    python analysis/summarize_overnight.py --root results/overnight

Writes <root>/report/: per-flight metrics, per-planner summary tables (csv and markdown), tuning table, and the figures.

Metrics (all per flight, then averaged over seeds per map, then mean and std over maps; every planner sees the same maps and noise seeds):
  occupied variance   trace of the posterior covariance over the ground-truth important cells (NDVI <= 0.3), divided by its prior value
  AUC                 area under that curve over wall-clock time (s) for paced flights, over steps for the equal-step stage
  time to 60%         first wall-clock time at which 60% of the prior occupied variance is gone (flights that never get there count as the horizon)
  final occupied RMSE posterior-mean error over the important cells at the end, divided by its prior value
  replanning          number of replans, total / median / max planner seconds (aipp FlightPlan.seconds)
  in view             share of steps in which an important cell was inside the camera footprint (half-width altitude * tan(30 deg))
  random reference    the same share for a uniformly random position (x, y in 4..96) at the altitudes the planner actually flew
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

_trapz = getattr(np, "trapezoid", None) or np.trapz
ROOT = Path(__file__).resolve().parents[1]
STEP, FIELD, THRESH, AOV = 2.0, 100.0, 0.3, 60.0
COLORS = {"diffusion": "#eb6834", "cmaes_expert": "#2a78d6", "cmaes_200": "#4a3aa7", "imitatetrans": "#1baf7a", "mdn": "#e87ba4",
          "mdn_other": "#b05c85", "lawnmower": "#eda100", "greedy": "#7f7f7f"}
ORDER = ["diffusion", "mdn", "mdn_other", "imitatetrans", "cmaes_expert", "cmaes_200", "greedy", "lawnmower"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.edgecolor": GRID, "figure.facecolor": SURF, "axes.facecolor": SURF})


def md(df):
    try:
        return df.to_markdown(index=False)
    except ImportError:
        return df.to_string(index=False)


def display_names(chosen):
    other = "argmax" if chosen.get("mdn_select", "sample") == "sample" else "sample"
    return {"diffusion": "Diffusion", "mdn": f"MDN ({chosen.get('mdn_select', 'sample')})", "mdn_other": f"MDN ({other})", "imitatetrans": "ImitateTrans",
            "cmaes_expert": f"CMA-ES ({chosen.get('cmaes_iters', 10)} it.)", "cmaes_200": "CMA-ES (200 it.)", "greedy": "Greedy", "lawnmower": "Lawnmower"}


def canonical(label, chosen):
    if label == "mdn_sample" or label == "mdn_argmax":
        return "mdn" if label.endswith(chosen.get("mdn_select", "sample")) else "mdn_other"
    return label


# ---------------------------------------------------------------- ground truth helpers
_truth = {}


def truth_grid(map_id, csv_dir):
    if map_id not in _truth:
        d = np.loadtxt(Path(csv_dir) / f"map_{map_id}_NAIP_grid_counts.csv", delimiter=",", skiprows=1)
        keep = np.isclose(np.mod(d[:, 0], STEP), 0) & np.isclose(np.mod(d[:, 1], STEP), 0)
        n = int(FIELD / STEP) + 1
        g = np.zeros((n, n))
        g[np.rint(d[keep, 1] / STEP).astype(int), np.rint(d[keep, 0] / STEP).astype(int)] = d[keep, 2]
        imp = g <= THRESH
        sat = np.zeros((n + 1, n + 1), dtype=int)                  # summed-area table for box queries
        sat[1:, 1:] = imp.cumsum(0).cumsum(1)
        _truth[map_id] = (imp, sat)
    return _truth[map_id]


def in_view(sat, cx, cy, z):
    r = z * np.tan(np.deg2rad(AOV / 2))
    n = sat.shape[0] - 1
    x0, x1 = int(np.ceil((cx - r) / STEP - 1e-9)), int(np.floor((cx + r) / STEP + 1e-9))
    y0, y1 = int(np.ceil((cy - r) / STEP - 1e-9)), int(np.floor((cy + r) / STEP + 1e-9))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, n - 1), min(y1, n - 1)
    if x1 < x0 or y1 < y0:
        return False
    return (sat[y1 + 1, x1 + 1] - sat[y0, x1 + 1] - sat[y1 + 1, x0] + sat[y0, x0]) > 0


_rand = {}


def random_prob(map_id, sat, z):
    key = (map_id, round(z, 3))
    if key not in _rand:
        centers = np.arange(4.0, FIELD - 4.0 + 1e-9, STEP)
        _rand[key] = float(np.mean([in_view(sat, x, y, z) for y in centers for x in centers]))
    return _rand[key]


# ---------------------------------------------------------------- per-flight metrics
def flight_metrics(d, map_id, horizon, paced, csv_dir):
    summ = json.loads((d / f"map_{map_id}_summary.json").read_text())
    ov = np.loadtxt(d / f"map_{map_id}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
    rm = np.loadtxt(d / f"map_{map_id}_rmse_over_time.csv", delimiter=",", skiprows=1, ndmin=2)
    tr = np.loadtxt(d / f"map_{map_id}_executed_trajectory.csv", delimiter=",", skiprows=1, ndmin=2)
    rp = np.loadtxt(d / f"map_{map_id}_replans.csv", delimiter=",", skiprows=1, ndmin=2).reshape(-1, 2)
    steps = np.concatenate([[0.0], ov[:, 0]])
    t = np.concatenate([[0.0], ov[:, 1]])
    v = np.concatenate([[1.0], ov[:, 2] / max(summ["initial_occupied_variance"], 1e-12)])
    rr = np.concatenate([[1.0], rm[:, 3] / max(summ["initial_occupied_rmse"], 1e-12)])
    out = {"map": map_id, "flight_seconds": summ["flight_seconds"], "steps": int(steps[-1]), "n_replans": len(rp),
           "total_replan_s": float(rp[:, 1].sum()) if len(rp) else 0.0, "median_replan_s": float(np.median(rp[:, 1])) if len(rp) else np.nan,
           "max_replan_s": float(rp[:, 1].max()) if len(rp) else np.nan, "final_occ_var": float(v[-1]), "final_occ_rmse": float(rr[-1]),
           "important_fraction": summ["n_occupied_cells"] / summ["n_cells"]}
    if paced:
        t_h = np.append(t[t < horizon], horizon)
        out["auc"] = float(_trapz(np.interp(t_h, t, v), t_h))
        reached = np.flatnonzero(v <= 0.40)
        out["time_to_60"] = float(t[reached[0]]) if len(reached) else float(horizon)
        out["reached_60"] = bool(len(reached))
    else:
        out["auc"] = float(_trapz(v, steps))
        reached = np.flatnonzero(v <= 0.40)
        out["time_to_60"] = float(steps[reached[0]]) if len(reached) else float(steps[-1])
        out["reached_60"] = bool(len(reached))
    imp, sat = truth_grid(map_id, csv_dir)
    pos = tr[1:, 2:5]                                              # the start pose is never measured
    vis = np.array([in_view(sat, x, y, z) for x, y, z in pos])
    out["in_view"] = float(vis.mean()) if len(vis) else np.nan
    out["in_view_random"] = float(np.mean([random_prob(map_id, sat, z) for z in pos[:, 2]])) if len(pos) else np.nan
    out["_t"], out["_v"], out["_rr"], out["_steps"], out["_cum_view"] = t, v, rr, steps, np.cumsum(vis) / np.arange(1, len(vis) + 1)
    return out


def load_stage(root, stage, horizon, paced, csv_dir, chosen):
    rows = []
    base = root / stage
    if not base.exists():
        return rows
    for d in sorted(base.glob("*_map_NAIP_*_viz_*")):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s(\d+)$", d.name)
        if not m or not (d / f"map_{m.group(1)}_summary.json").exists():
            continue
        try:
            r = flight_metrics(d, int(m.group(1)), horizon, paced, csv_dir)
        except Exception as exc:
            print(f"skipped {d.name}: {exc}")
            continue
        r.update(label=canonical(m.group(2), chosen), raw_label=m.group(2), seed=int(m.group(3)), stage=stage)
        rows.append(r)
    return rows


# ---------------------------------------------------------------- aggregation
def per_map(rows, key):
    """label -> {map: mean over seeds of metric}"""
    out = {}
    for r in rows:
        out.setdefault(r["label"], {}).setdefault(r["map"], []).append(r[key])
    return {lab: {m: float(np.nanmean(v)) for m, v in mm.items()} for lab, mm in out.items()}


def summary_table(rows, names, paced, ref="diffusion"):
    keys = ["auc", "time_to_60", "final_occ_rmse", "final_occ_var", "total_replan_s", "n_replans", "median_replan_s", "in_view", "in_view_random"]
    pm = {k: per_map(rows, k) for k in keys}
    reach = {}
    for r in rows:
        reach.setdefault(r["label"], []).append(r["reached_60"])
    table = []
    for lab in [l for l in ORDER if l in pm["auc"]]:
        maps = sorted(pm["auc"][lab])
        rec = {"planner": names[lab], "maps": len(maps), "flights": sum(1 for r in rows if r["label"] == lab), "reached_60_pct": 100 * float(np.mean(reach[lab]))}
        for k in keys:
            vals = np.array([pm[k][lab][m] for m in maps if m in pm[k][lab]])
            rec[k + "_mean"], rec[k + "_std"] = float(np.nanmean(vals)), float(np.nanstd(vals))
        if ref in pm["auc"] and lab != ref:
            common = sorted(set(pm["auc"][lab]) & set(pm["auc"][ref]))
            a = np.array([pm["auc"][lab][m] for m in common]); b = np.array([pm["auc"][ref][m] for m in common])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    rec["p_vs_" + ref] = float(stats.wilcoxon(a, b).pvalue)
                except Exception:
                    rec["p_vs_" + ref] = np.nan
            rec["auc_diff_vs_" + ref + "_pct"] = 100 * float(np.mean((a - b) / a))                 # how much lower the reference's AUC is
        table.append(rec)
    return pd.DataFrame(table)


def mean_curve(rows, label, key_t, key_v, grid):
    """Mean over maps of the seed-averaged curve interpolated on `grid`, plus the std over maps."""
    per = {}
    for r in rows:
        if r["label"] == label:
            per.setdefault(r["map"], []).append(np.interp(grid, r[key_t], r[key_v]))
    if not per:
        return None, None
    m = np.array([np.mean(v, axis=0) for v in per.values()])
    return m.mean(0), m.std(0)


def curves_figure(rows, names, grid, xlabel, path, title, ref="cmaes_expert"):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    for lab in [l for l in ORDER if any(r["label"] == l for r in rows)]:
        for ax, key in ((axes[0], "_v"), (axes[1], "_rr")):
            mu, sd = mean_curve(rows, lab, "_t" if "time" in xlabel else "_steps", key, grid)
            ax.plot(grid, mu, color=COLORS[lab], lw=2.2, label=names[lab])
            ax.fill_between(grid, mu - sd, mu + sd, color=COLORS[lab], alpha=0.10, lw=0)
        mu, _ = mean_curve(rows, lab, "_t" if "time" in xlabel else "_steps", "_v", grid)
        if ref and lab != ref:
            base, _ = mean_curve(rows, ref, "_t" if "time" in xlabel else "_steps", "_v", grid)
            if base is not None:
                axes[2].plot(grid, 100 * (mu - base) / np.maximum(base, 1e-9), color=COLORS[lab], lw=2.2, label=names[lab])
    axes[0].set_title("Occupied variance (share of prior)", loc="left", fontsize=11, fontweight="bold")
    axes[1].set_title("Occupied RMSE (share of prior)", loc="left", fontsize=11, fontweight="bold")
    axes[2].set_title(f"Relative to {names.get(ref, ref)} (%)", loc="left", fontsize=11, fontweight="bold")
    axes[2].axhline(0, color=INK2, lw=0.8, ls="--")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.savefig(path, dpi=150); plt.close(fig)


def inview_figure(rows, names, path, title):
    labs = [l for l in ORDER if any(r["label"] == l for r in rows)]
    sh, ref = per_map(rows, "in_view"), per_map(rows, "in_view_random")
    fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
    y = np.arange(len(labs))
    vals = [100 * np.mean(list(sh[l].values())) for l in labs]
    errs = [100 * np.std(list(sh[l].values())) for l in labs]
    refs = [100 * np.mean(list(ref[l].values())) for l in labs]
    ax.barh(y, vals, xerr=errs, color=[COLORS[l] for l in labs], height=0.6, error_kw={"ecolor": INK2, "lw": 1})
    ax.scatter(refs, y, marker="|", s=900, color=INK, zorder=5, label="uniformly random position, same altitudes")
    for yi, v in zip(y, vals):
        ax.text(v + 1.0, yi, f"{v:.0f}%", va="center", fontsize=10, fontweight="bold")
    ax.set_yticks(y); ax.set_yticklabels([names[l] for l in labs]); ax.invert_yaxis()
    ax.set_xlabel("share of steps with an important cell (NDVI < 0.3) in the camera footprint (%)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=150); plt.close(fig)


def cumulative_view_figure(rows, names, path, title):
    fig, ax = plt.subplots(figsize=(9.5, 4.6), constrained_layout=True)
    n = 600
    for lab in [l for l in ORDER if any(r["label"] == l for r in rows)]:
        runs = [r["_cum_view"] for r in rows if r["label"] == lab and len(r["_cum_view"])]
        if not runs:
            continue
        grid = np.linspace(1, max(len(c) for c in runs), n)
        ys = np.mean([np.interp(grid, np.arange(1, len(c) + 1), c) for c in runs], axis=0)
        ax.plot(grid, 100 * ys, color=COLORS[lab], lw=2.2, label=names[lab])
    ax.set_xlabel("step (2 m each)"); ax.set_ylabel("share of the flight so far (%)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(path, dpi=150); plt.close(fig)


def tuning_table(root, horizon):
    rows = []
    base = root / "A"
    if not base.exists():
        return pd.DataFrame()
    for d in base.glob("*_map_NAIP_*_viz_*"):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s(\d+)$", d.name)
        if not m or not (d / f"map_{m.group(1)}_summary.json").exists():
            continue
        t = np.loadtxt(d / f"map_{m.group(1)}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
        summ = json.loads((d / f"map_{m.group(1)}_summary.json").read_text())
        tt = np.concatenate([[0.0], t[:, 1]]); vv = np.concatenate([[1.0], t[:, 2] / summ["initial_occupied_variance"]])
        th = np.append(tt[tt < horizon], horizon)
        rp = np.loadtxt(d / f"map_{m.group(1)}_replans.csv", delimiter=",", skiprows=1, ndmin=2).reshape(-1, 2)
        rows.append({"config": m.group(2), "map": int(m.group(1)), "seed": int(m.group(3)), "auc": float(_trapz(np.interp(th, tt, vv), th)),
                     "final_occ_var": float(vv[-1]), "total_replan_s": float(rp[:, 1].sum()) if len(rp) else 0.0})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    g = df.groupby("config").agg(flights=("auc", "size"), auc_mean=("auc", "mean"), auc_std=("auc", "std"), final_occ_var=("final_occ_var", "mean"),
                                 total_replan_s=("total_replan_s", "mean")).sort_index()
    return g.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "overnight")
    ap.add_argument("--horizon", type=float, default=150.0)
    ap.add_argument("--corner-horizon", type=float, default=600.0)
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "csv")
    args = ap.parse_args()
    rep = args.root / "report"
    rep.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((args.root / "chosen_settings.json").read_text()) if (args.root / "chosen_settings.json").exists() else {}
    names = display_names(chosen)

    tun = tuning_table(args.root, args.horizon)
    if not tun.empty:
        tun.to_csv(rep / "tuning_validation_maps.csv", index=False)
        (rep / "tuning_validation_maps.md").write_text(md(tun.round(3)))
        print("tuning table:", len(tun), "configs")

    allrows = {}
    for stage, paced, horizon, title in (("B", True, args.horizon, "Main comparison, held-out NAIP maps"),
                                          ("C", False, None, "Equal number of steps, no wall-clock limit, held-out NAIP maps"),
                                          ("D", True, args.corner_horizon, "Four-corner NAIP map")):
        rows = load_stage(args.root, stage, horizon or args.horizon, paced, args.csv_dir, chosen)
        allrows[stage] = rows
        if not rows:
            print(f"stage {stage}: no finished flights")
            continue
        pd.DataFrame([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]).to_csv(rep / f"flights_{stage}.csv", index=False)
        tab = summary_table(rows, names, paced)
        tab.to_csv(rep / f"summary_{stage}.csv", index=False)
        cols = [c for c in ("planner", "maps", "flights", "auc_mean", "auc_std", "time_to_60_mean", "reached_60_pct", "final_occ_rmse_mean", "total_replan_s_mean",
                            "n_replans_mean", "median_replan_s_mean", "in_view_mean", "in_view_random_mean", "p_vs_diffusion", "auc_diff_vs_diffusion_pct") if c in tab]
        (rep / f"summary_{stage}.md").write_text(md(tab[cols].round(3)))
        print(f"stage {stage}: {len(rows)} flights, {tab.shape[0]} planners")
        if stage in ("B", "C"):
            grid = np.linspace(0, args.horizon, 301) if paced else np.arange(0, 226)
            curves_figure(rows, names, grid, "wall-clock time (s)" if paced else "step", rep / f"curves_{stage}.png", title)
            inview_figure(rows, names, rep / f"inview_{stage}.png", f"{title}: time with an important region in view")
        else:
            inview_figure(rows, names, rep / "inview_D.png", f"{title}, {int(args.corner_horizon)} s: time with an important region in view")
            cumulative_view_figure(rows, names, rep / "inview_D_cumulative.png", "Four-corner map: share of the flight so far with an important region in view")
    (rep / "chosen_settings_used.json").write_text(json.dumps(chosen, indent=2))
    print("report written to", rep)


if __name__ == "__main__":
    main()
