"""
The main results of the overnight run drawn in the format of the thesis figures.

    python analysis/thesis_format_figures.py --root results/overnight

Writes <root>/report/thesis_format/:
  fig14_occupied_region_performance.png   occupied-region variance and RMSE left (%) over clock time, mean over held-out maps, shaded standard deviation
  fig15_gap_vs_cmaes.png                  occupied variance gap against the CMA-ES expert in percentage points, with the extremum of every planner marked
  fig16_map51_heatmaps.png                sensor-FOV time spent on held-out map 51 (top) and executed-position heatmaps (bottom)
  fig16_map51_heatmaps_with_mdn.png       the same with the MDN baseline added
  fig17_fourcorner_heatmaps.png           the same on the four-corner map 200
  fig17_fourcorner_heatmaps_with_mdn.png
  table_vii_naip_heldout.md / .csv        wall-clock to 40% remaining, occupied Tr(P) AUC, final occupied RMSE, mean total replanning time
  table_v_vi_single_maps.md / .csv        Tr(P) at the start and end and the occupied AUC on map 51 and on the four-corner map

Conventions follow the thesis: every curve is normalized by its own initial value before averaging over maps (seeds are averaged inside a map first),
the dotted line marks 40% remaining, shaded regions are the standard deviation over maps, and the heatmaps are one flight (noise seed 1).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator
from matplotlib.colors import PowerNorm
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
plt.rcdefaults()
THR = 0.3
LOOK = {"cmaes_expert": ("CMA-ES", "tab:blue", "--"), "diffusion": ("Diffusion", "tab:red", "-"), "imitatetrans": ("ImitateTrans", "black", "-"),
        "greedy": ("RealGreedy", "tab:green", "-"), "lawnmower": ("Lawnmower", "tab:orange", "-"), "mdn": ("MDN", "tab:purple", "-"),
        "cmaes_200": ("CMA-ES (200 it.)", "tab:blue", ":")}
BASE_ORDER = ["cmaes_expert", "diffusion", "imitatetrans", "greedy", "lawnmower"]
FULL_ORDER = ["cmaes_expert", "cmaes_200", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
RAW = {"cmaes_expert": "cmaes_expert", "diffusion": "diffusion", "imitatetrans": "imitatetrans", "mdn": "mdn", "greedy": "greedy",
       "lawnmower": "lawnmower", "cmaes_200": "cmaes_200"}


def pct(v, _):
    return f"{v:.0f}%"


def curve_matrix(rows, lab, tkey, vkey, grid):
    per = {}
    for r in rows:
        if r["label"] == lab:
            per.setdefault(r["map"], []).append(np.interp(grid, r[tkey], r[vkey]))
    return np.array([np.mean(v, axis=0) for v in per.values()]) if per else None


def grid_style(ax):
    ax.minorticks_on()
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)


# ------------------------------------------------------------------ fig 14
def fig14(rows, order, path, horizon, dashed_200=False):
    grid = np.linspace(0, horizon, 301)
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    fig.suptitle("Occupied-region performance over clock time", fontsize=20, y=0.99)
    for ax, key, title, ylab in ((axes[0], "_v", "Occupied-region variance", "Occupied variance left (%)"),
                                 (axes[1], "_rr", "Occupied RMSE", "Occupied RMSE left (%)")):
        lows = []
        for lab in order:
            m = curve_matrix(rows, lab, "_t", key, grid)
            if m is None:
                continue
            name, col, ls = LOOK[lab]
            if dashed_200 and lab == "cmaes_200":
                ls = "--"
            mu, sd = 100 * m.mean(0), 100 * m.std(0)
            ax.plot(grid, mu, color=col, ls=ls, lw=2.8, label=name, zorder=3)
            ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.12, lw=0)
            lows.append((mu - sd).min())
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Clock time (s)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, horizon)
        lo = max(0.0, 5 * np.floor((min(lows) - 1) / 5))
        ax.set_ylim(lo, 100)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        ax.yaxis.set_major_locator(MultipleLocator(10))
        grid_style(ax)
    axes[0].axhline(40, color="0.4", ls=":", lw=2.2, zorder=1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=13, frameon=True, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.2, wspace=0.18)
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ fig 15
def fig15(rows, order, path, horizon, ref="cmaes_expert"):
    grid = np.linspace(0, horizon, 301)
    base = 100 * curve_matrix(rows, ref, "_t", "_v", grid).mean(0)
    fig, ax = plt.subplots(figsize=(10.5, 7))
    ax.axhline(0, color="tab:blue", ls="--", lw=3, label="CMA-ES (baseline)", zorder=2)
    extremes = []
    for lab in [l for l in order if l != ref]:
        m = curve_matrix(rows, lab, "_t", "_v", grid)
        if m is None:
            continue
        name, col, ls = LOOK[lab]
        gap = gaussian_filter1d(100 * m.mean(0) - base, 3)
        ax.plot(grid, gap, color=col, lw=3, ls=ls if lab == "cmaes_200" else "-", label=name, zorder=3)
        ax.fill_between(grid, 0, gap, color=col, alpha=0.1, lw=0)
        i = int(np.argmax(np.abs(gap)))
        extremes.append((lab, grid[i], gap[i], col))
    lim = max(abs(e[2]) for e in extremes)
    for lab, x, v, col in extremes:
        ax.plot([x, x], [0, v], color=col, ls=":", lw=2.2)
        ax.text(x, v + (0.025 * lim if v > 0 else -0.025 * lim), f"{v:+.1f}%", color=col, ha="center", va="bottom" if v > 0 else "top", fontsize=12, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.75, pad=1.5), zorder=6)
    ax.set_title("Performance gap against CMA-ES expert planner", fontsize=15)
    ax.set_xlabel("Clock time (s)", fontsize=13)
    ax.set_ylabel("Occupied variance gap vs. CMA-ES (percentage points)", fontsize=13)
    ax.set_xlim(0, horizon)
    lo_e = min(0.0, min(e[2] for e in extremes))
    hi_e = max(0.0, max(e[2] for e in extremes))
    ax.set_ylim(lo_e - 0.14 * lim, hi_e + 0.14 * lim)
    ax.yaxis.set_major_formatter(FuncFormatter(pct))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, fontsize=12, frameon=True)
    grid_style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ fig 18: CMA-ES iterations at equal step count
def fig18(root, csv_dir, chosen, path, maps, steps=225):
    rows = []
    for st in ("C", "H"):
        rows += [r for r in S.load_stage(root, st, 150.0, False, csv_dir, chosen) if r["map"] in maps and r["seed"] == 1]
    its = {"cmaes_expert": int(chosen.get("cmaes_iters", 5)), "cmaes_i10": 10, "cmaes_i25": 25, "cmaes_i50": 50, "cmaes_200": 200}
    have = [l for l in its if sum(r["label"] == l for r in rows) >= len(maps)]
    order = sorted(have, key=lambda l: its[l])
    grid = np.arange(0, steps + 1)
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(order)))
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2))
    fig.suptitle("CMA-ES occupied-region performance by optimization iterations, equal step count", fontsize=18, y=0.99)
    for ax, key, title, ylab in ((axes[0], "_v", "Occupied-region variance", "Occupied variance left (%)"), (axes[1], "_rr", "Occupied RMSE", "Occupied RMSE left (%)")):
        for lab, col in zip(order, cols):
            m = curve_matrix(rows, lab, "_steps", key, grid)
            mu, sd = 100 * m.mean(0), 100 * m.std(0)
            ax.plot(grid, mu, color=col, lw=3, label=f"{its[lab]} iterations", zorder=3)
            ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.10, lw=0)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Step (2 m each)")
        ax.set_ylabel(ylab)
        ax.set_xlim(0, steps)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        grid_style(ax)
    axes[0].axhline(40, color="0.4", ls=":", lw=2.2, zorder=1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=13, frameon=True, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.88, bottom=0.2, wspace=0.18)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return {its[l]: float(100 * curve_matrix(rows, l, "_steps", "_v", grid).mean(0)[-1]) for l in order}


# ------------------------------------------------------------------ heatmaps
def truth_map(map_id, csv_dir):
    d = np.loadtxt(Path(csv_dir) / f"map_{map_id}_NAIP_grid_counts.csv", delimiter=",", skiprows=1)
    keep = np.isclose(np.mod(d[:, 0], 2), 0) & np.isclose(np.mod(d[:, 1], 2), 0)
    n = 51
    g = np.full((n, n), np.nan)
    g[np.rint(d[keep, 1] / 2).astype(int), np.rint(d[keep, 0] / 2).astype(int)] = d[keep, 2]
    return np.arange(0, 101, 2.0), g


def find_flight(root, stage, map_id, label, seed=1):
    for d in sorted((root / stage).glob(f"*_map_NAIP_{map_id}_viz_{label}_m*_s{seed}")):
        if (d / f"map_{map_id}_summary.json").exists():
            return d
    return None


def load_trace(d, map_id, tmax=None):
    t = np.genfromtxt(d / f"map_{map_id}_executed_trajectory.csv", delimiter=",", names=True)
    t = np.atleast_1d(t)
    if tmax is not None:
        t = t[t["wall_time_seconds"] <= tmax]
    return t


def fov_heat(trace, xs):
    heat = np.zeros((len(xs), len(xs)))
    for r in trace:
        rad = float(r["z"]) * np.tan(np.deg2rad(30))
        xm = (xs >= r["x"] - rad) & (xs <= r["x"] + rad)
        ym = (xs >= r["y"] - rad) & (xs <= r["y"] + rad)
        heat[np.ix_(ym, xm)] += 1
    return heat


def pos_heat(trace, xs):
    heat = np.zeros((len(xs), len(xs)))
    ix = np.rint(trace["x"] / 2).astype(int)
    iy = np.rint(trace["y"] / 2).astype(int)
    ok = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(xs))
    np.add.at(heat, (iy[ok], ix[ok]), 1)
    return heat


def heatmap_figure(root, csv_dir, stage, map_id, planners, path, tmax, name, override=None):
    xs, gt = truth_map(map_id, csv_dir)
    ext = [xs.min(), xs.max(), xs.min(), xs.max()]
    traces = {}
    for lab in planners:
        st, sd = (override or {}).get(lab, (stage, 1))
        d = find_flight(root, st, map_id, lab, sd)
        if d is None:
            print(f"  heatmap {name}: no flight for {lab}")
            return
        traces[lab] = load_trace(d, map_id, tmax)
    fov = {l: fov_heat(t, xs) for l, t in traces.items()}
    pos = {l: pos_heat(t, xs) for l, t in traces.items()}
    vmax_f = max(h.max() for h in fov.values())
    fov_norm = PowerNorm(gamma=0.6, vmin=1, vmax=float(np.percentile(np.concatenate([h[h > 0] for h in fov.values()]), 99.5)), clip=True)
    vmax_p = max(h.max() for h in pos.values())
    secs = int(round(max(t["wall_time_seconds"].max() for t in traces.values())))
    steps = max(len(t) for t in traces.values())
    n = len(planners)
    ncol = 2 if n == 3 else 3
    fig = plt.figure(figsize=(12.8 if ncol == 2 else 17, 17.5 if ncol == 2 else 14.5))
    top, bottom = (0.385, 0.945) if ncol == 2 else (0.45, 0.945)
    gs = fig.add_gridspec(2, ncol + 1, left=0.06, right=0.92, top=bottom, bottom=top, width_ratios=[1] * ncol + [0.05], wspace=0.22, hspace=0.22)
    mn, mx = 0.0, 1.0                                                           # fixed NDVI scale so that 0.55 is mid-grey rather than black
    imp = np.ma.masked_where(gt > THR, gt)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(gt, origin="lower", extent=ext, cmap="Greys", vmin=mn, vmax=mx, aspect="equal")
    ax.imshow(imp, origin="lower", extent=ext, cmap="viridis", vmin=0.0, vmax=THR, alpha=0.65, aspect="equal")
    ax.contour(xs, xs, gt, levels=[THR], colors=["tab:red"], linewidths=1.2)
    ax.set_title(f"Ground truth ≤ {THR:g}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    cells = [(0, 1), (1, 0), (1, 1), (0, 2), (1, 2)][: n]
    if ncol == 3:
        cells = [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2)][: n]
    im = None
    for lab, (r, c) in zip(planners, cells):
        a = fig.add_subplot(gs[r, c])
        a.imshow(gt, origin="lower", extent=ext, cmap="Greys", vmin=mn, vmax=mx, alpha=0.30, aspect="equal")
        im = a.imshow(np.ma.masked_where(fov[lab] <= 0, fov[lab]), origin="lower", extent=ext, cmap="inferno", norm=fov_norm, alpha=1.0, aspect="equal")
        a.set_title({"cmaes_expert": "CMA-ES expert", "cmaes_200": "CMA-ES expert (200 it.)", "diffusion": "Diffusion planner", "imitatetrans": "ImitateTrans", "mdn": "MDN"}[lab])
        a.set_xlabel("x")
        if c == 0:
            a.set_ylabel("y")
    cax = fig.add_subplot(gs[:, ncol])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("FOV time spent at cell (simulation steps)")
    fig.text(0.5, 0.985, f"Map {map_id} NAIP sensor-FOV time-spent heatmaps ({secs}s wall clock, {steps} timesteps)", ha="center", va="top", fontsize=14)

    gs2 = fig.add_gridspec(1, n + 1, left=0.06, right=0.94, top=top - 0.07, bottom=0.04 if ncol == 2 else 0.05, width_ratios=[1] * n + [0.05], wspace=0.28)
    im2 = None
    for i, lab in enumerate(planners):
        a = fig.add_subplot(gs2[0, i])
        a.imshow(gt, origin="lower", extent=ext, cmap="Greys", vmin=mn, vmax=mx, alpha=0.25, aspect="equal")
        t = traces[lab]
        a.plot(t["x"], t["y"], color="0.15", lw=0.9, alpha=0.95, zorder=2)
        im2 = a.imshow(np.ma.masked_where(pos[lab] < 2, pos[lab]), origin="lower", extent=ext, cmap="turbo", vmin=2, vmax=max(vmax_p, 3), alpha=1.0, aspect="equal", zorder=3)
        a.set_title({"cmaes_expert": "CMA-ES expert", "cmaes_200": "CMA-ES expert (200 it.)", "diffusion": "Diffusion planner", "imitatetrans": "ImitateTrans", "mdn": "MDN"}[lab], fontsize=10)
        a.set_xlabel("x", fontsize=9)
        if i == 0:
            a.set_ylabel("y", fontsize=9)
        a.tick_params(labelsize=8)
    cb2 = fig.colorbar(im2, cax=fig.add_subplot(gs2[0, n]))
    cb2.set_label("Revisits: time spent at location (simulation steps)", fontsize=9)
    fig.text(0.5, top - 0.045, f"Map {map_id} NAIP executed-position heatmaps ({secs}s wall clock, {steps} timesteps)", ha="center", va="top", fontsize=11)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# ------------------------------------------------------------------ tables
def table_vii(rows, root, names, horizon, path):
    grid = np.linspace(0, horizon, 1501)
    rec = []
    abs_auc, init_tr = {}, {}
    for r in rows:
        pass
    for lab in FULL_ORDER:
        sel = [r for r in rows if r["label"] == lab]
        if not sel:
            continue
        m = curve_matrix(rows, lab, "_t", "_v", grid).mean(0)
        hit = np.flatnonzero(m <= 0.40)
        t40 = f"{grid[hit[0]]:.1f}" if len(hit) else f">{horizon:g}"
        pm_rr = S.per_map(rows, "final_occ_rmse")[lab]
        pm_rp = S.per_map(rows, "total_replan_s")[lab]
        pm_auc = S.per_map(rows, "auc")[lab]
        rec.append({"Planner": LOOK[lab][0] if lab != "greedy" else "Greedy", "Wall-clock 40% (s)": t40,
                    "Final occupied RMSE (%)": round(100 * np.mean(list(pm_rr.values())), 2),
                    "Mean total replanning time (s)": "-" if lab == "lawnmower" else round(np.mean(list(pm_rp.values())), 3)})
    df = pd.DataFrame(rec)
    df.to_csv(path.with_suffix(".csv"), index=False)
    path.write_text(S.md(df))
    return df


def absolute_auc(root, stage, label, horizon, maps=None):
    """mean over maps of the AUC of the absolute occupied Tr(P) (as in the thesis tables), seeds averaged first"""
    per = {}
    for d in sorted((root / stage).glob(f"*_viz_{label}_m*_s*")):
        m = re.match(r".*_map_NAIP_(\d+)_viz_.+_m\d+_s\d+$", d.name)
        if not m or not (d / f"map_{m.group(1)}_summary.json").exists():
            continue
        mid = int(m.group(1))
        ov = np.loadtxt(d / f"map_{mid}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
        sm = json.loads((d / f"map_{mid}_summary.json").read_text())
        t = np.concatenate([[0.0], ov[:, 1]])
        v = np.concatenate([[sm["initial_occupied_variance"]], ov[:, 2]])
        th = np.append(t[t < horizon], horizon)
        per.setdefault(mid, []).append((float(S._trapz(np.interp(th, t, v), th)), sm["initial_occupied_variance"], float(np.interp(horizon, t, v))))
    return {k: np.mean(v, axis=0) for k, v in per.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "overnight")
    ap.add_argument("--horizon", type=float, default=150.0)
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "csv")
    ap.add_argument("--heatmap-seconds", type=float, default=300.0)
    args = ap.parse_args()
    out = args.root / "report" / "thesis_format"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((args.root / "chosen_settings.json").read_text())
    names = S.display_names(chosen)
    rows = S.load_stage(args.root, "B", args.horizon, True, args.csv_dir, chosen)
    present = {r["label"] for r in rows}

    fig14(rows, [l for l in FULL_ORDER if l in present], out / "fig14_occupied_region_performance.png", args.horizon)
    fig14(rows, [l for l in BASE_ORDER if l in present], out / "fig14_occupied_region_performance_five_planners.png", args.horizon)
    only200 = ["cmaes_200", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
    fig14(rows, [l for l in only200 if l in present], out / "fig14_occupied_region_performance_cmaes200_only.png", args.horizon, dashed_200=True)

    g_rows = S.load_stage(args.root, "G", 300.0, True, args.csv_dir, chosen)
    gl = {r["label"] for r in g_rows}
    if g_rows:
        gmaps = sorted({r["map"] for r in g_rows if all(any(q["map"] == r["map"] and q["label"] == l for q in g_rows) for l in BASE_ORDER)})
        g_rows = [r for r in g_rows if r["map"] in gmaps]
        print("300 s flights complete on maps", gmaps)
        fig15(g_rows, [l for l in FULL_ORDER if l in gl and l != "cmaes_200"], out / "fig15_gap_vs_cmaes_300s.png", 300.0)
        fig14(g_rows, [l for l in FULL_ORDER if l in gl and l != "cmaes_200"], out / "fig14_occupied_region_performance_300s.png", 300.0)
    fig15(rows, [l for l in FULL_ORDER if l in present], out / "fig15_gap_vs_cmaes_150s.png", args.horizon)
    try:
        fin = fig18(args.root, args.csv_dir, chosen, out / "fig18_cmaes_iterations_per_step.png", [41, 43, 45])
        print("fig 18 final occupied variance left (%) by iterations:", fin)
    except Exception as exc:
        print("fig 18 skipped:", exc)

    for stage, mid, tmax, tag, fname in (("G", 51, None, "fig16_map51_heatmaps_300s", "map 51"), ("D", 200, args.heatmap_seconds, "fig17_fourcorner_heatmaps", "map 200")):
        heatmap_figure(args.root, args.csv_dir, stage, mid, ["cmaes_expert", "diffusion", "imitatetrans"], out / f"{tag}.png", tmax, fname)
        heatmap_figure(args.root, args.csv_dir, stage, mid, ["cmaes_expert", "diffusion", "imitatetrans", "mdn"], out / f"{tag}_with_mdn.png", tmax, fname)

    # Table VII: normalized AUC is the mean over maps of the area under the fraction-remaining curve (in s); the thesis reports absolute Tr(P) AUC
    df = table_vii(rows, args.root, names, args.horizon, out / "table_vii_naip_heldout.md")
    absrows = []
    for lab in FULL_ORDER:
        a = absolute_auc(args.root, "B", lab, args.horizon, None)
        a = {k: v for k, v in a.items() if k != 51 or True}
        if not a:
            continue
        held = [k for k in a if k in {r["map"] for r in rows}]
        absrows.append({"Planner": LOOK[lab][0] if lab != "greedy" else "Greedy", "Occupied Tr(P)-AUC (absolute)": round(float(np.mean([a[k][0] for k in held])), 2)})
    ab = pd.DataFrame(absrows)
    full = df.merge(ab, on="Planner")
    full.to_csv(out / "table_vii_naip_heldout.csv", index=False)
    (out / "table_vii_naip_heldout.md").write_text(S.md(full))
    print(S.md(full))

    # Tables V and VI: single maps
    t56 = []
    for stage, mid, hz, ttl in (("B", 51, args.horizon, "Held-out map 51 (150 s)"), ("D", 200, args.heatmap_seconds, "Four-corner map 200, start (50,50) (300 s)")):
        for lab in FULL_ORDER:
            a = absolute_auc(args.root, stage, lab, hz)
            if mid in a:
                auc, tr0, trf = a[mid]
                t56.append({"Scenario": ttl, "Planner": LOOK[lab][0] if lab != "greedy" else "Greedy", "Tr(P)_0": round(tr0, 3), "Tr(P)_final": round(trf, 3), "Occupied-Tr(P) AUC": round(auc, 1)})
    d56 = pd.DataFrame(t56)
    d56.to_csv(out / "table_v_vi_single_maps.csv", index=False)
    (out / "table_v_vi_single_maps.md").write_text(S.md(d56))
    print(S.md(d56))
    print("written to", out)


if __name__ == "__main__":
    main()
