"""
Where does each planner look? Fly CMA-ES, diffusion, ImitateTrans and the MDN on the synthetic four-corner map (maps/make_corner_map.py),
in parallel, and draw each planner's sensor-footprint (FOV) heatmap over the map.

    python analysis/corner_map_experiment.py                      # 300 s wall clock each, start (50, 50), all four at once
    python analysis/corner_map_experiment.py --skip-run           # redraw the figure and table from the existing flights
    python analysis/corner_map_experiment.py --wallclock 20 --tag smoke20      # quick pipeline check

Each flight is a separate process limited to ONE math thread (OMP / MKL / OpenBLAS / NumExpr, which also fixes torch), so four planners use
four busy threads and nothing is oversubscribed. The script checks the machine is idle first and counts the planner processes during the run.

Heatmap value: the fraction of a planner's own steps in which a cell was inside the camera footprint (half-width altitude * tan(30 deg), the same
rule as aipp/sensor_model.py), on the simulator's 2 m grid. The start pose (trajectory row 0) is never measured, so it is not counted.
"Time in important regions" (column steps_with_important_in_view_pct, in the panel titles): the share of a planner's steps in which at least one
important cell (NDVI < 0.3) was inside the camera footprint. One step is one 2 m move, so steps are flight time (2/3 s each at 3 m/s).
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
import csv
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, PowerNorm
from scipy import ndimage
from scipy.ndimage import maximum_filter

from analysis.run_map51_planner_heatmaps import load_grid, read_metrics_trace, read_trace, save_heatmap_csv
from functions import fov_lateral_radius

ROOT = Path(__file__).resolve().parents[1]
VIZ_DIR = ROOT / "Vizualization"

PLANNERS = [
    {"key": "cmaes", "label": "CMA-ES (expert)", "script": "planners/cmaes/run.py", "prefix": "classic", "env": {}},
    {"key": "diffusion", "label": "Diffusion", "script": "planners/diffusion/run.py", "prefix": "diffusion", "env": {"RUN_SEED": "1"}},
    {"key": "imitation", "label": "ImitateTrans", "script": "planners/imitatetrans/run.py", "prefix": "imitate_trans", "env": {}},
    {"key": "mdn", "label": "MDN (sampled)", "script": "planners/mdn/run.py", "prefix": "mdn", "env": {"MDN_SELECT": "sample", "RUN_SEED": "1"}},
]
# Optional pinning (--pin) for a quiet machine. 12th-gen i7-1255U (12 logical cores): logical CPUs 0-3 are the two fast cores (2 threads each),
# 4-11 are slow cores (measured: 2x slower on this workload). The planners that compute at replan time (CMA-ES ~9 s, diffusion ~0.3 s) get a
# fast core each, with the sibling hyperthread left idle; the two single-pass networks (~0.03 s per replan) go on slow cores.
PIN = {"cmaes": [0], "diffusion": [2], "imitation": [4], "mdn": [5]}
ONE_THREAD = {k: "1" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")}
CORNERS = {"lower-left": (False, False), "lower-right": (True, False), "upper-left": (False, True), "upper-right": (True, True)}   # (right, upper)


def run_dir(planner, args):
    return VIZ_DIR / f"{planner['prefix']}_map_{args.maptype}_{args.map_id}_viz_{args.tag}"


def run_all(args):
    load = psutil.cpu_percent(interval=2.0)
    cores = psutil.cpu_count()
    print(f"machine: {cores} logical cores, CPU load before start {load:.0f}%; {len(PLANNERS)} planner processes x 1 thread each")
    if load > args.max_load and not args.ignore_load:
        raise SystemExit(f"CPU load is {load:.0f}% (> {args.max_load:g}%): something else is running, which would distort a wall-clock-limited run. "
                         f"Stop it or pass --ignore-load.")
    procs = {}
    for p in PLANNERS:
        out = run_dir(p, args)
        out.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.update(ONE_THREAD)
        env.update({
            "SELECTED_MAP": str(args.map_id), "MAPTYPE": args.maptype, "WALLCLOCK_SECONDS": str(args.wallclock), "TIMEALLOTED": str(args.timealloted),
            "START_X": str(args.start[0]), "START_Y": str(args.start[1]), "ENFORCE_MIN_STEP_TIME": "0" if args.no_pacing else "1", "SKIP_VIZ": "1",
            "RUN_OUTPUT_TAG": args.tag, "PYTHONUNBUFFERED": "1",
        })
        env.update(p["env"])
        log = (out / f"map_{args.map_id}_{p['key']}_stdout.log").open("w", encoding="utf-8")
        procs[p["key"]] = (subprocess.Popen([sys.executable, "-u", str(ROOT / p["script"])], cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT), log)
        pinned = ""
        if args.pin and psutil.cpu_count() == 12:
            psutil.Process(procs[p["key"]][0].pid).cpu_affinity(PIN[p["key"]])
            pinned = f" on logical CPU {PIN[p['key']][0]}"
        print(f"started {p['key']}: {p['script']}{pinned}")
    time.sleep(min(25.0, args.wallclock / 2))
    mine = [q for q in psutil.process_iter(["cmdline"]) if q.info["cmdline"] and any("planners" in c and c.endswith("run.py") for c in q.info["cmdline"])]
    print(f"mid-run check: {len(mine)} planner processes alive, system CPU {psutil.cpu_percent(interval=1.0):.0f}%")
    failed = []
    for key, (proc, log) in procs.items():
        code = proc.wait()
        log.close()
        print(f"{key} finished with exit code {code}")
        if code != 0:
            failed.append(key)
    if failed:
        raise SystemExit(f"flights failed: {failed}; see the stdout logs in {VIZ_DIR}")


def footprint(x, y, z, xs, ys):
    r = fov_lateral_radius(float(z), 60.0)
    return (ys >= y - r) & (ys <= y + r), (xs >= x - r) & (xs <= x + r)


def analyse(planner, args, xs, ys, important):
    out = run_dir(planner, args)
    _, trace = read_trace(out, args.map_id)
    _, metrics = read_metrics_trace(out, args.map_id)
    measured = trace[1:]                                           # row 0 is the start pose: nothing was measured there
    heat = np.zeros((len(ys), len(xs)))
    first_important = None
    steps_with_important = 0
    in_view = np.zeros(len(measured), dtype=bool)
    for i, row in enumerate(measured):
        ym, xm = footprint(row["x"], row["y"], row["z"], xs, ys)
        block = np.ix_(ym, xm)
        heat[block] += 1.0
        if important[block].any():
            in_view[i] = True
            steps_with_important += 1
            if first_important is None:
                first_important = (i + 1, float(row["wall_time_seconds"]))
    steps = len(measured)
    log = (out / f"map_{args.map_id}_{planner['key']}_stdout.log").read_text(encoding="utf-8", errors="ignore")
    replans = [float(v) for v in re.findall(r"Replanning time: ([0-9.]+) seconds", log)]
    X, Y = np.meshgrid(xs, ys)
    flat = np.sort(heat.ravel())[::-1]
    row = {
        "planner": planner["label"], "steps": steps, "wall_seconds": float(trace["wall_time_seconds"][-1]),
        "field_covered_pct": 100 * float((heat > 0).mean()),
        "important_area_pct": 100 * float(important.mean()),
        "footprint_on_important_pct": 100 * float(heat[important].sum() / max(heat.sum(), 1e-9)),      # share of all (cell, step) observations that fall on important cells
        "drone_over_important_pct": 100 * float(np.mean([important[int(np.clip(round(y / (ys[1] - ys[0])), 0, len(ys) - 1)),
                                                                    int(np.clip(round(x / (xs[1] - xs[0])), 0, len(xs) - 1))]
                                                         for x, y in zip(measured["x"], measured["y"])])),
        "time_in_busiest_10pct_cells_pct": 100 * float(flat[:max(len(flat) // 10, 1)].sum() / max(flat.sum(), 1e-9)),
        "replans": len(replans), "mean_replan_seconds": float(np.mean(replans)) if replans else float("nan"),
        "important_cells_seen_pct": 100 * float(((heat > 0) & important).sum() / important.sum()),
        "steps_with_important_in_view_pct": 100 * steps_with_important / max(steps, 1),
        "first_important_in_view_step": first_important[0] if first_important else "never",
        "first_important_in_view_wall_s": round(first_important[1], 1) if first_important else "never",
        "final_occupied_rmse": float(metrics["occupied_rmse"][-1]), "final_global_variance": float(metrics["global_variance"][-1]),
    }
    for name, (right, upper) in CORNERS.items():
        quadrant = ((X >= 50) == right) & ((Y >= 50) == upper) & important
        row[f"seen_{name}_pct"] = 100 * float(((heat > 0) & quadrant).sum() / quadrant.sum())
    return heat, trace, row, in_view


def uniform_reference(trace, xs, ys, important, lo=4.0, hi=96.0):
    """Share of time a planner would have an important cell in view if, at its own altitudes, it sat at uniformly random positions of the field."""
    inside = np.ix_((ys >= lo) & (ys <= hi), (xs >= lo) & (xs <= hi))
    altitudes = np.round(np.asarray(trace["z"][1:], dtype=float) * 2) / 2
    values, counts = np.unique(altitudes, return_counts=True)
    shares = []
    for z in values:
        k = int(fov_lateral_radius(float(z), 60.0) // (xs[1] - xs[0]))
        shares.append(maximum_filter(important.astype(float), size=2 * k + 1, mode="constant")[inside].mean())
    return float(np.average(shares, weights=counts))


def make_ranking_figure(args, rows, flags, references, path):
    colors = {"cmaes": "#0072B2", "diffusion": "#D55E00", "imitation": "#009E73", "mdn": "#CC79A7"}
    fig, (ax_bar, ax_run) = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1.5]})
    order = sorted(range(len(PLANNERS)), key=lambda i: rows[i]["steps_with_important_in_view_pct"])
    for pos, i in enumerate(order):
        p, r = PLANNERS[i], rows[i]
        value = r["steps_with_important_in_view_pct"]
        ax_bar.barh(pos, value, color=colors[p["key"]], height=0.62)
        ax_bar.text(value + 1, pos, f"{value:.0f}%", va="center", fontsize=12, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    ax_bar.set_yticks(range(len(order)), [PLANNERS[i]["label"] for i in order], fontsize=11)
    reference = 100 * float(np.mean(references))
    ax_bar.axvline(reference, color="#555555", linestyle="--", linewidth=1.3, label=f"flying at uniformly random positions: {reference:.0f}%")
    ax_bar.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=9)
    ax_bar.set_xlim(0, max(60, reference + 25)); ax_bar.set_xlabel("share of the flight with an important cell in the camera footprint (%)")
    ax_bar.set_title("Time spent in important regions", fontsize=12)
    for side in ("top", "right"):
        ax_bar.spines[side].set_visible(False)
    for i, flag in enumerate(flags):
        p, r = PLANNERS[i], rows[i]
        running = 100 * np.cumsum(flag) / np.arange(1, len(flag) + 1)
        ax_run.plot(np.arange(1, len(flag) + 1), running, color=colors[p["key"]], linewidth=2.2, label=f"{p['label']}  ({r['steps_with_important_in_view_pct']:.0f}%)")
    ax_run.axhline(reference, color="#555555", linestyle="--", linewidth=1.3, label="uniformly random positions")
    ax_run.set_xlabel("step (2 m each)"); ax_run.set_ylabel("share of the flight so far (%)"); ax_run.set_ylim(0, 100)
    ax_run.set_title("... and how it builds up over the flight", fontsize=12)
    ax_run.legend(loc="lower right", frameon=False)
    for side in ("top", "right"):
        ax_run.spines[side].set_visible(False)
    fig.suptitle(f"{args.map_name[0].upper() + args.map_name[1:]}, {args.wallclock:g} s wall clock each: time with an important region (NDVI < 0.3) in view", fontsize=12)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def make_figure(args, rows, heats, traces, xs, ys, truth, important, path):
    fig, axes = plt.subplots(1, 1 + len(PLANNERS), figsize=(4.4 * (1 + len(PLANNERS)), 5.0), constrained_layout=True)
    extent = (xs[0] - 1, xs[-1] + 1, ys[0] - 1, ys[-1] + 1)
    vmax = max(max(h.max() / max(r["steps"], 1) for h, r in zip(heats, rows)), 1e-9)

    # Light map and viridis (dark purple = rarely in view, yellow = most of the flight) on a square-root scale shared by all panels, with faint paths:
    # an evenly spread planner shows as a uniform teal field, one that dwells shows as a yellow blob with dark surroundings.
    outline = "#d62728"
    heat_cmap = plt.cm.viridis
    norm = PowerNorm(gamma=0.5, vmin=0.0, vmax=vmax)

    def background(ax):
        if args.ndvi_background:                   # a real map: the NDVI itself (red = low) under the contour of the important region
            ax.imshow(truth, origin="lower", extent=extent, cmap="RdYlGn", vmin=0.0, vmax=0.7, interpolation="nearest")
        else:
            ax.imshow(important, origin="lower", extent=extent, cmap=ListedColormap(["#f4f4f4", "#ffd0d0"]), vmin=0, vmax=1, interpolation="nearest")
        smooth = ndimage.gaussian_filter(important.astype(float), 0.7) if args.ndvi_background else important.astype(float)
        ax.contour(xs, ys, smooth, levels=[0.5], colors="white", linewidths=3.4)                       # white halo so the line shows on every colour
        ax.contour(xs, ys, smooth, levels=[0.5], colors=outline, linewidths=1.6)
        ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.set_aspect("equal")
        ax.set_xlabel("x (m)")

    background(axes[0])
    axes[0].set_title(f"Map {args.map_id}: NDVI, important region\n(NDVI < 0.3) contoured in red" if args.ndvi_background else
                      f"Map {args.map_id}: important cells\n(NDVI < 0.3) in red", fontsize=10)
    axes[0].set_ylabel("y (m)")
    axes[0].plot(*args.start, marker="*", color="white", markeredgecolor="black", markersize=13, linestyle="none")
    image = None
    for ax, p, r, heat, trace in zip(axes[1:], PLANNERS, rows, heats, traces):
        background(ax)
        frac = heat / max(r["steps"], 1)
        image = ax.imshow(np.ma.masked_where(frac <= 0, frac), origin="lower", extent=extent, cmap=heat_cmap, norm=norm, alpha=1.0, interpolation="nearest")
        ax.plot(trace["x"], trace["y"], color="white", linewidth=0.4, alpha=0.18)
        ax.plot(*args.start, marker="*", color="white", markeredgecolor="black", markersize=13, linestyle="none")
        ax.plot(trace["x"][-1], trace["y"][-1], marker="s", color="lime", markeredgecolor="black", markersize=7, linestyle="none")
        ax.set_title(f"{p['label']}: {r['steps']} steps\n{r['steps_with_important_in_view_pct']:.0f}% of time in important regions\n"
                     f"field covered: {r['field_covered_pct']:.0f}%\nbusiest 10% of cells: {r['time_in_busiest_10pct_cells_pct']:.0f}% of the time", fontsize=9.5)
    ticks = [t for t in (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5) if t <= vmax]
    fig.colorbar(image, ax=axes[1:], shrink=0.8, ticks=ticks, label="fraction of the planner's steps\nwith the cell in view (square-root scale)")
    fig.suptitle(f"Camera footprint over the {args.map_name}, {args.wallclock:g} s wall clock each, start {tuple(args.start)} (star), end (green square)", fontsize=11)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-id", type=int, default=200)
    ap.add_argument("--maptype", default="NAIP")
    ap.add_argument("--map-name", default="four-corner map", help="how the map is called in figure titles")
    ap.add_argument("--ndvi-background", action="store_true", help="real map: show the NDVI under the contour of the important region (default: the important cells filled)")
    ap.add_argument("--wallclock", type=float, default=300.0)
    ap.add_argument("--timealloted", type=int, default=4000)
    ap.add_argument("--no-pacing", action="store_true", help="do not pad steps to 2/3 s (ENFORCE_MIN_STEP_TIME=0): the wall clock then measures compute only, "
                    "and a flight ends at --wallclock seconds or --timealloted steps, whichever comes first")
    ap.add_argument("--start", type=float, nargs=2, default=(50.0, 50.0))
    ap.add_argument("--tag", default="corners_start5050")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--max-load", type=float, default=35.0, help="refuse to start when the CPU is busier than this (percent)")
    ap.add_argument("--ignore-load", action="store_true")
    ap.add_argument("--skip-run", action="store_true", help="redraw from existing flights")
    ap.add_argument("--pin", action="store_true", help="pin each planner to its own core (PIN table). Off by default: with OneDrive and other apps busy on "
                    "the fast cores, pinning made CMA-ES slower (replan 24 s vs 16 s unpinned vs 12 s alone), so the OS decides")
    args = ap.parse_args()

    if not args.skip_run:
        run_all(args)

    _, xs_all, ys_all, grid = load_grid(args.map_id, args.maptype)
    xs, ys, truth = xs_all[::2], ys_all[::2], grid[::2, ::2]               # the simulator's 2 m cells
    important = truth <= args.threshold
    heats, traces, rows, flags = [], [], [], []
    for p in PLANNERS:
        heat, trace, row, in_view = analyse(p, args, xs, ys, important)
        heats.append(heat); traces.append(trace); rows.append(row); flags.append(in_view)
    out_dir = VIZ_DIR / f"corner_map_{args.map_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    for p, heat in zip(PLANNERS, heats):
        save_heatmap_csv(out_dir / f"map_{args.map_id}_{args.tag}_{p['key']}_fov_heatmap.csv", xs, ys, heat)
    summary = out_dir / f"map_{args.map_id}_{args.tag}_summary.csv"
    with summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    figure = out_dir / f"map_{args.map_id}_{args.tag}_fov_heatmaps.png"
    make_figure(args, rows, heats, traces, xs, ys, truth, important, figure)
    ranking = out_dir / f"map_{args.map_id}_{args.tag}_time_in_important.png"
    references = [uniform_reference(t, xs, ys, important) for t in traces]
    make_ranking_figure(args, rows, flags, references, ranking)
    print(f"\nfigure : {figure}\nranking: {ranking}\nsummary: {summary}\n")
    for r in rows:
        print(f"{r['planner']:<16} steps {r['steps']:>4} in {r['wall_seconds']:>5.0f}s | replans {r['replans']:>2} (mean {r['mean_replan_seconds']:.2f}s) | "
              f"important seen {r['important_cells_seen_pct']:>5.1f}% | corners " +
              " ".join(f"{abbr}={r[f'seen_{k}_pct']:.0f}" for abbr, k in zip(("LL", "LR", "UL", "UR"), CORNERS)) +
              f" | first in view: step {r['first_important_in_view_step']} | steps with important in view {r['steps_with_important_in_view_pct']:.0f}%")


if __name__ == "__main__":
    main()
