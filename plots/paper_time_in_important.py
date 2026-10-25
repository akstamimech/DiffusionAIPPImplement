"""
Paper-style version of the "time spent in important regions" figure (bars + cumulative share), from finished corner-map-experiment flights.

    python plots/paper_time_in_important.py --map-id 202 --tag strips600
    python plots/paper_time_in_important.py --map-id 59 --tag naip600 --width 7.1

Writes <stem>.pdf (vector, fonts embedded) and <stem>.png (300 dpi) next to the experiment's other outputs. Planners are told apart by colour,
line style and bar hatch, so the figure survives greyscale printing and colour-vision deficiency.
"""
# --- repo root on sys.path (this file lives in a sub-package) ---
import sys as _sys
from pathlib import Path as _Path
_ROOT = _Path(__file__).resolve().parents[1]
if str(_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_ROOT))
# ---
import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from analysis.corner_map_experiment import PLANNERS, analyse, uniform_reference
from analysis.run_map51_planner_heatmaps import load_grid

ROOT = Path(__file__).resolve().parents[1]
STYLE = {   # colour (Okabe-Ito), line style, bar hatch: three redundant encodings of the planner
    "cmaes": ("#0072B2", "-", ""),
    "diffusion": ("#D55E00", (0, (5, 1.6)), "////"),
    "imitation": ("#009E73", (0, (3, 1.2, 1, 1.2)), "\\\\\\\\"),
    "mdn": ("#CC79A7", (0, (1, 1.4)), "...."),
}
SHORT = {"cmaes": "CMA-ES", "diffusion": "Diffusion", "imitation": "ImitateTrans", "mdn": "MDN"}


def set_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
        "hatch.linewidth": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map-id", type=int, required=True)
    ap.add_argument("--tag", required=True, help="RUN_OUTPUT_TAG of the finished experiment")
    ap.add_argument("--maptype", default="NAIP")
    ap.add_argument("--threshold", type=float, default=0.3)
    ap.add_argument("--width", type=float, default=7.1, help="figure width in inches (7.1 = two columns, 3.4 = one column)")
    ap.add_argument("--out", type=Path, default=None, help="output stem (default: next to the experiment's outputs)")
    args = ap.parse_args()

    set_style()
    _, xs_all, ys_all, grid = load_grid(args.map_id, args.maptype)
    xs, ys, truth = xs_all[::2], ys_all[::2], grid[::2, ::2]
    important = truth <= args.threshold
    runs = [analyse(p, args, xs, ys, important) for p in PLANNERS]                 # (heat, trace, row, in_view)
    reference = 100 * float(np.mean([uniform_reference(trace, xs, ys, important) for _, trace, _, _ in runs]))

    order = sorted(range(len(PLANNERS)), key=lambda i: runs[i][2]["steps_with_important_in_view_pct"], reverse=True)
    fig, (ax_bar, ax_run) = plt.subplots(1, 2, figsize=(args.width, args.width * 0.37), gridspec_kw={"width_ratios": [1, 1.55]}, constrained_layout=True)

    # (a) final share, one bar per planner
    top = max(runs[i][2]["steps_with_important_in_view_pct"] for i in order)
    for pos, i in enumerate(order):
        key, row = PLANNERS[i]["key"], runs[i][2]
        colour, _, hatch = STYLE[key]
        value = row["steps_with_important_in_view_pct"]
        ax_bar.barh(pos, value, height=0.62, facecolor=colour, edgecolor="white", linewidth=0, hatch=hatch)
        ax_bar.text(value + 1.0, pos, f"{value:.0f}", va="center", ha="left", fontsize=8, zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    ax_bar.axvline(reference, color="0.35", linewidth=0.8, linestyle=(0, (6, 3)), zorder=0)
    ax_bar.set_yticks(range(len(order)), [f"{SHORT[PLANNERS[i]['key']]}\n($n$ = {runs[i][2]['steps']})" for i in order])
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, np.ceil((max(top, reference) + 6) / 10) * 10)
    ax_bar.set_xlabel("Time with an important region in view (%)")
    ax_bar.tick_params(axis="y", length=0)

    # (b) share of the flight so far
    for i in range(len(PLANNERS)):
        key, in_view = PLANNERS[i]["key"], runs[i][3]
        colour, linestyle, _ = STYLE[key]
        ax_run.plot(np.arange(1, len(in_view) + 1), 100 * np.cumsum(in_view) / np.arange(1, len(in_view) + 1), color=colour, linestyle=linestyle, linewidth=1.15)
    ax_run.axhline(reference, color="0.35", linewidth=0.8, linestyle=(0, (6, 3)), zorder=0)
    ax_run.set_xlabel("Step $k$ (2 m per step)")
    ax_run.set_ylabel("Cumulative share of flight (%)")
    ax_run.set_xlim(0, None)
    ax_run.set_ylim(0, ax_bar.get_xlim()[1])
    ax_run.grid(axis="y", color="0.85", linewidth=0.4)
    ax_run.set_axisbelow(True)

    for ax, tag in ((ax_bar, "(a)"), (ax_run, "(b)")):
        ax.text(0.0, 1.03, tag, transform=ax.transAxes, fontweight="bold", fontsize=9, va="bottom", ha="left")

    handles = [Line2D([0], [0], color=STYLE[PLANNERS[i]["key"]][0], linestyle=STYLE[PLANNERS[i]["key"]][1], linewidth=1.3) for i in order]
    labels = [SHORT[PLANNERS[i]["key"]] for i in order]
    handles.append(Line2D([0], [0], color="0.35", linewidth=0.8, linestyle=(0, (6, 3))))
    labels.append(f"uniformly random position ({reference:.0f}%)")
    fig.legend(handles, labels, loc="outside upper center", ncol=5, frameon=False, handlelength=2.6, columnspacing=1.4)

    stem = args.out or ROOT / "Vizualization" / f"corner_map_{args.map_id}" / f"map_{args.map_id}_{args.tag}_time_in_important_paper"
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"))
    plt.close(fig)
    print(f"wrote {stem.with_suffix('.pdf')}\nwrote {stem.with_suffix('.png')}")


if __name__ == "__main__":
    main()
