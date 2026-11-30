"""
Paper-sized versions of the main result figures (IEEE RA-L: column 3.5 in, text width 7.16 in, 8 pt text).

    python analysis/ral_figures.py --root results/overnight

Writes <root>/report/thesis_format/ral_* as PDF (vector, for LaTeX) and PNG (300 dpi, for previews):
  curves_2col[_cmaes200]      occupied variance and occupied RMSE left over clock time, side by side, full text width
  curves_1col[_cmaes200]      the same stacked, one column wide
  gap_1col                    occupied variance gap to the CMA-ES expert over a 300 s flight, one column wide
  heatmaps_2col               FOV time-spent heatmaps with the flown path on top, held-out map 51 and the four-corner map, full text width
  heatmaps_1col               the same for diffusion, ImitateTrans and CMA-ES only, one column wide

Data and conventions are those of thesis_format_figures.py: curves are normalized per flight, seeds averaged within a map, mean over maps with
the standard deviation over maps shaded; heatmaps are single flights (noise seed 1) of 300 s.
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402
import thesis_format_figures as T                                         # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COL, TEXT = 3.5, 7.16
plt.rcdefaults()
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "mathtext.fontset": "stix",
                     "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                     "lines.linewidth": 1.2, "legend.handlelength": 2.2, "legend.columnspacing": 1.2, "pdf.fonttype": 42, "savefig.dpi": 300})
NAMES = {"cmaes_expert": "CMA-ES expert", "cmaes_200": "CMA-ES expert (200 it.)", "diffusion": "MAD-AIPP", "imitatetrans": "ImitateTrans", "mdn": "MDN"}


def pct(v, _):
    return f"{v:.0f}%"


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    plt.close(fig)


def light_grid(ax):
    ax.grid(True, alpha=0.25, lw=0.4)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------ occupied variance and RMSE curves
def curves(rows, order, stem, horizon, layout, dashed_200=False, rename=None):
    grid = np.linspace(0, horizon, 301)
    if layout == "2col":
        fig, axes = plt.subplots(1, 2, figsize=(TEXT, 2.25), constrained_layout=True)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(COL, 3.9), sharex=True, constrained_layout=True)
    for ax, key, ylab in zip(axes, ("_v", "_rr"), ("Occupied variance left", "Occupied RMSE left")):
        lows, highs = [], []
        for lab in order:
            m = T.curve_matrix(rows, lab, "_t", key, grid)
            if m is None:
                continue
            name, col, ls = T.LOOK[lab]
            name = (rename or {}).get(lab, name)
            if dashed_200 and lab == "cmaes_200":
                ls = "--"
            mu, sd = 100 * m.mean(0), 100 * m.std(0)
            ax.plot(grid, mu, color=col, ls=ls, lw=1.3, label=name, zorder=3)
            ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.10, lw=0)
            lows.append(np.min(mu - sd))
            highs.append(np.max(mu + sd))
        lo = 5 * np.floor(min(lows) / 5)
        ax.set_ylim(lo, min(max(100.0, max(highs)), 103))
        ax.set_xlim(0, horizon)
        ax.set_ylabel(ylab)
        ax.yaxis.set_major_formatter(FuncFormatter(pct))
        ax.yaxis.set_major_locator(MultipleLocator(10))
        light_grid(ax)
        if layout == "2col" or ax is axes[-1]:
            ax.set_xlabel("Clock time (s)")
    axes[0].axhline(40, color="0.35", ls=":", lw=1.0, zorder=1)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=len(l) if layout == "2col" else 3, frameon=False)
    save(fig, stem)


# ------------------------------------------------------------------ gap to the expert
def gap(rows, order, stem, horizon, ref="cmaes_expert"):
    grid = np.linspace(0, horizon, 301)
    base = 100 * T.curve_matrix(rows, ref, "_t", "_v", grid).mean(0)
    fig, ax = plt.subplots(figsize=(COL, 2.45), constrained_layout=True)
    ax.axhline(0, color="tab:blue", ls="--", lw=1.4, label="CMA-ES expert", zorder=2)
    ext = []
    for lab in [l for l in order if l != ref]:
        m = T.curve_matrix(rows, lab, "_t", "_v", grid)
        if m is None:
            continue
        name, col, _ = T.LOOK[lab]
        g = gaussian_filter1d(100 * m.mean(0) - base, 3)
        ax.plot(grid, g, color=col, lw=1.3, label=name, zorder=3)
        ax.fill_between(grid, 0, g, color=col, alpha=0.08, lw=0)
        i = int(np.argmax(np.abs(g)))
        ext.append((grid[i], g[i], col))
    lim = max(abs(e[1]) for e in ext)
    for x, v, col in ext:
        ax.plot([x, x], [0, v], color=col, ls=":", lw=1.0)
        ax.text(x, v + (0.03 if v > 0 else -0.03) * lim, f"{v:+.1f}", color=col, ha="center", va="bottom" if v > 0 else "top", fontsize=7, fontweight="bold",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.6), zorder=6)
    ax.set_ylim(min(0, min(e[1] for e in ext)) - 0.16 * lim, max(0, max(e[1] for e in ext)) + 0.16 * lim)
    ax.set_xlim(0, horizon)
    ax.set_xlabel("Clock time (s)")
    ax.set_ylabel("Occupied variance gap to CMA-ES (pp)")
    light_grid(ax)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False)
    save(fig, stem)


# ------------------------------------------------------------------ compact heatmaps: FOV time spent with the flown path on top
def heatmaps(root, csv_dir, specs, planners, stem, width, override=None):
    """override: {(map_id, label): (stage, seed)} to show another flight for one panel"""
    xs = np.arange(0, 101, 2.0)
    ext = [0, 100, 0, 100]
    data = []
    for stage, mid, tmax, rowname in specs:
        _, gt = T.truth_map(mid, csv_dir)
        tr = {}
        for lab in planners:
            st, sd = (override or {}).get((mid, lab), (stage, 1))
            d = T.find_flight(root, st, mid, lab, sd)
            tr[lab] = T.load_trace(d, mid, tmax)
        data.append((rowname, gt, tr, {l: T.fov_heat(t, xs) for l, t in tr.items()}))
    allpos = np.concatenate([h[h > 0] for _, _, _, hs in data for h in hs.values()])
    norm = PowerNorm(gamma=0.6, vmin=1, vmax=float(np.percentile(allpos, 99.5)), clip=True)
    ncol, nrow = 1 + len(planners), len(data)
    panel = (width - 0.55) / ncol
    fig = plt.figure(figsize=(width, panel * nrow + 0.32))
    narrow = width < 5
    short = {"cmaes_expert": "CMA-ES", "cmaes_200": "CMA-ES (200 it.)", "diffusion": "MAD-AIPP", "imitatetrans": "ImitateTrans", "mdn": "MDN"}
    gs = fig.add_gridspec(nrow, ncol + 1, width_ratios=[1] * ncol + [0.07], left=0.035 * TEXT / width, right=0.86 if narrow else 0.93,
                          top=1 - 0.2 / (panel * nrow + 0.32),
                          bottom=0.02, wspace=0.05, hspace=0.06)
    im = None
    for r, (rowname, gt, tr, fov) in enumerate(data):
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(gt, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1, aspect="equal")
        ax.imshow(np.ma.masked_where(gt > T.THR, gt), origin="lower", extent=ext, cmap="viridis", vmin=0, vmax=T.THR, alpha=0.75, aspect="equal")
        ax.contour(xs, xs, gt, levels=[T.THR], colors=["tab:red"], linewidths=0.6)
        ax.set_ylabel(rowname)
        if r == 0:
            ax.set_title("Ground truth" if narrow else f"Ground truth (NDVI $\\leq$ {T.THR:g})", fontsize=7 if narrow else 8)
        for c, lab in enumerate(planners, start=1):
            a = fig.add_subplot(gs[r, c])
            a.imshow(gt, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=1, alpha=0.25, aspect="equal")
            im = a.imshow(np.ma.masked_where(fov[lab] <= 0, fov[lab]), origin="lower", extent=ext, cmap="inferno", norm=norm, aspect="equal")
            a.contour(xs, xs, gt, levels=[T.THR], colors=["#3fd0ff"], linewidths=0.5)
            t = tr[lab]
            a.plot(t["x"], t["y"], color="white", lw=0.45, alpha=0.85, zorder=4)
            a.plot(t["x"][0], t["y"][0], marker="o", ms=2.2, color="#3fd0ff", mec="white", mew=0.3, zorder=5)
            if r == 0:
                a.set_title(short[lab] if narrow else NAMES[lab], fontsize=7 if narrow else 8)
            for s in (a, ax):
                s.set_xticks([])
                s.set_yticks([])
    cax = fig.add_subplot(gs[:, ncol])
    cb = fig.colorbar(im, cax=cax)
    cb.set_ticks([t for t in (1, 10, 20, 40, 60, 80, 100) if t <= norm.vmax])
    cb.set_label("FOV time spent (steps)", fontsize=7 if narrow else 8)
    cb.ax.tick_params(labelsize=6.5)
    save(fig, stem)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "overnight")
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "csv")
    args = ap.parse_args()
    out = args.root / "report" / "thesis_format"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((args.root / "chosen_settings.json").read_text())
    rows_b = S.load_stage(args.root, "B", 150.0, True, args.csv_dir, chosen)
    rows_g = S.load_stage(args.root, "G", 300.0, True, args.csv_dir, chosen)

    with5 = ["cmaes_expert", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
    with200 = ["cmaes_200", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
    for layout in ("2col", "1col"):
        curves(rows_b, with5, out / f"ral_curves_{layout}", 150.0, layout)
        curves(rows_b, with200, out / f"ral_curves_{layout}_cmaes200", 150.0, layout, dashed_200=True)
        both = ["cmaes_expert", "cmaes_200", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
        curves(rows_b, both, out / f"ral_curves_{layout}_both_experts", 150.0, layout, rename={"cmaes_expert": "CMA-ES (5 it.)", "greedy": "Greedy"})
    if rows_g:
        gap(rows_g, with5, out / "ral_gap_1col", 300.0)

    specs = [("G", 51, None, "Held-out map 51"), ("D", 200, 300.0, "Four-corner map")]
    heatmaps(args.root, args.csv_dir, specs, ["cmaes_expert", "diffusion", "imitatetrans", "mdn"], out / "ral_heatmaps_2col", TEXT)
    heatmaps(args.root, args.csv_dir, specs, ["cmaes_expert", "diffusion", "imitatetrans"], out / "ral_heatmaps_1col", COL)
    print("written to", out)


if __name__ == "__main__":
    main()
