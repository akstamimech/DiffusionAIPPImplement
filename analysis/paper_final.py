"""
Final paper figures and tables from results/paper2 (see merge_paper_results.py for where each planner's flights come from).

    python analysis/paper_final.py

Writes results/paper2/report/:
  curves_1col / curves_2col                 occupied variance and RMSE over clock time, 150 s, 12 held-out maps
  fig14_thesis_format.png                   the same in the thesis layout
  main_table                                AUC, share of flights reaching 40% remaining, final RMSE, median replanning time, paired tests
  main_table_same_machine                   the same with the 5900X run of the 200-iteration expert
  heatmaps_2col / heatmaps_1col             300 s FOV time-spent heatmaps with the flown path, held-out map 51 and the four-corner map
  fig16 / fig17 ..._thesis_format.png       the heatmaps in the thesis layout
  map51_mad_aipp_seeds.png                  MAD-AIPP on map 51 with four sampling seeds (same sensor noise)
  behaviour_table                           important cells observed and the belief-directed score, 300 s, 12 held-out maps and the four-corner map

Belief-directed score of a flight: at every replan the masked variance is the posterior variance of the cells whose lower confidence bound is
at most the importance threshold (zero elsewhere). The score of the plan executed next is the mean masked variance inside its sensor footprint
divided by the mean masked variance over the map, and the flight's score is the step-weighted mean over its plans. 1 means no preference.
The first plan of every flight is left out: it is made from the nearly uniform prior, where every path scores about 1, and leaving it in
dilutes planners that replan rarely.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402
import thesis_format_figures as T                                         # noqa: E402
import ral_figures as R                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
root, csv = ROOT / "results" / "paper2", ROOT / "csv"
XS = np.arange(0, 101, 2.0)
FOUR = ["cmaes_200", "diffusion", "imitatetrans", "mdn"]
T.LOOK["cmaes_expert"] = ("CMA-ES (10 it.)", "#17becf", ":")              # the latency-tuned expert, next to the 200-iteration one
NAME = {"cmaes_expert": "CMA-ES (10 it.)", "cmaes_200": "CMA-ES (200 it.)", "diffusion": "MAD-AIPP", "imitatetrans": "ImitateTrans", "mdn": "MDN", "greedy": "Greedy", "lawnmower": "Lawnmower"}


def footprint(r):
    rad = float(r["z"]) * np.tan(np.deg2rad(30))
    return np.ix_((XS >= r["y"] - rad) & (XS <= r["y"] + rad), (XS >= r["x"] - rad) & (XS <= r["x"] + rad))


def behaviour(d, mid, tmax=None):
    """(share of the important cells observed at least once, belief-directed score, steps flown, plans scored) of one flight"""
    _, gt = T.truth_map(mid, csv)
    imp = gt <= T.THR
    tr = T.load_trace(d, mid, tmax)[1:]
    seen = T.fov_heat(tr, XS) > 0
    observed = (seen & imp).sum() / imp.sum()
    z = np.load(d / f"map_{mid}_replan_states.npz")
    steps = z["steps"].astype(int)
    mu, var = z["mu"].reshape(len(steps), 51, 51), z["var"].reshape(len(steps), 51, 51)
    ts = tr["timestep"].astype(int)
    num = den = 0.0
    plans = 0
    for k in range(1, len(steps)):                                        # the first plan is made from the prior
        seg = tr[(ts > steps[k]) & (ts <= (steps[k + 1] if k + 1 < len(steps) else 10 ** 9))]
        w = var[k] * (mu[k] - np.sqrt(np.maximum(var[k], 0)) <= T.THR)
        if len(seg) == 0 or w.mean() <= 0:
            continue
        a = b = 0.0
        for r in seg:
            sub = w[footprint(r)]
            a += sub.sum()
            b += sub.size
        num += (a / b) / w.mean() * len(seg)
        den += len(seg)
        plans += 1
    return observed, (num / den if den else np.nan), len(tr), plans


def flights(stage, maps=None, labels=None):
    for d in sorted((root / stage).glob("*_map_NAIP_*_viz_*")):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s(\d+)$", d.name)
        if m and (not maps or int(m.group(1)) in maps) and (not labels or m.group(2) in labels):
            yield d, int(m.group(1)), m.group(2), int(m.group(3))


def per_map(stage, maps=None):
    res = {}
    for d, mid, lab, _ in flights(stage, maps, FOUR):
        res.setdefault(lab, {}).setdefault(mid, []).append(behaviour(d, mid))
    return {lab: {k: np.nanmean(v, axis=0) for k, v in mm.items()} for lab, mm in res.items()}


def replan_events(stage, labels):
    """label -> list of (mission time at which the planning call started, its duration in s), pooled over maps and seeds"""
    ev = {}
    for d, mid, lab, _ in flights(stage, labels=labels):
        rp = np.loadtxt(d / f"map_{mid}_replans.csv", delimiter=",", skiprows=1, ndmin=2).reshape(-1, 2)
        ov = np.loadtxt(d / f"map_{mid}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
        steps, wall = np.concatenate([[0.0], ov[:, 0]]), np.concatenate([[0.0], ov[:, 1]])
        for ts, secs in rp:
            start = float(np.interp(ts - 1, steps, wall))                 # the call is made at the start of step ts
            if start <= 150.0:
                ev.setdefault(lab, []).append((start, float(secs)))
    return {k: np.array(v) for k, v in ev.items()}


def variance_and_replans(rows, order, rename, stem, layout, dashed_200=True):
    """left: occupied variance over clock time (as in the curves figure); right: every planning call, its start in the mission against its duration"""
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    grid = np.linspace(0, 150.0, 301)
    if layout == "2col":
        fig, axes = plt.subplots(1, 2, figsize=(R.TEXT, 2.25), constrained_layout=True)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(R.COL, 3.9), constrained_layout=True)
    ax = axes[0]
    lows = []
    for lab in order:
        m = T.curve_matrix(rows, lab, "_t", "_v", grid)
        if m is None:
            continue
        name, col, ls = T.LOOK[lab]
        ls = "--" if (dashed_200 and lab == "cmaes_200") else ls
        mu, sd = 100 * m.mean(0), 100 * m.std(0)
        ax.plot(grid, mu, color=col, ls=ls, lw=1.3, label=rename.get(lab, name), zorder=3)
        ax.fill_between(grid, mu - sd, mu + sd, color=col, alpha=0.10, lw=0)
        lows.append(np.min(mu - sd))
    ax.axhline(40, color="0.35", ls=":", lw=1.0, zorder=1)
    ax.set_ylim(5 * np.floor(min(lows) / 5), 100)
    ax.set_xlim(0, 150)
    ax.set_ylabel("Occupied variance left")
    ax.set_xlabel("Clock time (s)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.yaxis.set_major_locator(MultipleLocator(10))
    R.light_grid(ax)
    ax = axes[1]
    ev = replan_events("B", [l for l in order if l != "lawnmower"])
    rng = np.random.default_rng(0)
    for lab in sorted(order, key=lambda l: -len(ev.get(l, []))):            # most frequent planners first, so the sparse experts stay visible
        if lab not in ev:
            continue
        name, col, _ = T.LOOK[lab]
        e = ev[lab]
        sparse = lab.startswith("cmaes")
        ax.scatter(e[:, 0], e[:, 1] * np.exp(rng.normal(0, 0.04, len(e))), s=11 if sparse else 5, color=col, alpha=0.8 if sparse else 0.3,
                   lw=0.3 if sparse else 0, edgecolors="k" if sparse else "none", zorder=4 if sparse else 2, rasterized=True)
        ax.plot([], [], marker="o", ls="", ms=3, color=col)
        med = np.median(e[:, 1])
        ax.axhline(med, color=col, lw=0.9, ls="-", alpha=0.9, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(0, 150)
    ax.set_xlabel("Clock time (s)")
    ax.set_ylabel("Planning time per replan (s)")
    R.light_grid(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=len(l) if layout == "2col" else 3, frameon=False)
    R.save(fig, stem)


def main_table(rows, out_stem):
    tab = S.summary_table(rows, {**S.display_names(json.loads((root / "chosen_settings.json").read_text())), **NAME}, True)
    keep = tab[["planner", "maps", "flights", "auc_mean", "auc_std", "reached_60_pct", "final_occ_rmse_mean", "median_replan_s_mean", "n_replans_mean",
                "p_vs_diffusion", "auc_diff_vs_diffusion_pct"]]
    keep.to_csv(out_stem.with_suffix(".csv"), index=False)
    out_stem.with_suffix(".md").write_text(S.md(keep.round(3)))
    return keep


def seed_figure(out):
    """MAD-AIPP on map 51 for every sampling seed (same sensor noise), with its metrics"""
    runs = [(1, T.find_flight(root, "G", 51, "diffusion", 1))] + [(s, T.find_flight(root, "K", 51, "diffusion", s)) for s in (2, 3, 4)]
    runs = [(s, d) for s, d in runs if d is not None]
    _, gt = T.truth_map(51, csv)
    heats, mets = [], []
    for s, d in runs:
        tr = T.load_trace(d, 51)
        heats.append((T.fov_heat(tr[1:], XS), tr))
        mets.append(behaviour(d, 51))
    from matplotlib.colors import PowerNorm
    allpos = np.concatenate([h[h > 0] for h, _ in heats])
    norm = PowerNorm(gamma=0.6, vmin=1, vmax=float(np.percentile(allpos, 99.5)), clip=True)
    fig, axes = plt.subplots(1, len(runs), figsize=(R.TEXT, R.TEXT / len(runs) + 0.35), constrained_layout=True)
    for ax, (s, _), (h, tr), mt in zip(axes, runs, heats, mets):
        ax.imshow(gt, origin="lower", extent=[0, 100, 0, 100], cmap="Greys", vmin=0, vmax=1, alpha=0.25)
        im = ax.imshow(np.ma.masked_where(h <= 0, h), origin="lower", extent=[0, 100, 0, 100], cmap="inferno", norm=norm)
        ax.contour(XS, XS, gt, levels=[T.THR], colors=["#3fd0ff"], linewidths=0.5)
        ax.plot(tr["x"], tr["y"], color="white", lw=0.45, alpha=0.85)
        ax.set_title(f"seed {s}: {100 * mt[0]:.0f}% observed, score {mt[1]:.2f}", fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01).set_label("FOV time spent (steps)", fontsize=7)
    R.save(fig, out / "map51_mad_aipp_seeds")
    return [(s, 100 * m[0], m[1]) for (s, _), m in zip(runs, mets)]


def main():
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((root / "chosen_settings.json").read_text())

    # main comparison
    rows = S.load_stage(root, "B", 150.0, True, csv, chosen)
    order = ["cmaes_200", "cmaes_expert", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
    ren = {"cmaes_200": "CMA-ES (200 it.)", "cmaes_expert": "CMA-ES (10 it.)", "diffusion": "MAD-AIPP", "greedy": "Greedy"}
    for layout in ("1col", "2col"):
        R.curves(rows, order, out / f"curves_{layout}", 150.0, layout, dashed_200=True, rename=ren)
    T.fig14(rows, order, out / "fig14_thesis_format.png", 150.0, dashed_200=True)
    for layout in ("1col", "2col"):
        variance_and_replans(rows, order, ren, out / f"variance_replans_{layout}", layout)
    print(S.md(main_table(rows, out / "main_table").round(3)))
    same = [r for r in rows if r["label"] != "cmaes_200"] + S.load_stage(root, "B5900", 150.0, True, csv, chosen)
    print("same-machine check (5900X expert):")
    print(S.md(main_table(same, out / "main_table_same_machine").round(3)))

    # heatmaps (300 s, noise seed 1)
    specs = [("G", 51, None, "Held-out map 51"), ("D", 200, None, "Four-corner map")]
    pick = {(51, "diffusion"): ("K", 2)}                                   # MAD-AIPP panel on map 51: sampling seed 2 (see map51_mad_aipp_seeds)
    R.heatmaps(root, csv, specs, FOUR, out / "heatmaps_2col", R.TEXT, override=pick)
    R.heatmaps(root, csv, specs, ["cmaes_200", "diffusion", "imitatetrans"], out / "heatmaps_1col", R.COL, override=pick)
    T.heatmap_figure(root, csv, "G", 51, FOUR, out / "fig16_map51_heatmaps_thesis_format.png", None, "", override={"diffusion": ("K", 2)})
    T.heatmap_figure(root, csv, "D", 200, FOUR, out / "fig17_fourcorner_heatmaps_thesis_format.png", None, "")
    seeds = seed_figure(out)
    print("MAD-AIPP on map 51 by sampling seed (observed %, score):", [(s, round(o, 1), round(sc, 2)) for s, o, sc in seeds])

    # behaviour table
    rec = []
    for stage, nm in (("G", "12 held-out maps, 300 s"), ("D", "Four-corner map, 300 s")):
        b = per_map(stage)
        ref = b["diffusion"]
        for lab in FOUR:
            maps = sorted(set(b[lab]) & set(ref))
            a = np.array([b[lab][m] for m in maps])
            r0 = np.array([ref[m] for m in maps])
            test = stage == "G" and lab != "diffusion"
            rec.append({"Scenario": nm, "Planner": NAME[lab], "maps": len(maps), "steps flown": a[:, 2].mean(), "plans scored": a[:, 3].mean(),
                        "Important cells observed (%)": 100 * a[:, 0].mean(), "std obs": 100 * a[:, 0].std(),
                        "Belief-directed score": np.nanmean(a[:, 1]), "std score": np.nanstd(a[:, 1]),
                        "p observed": stats.wilcoxon(a[:, 0], r0[:, 0]).pvalue if test else np.nan,
                        "p score": stats.wilcoxon(a[:, 1], r0[:, 1]).pvalue if test else np.nan})
    df = pd.DataFrame(rec)
    df.to_csv(out / "behaviour_table.csv", index=False)
    (out / "behaviour_table.md").write_text(S.md(df.round(3)))
    print(S.md(df.round(3)))
    print("written to", out)


if __name__ == "__main__":
    main()
