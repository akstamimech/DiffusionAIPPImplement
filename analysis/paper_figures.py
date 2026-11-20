"""
Publication figures for the overnight experiments.

    python analysis/paper_figures.py --root results/overnight

Statistics. The unit of replication is the map: every flight is first averaged over its noise seeds, so a map contributes one number per
planner and all planners see the same maps and seeds. Bands and error bars are 95% bootstrap confidence intervals of the mean over maps
(10000 resamples). Planner differences are paired by map and tested with a two-sided Wilcoxon signed-rank test against diffusion; the
p-values are Holm-corrected over the planners compared in a panel. The four-corner map is a single map, so its bands show the range over
the three noise seeds and no test is made.

Figures written to <root>/report/paper/:
  F1_main_curves          occupied variance and occupied RMSE against wall-clock time (150 s), held-out maps
  F2_equal_step_curves    the same against step count with no time limit
  F3_paired_auc           per-map AUC difference to diffusion, both settings, with confidence intervals and Holm-corrected p-values
  F4_quality_vs_compute   normalized AUC against median replanning time (log axis), both settings
  F5_time_to_60           time to remove 60% of the prior occupied variance and the share of flights that get there
  F6_inview               share of steps with an important cell in view against the uniformly random position reference
  F7_corner_map           four-corner map, occupied variance over 600 s and cumulative in-view share
  F8_state_shift          share of visited belief states outside the training 95% region
  F9_tuning               validation-map tuning of every planner setting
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
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID = "#111111", "#4d4d4d", "#e2e2e2"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": INK2, "axes.linewidth": 0.8, "figure.facecolor": "white", "axes.facecolor": "white",
                     "savefig.facecolor": "white", "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID, "grid.linewidth": 0.7})
RNG = np.random.default_rng(0)
NBOOT = 10000


def boot_ci(x, stat=np.mean):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(stat(x)), float(stat(x))
    idx = RNG.integers(0, len(x), size=(NBOOT, len(x)))
    b = stat(x[idx], axis=1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def style(ax, grid="y"):
    ax.grid(True, axis=grid)
    ax.set_axisbelow(True)


def curve_stats(rows, lab, tkey, vkey, grid):
    """map x grid matrix of seed-averaged curves"""
    per = {}
    for r in rows:
        if r["label"] == lab:
            per.setdefault(r["map"], []).append(np.interp(grid, r[tkey], r[vkey]))
    return np.array([np.mean(v, axis=0) for v in per.values()]) if per else None


def curves_fig(rows, names, grid, xlabel, tkey, path, labs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    for lab in labs:
        for ax, key in zip(axes, ("_v", "_rr")):
            m = curve_stats(rows, lab, tkey, key, grid)
            if m is None:
                continue
            mu = m.mean(0)
            lo, hi = np.percentile(mu[None, :] + (m[RNG.integers(0, len(m), (2000, len(m)))].mean(1) - mu[None, :]), [2.5, 97.5], axis=0)
            ls = "--" if lab in ("cmaes_200", "mdn_other") else "-"
            ax.plot(grid, mu, color=S.COLORS[lab], lw=2.0, ls=ls, label=names[lab], zorder=3 if lab == "diffusion" else 2)
            ax.fill_between(grid, lo, hi, color=S.COLORS[lab], alpha=0.16, lw=0)
    axes[0].set_ylabel("occupied variance / prior")
    axes[1].set_ylabel("occupied RMSE / prior")
    for ax in axes:
        ax.set_xlabel(xlabel)
        ax.set_xlim(grid[0], grid[-1])
        style(ax, "both")
    axes[0].legend(frameon=False, loc="lower left")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def paired_panel(ax, rows, names, labs, title, ref="diffusion"):
    pm = S.per_map(rows, "auc")
    cmp = [l for l in labs if l != ref and l in pm]
    res = []
    for lab in cmp:
        common = sorted(set(pm[lab]) & set(pm[ref]))
        a = np.array([pm[lab][m] for m in common]); b = np.array([pm[ref][m] for m in common])
        d = 100 * (a - b) / b                                              # positive: the planner is worse than diffusion
        try:
            p = stats.wilcoxon(a, b).pvalue
        except Exception:
            p = np.nan
        res.append((lab, d, p))
    padj = holm([r[2] for r in res])
    ax.axvline(0, color=INK2, lw=0.9)
    for i, ((lab, d, p), pa) in enumerate(zip(res, padj)):
        ax.scatter(d, np.full(len(d), i) + RNG.uniform(-0.17, 0.17, len(d)), s=16, color=S.COLORS[lab], alpha=0.45, lw=0, zorder=2)
        lo, hi = boot_ci(d)
        ax.errorbar(d.mean(), i, xerr=[[d.mean() - lo], [hi - d.mean()]], fmt="o", color=S.COLORS[lab], mec=INK, mew=0.8, ms=7, capsize=3, lw=1.6, zorder=4)
        ax.text(1.02, i, f"{d.mean():+.1f}%  {stars(pa)}", transform=ax.get_yaxis_transform(), va="center", fontsize=9, clip_on=False)
    ax.set_yticks(range(len(res)))
    ax.set_yticklabels([names[r[0]] for r in res])
    ax.invert_yaxis()
    ax.set_xlabel("AUC difference to diffusion (%)")
    ax.set_title(title, loc="left", fontweight="bold")
    style(ax, "x")
    return {names[l]: (float(d.mean()), p, pa) for (l, d, p), pa in zip(res, padj)}


def pareto_panel(ax, rows, names, labs, title):
    pa, pr = S.per_map(rows, "auc"), S.per_map(rows, "median_replan_s")
    for lab in labs:
        if lab not in pa:
            continue
        maps = sorted(pa[lab])
        auc = np.array([pa[lab][m] for m in maps])
        rp = np.array([pr[lab][m] for m in maps])
        lo, hi = boot_ci(auc)
        x = max(float(np.median(rp)), 1e-3)
        ax.errorbar(x, auc.mean(), yerr=[[auc.mean() - lo], [hi - auc.mean()]], fmt="o", color=S.COLORS[lab], mec=INK, mew=0.8, ms=9, capsize=3, lw=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("median replanning time (s, log scale)")
    ax.set_ylabel("AUC of occupied variance")
    ax.set_title(title, loc="left", fontweight="bold")
    style(ax, "both")


def time60_fig(rows_b, rows_c, names, labs, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    for ax, rows, key, ttl, xl in ((axes[0], rows_b, "time_to_60", "Main comparison", "time to 60% reduction (s)"),
                                   (axes[1], rows_c, "time_to_60", "Equal steps", "steps to 60% reduction")):
        pm = S.per_map(rows, key)
        ls = [l for l in labs if l in pm]
        for i, lab in enumerate(ls):
            v = np.array(list(pm[lab].values()))
            lo, hi = boot_ci(v)
            ax.errorbar(v.mean(), i, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color=S.COLORS[lab], mec=INK, mew=0.8, ms=8, capsize=3, lw=1.6)
        ax.set_yticks(range(len(ls)))
        ax.set_yticklabels([names[l] for l in ls])
        ax.invert_yaxis()
        ax.set_xlabel(xl)
        ax.set_title(ttl, loc="left", fontweight="bold")
        style(ax, "x")
    reach = {}
    for r in rows_b:
        reach.setdefault(r["label"], []).append(r["reached_60"])
    ls = [l for l in labs if l in reach]
    for i, lab in enumerate(ls):
        k, n = int(np.sum(reach[lab])), len(reach[lab])
        lo, hi = stats.beta.ppf(0.025, k, n - k + 1) if k else 0.0, stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
        axes[2].errorbar(100 * k / n, i, xerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], fmt="o", color=S.COLORS[lab], mec=INK, mew=0.8, ms=8, capsize=3, lw=1.6)
    axes[2].set_yticks(range(len(ls)))
    axes[2].set_yticklabels([names[l] for l in ls])
    axes[2].invert_yaxis()
    axes[2].set_xlim(-3, 103)
    axes[2].set_xlabel("flights reaching 60% within 150 s (%)")
    axes[2].set_title("Main comparison", loc="left", fontweight="bold")
    style(axes[2], "x")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def inview_fig(rows_b, rows_d, names, labs, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True, gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, rows, ttl in ((axes[0], rows_b, "Held-out maps (150 s), mean over maps"), (axes[1], rows_d, "Four-corner map (600 s), mean over seeds")):
        sh, rf = S.per_map(rows, "in_view"), S.per_map(rows, "in_view_random")
        ls = [l for l in labs if l in sh]
        for i, lab in enumerate(ls):
            v = 100 * np.array(list(sh[lab].values()))
            r = 100 * np.array(list(rf[lab].values()))
            lo, hi = boot_ci(v)
            ax.barh(i, v.mean(), color=S.COLORS[lab], height=0.58, alpha=0.9, zorder=2)
            if len(v) > 1:
                ax.errorbar(v.mean(), i, xerr=[[v.mean() - lo], [hi - v.mean()]], color=INK, capsize=3, lw=1.2, zorder=4)
            ax.plot([r.mean()] * 2, [i - 0.36, i + 0.36], color=INK, lw=2.2, zorder=5, )
            ax.text(max(v.mean(), hi if len(v) > 1 else 0) + 1.5, i, f"{v.mean():.0f}%", va="center", fontsize=9)
        ax.set_yticks(range(len(ls)))
        ax.set_yticklabels([names[l] for l in ls])
        ax.invert_yaxis()
        ax.set_xlim(0, 112)
        ax.set_xlabel("steps with an important cell (NDVI below 0.3) in view (%)")
        ax.set_title(ttl, loc="left", fontweight="bold")
        style(ax, "x")
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=INK, lw=2.2, label="uniformly random position at the same altitudes")], loc="outside lower center", frameon=False, fontsize=9)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def corner_fig(rows, names, labs, path, horizon):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    grid = np.linspace(0, horizon, 601)
    for lab in labs:
        runs = [np.interp(grid, r["_t"], r["_v"]) for r in rows if r["label"] == lab]
        if not runs:
            continue
        runs = np.array(runs)
        axes[0].plot(grid, runs.mean(0), color=S.COLORS[lab], lw=2.0, label=names[lab])
        axes[0].fill_between(grid, runs.min(0), runs.max(0), color=S.COLORS[lab], alpha=0.16, lw=0)
        rr = np.array([np.interp(grid, r["_t"], r["_rr"]) for r in rows if r["label"] == lab])
        axes[1].plot(grid, rr.mean(0), color=S.COLORS[lab], lw=2.0)
        axes[1].fill_between(grid, rr.min(0), rr.max(0), color=S.COLORS[lab], alpha=0.16, lw=0)
        cum = [r["_cum_view"] for r in rows if r["label"] == lab and len(r["_cum_view"])]
        n = max(len(c) for c in cum)
        g = np.arange(1, n + 1)
        ys = np.array([np.interp(g, np.arange(1, len(c) + 1), c) for c in cum])
        axes[2].plot(g, 100 * ys.mean(0), color=S.COLORS[lab], lw=2.0)
    axes[0].set_ylabel("occupied variance / prior")
    axes[1].set_ylabel("occupied RMSE / prior")
    axes[2].set_ylabel("in-view share so far (%)")
    axes[0].set_xlabel("wall-clock time (s)")
    axes[1].set_xlabel("wall-clock time (s)")
    axes[2].set_xlabel("step (2 m each)")
    axes[0].legend(frameon=False, loc="upper right")
    for ax in axes:
        style(ax, "both")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def shift_fig(root, path):
    f = root / "report" / "state_shift.csv"
    if not f.exists():
        return
    df = pd.read_csv(f)
    cn = {"diffusion": "Diffusion", "cmaes_expert": "CMA-ES (5 it.)", "cmaes_200": "CMA-ES (200 it.)", "imitatetrans": "ImitateTrans", "mdn": "MDN (sample)",
          "mdn_sample": "MDN (sample)", "mdn_argmax": "MDN (argmax)", "lawnmower": "Lawnmower", "greedy": "Greedy"}
    col = {"diffusion": "diffusion", "cmaes_expert": "cmaes_expert", "cmaes_200": "cmaes_200", "imitatetrans": "imitatetrans", "mdn": "mdn", "mdn_sample": "mdn",
           "mdn_argmax": "mdn_other", "lawnmower": "lawnmower", "greedy": "greedy"}
    stages = [s for s in ("main comparison", "equal steps", "four-corner map") if (df["stage"] == s).any()]
    fig, axes = plt.subplots(1, len(stages), figsize=(5.0 * len(stages), 4.2), constrained_layout=True)
    for ax, st in zip(np.atleast_1d(axes), stages):
        sub = df[(df["stage"] == st) & (df["planner"] != "lawnmower")].sort_values("outside_95pct", ascending=False)
        top = max(sub["outside_95pct"].max(), 5.0)
        for i, (_, r) in enumerate(sub.iterrows()):
            ax.barh(i, r["outside_95pct"], color=S.COLORS[col.get(r["planner"], "greedy")], height=0.6, zorder=2)
            ax.text(r["outside_95pct"] + 0.02 * top, i, f"{r['outside_95pct']:.0f}%", va="center", fontsize=9, bbox=dict(fc="white", ec="none", pad=0.6), zorder=6)
        ax.axvline(5, color=INK, lw=1.0, ls="--", zorder=3)
        ax.set_yticks(range(len(sub)))
        ax.set_yticklabels([cn.get(p, p) for p in sub["planner"]])
        ax.invert_yaxis()
        ax.set_xlabel("states outside the training 95% region (%)")
        ax.set_title(st[0].upper() + st[1:], loc="left", fontweight="bold")
        style(ax, "x")
        ax.set_xlim(0, top * 1.15)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def tuning_fig(root, horizon, path):
    base = root / "A"
    rows = []
    if not base.exists():
        return
    for d in base.glob("*_map_NAIP_*_viz_*"):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s(\d+)$", d.name)
        if not m or not (d / f"map_{m.group(1)}_summary.json").exists():
            continue
        t = np.loadtxt(d / f"map_{m.group(1)}_occupied_variance.csv", delimiter=",", skiprows=1, ndmin=2)
        sm = json.loads((d / f"map_{m.group(1)}_summary.json").read_text())
        tt = np.concatenate([[0.0], t[:, 1]])
        vv = np.concatenate([[1.0], t[:, 2] / sm["initial_occupied_variance"]])
        th = np.append(tt[tt < horizon], horizon)
        rows.append({"config": m.group(2), "map": int(m.group(1)), "auc": float(S._trapz(np.interp(th, tt, vv), th))})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    pm = df.groupby(["config", "map"]).auc.mean().reset_index()
    groups = {"CMA-ES iterations": [c for c in pm.config.unique() if re.fullmatch(r"cmaes_\d+", c) or c == "cmaes_10"],
              "Execution chunk": [c for c in pm.config.unique() if re.search(r"_c\d+$", c) or "chunk" in c],
              "Other": []}
    cfgs = sorted(pm.config.unique())
    stat = {c: pm[pm.config == c].auc.values for c in cfgs}
    order = sorted(cfgs, key=lambda c: stat[c].mean())
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(order) + 1.4), constrained_layout=True)
    for i, c in enumerate(order):
        v = stat[c]
        lo, hi = boot_ci(v)
        fam = "diffusion" if c.startswith("diff") else "cmaes_expert" if c.startswith("cmaes") else "imitatetrans" if c.startswith("imit") else "mdn" if c.startswith("mdn") else "greedy"
        ax.scatter(v, np.full(len(v), i) + RNG.uniform(-0.15, 0.15, len(v)), s=14, color=S.COLORS[fam], alpha=0.4, lw=0, zorder=2)
        ax.errorbar(v.mean(), i, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color=S.COLORS[fam], mec=INK, mew=0.8, ms=7, capsize=3, lw=1.4, zorder=4)
    ax.set_yticks(range(len(order)))
    def pretty(c):
        t = []
        fam = c.split("_")[0]
        t.append({"diffusion": "Diffusion", "cmaes": "CMA-ES", "imitatetrans": "ImitateTrans", "mdn": "MDN"}.get(fam, fam))
        if (m := re.search(r"eta([\d.]+)", c)): t.append(f"eta {m.group(1)}")
        if (m := re.search(r"_i(\d+)", c)): t.append(f"{m.group(1)} iterations")
        if (m := re.search(r"_(sample|argmax)", c)): t.append(m.group(1))
        if (m := re.search(r"_c(\d+)", c)): t.append(f"chunk {m.group(1)}")
        if (m := re.search(r"ck(\d+)", c)): t.append(f"checkpoint {m.group(1)}")
        return ", ".join(t)
    ax.set_yticklabels([pretty(c) for c in order])
    ax.invert_yaxis()
    ax.set_xlabel("AUC of occupied variance over 150 s on validation maps (lower is better)")
    style(ax, "x")
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT / "results" / "overnight")
    ap.add_argument("--horizon", type=float, default=150.0)
    ap.add_argument("--corner-horizon", type=float, default=600.0)
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "csv")
    args = ap.parse_args()
    out = args.root / "report" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((args.root / "chosen_settings.json").read_text())
    names = S.display_names(chosen)
    rows = {st: S.load_stage(args.root, st, h, paced, args.csv_dir, chosen)
            for st, h, paced in (("B", args.horizon, True), ("C", args.horizon, False), ("D", args.corner_horizon, True))}
    main_labs = [l for l in S.ORDER if l in {r["label"] for r in rows["B"]}]
    curve_labs = [l for l in main_labs if l != "mdn_other"]

    curves_fig(rows["B"], names, np.linspace(0, args.horizon, 301), "wall-clock time (s)", "_t", out / "F1_main_curves.png", curve_labs)
    curves_fig(rows["C"], names, np.arange(0, 226), "step", "_steps", out / "F2_equal_step_curves.png", curve_labs)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), constrained_layout=True)
    tests = {"main comparison": paired_panel(axes[0], rows["B"], names, main_labs, "Main comparison (150 s)"),
             "equal steps": paired_panel(axes[1], rows["C"], names, main_labs, "Equal steps (225)")}
    fig.savefig(out / "F3_paired_auc.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    pareto_panel(axes[0], rows["B"], names, curve_labs, "Main comparison (150 s)")
    pareto_panel(axes[1], rows["C"], names, curve_labs, "Equal steps (225)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=S.COLORS[l], mec=INK, ms=8, label=names[l]) for l in curve_labs if l in names]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.savefig(out / "F4_quality_vs_compute.png", dpi=300)
    plt.close(fig)

    time60_fig(rows["B"], rows["C"], names, curve_labs, out / "F5_time_to_60.png")
    inview_fig(rows["B"], rows["D"], names, curve_labs, out / "F6_inview.png")
    corner_fig(rows["D"], names, curve_labs, out / "F7_corner_map.png", args.corner_horizon)
    shift_fig(args.root, out / "F8_state_shift.png")
    tuning_fig(args.root, args.horizon, out / "F9_tuning.png")
    (out / "paired_tests.json").write_text(json.dumps({k: {p: {"mean_auc_diff_pct": v[0], "p_raw": v[1], "p_holm": v[2]} for p, v in d.items()} for k, d in tests.items()}, indent=2))
    print("figures written to", out)
    print(json.dumps({k: {p: [round(x, 4) for x in v] for p, v in d.items()} for k, d in tests.items()}, indent=1))


if __name__ == "__main__":
    main()
