"""
Final paper figures and tables from results/paper (see merge_paper_results.py for where each planner's flights come from).

    python analysis/paper_final.py

Writes results/paper/report/:
  curves_1col / curves_2col                 occupied variance and RMSE over clock time, 150 s, 12 held-out maps
  fig14_thesis_format.png                   the same in the thesis layout
  heatmaps_2col / heatmaps_1col             FOV time-spent heatmaps with the flown path, 300 s, held-out map 51 and the four-corner map
  fig16 / fig17 ..._thesis_format.png       the heatmaps in the thesis layout
  main_table                                AUC, share of flights reaching 40% remaining, final RMSE, median replanning time
  behaviour_table                           important cells observed and the belief-directed score for the four planners of the heatmap section

Belief-directed score of a flight: at every replan the masked variance is the posterior variance of the cells whose lower confidence bound is
at most the importance threshold (zero elsewhere). The score of the plan executed next is the mean masked variance inside its sensor footprint
divided by the mean masked variance over the map, and the flight's score is the step-weighted mean over its plans. 1 means no preference.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402
import thesis_format_figures as T                                         # noqa: E402
import ral_figures as R                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
root, csv = ROOT / "results" / "paper", ROOT / "csv"
XS = np.arange(0, 101, 2.0)
FOUR = ["cmaes_200", "diffusion", "imitatetrans", "mdn"]
NAME = {"cmaes_200": "CMA-ES (200 it.)", "diffusion": "MAD-AIPP", "imitatetrans": "ImitateTrans", "mdn": "MDN", "greedy": "Greedy", "lawnmower": "Lawnmower"}


def footprint(r):
    rad = float(r["z"]) * np.tan(np.deg2rad(30))
    return np.ix_((XS >= r["y"] - rad) & (XS <= r["y"] + rad), (XS >= r["x"] - rad) & (XS <= r["x"] + rad))


def behaviour(d, mid, tmax=None):
    """(share of the important cells observed at least once, belief-directed score, steps flown) of one flight"""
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
    for k in range(len(steps)):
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
    return observed, (num / den if den else np.nan), len(tr)


def per_map(stage, tmax=None, maps=None):
    res = {}
    for d in sorted((root / stage).glob("*_map_NAIP_*_viz_*")):
        m = re.match(r".*_map_NAIP_(\d+)_viz_(.+)_m\d+_s(\d+)$", d.name)
        if not m or (maps and int(m.group(1)) not in maps):
            continue
        res.setdefault(m.group(2), {}).setdefault(int(m.group(1)), []).append(behaviour(d, int(m.group(1)), tmax))
    return {lab: {k: np.nanmean(v, axis=0) for k, v in mm.items()} for lab, mm in res.items()}


def main():
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((root / "chosen_settings.json").read_text())

    # figures
    rows = S.load_stage(root, "B", 150.0, True, csv, chosen)
    order = ["cmaes_200", "diffusion", "imitatetrans", "mdn", "greedy", "lawnmower"]
    ren = {"cmaes_200": "CMA-ES (200 it.)", "diffusion": "MAD-AIPP", "greedy": "Greedy"}
    for layout in ("1col", "2col"):
        R.curves(rows, order, out / f"curves_{layout}", 150.0, layout, dashed_200=True, rename=ren)
    T.fig14(rows, order, out / "fig14_thesis_format.png", 150.0, dashed_200=True)
    specs = [("G", 51, None, "Held-out map 51"), ("D", 200, 300.0, "Four-corner map")]
    R.heatmaps(root, csv, specs, FOUR, out / "heatmaps_2col", R.TEXT)
    R.heatmaps(root, csv, specs, ["cmaes_200", "diffusion", "imitatetrans"], out / "heatmaps_1col", R.COL)
    T.heatmap_figure(root, csv, "G", 51, FOUR, out / "fig16_map51_heatmaps_thesis_format.png", None, "")
    T.heatmap_figure(root, csv, "D", 200, FOUR, out / "fig17_fourcorner_heatmaps_thesis_format.png", 300.0, "")

    # main table
    tab = S.summary_table(rows, {**S.display_names(chosen), **NAME}, True)
    keep = tab[["planner", "maps", "flights", "auc_mean", "auc_std", "reached_60_pct", "final_occ_rmse_mean", "median_replan_s_mean", "n_replans_mean",
                "p_vs_diffusion", "auc_diff_vs_diffusion_pct"]]
    keep.to_csv(out / "main_table.csv", index=False)
    (out / "main_table.md").write_text(S.md(keep.round(3)))
    print(S.md(keep.round(3)))

    # behaviour table
    b = per_map("B")
    ref = b["diffusion"]
    rec = []
    for lab in FOUR:
        maps = sorted(set(b[lab]) & set(ref))
        a = np.array([b[lab][m] for m in maps])
        r0 = np.array([ref[m] for m in maps])
        rec.append({"Planner": NAME[lab], "maps": len(maps), "steps flown": a[:, 2].mean(), "Important cells observed (%)": 100 * a[:, 0].mean(),
                    "std obs": 100 * a[:, 0].std(), "Belief-directed score": np.nanmean(a[:, 1]), "std score": np.nanstd(a[:, 1]),
                    "p observed": np.nan if lab == "diffusion" else stats.wilcoxon(a[:, 0], r0[:, 0]).pvalue,
                    "p score": np.nan if lab == "diffusion" else stats.wilcoxon(a[:, 1], r0[:, 1]).pvalue})
    df = pd.DataFrame(rec)
    single = []
    for stage, mid, tmax, nm in (("G", 51, None, "Held-out map 51, 300 s"), ("D", 200, 300.0, "Four-corner map, 300 s")):
        r = per_map(stage, tmax, {mid})
        for lab in FOUR:
            v = r[lab][mid]
            single.append({"Scenario": nm, "Planner": NAME[lab], "steps flown": v[2], "Important cells observed (%)": 100 * v[0], "Belief-directed score": v[1]})
    ds = pd.DataFrame(single)
    df.to_csv(out / "behaviour_table.csv", index=False)
    ds.to_csv(out / "behaviour_table_heatmap_flights.csv", index=False)
    (out / "behaviour_table.md").write_text("Held-out maps, 150 s (seeds averaged per map)\n" + S.md(df.round(3)) + "\n\nThe flights shown in the heatmaps\n" + S.md(ds.round(2)))
    print(S.md(df.round(3)))
    print(S.md(ds.round(2)))
    print("written to", out)


if __name__ == "__main__":
    main()
