"""
CMA-ES plan quality per simulation step for every iteration budget (results/vast_iters, 225 steps, no clock, 12 held-out maps x 3 seeds).

    python analysis/iterations_per_step.py

Writes results/vast_iters/report/: iterations_per_step_{1col,2col}.{pdf,png} (left: occupied variance left over steps per budget,
right: AUC per budget with one dot per map) and iterations_per_step.md.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MultipleLocator
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize_overnight as S                                           # noqa: E402
import thesis_format_figures as T                                         # noqa: E402
import ral_figures as R                                                   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
import os
root = ROOT / "results" / os.environ.get("ITER_SWEEP_DIR", "vast_iters")
BUDGETS = [int(b) for b in os.environ.get("ITER_SWEEP_BUDGETS", "5,10,25,50,100,200").split(",")]


def main():
    out = root / "report"
    out.mkdir(parents=True, exist_ok=True)
    rows = S.load_stage(root, "I", 150.0, False, ROOT / "csv", json.loads((ROOT / "results" / "overnight" / "chosen_settings.json").read_text()))
    pm = S.per_map(rows, "auc")
    cols = plt.cm.viridis(np.linspace(0.05, 0.85, len(BUDGETS)))
    grid = np.arange(0, 226)
    for layout in ("1col", "2col"):
        fig, axes = (plt.subplots(1, 2, figsize=(R.TEXT, 2.3), constrained_layout=True) if layout == "2col"
                     else plt.subplots(2, 1, figsize=(R.COL, 4.0), constrained_layout=True))
        for b, c in zip(BUDGETS, cols):
            m = T.curve_matrix(rows, f"cmaes_i{b}", "_steps", "_v", grid)
            mu = 100 * m.mean(0)
            axes[0].plot(grid, mu, color=c, lw=1.3, label=f"{b} it.")
        axes[0].axhline(40, color="0.35", ls=":", lw=1.0)
        axes[0].set_xlim(0, 225)
        axes[0].set_xlabel("Simulation step")
        axes[0].set_ylabel("Occupied variance left")
        axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
        axes[0].yaxis.set_major_locator(MultipleLocator(10))
        R.light_grid(axes[0])
        rng = np.random.default_rng(0)
        for i, (b, c) in enumerate(zip(BUDGETS, cols)):
            v = np.array(list(pm[f"cmaes_i{b}"].values()))
            axes[1].scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=c, alpha=0.6, lw=0)
            axes[1].errorbar(i, v.mean(), yerr=v.std(), fmt="o", color=c, mec="k", mew=0.5, ms=5, capsize=2, lw=1.0)
        axes[1].set_xticks(range(len(BUDGETS)))
        axes[1].set_xticklabels([str(b) for b in BUDGETS])
        axes[1].set_xlabel("CMA-ES iterations per replan")
        axes[1].set_ylabel("AUC over 225 steps")
        R.light_grid(axes[1])
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="outside upper center", ncol=len(l), frameon=False)
        R.save(fig, out / f"iterations_per_step_{layout}")
    rec = []
    ref = pm["cmaes_i200"]
    for b in BUDGETS:
        lab = f"cmaes_i{b}"
        maps = sorted(set(pm[lab]) & set(ref))
        x = np.array([pm[lab][m] for m in maps]); y = np.array([ref[m] for m in maps])
        rec.append({"iterations": b, "AUC (225 steps)": x.mean(), "std": x.std(),
                    "variance left (%)": 100 * np.mean(list(S.per_map(rows, "final_occ_var")[lab].values())),
                    "plans per flight": np.mean(list(S.per_map(rows, "n_replans")[lab].values())),
                    "vs 200 it. (%)": 100 * (x.mean() - y.mean()) / y.mean(), "maps better than 200 it.": int(np.sum(x < y)),
                    "p vs 200 it.": np.nan if b == 200 else stats.wilcoxon(x, y).pvalue})
    df = pd.DataFrame(rec)
    (out / "iterations_per_step.md").write_text(S.md(df.round(3)))
    df.to_csv(out / "iterations_per_step.csv", index=False)
    print(S.md(df.round(3)))


if __name__ == "__main__":
    main()
