"""
Follow-up flights requested after the overnight run.

    python experiments/extra_runs.py G --first-core 4 --workers 6     300 s wall-clock flights on held-out maps 51, 41, 43 (one seed) for the gap figure and the heatmaps
    python experiments/extra_runs.py H --first-core 10 --workers 2    CMA-ES with 10, 25 and 50 iterations for 225 steps without a clock, on maps 41, 43, 45 (5 and 200 iterations come from stage C)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as O                                                       # noqa: E402

MAPS_G = [51, 41, 43]
MAPS_H = [41, 43, 45]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["G", "H", "K"])
    ap.add_argument("--first-core", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.smoke = False
    results = O.ROOT / "results" / "overnight"
    ch = json.loads((results / "chosen_settings.json").read_text())
    log = O.Log(results / f"extra_{args.stage}.log")
    jobs = []
    if args.stage == "G":
        cfg = O.planner_configs(ch, 300.0, True, 0)
        for m in MAPS_G:
            for label, (planner, env) in cfg.items():
                jobs.append(O.job("G", label, planner, m, 1, env, 300.0))
    else:
        wc = O.planner_configs(ch, 150.0, False, 225)["lawnmower"][1]
        for m in MAPS_H:
            for it in (10, 25, 50):
                jobs.append(O.job("H", f"cmaes_i{it}", "cmaes", m, 1, {**wc, "CMA_PREDICTIVE_MAXITER": it, "EXECUTION_CHUNK": ch["cmaes_chunk"]}, 60 + 4 * it))
    if args.stage == "K":
        # 300 s flights for the heatmap section: (K) MAD-AIPP on map 51 with other sampling seeds and the same sensor noise as the published panels,
        # then (G) the learned policies on the nine held-out maps that had no 300 s flight yet
        cfg = O.planner_configs(ch, 300.0, True, 0)
        planner, env = cfg["diffusion"]
        seeds = [O.job("K", "diffusion", planner, 51, s, {**env, "SENSORNOISE_SEED": 101}, 300.0) for s in (2, 3, 4)]
        O.run_stage(results, "K", seeds, args, log)
        rest = [m for m in O.TEST if m not in MAPS_G]
        jobs = [O.job("G", lab, cfg[lab][0], m, 1, cfg[lab][1], 300.0) for m in rest for lab in ("diffusion", "imitatetrans", "mdn")]
        O.run_stage(results, "G", jobs, args, log)
        log("done")
        return
    O.run_stage(results, args.stage, jobs, args, log)
    log("done")


if __name__ == "__main__":
    main()
