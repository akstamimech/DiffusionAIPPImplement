"""
300 s flights for the heatmap section, all four planners on one machine (run on the rented AMD Ryzen 9 9900X).

    python experiments/vast_heatmap.py --cores 0,1,...,11

  K   MAD-AIPP on held-out map 51 with sampling seeds 2 to 4 and the sensor noise of seed 1 (run first)
  G   the 12 held-out maps, one seed: CMA-ES with 200 iterations, MAD-AIPP, ImitateTrans, MDN
  D   the four-corner map from the centre, three seeds, the same four planners
Results in results/vast300.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as O                                                       # noqa: E402

H = 300.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True)
    args = ap.parse_args()
    args.core_list = [int(c) for c in args.cores.split(",")]
    args.workers, args.first_core, args.smoke = len(args.core_list), args.core_list[0], False
    results = O.ROOT / "results" / "vast300"
    ch = json.loads((O.ROOT / "laptop_chosen_settings.json").read_text())
    log = O.Log(results / "vast300.log")
    cfg = O.planner_configs(ch, H, True, 0)
    planners = {lab: cfg[lab] for lab in ("diffusion", "imitatetrans", "mdn")}
    planners["cmaes_200"] = ("cmaes", {"WALLCLOCK_SECONDS": H, "TIMEALLOTED": 4000, "CMA_PREDICTIVE_MAXITER": 200, "CMA_PREDICTIVE_MAXFEVALS": 4000,
                                       "EXECUTION_CHUNK": ch["cmaes_chunk"]})
    (results).mkdir(parents=True, exist_ok=True)
    (results / "chosen_settings.json").write_text(json.dumps(ch, indent=2))

    planner, env = planners["diffusion"]
    O.run_stage(results, "K", [O.job("K", "diffusion", planner, 51, s, {**env, "SENSORNOISE_SEED": 101}, H) for s in (2, 3, 4)], args, log)
    O.run_stage(results, "G", [O.job("G", lab, p, m, 1, e, H) for m in O.TEST for lab, (p, e) in planners.items()], args, log)
    O.run_stage(results, "D", [O.job("D", lab, p, O.CORNER_MAP, s, {**e, "START_X": 50.0, "START_Y": 50.0}, H) for s in O.SEEDS for lab, (p, e) in planners.items()],
                args, log)
    log("all stages finished")


if __name__ == "__main__":
    main()
