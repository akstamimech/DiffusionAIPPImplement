"""
Why does CMA-ES plan worse per step with more iterations? Two suspects, varied one at a time, at 5, 50 and 200 iterations.

    python experiments/vast_ablation.py --cores 0,1,...

All flights: 225 steps, no clock, execution chunk 40, the fixed sensor model (a camera position every 8 m, at most 8, at
most 16 rows per position), 12 held-out maps, noise seed 1.
  mask   belief (lower confidence bound of the current belief, as deployed) | truth (ground-truth important cells, privileged)
  cost   1 (gain per metre, as deployed) | 0 (total predicted gain, no length division); applies to grid search and CMA-ES
The (belief, 1) cell is the stage-I run of vast_iters.py --fixed-sensor-model and is not repeated here.
Results in results/vast_ablation, stage J, labels cmaes_i<iterations>_<mask>_e<cost>.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as O                                                       # noqa: E402

BUDGETS = [200, 50, 5]
CELLS = [("truth", 1), ("belief", 0), ("truth", 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True)
    args = ap.parse_args()
    args.core_list = [int(c) for c in args.cores.split(",")]
    args.workers, args.first_core, args.smoke = len(args.core_list), args.core_list[0], False
    results = O.ROOT / "results" / "vast_ablation"
    results.mkdir(parents=True, exist_ok=True)
    log = O.Log(results / "vast_ablation.log")
    base = {"WALLCLOCK_SECONDS": 0, "ENFORCE_MIN_STEP_TIME": 0, "TIMEALLOTED": 225, "EXECUTION_CHUNK": 40, "CMA_PREDICTIVE_MAXFEVALS": 4000,
            "SENSOR_POSITION_SPACING": 8, "SENSOR_ROWS_PER_POSITION": 16, "SENSOR_MAX_POSITIONS": 8}
    jobs = [O.job("J", f"cmaes_i{it}_{mask}_e{cost}", "cmaes", m, 1,
                  {**base, "CMA_PREDICTIVE_MAXITER": it, "CMA_IMPORTANCE_MASK": mask, "COST_EXPONENT": cost}, 30 + 3 * it)
            for it in BUDGETS for mask, cost in CELLS for m in O.TEST]
    O.run_stage(results, "J", jobs, args, log)
    log("all stages finished")


if __name__ == "__main__":
    main()
