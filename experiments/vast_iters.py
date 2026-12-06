"""
CMA-ES plan quality per simulation step: every iteration budget flies 225 steps with no clock, so planning time plays no role.

    python experiments/vast_iters.py --cores 0,1,...

12 held-out maps x 3 noise seeds x budgets 5, 10, 25, 50, 100, 200; execution chunk 40 as everywhere else.
CMA_PREDICTIVE_MAXFEVALS is raised to 4000 for every budget so that only the iteration count limits the optimizer
(the default of 1000 evaluations would cut the 100- and 200-iteration runs short; it never binds at 50 or fewer).
Results in results/vast_iters, stage I.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import overnight as O                                                       # noqa: E402

BUDGETS = [5, 10, 25, 50, 100, 200]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cores", required=True)
    ap.add_argument("--budgets", default=",".join(map(str, BUDGETS)), help="comma-separated iteration budgets")
    ap.add_argument("--fixed-sensor-model", action="store_true",
                    help="predicted gain with camera positions every 8 m along the plan (at most 8) and 16 rows per position, "
                         "instead of 64 rows for the whole plan; results in results/vast_iters_fixed")
    args = ap.parse_args()
    args.core_list = [int(c) for c in args.cores.split(",")]
    args.workers, args.first_core, args.smoke = len(args.core_list), args.core_list[0], False
    results = O.ROOT / "results" / ("vast_iters_fixed" if args.fixed_sensor_model else "vast_iters")
    results.mkdir(parents=True, exist_ok=True)
    log = O.Log(results / "vast_iters.log")
    env = {"WALLCLOCK_SECONDS": 0, "ENFORCE_MIN_STEP_TIME": 0, "TIMEALLOTED": 225, "EXECUTION_CHUNK": 40, "CMA_PREDICTIVE_MAXFEVALS": 4000}
    if args.fixed_sensor_model:
        env.update({"SENSOR_POSITION_SPACING": 8, "SENSOR_ROWS_PER_POSITION": 16, "SENSOR_MAX_POSITIONS": 8})
    jobs = [O.job("I", f"cmaes_i{it}", "cmaes", m, s, {**env, "CMA_PREDICTIVE_MAXITER": it}, 30 + 1.2 * it)
            for it in [int(b) for b in args.budgets.split(",")] for m in O.TEST for s in O.SEEDS]
    O.run_stage(results, "I", jobs, args, log)
    log("all stages finished")


if __name__ == "__main__":
    main()
