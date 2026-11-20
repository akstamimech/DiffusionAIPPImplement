"""
Single-map flight with the mixture density network (MDN) planner.

    SELECTED_MAP=5 TIMEALLOTED=200 RUN_SEED=1 python planners/mdn/run.py

Simulator and loop are the shared `sim` / `aipp`; settings: see sim/flight.py plus the planner's own below.

    MDN_CHECKPOINT   network weights (default planners/mdn/checkpoints/new_MDN_1200.pth)
    MDN_SELECT       how a plan is chosen from the mixture: "sample" (draw a component with its probability; default)
                     or "argmax" (always the most likely component, deterministic)
    RUN_SEED         seeds numpy and torch, which makes the "sample" draws repeatable (unset: not seeded)
The belief normalization comes from HIGHOPT_DATASET_NAIP_141026.pt, fixed in training/mdn/MDN_periodic_eval_headingremoved.py.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]       # scripts/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from planners.mdn.planner import DEFAULT_CHECKPOINT, MDNPlanner, import_mdn_module
from sim import FlightSettings, run_flight
from sim.flight import GRID


def main():
    settings = FlightSettings.from_env(
        output_prefix="mdn", plot_label="MDN",
        selected_map=55, timealloted=4000, execution_chunk=20,
    )
    module = import_mdn_module()                # loads the dataset the normalization comes from; seed after, as the other planners do
    run_seed = os.environ.get("RUN_SEED")
    if run_seed is not None:
        np.random.seed(int(run_seed))
        torch.manual_seed(int(run_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(run_seed))
    planner = MDNPlanner(
        GRID,
        checkpoint_path=Path(os.environ.get("MDN_CHECKPOINT", str(DEFAULT_CHECKPOINT))),
        select=os.environ.get("MDN_SELECT", "sample"),
        module=module,
    )
    print(f"MDN planner: {planner.num_components} components, plan chosen by {planner.select}", flush=True)
    run_flight(planner, settings)


if __name__ == "__main__":
    main()
