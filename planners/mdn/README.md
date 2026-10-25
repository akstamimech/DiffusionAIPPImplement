# planners/mdn: mixture density network planner

The imitation network (`training/imitatetrans`) with a Gaussian-mixture head instead of a single regressed output
(`training/mdn/MDN_periodic_eval_headingremoved.py`). For one belief it predicts K = 4 candidate trajectories (each an
8-waypoint set) and a probability for each; a plan is one of them.

    SELECTED_MAP=5 TIMEALLOTED=200 RUN_SEED=1 python planners/mdn/run.py

| file | what |
|---|---|
| `planner.py` | `MDNPlanner`: rebuilds the model from a checkpoint, picks one component per replan, splines and clamps it like the other PyTorch planners |
| `run.py` | flies one map in the shared simulator |
| `checkpoints/` | trained weights (`new_MDN_1200.pth`, epoch 1200, K = 4, normalized with `HIGHOPT_DATASET_NAIP_141026.pt`) |

Settings (besides the shared ones in `sim/README.md`):

| variable | default | meaning |
|---|---|---|
| `MDN_CHECKPOINT` | `planners/mdn/checkpoints/new_MDN_1200.pth` | network weights |
| `MDN_SELECT` | `sample` | `sample`: draw a component with its probability; `argmax`: always the most likely one (deterministic) |
| `RUN_SEED` | unset | seeds numpy and torch, which makes the `sample` draws repeatable |

How a plan is chosen: the logits become probabilities with a softmax; `sample` draws a component from them, `argmax` takes the
largest. The component's mean trajectory is flown as it is. The mixture's scales (sigma) are not used at flight time.
Randomness therefore comes from *which* trajectory is drawn, never from noise added to one, so a plan is always a complete
route, never a blend of routes.

The number of components is fixed by the model definition; `MDNPlanner` refuses a checkpoint trained with another K and says so.
The belief normalization comes from HIGHOPT_DATASET_NAIP_141026.pt, set in the training module.

Tests: `tests/test_mission.py` (`MDNPlannerTests`: the mixture is a distribution over four trajectories, argmax flies the most
likely component, sampling only ever returns one of the four components and is repeatable with a seed, plans stay inside the
padded field, a checkpoint with a different K is refused) and `tests/test_golden_flights.py` (planner `mdn`: an argmax flight
and a seeded sampled flight; recorded from the planner itself, there is no legacy script to compare with).

ONNX export for the drone (fp32, INT8, 16 bit, one network call per plan, numpy + onnxruntime only):
[`planners/mdn_onnx`](../mdn_onnx/README.md). With the fp32 file its `argmax` flight equals this planner's argmax flight, pose for pose.
