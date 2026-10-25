"""
The mixture density network planner: the imitation network with a Gaussian-mixture head (training/mdn).

One forward pass gives K candidate trajectories (each an 8-waypoint set) and a probability for each. A plan is one of them:
a candidate drawn with those probabilities ("sample", the default, like the diffusion planner's random draw) or the most
likely one ("argmax", deterministic). Its waypoints then go through the same splining and clamping as every other
PyTorch planner (planners/_torch_policy.py). The scales (sigma) of the mixture are not used at flight time.
"""
import os
import sys
import time
from pathlib import Path

import torch

from aipp.config import GridSpec
from aipp.interfaces import FlightPlan

from planners._torch_policy import TorchPolicyPlanner, load_state_dict_into

ROOT = Path(__file__).resolve().parents[2]
TRAINING_DIR = ROOT                                                # training.mdn.MDN_periodic_eval_headingremoved: network + normalization
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent / "checkpoints" / "new_MDN_1200.pth"
SELECT_MODES = ("sample", "argmax")


def import_mdn_module():
    """The MDN training module derives the belief normalization constants from HIGHOPT_DATASET_NAIP_141026.pt when imported."""
    if str(TRAINING_DIR) not in sys.path:
        sys.path.insert(0, str(TRAINING_DIR))
    from training.mdn import MDN_periodic_eval_headingremoved as mdn
    return mdn


class MDNPlanner(TorchPolicyPlanner):
    def __init__(self, grid: GridSpec, checkpoint_path=None, select="sample", module=None):
        if select not in SELECT_MODES:
            raise ValueError(f"select must be one of {SELECT_MODES}, got {select!r}")
        mdn = module or import_mdn_module()
        path = Path(checkpoint_path or DEFAULT_CHECKPOINT)
        model = mdn.WaypointPredictor().to(mdn.device)
        # the number of components is fixed by the architecture; say so clearly if the checkpoint was trained with another K
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model_state_dict", state) if isinstance(state, dict) else state
        k_checkpoint = state["mixturehead.logit_mlp.3.weight"].shape[0]
        if k_checkpoint != model.mixturehead.K:
            raise ValueError(f"{path.name} has {k_checkpoint} mixture components but the model in "
                             f"training/mdn/MDN_periodic_eval_headingremoved.py is built with {model.mixturehead.K}")
        load_state_dict_into(mdn, model, path)
        model.eval()
        mdn.model = model
        super().__init__(mdn, model, grid)
        self.select = select
        self.num_components = k_checkpoint

    @torch.no_grad()
    def mixture(self, belief, pose):
        """The model's distribution for this belief: (weights pi [K], means [K, 3, 8] normalized, position_world [1, 3])."""
        maps, position_model, total_variance, position_world = self.conditioning(belief, pose)
        logits, means, _ = self.model(maps, position_model, total_variance)
        return torch.softmax(logits, dim=1)[0], means[0], position_world

    @torch.no_grad()
    def plan(self, belief, pose) -> FlightPlan:
        started = time.time()
        self.model.eval()
        maps, position_model, total_variance, position_world = self.conditioning(belief, pose)
        logits, means, _ = self.model(maps, position_model, total_variance)
        normalized = self.m.select_waypoints(logits, means, self.select)       # one component's trajectory, [1, 3, 8]
        return self.to_plan(normalized[0], position_world, started)
