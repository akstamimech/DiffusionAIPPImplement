"""
The ONNX MDN planner as the mission loop sees it: belief and pose in, a FlightPlan out.

The network math (input normalization, the position marker, choosing a component, denormalization, the spline) lives in
onnx_reference.py, the single-file reference an external port follows and the one its self-test checks against PyTorch. This
wrapper adds what the mission needs on top of it: keeping the plan inside the padded field, timing, the random generator for
sampled plans, and the FlightPlan type. Needs onnxruntime.

A plan is one of the mixture's K candidate trajectories: `select="sample"` draws one with the model's probabilities (default,
like the PyTorch planner), `select="argmax"` always flies the most likely one. The draws come from numpy's generator seeded
with `seed`, so a seeded flight is repeatable, but the sequence is not the one torch's generator gives the PyTorch planner:
only argmax flights are expected to equal the PyTorch planner's.
"""
import time
from dataclasses import dataclass

import numpy as np

from aipp.config import GridSpec
from aipp.interfaces import FlightPlan

from .onnx_reference import SELECT_MODES, Planner as _Network


@dataclass(frozen=True)
class PlannerConfig:
    padding_cells: float = 2.0          # plans stay this many grid steps inside the field edge


class MDNOnnxPlanner:
    def __init__(self, model_path, deploy_json, grid: GridSpec, select="sample", seed=None, config: PlannerConfig = PlannerConfig(), threads=None):
        if select not in SELECT_MODES:
            raise ValueError(f"select must be one of {SELECT_MODES}, got {select!r}")
        self.grid = grid
        self.config = config
        self.select = select
        self.rng = np.random.default_rng(seed)
        self.network = _Network(model_path, deploy_json, threads=threads)
        self.num_components = self.network.num_components

    @property
    def z_range(self):
        w = self.network.w
        return float(w["z_min_m"]), float(w["z_max_m"])

    def _inside(self, points):
        g, pad = self.grid, self.grid.step * self.config.padding_cells
        z_min, z_max = self.z_range
        points[:, 0] = np.clip(points[:, 0], g.xmin + pad, g.xmax - pad)
        points[:, 1] = np.clip(points[:, 1], g.ymin + pad, g.ymax - pad)
        points[:, 2] = np.clip(points[:, 2], z_min, z_max)
        return points

    def mixture(self, belief, pose):
        """The model's whole distribution for this belief: (pi [K], waypoints [K, 8, 3] in meters, unclamped)."""
        position = np.asarray(pose, dtype=np.float64).reshape(3)
        return self.network.mixture(belief.mean_map(), belief.var_map(), position)

    def plan(self, belief, pose) -> FlightPlan:
        mean_map, var_map = belief.mean_map(), belief.var_map()
        started = time.time()
        position = np.asarray(pose, dtype=np.float64).reshape(3)
        pi, components = self.network.predict_mixture(*self.network.build_inputs(mean_map, var_map, position))
        waypoints = self.network.denormalize(components[self.network.choose(pi, self.select, self.rng)])          # (8, 3)
        path = self.network.cubic_spline(position, waypoints)                                                    # (41, 3)
        return FlightPlan(waypoints=self._inside(waypoints), path=self._inside(path), seconds=time.time() - started)
