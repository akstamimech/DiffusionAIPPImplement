"""
Reference runtime for the exported mixture density (MDN) planner: numpy + onnxruntime only (no PyTorch).

    pip install numpy onnxruntime
    python onnx_reference.py --model allrows_MDN_450_int8.onnx --selftest

The ONNX file contains the WHOLE network: one call maps the belief to a Gaussian mixture over the 8 control waypoints, given as
K = 4 candidate trajectories and a weight for each (pi = softmax of the logits). A plan is ONE of the candidates:
  "argmax"  the most likely one (deterministic)
  "sample"  one drawn with probability pi (what the PyTorch planner does by default); needs a random generator
Everything around the call is here: input normalization, rendering the agent-position marker, choosing the component,
denormalization to meters, and the cubic spline through the waypoints. All constants come from allrows_MDN_450_deploy.json.
The per-component scales of the mixture are not exported: they only matter for training.

Typical use on the robot (once per replan):

    planner = Planner("allrows_MDN_450_int8.onnx", "allrows_MDN_450_deploy.json")
    waypoints, dense_path = planner.plan(mean_map, var_map, position_xyz, select="sample", rng=np.random.default_rng(1))
        mean_map, var_map : float arrays [51, 51], rows = y, columns = x (the GP posterior mean and variance
                            on the 2 m grid over the 100 m x 100 m field)
        position_xyz      : (x, y, z) of the agent in meters (z in 10..40)
    -> waypoints [8, 3] meters (the chosen component), dense_path [41, 3] (spline through the current
       position and the 8 waypoints, 5 points per segment, to be flown point by point).

The belief-map branch inside the graph is recomputed on every call; with a single call per plan that is one pass.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
SELECT_MODES = ("sample", "argmax")


class Planner:
    def __init__(self, model_path, deploy_json, threads=None):
        self.meta = json.loads(Path(deploy_json).read_text())
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.n = self.meta["normalization"]
        self.w = self.meta["world"]
        self.num_waypoints = self.meta["policy"]["num_waypoints"]
        self.num_components = self.meta["policy"]["num_components"]

    # ----- inputs -----
    def _normalize_position(self, p):
        w = self.w
        return np.array([p[0] * 2 / w["xy_scale_m"] - 1, p[1] * 2 / w["xy_scale_m"] - 1,
                         (p[2] - w["z_min_m"]) * 2 / (w["z_max_m"] - w["z_min_m"]) - 1], dtype=np.float32)

    def build_inputs(self, mean_map, var_map, position_xyz):
        n, w = self.n, self.w
        grid = w["grid"]
        marker = np.zeros((grid, grid), dtype=np.float32)
        cx = int(np.clip(np.round(position_xyz[0] / w["xy_scale_m"] * (grid - 1)), 0, grid - 1))
        cy = int(np.clip(np.round(position_xyz[1] / w["xy_scale_m"] * (grid - 1)), 0, grid - 1))
        marker[cy, cx] = 1.0                                         # row = y, column = x
        maps = np.stack([(np.asarray(mean_map, np.float32) - n["mean_center"]) / n["mean_scale"],
                         (np.asarray(var_map, np.float32) - n["var_center"]) / n["var_scale"], marker])[None]
        tv = (np.log1p(max(float(np.sum(var_map)), 0.0)) - n["total_variance_center"]) / n["total_variance_scale"]
        return (maps.astype(np.float32), self._normalize_position(position_xyz)[None],
                np.array([[tv]], dtype=np.float32))

    # ----- the network: one call -----
    def predict_mixture(self, maps, pos, tv):
        """-> (pi [K] float64, components [K, 3, 8] normalized xyz in [-1, 1]) for a single belief (batch 1)."""
        logits, components = self.session.run(None, {"meanvarmarker_map": maps, "current_position": pos, "total_variance_condition": tv})
        z = logits[0].astype(np.float64)
        pi = np.exp(z - z.max())
        return pi / pi.sum(), components[0]

    def choose(self, pi, select="argmax", rng=None):
        """Index of the component to fly."""
        if select == "argmax":
            return int(np.argmax(pi))
        if select == "sample":
            if rng is None:
                raise ValueError('select="sample" needs a random generator, e.g. np.random.default_rng(seed)')
            return int(rng.choice(len(pi), p=pi))
        raise ValueError(f"select must be one of {SELECT_MODES}, got {select!r}")

    def denormalize(self, wp):                                       # [3,8] (or [1,3,8]) normalized -> [8,3] meters
        w = self.w
        wp = np.asarray(wp)
        if wp.ndim == 3:
            wp = wp[0]
        xy = (wp[:2].T + 1.0) * (w["xy_scale_m"] / 2.0)
        z = (wp[2] + 1.0) * ((w["z_max_m"] - w["z_min_m"]) / 2.0) + w["z_min_m"]
        out = np.concatenate([xy, z[:, None]], axis=1).astype(np.float64)
        out[:, :2] = np.clip(out[:, :2], 0.0, w["xy_scale_m"])
        out[:, 2] = np.clip(out[:, 2], w["z_min_m"], w["z_max_m"])
        return out

    @staticmethod
    def cubic_spline(start_xyz, waypoints, samples_per_segment=5, eps=1e-9):
        """Natural cubic spline through [start, waypoints], parametrized by cumulative chord length
        (same construction as the training code); returns [samples_per_segment * K + 1, 3]."""
        pts = np.vstack([np.asarray(start_xyz, float)[None], waypoints]).astype(np.float64)
        h = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), eps)
        N = len(pts)
        A = np.zeros((N, N)); rhs = np.zeros((N, 3)); A[0, 0] = A[-1, -1] = 1.0
        for i in range(1, N - 1):
            A[i, i - 1], A[i, i], A[i, i + 1] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
            rhs[i] = 6 * ((pts[i + 1] - pts[i]) / h[i] - (pts[i] - pts[i - 1]) / h[i - 1])
        M = np.linalg.solve(A, rhs)
        out = []
        for i in range(N - 1):
            tau = np.linspace(0, 1, samples_per_segment + 1)[:-1] * h[i]
            a_, b_ = (h[i] - tau)[:, None], tau[:, None]
            out.append(M[i] * a_ ** 3 / (6 * h[i]) + M[i + 1] * b_ ** 3 / (6 * h[i])
                       + (pts[i] - M[i] * h[i] ** 2 / 6) * (a_ / h[i]) + (pts[i + 1] - M[i + 1] * h[i] ** 2 / 6) * (b_ / h[i]))
        out.append(pts[-1:])
        return np.vstack(out)

    def mixture(self, mean_map, var_map, position_xyz):
        """The model's whole distribution for a belief: (pi [K], waypoints_m [K, 8, 3])."""
        pi, components = self.predict_mixture(*self.build_inputs(mean_map, var_map, position_xyz))
        return pi, np.stack([self.denormalize(c) for c in components])

    def plan(self, mean_map, var_map, position_xyz, select="argmax", rng=None):
        pi, components = self.predict_mixture(*self.build_inputs(mean_map, var_map, position_xyz))
        waypoints = self.denormalize(components[self.choose(pi, select, rng)])
        return waypoints, self.cubic_spline(position_xyz, waypoints)


def selftest(model, deploy, cases, return_pi_errors=False):
    """Reproduce the PyTorch fp32 mixture on the reference cases. Returns the per-case worst waypoint difference (meters) over all
    components; the largest difference between the mixture weights is printed (and returned too with return_pi_errors)."""
    import time
    planner = Planner(model, deploy)
    z = np.load(cases)
    errs, pi_errs = [], []
    t0 = time.time()
    for i in range(len(z["position_xyz"])):
        pi, components = planner.predict_mixture(*planner.build_inputs(z["mean_map"][i], z["var_map"][i], z["position_xyz"][i]))
        wp = np.stack([planner.denormalize(c) for c in components])                    # [K, 8, 3]
        errs.append(np.abs(wp - z["expected_waypoints_m"][i]).max())
        pi_errs.append(np.abs(pi - z["expected_pi"][i]).max())
    dt = (time.time() - t0) / len(errs)
    print(f"{len(errs)} reference cases: max abs component-waypoint difference vs the PyTorch fp32 policy {max(errs):.3f} m "
          f"(mean of per-case max {np.mean(errs):.3f} m); max difference of the mixture weights {max(pi_errs):.4f}; "
          f"{dt * 1000:.1f} ms per plan on this machine (1 network call)")
    return (errs, pi_errs) if return_pi_errors else errs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(HERE / "allrows_MDN_450_int8.onnx"))
    p.add_argument("--deploy", default=str(HERE / "allrows_MDN_450_deploy.json"))
    p.add_argument("--cases", default=str(HERE / "allrows_MDN_450_reference_cases.npz"))
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        selftest(a.model, a.deploy, a.cases)
    else:
        print(__doc__)
