"""
The mission loop and the planner wrapper, tested without the simulator's ground truth.

Mission tests use stub collaborators and a fake clock, so they cover what the golden regression cannot (it runs with no
wall-clock budget and no pacing): warm-up, when replans happen, the wall-clock budget, step pacing, observers.
The planner test checks the wrapper against the original composition of the reference network calls.

Run:  python tests/test_mission.py
"""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ONNX_DIR = ROOT / "planners" / "diffusion_onnx"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aipp import FlightPlan, GridSpec, Mission, MissionConfig, PathFollower  # noqa: E402
from sim import PointMassVehicle  # noqa: E402

GRID = GridSpec()
Z_RANGE = (10.0, 40.0)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class StubBelief:
    """Just the surface the mission uses; avoids building a 2601 x 2601 covariance for every test."""
    def __init__(self):
        self.updates = 0

    def mean_map(self):
        return np.zeros((GRID.ny, GRID.nx))

    def var_map(self):
        return np.ones((GRID.ny, GRID.nx))

    def update(self, H, z, noise_var):
        self.updates += 1

    def total_variance(self):
        return 100.0 - self.updates


class StubSensor:
    def __init__(self, clock=None, seconds_per_measurement=0.0):
        self.clock, self.seconds = clock, seconds_per_measurement
        self.poses = []

    def measure(self, pose):
        self.poses.append(tuple(pose))
        if self.clock is not None:
            self.clock.now += self.seconds
        return np.zeros((0, GRID.n_cells)), np.zeros(0), 0.01


class LinePlanner:
    """Plans a straight line of `points` points, 2 m apart in x, starting one step ahead of the current pose."""
    z_range = (10.0, 40.0)

    def __init__(self, points=20):
        self.points, self.calls = points, []

    def plan(self, belief, pose):
        self.calls.append(tuple(pose))
        path = np.array([[pose[0] + 2.0 * (i + 1), pose[1], pose[2]] for i in range(self.points)])
        return FlightPlan(waypoints=path[::5][:8].copy(), path=path, seconds=0.01)


def make_mission(planner, chunk=5, clock=None, sensor=None, **config):
    clock = clock or FakeClock()
    vehicle = PointMassVehicle((4.0, 4.0, 10.0), GRID, Z_RANGE)
    mission = Mission(StubBelief(), sensor or StubSensor(), planner, PathFollower(GRID, Z_RANGE, chunk), vehicle,
                      MissionConfig(**config), clock=clock, sleep=clock.sleep)
    return mission, vehicle, clock


class MissionLoop(unittest.TestCase):
    def test_warmup_flies_toward_goal_then_first_plan_at_step_two(self):
        planner = LinePlanner()
        mission, vehicle, _ = make_mission(planner)
        result = mission.run(5)
        phases = [r.phase for r in result.records]
        self.assertEqual(phases, ["warmup", "warmup", "flight", "flight", "flight"])
        self.assertEqual([r.replanned for r in result.records], [False, False, True, False, False])
        self.assertEqual(len(planner.calls), 1)
        # the two warm-up steps move toward (80, 80, 10): up and to the right, altitude unchanged
        first, second = result.records[0].pose, result.records[1].pose
        self.assertTrue(4.0 < first[0] < second[0] and 4.0 < first[1] < second[1])
        self.assertEqual((first[2], second[2]), (10.0, 10.0))
        # the plan was requested from where the warm-up ended
        self.assertEqual(planner.calls[0], tuple(second))

    def test_replans_every_execution_chunk(self):
        planner = LinePlanner(points=20)
        mission, _, _ = make_mission(planner, chunk=5)
        result = mission.run(15)
        self.assertEqual([r.ts for r in result.records if r.replanned], [2, 7, 12])

    def test_replans_when_plan_runs_out_before_chunk(self):
        planner = LinePlanner(points=5)
        mission, _, _ = make_mission(planner, chunk=40)
        result = mission.run(14)
        self.assertEqual([r.ts for r in result.records if r.replanned], [2, 7, 12])

    def test_every_step_measures_at_the_new_pose_and_updates_the_belief(self):
        sensor = StubSensor()
        mission, _, _ = make_mission(LinePlanner(), sensor=sensor)
        result = mission.run(8)
        self.assertEqual(sensor.poses, [tuple(r.pose) for r in result.records])
        self.assertEqual(mission.belief.updates, 8)
        self.assertEqual([r.total_variance for r in result.records], [99.0 - i for i in range(8)])

    def test_records_describe_the_plan_still_ahead(self):
        mission, _, _ = make_mission(LinePlanner(points=20), chunk=40)
        result = mission.run(6)
        warmup, flight = result.records[:2], result.records[2:]
        for r in warmup:
            self.assertEqual((r.planned_path_xy, r.control_waypoints_xy), ([], []))
        self.assertTrue(result.records[2].replanned and result.records[2].plan is not None)
        counts = [len(r.planned_path_xy) for r in flight]
        self.assertEqual(counts, sorted(counts, reverse=True))        # shrinks as points are consumed
        self.assertTrue(all(len(r.control_waypoints_xy) > 0 for r in flight))

    def test_empty_plan_holds_position(self):
        class EmptyPlanner:
            z_range = (10.0, 40.0)

            def plan(self, belief, pose):
                return FlightPlan(waypoints=np.zeros((0, 3)), path=np.zeros((0, 3)), seconds=0.0)
        mission, _, _ = make_mission(EmptyPlanner())
        result = mission.run(6)
        flight_poses = {tuple(r.pose) for r in result.records[2:]}
        self.assertEqual(len(flight_poses), 1)                         # not moving
        self.assertTrue(all(r.planned_path_xy == [] for r in result.records))

    def test_observers_see_each_step_before_pacing_and_wall_time_is_set_after(self):
        seen = []
        mission, _, _ = make_mission(LinePlanner(), min_step_seconds=0.5)
        result = mission.run(4, observers=[lambda r: seen.append((r.ts, math.isnan(r.wall_time)))])
        self.assertEqual(seen, [(0, True), (1, True), (2, True), (3, True)])
        self.assertTrue(all(not math.isnan(r.wall_time) for r in result.records))


class Pacing(unittest.TestCase):
    def test_fast_steps_are_padded_to_the_floor(self):
        mission, _, clock = make_mission(LinePlanner(), min_step_seconds=1 / 3)
        result = mission.run(6)
        self.assertEqual(len(clock.sleeps), 6)
        np.testing.assert_allclose(clock.sleeps, 1 / 3)
        np.testing.assert_allclose([r.wall_time for r in result.records], [(i + 1) / 3 for i in range(6)])

    def test_slow_steps_are_left_alone(self):
        clock = FakeClock()
        mission, _, _ = make_mission(LinePlanner(), clock=clock, sensor=StubSensor(clock, 1.0), min_step_seconds=1 / 3)
        mission.run(4)
        self.assertEqual(clock.sleeps, [])

    def test_no_pacing_by_default(self):
        mission, _, clock = make_mission(LinePlanner())
        mission.run(4)
        self.assertEqual(clock.sleeps, [])


class WallClockBudget(unittest.TestCase):
    def test_stops_starting_steps_once_the_budget_is_spent(self):
        clock = FakeClock()
        mission, _, _ = make_mission(LinePlanner(), clock=clock, sensor=StubSensor(clock, 1.0), wallclock_seconds=3.5)
        result = mission.run(10)
        self.assertEqual(len(result.records), 4)                       # steps start at t = 0, 1, 2, 3; t = 4 is over budget
        self.assertTrue(result.stopped_early)
        self.assertEqual(result.flight_seconds, 4.0)

    def test_zero_budget_means_unconstrained(self):
        clock = FakeClock()
        mission, _, _ = make_mission(LinePlanner(), clock=clock, sensor=StubSensor(clock, 1000.0), wallclock_seconds=0.0)
        result = mission.run(5)
        self.assertEqual(len(result.records), 5)
        self.assertFalse(result.stopped_early)


class PlannerWrapper(unittest.TestCase):
    MODEL = ONNX_DIR / "allrows_1600_fp32.onnx"
    DEPLOY = ONNX_DIR / "allrows_1600_deploy.json"

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("onnxruntime not installed")
        if not cls.MODEL.exists():
            raise unittest.SkipTest(f"{cls.MODEL.name} not found")

    def belief(self):
        """Just the two maps a planner reads from a belief."""
        rng = np.random.default_rng(5)
        mean = np.clip(0.2 + 0.1 * rng.standard_normal((51, 51)), 0.0, 1.0)
        var = np.clip(0.004 * rng.random((51, 51)), 1e-6, None)

        class MapsBelief:
            def mean_map(self):
                return mean

            def var_map(self):
                return var
        return MapsBelief(), mean, var

    def test_matches_the_original_composition(self):
        from planners.diffusion_onnx.planner import DiffusionPlanner
        from planners.diffusion_onnx.onnx_sample_reference import Planner

        belief, mean, var = self.belief()
        pose = (30.0, 44.0, 16.0)
        plan = DiffusionPlanner(self.MODEL, self.DEPLOY, GRID, threads=1, seed=3).plan(belief, pose)

        # what the pre-refactor script did, step by step
        net = Planner(self.MODEL, self.DEPLOY, threads=1, seed=3)
        position = np.asarray(pose, dtype=np.float64).reshape(3)
        maps, pos_n, tv = net.build_inputs(mean, var, position)
        waypoints = net.denormalize(net.sample_normalized(maps, pos_n, tv, eta=0.0, clip_x0=True, num_steps=None))
        dense = net.cubic_spline(position, waypoints).T.copy()
        controls = waypoints.T.copy()
        pad, (zmin, zmax) = GRID.step * 2, (10.0, 40.0)
        for arr in (dense, controls):
            arr[0] = np.clip(arr[0], GRID.xmin + pad, GRID.xmax - pad)
            arr[1] = np.clip(arr[1], GRID.ymin + pad, GRID.ymax - pad)
            arr[2] = np.clip(arr[2], zmin, zmax)

        np.testing.assert_array_equal(plan.path, dense.T)
        np.testing.assert_array_equal(plan.waypoints, controls.T)
        self.assertEqual(plan.path.shape, (41, 3))
        self.assertEqual(plan.waypoints.shape, (8, 3))
        self.assertGreater(plan.seconds, 0.0)

    def test_plan_stays_inside_the_padded_field_and_altitude_band(self):
        from planners.diffusion_onnx.planner import DiffusionPlanner

        belief, _, _ = self.belief()
        planner = DiffusionPlanner(self.MODEL, self.DEPLOY, GRID, threads=1, seed=0)
        self.assertEqual(planner.z_range, (10.0, 40.0))
        for pose in [(4.0, 4.0, 10.0), (96.0, 96.0, 40.0), (50.0, 2.0, 25.0)]:
            plan = planner.plan(belief, pose)
            for pts in (plan.path, plan.waypoints):
                self.assertTrue(np.all(pts[:, :2] >= 4.0) and np.all(pts[:, :2] <= 96.0))
                self.assertTrue(np.all(pts[:, 2] >= 10.0) and np.all(pts[:, 2] <= 40.0))

    def test_same_seed_same_plan_different_seed_different_plan(self):
        from planners.diffusion_onnx.planner import DiffusionPlanner

        belief, _, _ = self.belief()
        make = lambda seed: DiffusionPlanner(self.MODEL, self.DEPLOY, GRID, threads=1, seed=seed).plan(belief, (30.0, 44.0, 16.0))
        np.testing.assert_array_equal(make(1).path, make(1).path)
        self.assertFalse(np.array_equal(make(1).path, make(2).path))      # the initial noise comes from the seeded generator


class ImitationOnnxPlannerWrapper(unittest.TestCase):
    DIR = ROOT / "planners" / "imitatetrans_onnx"
    MODEL, DEPLOY = DIR / "allrows_imitate_350_fp32.onnx", DIR / "allrows_imitate_350_deploy.json"

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("onnxruntime not installed")
        if not cls.MODEL.exists():
            raise unittest.SkipTest(f"{cls.MODEL.name} not found")

    def belief(self):
        rng = np.random.default_rng(5)
        mean = np.clip(0.2 + 0.1 * rng.standard_normal((51, 51)), 0.0, 1.0)
        var = np.clip(0.004 * rng.random((51, 51)), 1e-6, None)

        class MapsBelief:
            def mean_map(self):
                return mean

            def var_map(self):
                return var
        return MapsBelief(), mean, var

    def test_matches_the_plain_composition_of_reference_calls(self):
        from planners.imitatetrans_onnx.onnx_reference import Planner
        from planners.imitatetrans_onnx.planner import ImitationOnnxPlanner

        belief, mean, var = self.belief()
        pose = (30.0, 44.0, 16.0)
        plan = ImitationOnnxPlanner(self.MODEL, self.DEPLOY, GRID, threads=1).plan(belief, pose)

        net = Planner(self.MODEL, self.DEPLOY, threads=1)
        position = np.asarray(pose, dtype=np.float64)
        waypoints = net.denormalize(net.predict_normalized(*net.build_inputs(mean, var, position)))
        dense = net.cubic_spline(position, waypoints)
        for arr in (dense, waypoints):
            arr[:, 0] = np.clip(arr[:, 0], 4.0, 96.0)
            arr[:, 1] = np.clip(arr[:, 1], 4.0, 96.0)
            arr[:, 2] = np.clip(arr[:, 2], 10.0, 40.0)
        np.testing.assert_array_equal(plan.path, dense)
        np.testing.assert_array_equal(plan.waypoints, waypoints)
        self.assertEqual((plan.path.shape, plan.waypoints.shape), ((41, 3), (8, 3)))

    def test_is_deterministic_and_stays_inside_the_padded_field(self):
        from planners.imitatetrans_onnx.planner import ImitationOnnxPlanner

        belief, _, _ = self.belief()
        planner = ImitationOnnxPlanner(self.MODEL, self.DEPLOY, GRID, threads=1)
        self.assertEqual(planner.z_range, (10.0, 40.0))
        for pose in [(4.0, 4.0, 10.0), (96.0, 96.0, 40.0), (50.0, 2.0, 25.0)]:
            a, b = planner.plan(belief, pose), planner.plan(belief, pose)
            np.testing.assert_array_equal(a.path, b.path)                 # no sampling noise: one forward pass
            for pts in (a.path, a.waypoints):
                self.assertTrue(np.all(pts[:, :2] >= 4.0) and np.all(pts[:, :2] <= 96.0))
                self.assertTrue(np.all(pts[:, 2] >= 10.0) and np.all(pts[:, 2] <= 40.0))

    def test_reference_cases_reproduce_the_pytorch_policy(self):
        cases = self.DIR / "allrows_imitate_350_reference_cases.npz"
        if not cases.exists():
            self.skipTest("reference cases not built")
        from planners.imitatetrans_onnx.onnx_reference import selftest

        errs = selftest(self.MODEL, self.DEPLOY, cases)
        self.assertLess(max(errs), 0.01)                                  # fp32 ONNX == PyTorch to well under a centimeter


class MDNOnnxPlannerWrapper(unittest.TestCase):
    DIR = ROOT / "planners" / "mdn_onnx"
    MODEL, DEPLOY = DIR / "allrows_MDN_450_fp32.onnx", DIR / "allrows_MDN_450_deploy.json"

    @classmethod
    def setUpClass(cls):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("onnxruntime not installed")
        if not cls.MODEL.exists():
            raise unittest.SkipTest(f"{cls.MODEL.name} not found")

    def belief(self):
        rng = np.random.default_rng(5)
        mean = np.clip(0.2 + 0.1 * rng.standard_normal((51, 51)), 0.0, 1.0)
        var = np.clip(0.004 * rng.random((51, 51)), 1e-6, None)

        class MapsBelief:
            def mean_map(self):
                return mean

            def var_map(self):
                return var
        return MapsBelief(), mean, var

    @staticmethod
    def clamp(arr):
        arr[:, 0] = np.clip(arr[:, 0], 4.0, 96.0)
        arr[:, 1] = np.clip(arr[:, 1], 4.0, 96.0)
        arr[:, 2] = np.clip(arr[:, 2], 10.0, 40.0)
        return arr

    def test_argmax_matches_the_plain_composition_of_reference_calls(self):
        from planners.mdn_onnx.onnx_reference import Planner
        from planners.mdn_onnx.planner import MDNOnnxPlanner

        belief, mean, var = self.belief()
        pose = (30.0, 44.0, 16.0)
        plan = MDNOnnxPlanner(self.MODEL, self.DEPLOY, GRID, select="argmax", threads=1).plan(belief, pose)

        net = Planner(self.MODEL, self.DEPLOY, threads=1)
        position = np.asarray(pose, dtype=np.float64)
        pi, components = net.predict_mixture(*net.build_inputs(mean, var, position))
        waypoints = net.denormalize(components[int(np.argmax(pi))])
        np.testing.assert_array_equal(plan.path, self.clamp(net.cubic_spline(position, waypoints)))
        np.testing.assert_array_equal(plan.waypoints, self.clamp(waypoints))
        self.assertEqual((plan.path.shape, plan.waypoints.shape), ((41, 3), (8, 3)))

    def test_argmax_is_deterministic_and_every_plan_stays_inside_the_padded_field(self):
        from planners.mdn_onnx.planner import MDNOnnxPlanner

        belief, _, _ = self.belief()
        for select in ("argmax", "sample"):
            planner = MDNOnnxPlanner(self.MODEL, self.DEPLOY, GRID, select=select, seed=3, threads=1)
            self.assertEqual(planner.z_range, (10.0, 40.0))
            for pose in [(4.0, 4.0, 10.0), (96.0, 96.0, 40.0), (50.0, 2.0, 25.0)]:
                plan = planner.plan(belief, pose)
                for pts in (plan.path, plan.waypoints):
                    self.assertTrue(np.all(pts[:, :2] >= 4.0) and np.all(pts[:, :2] <= 96.0))
                    self.assertTrue(np.all(pts[:, 2] >= 10.0) and np.all(pts[:, 2] <= 40.0))
        argmax = MDNOnnxPlanner(self.MODEL, self.DEPLOY, GRID, select="argmax", threads=1)
        np.testing.assert_array_equal(argmax.plan(belief, (30.0, 44.0, 16.0)).path, argmax.plan(belief, (30.0, 44.0, 16.0)).path)

    def test_sampling_follows_the_mixture_weights_and_the_seed(self):
        from planners.mdn_onnx.planner import MDNOnnxPlanner

        belief, _, _ = self.belief()
        pose = (30.0, 44.0, 16.0)
        make = lambda seed: MDNOnnxPlanner(self.MODEL, self.DEPLOY, GRID, select="sample", seed=seed, threads=1)
        planner = make(1)
        pi, components = planner.mixture(belief, pose)
        flown = [self.clamp(c.copy()) for c in components]                                    # what each component becomes inside the padded field
        counts = np.zeros(len(pi))
        n = 400
        for _ in range(n):
            wp = planner.plan(belief, pose).waypoints
            counts[int(np.argmin([np.abs(wp - f).max() for f in flown]))] += 1
        np.testing.assert_allclose(counts / n, pi, atol=0.09)                                 # the draws follow pi (binomial s.d. <= 0.025)
        np.testing.assert_array_equal(make(7).plan(belief, pose).path, make(7).plan(belief, pose).path)
        paths = {tuple(make(s).plan(belief, pose).path.ravel()[:5]) for s in range(12)}
        if (pi > 0.1).sum() > 1:                                                              # a belief where the mixture is genuinely split
            self.assertGreater(len(paths), 1)

    def test_rejects_an_unknown_selection_rule(self):
        from planners.mdn_onnx.planner import MDNOnnxPlanner

        with self.assertRaisesRegex(ValueError, "select must be one of"):
            MDNOnnxPlanner(self.MODEL, self.DEPLOY, GRID, select="median")

    def test_reference_cases_reproduce_the_pytorch_mixture(self):
        cases = self.DIR / "allrows_MDN_450_reference_cases.npz"
        if not cases.exists():
            self.skipTest("reference cases not built")
        from planners.mdn_onnx.onnx_reference import selftest

        errs, pi_errs = selftest(self.MODEL, self.DEPLOY, cases, return_pi_errors=True)
        self.assertLess(max(errs), 0.01)                                  # fp32 ONNX == PyTorch to well under a centimeter, every component
        self.assertLess(max(pi_errs), 1e-4)


class MDNPlannerTests(unittest.TestCase):
    CHECKPOINT = ROOT / "planners" / "mdn" / "checkpoints" / "new_MDN_1200.pth"

    @classmethod
    def setUpClass(cls):
        try:
            import torch  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("torch not installed")
        if not cls.CHECKPOINT.exists():
            raise unittest.SkipTest(f"{cls.CHECKPOINT.name} not found")
        from planners.mdn.planner import MDNPlanner, import_mdn_module
        cls.module = import_mdn_module()
        cls.planner = MDNPlanner(GRID, select="argmax", module=cls.module)
        rng = np.random.default_rng(5)
        mean = np.clip(0.2 + 0.1 * rng.standard_normal((51, 51)), 0.0, 1.0)
        var = np.clip(0.004 * rng.random((51, 51)), 1e-6, None)

        class MapsBelief:
            def mean_map(self):
                return mean

            def var_map(self):
                return var
        cls.belief = MapsBelief()
        cls.pose = (30.0, 44.0, 16.0)

    def test_mixture_is_a_distribution_over_four_trajectories(self):
        pi, means, _ = self.planner.mixture(self.belief, self.pose)
        self.assertEqual((tuple(pi.shape), tuple(means.shape)), ((4,), (4, 3, 8)))
        self.assertAlmostEqual(float(pi.sum()), 1.0, places=5)
        self.assertEqual(self.planner.num_components, 4)

    def test_argmax_flies_the_most_likely_component(self):
        pi, means, position_world = self.planner.mixture(self.belief, self.pose)
        plan = self.planner.plan(self.belief, self.pose)
        expected = self.planner.to_plan(means[int(pi.argmax())], position_world, 0.0)
        np.testing.assert_array_equal(plan.waypoints, expected.waypoints)
        np.testing.assert_array_equal(plan.path, expected.path)
        again = self.planner.plan(self.belief, self.pose)
        np.testing.assert_array_equal(plan.path, again.path)                     # deterministic

    def test_sampling_always_returns_one_of_the_components_never_a_blend(self):
        import torch
        from planners.mdn.planner import MDNPlanner
        sampler = MDNPlanner(GRID, select="sample", module=self.module)
        pi, means, position_world = sampler.mixture(self.belief, self.pose)
        candidates = [sampler.to_plan(means[k], position_world, 0.0).waypoints for k in range(4)]
        torch.manual_seed(0)
        for _ in range(30):
            wp = sampler.plan(self.belief, self.pose).waypoints
            self.assertTrue(any(np.array_equal(wp, c) for c in candidates))
        torch.manual_seed(3)
        a = sampler.plan(self.belief, self.pose).path
        torch.manual_seed(3)
        b = sampler.plan(self.belief, self.pose).path
        np.testing.assert_array_equal(a, b)                                      # same seed, same draw

    def test_plans_stay_inside_the_padded_field_and_altitude_band(self):
        self.assertEqual(self.planner.z_range, (10.0, 40.0))
        for pose in [(4.0, 4.0, 10.0), (96.0, 96.0, 40.0), (50.0, 2.0, 25.0)]:
            plan = self.planner.plan(self.belief, pose)
            for pts in (plan.path, plan.waypoints):
                self.assertTrue(np.all(pts[:, :2] >= 4.0) and np.all(pts[:, :2] <= 96.0))
                self.assertTrue(np.all(pts[:, 2] >= 10.0) and np.all(pts[:, 2] <= 40.0))

    def test_checkpoint_with_another_component_count_is_refused_clearly(self):
        import tempfile
        import torch
        from planners.mdn.planner import MDNPlanner
        state = dict(torch.load(self.CHECKPOINT, map_location="cpu", weights_only=False)["model_state_dict"])
        state["mixturehead.logit_mlp.3.weight"] = state["mixturehead.logit_mlp.3.weight"][:3].clone()   # looks like K = 3
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "k3.pth"
            torch.save({"model_state_dict": state}, bad)
            with self.assertRaisesRegex(ValueError, "mixture components"):
                MDNPlanner(GRID, checkpoint_path=bad, module=self.module)


class Int16Models(unittest.TestCase):
    """The 16-bit models must stay within centimeters (imitation) / decimeters (diffusion, 20 sampling steps) of PyTorch."""

    def setUp(self):
        try:
            import onnxruntime  # noqa: F401
        except ImportError:
            self.skipTest("onnxruntime not installed")

    def test_imitation_int16_reproduces_reference_cases(self):
        d = ROOT / "planners" / "imitatetrans_onnx"
        if not (d / "allrows_imitate_350_int16.onnx").exists():
            self.skipTest("int16 model not built")
        from planners.imitatetrans_onnx.onnx_reference import selftest
        self.assertLess(max(selftest(d / "allrows_imitate_350_int16.onnx", d / "allrows_imitate_350_deploy.json", d / "allrows_imitate_350_reference_cases.npz")), 0.25)

    def test_mdn_int16_reproduces_reference_cases(self):
        d = ROOT / "planners" / "mdn_onnx"
        if not (d / "allrows_MDN_450_int16.onnx").exists():
            self.skipTest("int16 model not built")
        from planners.mdn_onnx.onnx_reference import selftest
        errs, pi_errs = selftest(d / "allrows_MDN_450_int16.onnx", d / "allrows_MDN_450_deploy.json", d / "allrows_MDN_450_reference_cases.npz", return_pi_errors=True)
        self.assertLess(max(errs), 0.5)                                   # measured worst case over 1024 held-out conditions: 0.37 m
        self.assertLess(max(pi_errs), 0.02)

    def test_diffusion_int16_reproduces_reference_cases(self):
        d = ROOT / "planners" / "diffusion_onnx"
        if not (d / "allrows_1600_int16.onnx").exists():
            self.skipTest("int16 model not built")
        from planners.diffusion_onnx.onnx_sample_reference import selftest
        self.assertLess(max(selftest(d / "allrows_1600_int16.onnx", d / "allrows_1600_deploy.json", d / "allrows_1600_reference_cases.npz")), 1.0)   # one of the 16 cases is 0.9 m: a rounding flip along the 20 DDIM steps (calibration size does not change it)


if __name__ == "__main__":
    unittest.main(verbosity=2)
