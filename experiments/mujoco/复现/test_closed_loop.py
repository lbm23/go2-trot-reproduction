"""Regression tests for the frame, experimental schedule, sensor frame and force direction."""

import json
import os
from pathlib import Path
import unittest
import mujoco
import numpy as np
from closed_loop import (
    Go2,
    actor_fraction,
    command,
    count_switches,
    frame,
    trial,
    guard_target,
    speed_at,
)


class ZeroActor:
    def run(self, names, feeds):
        assert list(feeds.values())[0].shape == (1, 470)
        return [np.zeros((1, 12), dtype=np.float32)]


class StartStopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.contract = json.loads(
            (Path(__file__).resolve().parent.parent / "模型" / "actor_contract.json").read_text(
                encoding="utf8"
            )
        )
        cls.robot = Go2(Path(os.environ.get("GO2_PROJECT", Path(__file__).resolve().parents[3])), cls.contract)

    def test_envelope(self):
        np.testing.assert_allclose(
            [command(t) for t in (0, 2, 4, 5, 6, 12, 13, 14, 20)],
            [0, 0, 0, 0.2, 0.4, 0.4, 0.2, 0, 0],
            atol=1e-12,
        )
        np.testing.assert_allclose(
            [actor_fraction(t, "actor") for t in (1, 2, 2.5, 3, 20)], [0, 0, 0.5, 1, 1]
        )
        np.testing.assert_allclose(
            [actor_fraction(t, "guarded") for t in (2, 2.5, 3, 20)], [0, 0.5, 1, 1]
        )
        self.assertEqual(speed_at(19.0, "direct"), 0.4)

    def test_guard_clamps_joint_targets_and_slew_during_takeover(self):
        limits = np.array([[-1.0, 1.0], [-2.0, -0.5]])
        previous = np.array([0.0, -1.0])
        raw = np.array([1.6, -4.0])
        np.testing.assert_allclose(guard_target(raw, previous, limits, 2.4), [0.1, -1.1])
        np.testing.assert_allclose(guard_target(raw, previous, limits, 8.0), [1.0, -2.0])
        target = np.array([0.02, -0.99])
        np.testing.assert_allclose(guard_target(target, previous, limits, 2.1), target)

    def test_frame_matches_training_fields(self):
        imu = np.array([0.25, -1.0, 0.5, 0.11, -0.17, 0.81])
        motor = np.arange(24)
        prev = -np.arange(12)
        v = frame(0.125, 0.4, imu, motor, prev)
        np.testing.assert_allclose(v[:5], [1, 0, 0.8, 0, 0], atol=1e-6)
        np.testing.assert_allclose(v[5:11], imu)
        np.testing.assert_array_equal(v[11:35], motor)
        np.testing.assert_array_equal(v[35:47], prev)
        self.assertEqual(v.dtype, np.float32)

    def test_imu_axes_and_motor_mapping(self):
        r = self.robot
        q = r.q0.copy()
        q[3] += 0.073
        r.reset(q)
        d = r.data
        d.qpos[3:7] = [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
        d.qvel[3:6] = [0.5, -0.25, 1.0]
        d.qvel[r.vadr[3]] = 2.0
        mujoco.mj_forward(r.model, d)
        imu, motor = r.sensors()
        np.testing.assert_allclose(imu, [0.125, -0.0625, 0.25, 0, 0, np.pi / 2], atol=1e-6)
        self.assertAlmostEqual(motor[3], 0.073)
        self.assertAlmostEqual(motor[15], 0.1)
        np.testing.assert_allclose(r.limits, np.tile([23.7, 23.7, 35.55], 4))

    def test_default_pd_stands_and_positive_ground_forces_support_its_weight(self):
        r = self.robot
        z, result = trial(r, ZeroActor(), {"q_rad": r.q0, "id": "PD", "seed": None}, "pd")
        self.assertTrue(result["remained_upright"])
        self.assertTrue(result["stop_pass"])
        self.assertFalse(result["cruise_pass"])
        force = z["foot_force_z"][-100:]
        self.assertTrue(np.all(force > 5))
        total = z["all_floor_vertical_n"][-100:]
        self.assertAlmostEqual(
            float(total.mean()), float(r.model.body_mass.sum() * -r.model.opt.gravity[2]), delta=3.0
        )
        self.assertTrue(np.all(force.sum(axis=1) <= total + 0.02))
        np.testing.assert_allclose(z["target_q"], np.broadcast_to(r.q0, z["target_q"].shape))
        self.assertGreater(z["root_xyz"][-1, 2], 0.2)

    def test_diagonal_switches_exclude_four_foot_support(self):
        a = [1, 0, 0, 1]
        b = [0, 1, 1, 0]
        c = [1, 1, 1, 1]
        score, n = count_switches(np.array([a, a, c, b, b, a, a], dtype=bool))
        self.assertAlmostEqual(score, 6 / 7)
        self.assertEqual(n, 2)

    def test_checkpoint_reproduces_recorded_start_stop(self):
        from closed_loop import settings

        folder = Path(__file__).resolve().parent
        reference = json.loads(
            (folder.parent / "结果" / "限位与平滑接管" / "metrics.json").read_text(encoding="utf8")
        )["rows"][0]
        pose = json.loads((folder / "poses.json").read_text(encoding="utf8"))["poses"][0]
        self.assertEqual(pose["id"], reference["pose"])
        _, actor, _ = settings(folder.parent / "模型")
        trajectory, result = trial(self.robot, actor, pose, "guarded")
        for metric in (
            "cruise_forward_mean_mps",
            "rest_max_excursion_m",
            "handover_max_target_step_rad",
        ):
            self.assertAlmostEqual(result[metric], reference[metric], delta=0.0001)
        self.assertTrue(result["remained_upright"] and result["stop_pass"])
        self.assertTrue(result["handover_pass"])
        self.assertEqual(len(trajectory["raw_action"]), 1000)

    def test_cross_engine_speed_window_excludes_ramps_and_uses_forward_component(self):
        from compare_engines import speed_metrics

        times = np.arange(1001) * 0.02
        velocity = np.full((len(times), 3), 9.0)
        velocity[(times >= 7) & (times < 12), 0] = 0.25
        stats = speed_metrics(times, velocity)
        self.assertEqual(stats["samples"], 250)
        self.assertAlmostEqual(stats["mean_body_vx_mps"], 0.25)
        self.assertAlmostEqual(stats["rmse_from_0_4_mps"], 0.15)


if __name__ == "__main__":
    unittest.main()
