import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluate import completed_run, summarize


class TestTrial(unittest.TestCase):
    def test_requires_final_model_and_correct_sample_count(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            config = {"task": "go2_trot", "max_iterations": 10, "num_envs": 2,
                      "ppo": {"runner": {"num_steps_per_env": 4}}}
            (path / "run_config.json").write_text(json.dumps(config))
            (path / "progress.json").write_text('{"iteration": 9, "samples": 72}')
            with self.assertRaisesRegex(ValueError, "final iteration"):
                completed_run(path)
            (path / "progress.json").write_text('{"iteration": 10, "samples": 72}')
            with self.assertRaisesRegex(ValueError, "sample"):
                completed_run(path)
            (path / "progress.json").write_text('{"iteration": 10, "samples": 80}')
            with self.assertRaises(FileNotFoundError):
                completed_run(path)
            (path / "model_10.pt").touch()
            self.assertEqual(completed_run(path), (config, path / "model_10.pt"))

    def test_speed_contacts_and_first_termination(self):
        t = np.arange(120) * 0.02
        pos = np.column_stack((0.8 * t, t * 0.0, 0.35 + t * 0.0))
        q = np.tile([1, 0, 0, 0], (len(t), 1))
        phase = np.arange(len(t)) // 10 % 2 == 0
        forces = np.stack([phase, ~phase, ~phase, phase], axis=-1) * 35.0
        frames = {"time_s": t, "root_xyz": pos, "root_quat_wxyz": q, "foot_force_z": forces,
                  "body_velocity": np.tile([0.8, 0, 0], (len(t), 1)), "task_done": t >= 1.5}
        stats = summarize(frames)
        self.assertAlmostEqual(stats["mean_world_forward_mps"], 0.8)
        self.assertEqual(stats["diagonal_only_support_fraction"], 1.0)
        self.assertEqual(stats["diagonal_switches"], 6)
        self.assertEqual(stats["first_task_termination_s"], 1.5)
        frames["foot_force_z"][:] = 35
        frames["task_done"][:] = False
        stats = summarize(frames)
        self.assertEqual(stats["diagonal_only_support_fraction"], 0)
        self.assertEqual(stats["diagonal_switches"], 0)
        self.assertIsNone(stats["first_task_termination_s"])


if __name__ == "__main__":
    unittest.main()
