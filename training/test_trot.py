"""Run against the built bundle. Tensor checks run on CPU without Isaac Sim."""
import unittest
from argparse import Namespace
from unittest.mock import Mock, call, patch

import torch

from original.config import GO2_Trot_Cfg_Yu, GO2_Trot_PPO_Yu
from original.mdp import class_to_dict
from trot_env import LabTrot
from train import run_with_app, verify_physics


class TestTrainingShutdown(unittest.TestCase):
    def test_headless_success_closes_writer_before_releasing_kit(self):
        services = Mock()
        with patch("train.run_training", return_value=services.runner):
            run_with_app(Namespace(headless=True), services.app)
        self.assertEqual(services.mock_calls, [
            call.runner.writer.close(),
            call.app.close(wait_for_replicator=False, skip_cleanup=True),
        ])

    def test_failed_training_preserves_exception(self):
        app = Mock()
        with patch("train.run_training", side_effect=ValueError("training failed")):
            with self.assertRaisesRegex(ValueError, "training failed"):
                run_with_app(Namespace(headless=True), app)
        app.close.assert_called_once_with(wait_for_replicator=False, skip_cleanup=False)


class TestOriginalTrot(unittest.TestCase):
    def setUp(self):
        self.env = env = LabTrot.__new__(LabTrot)
        env.cfg = GO2_Trot_Cfg_Yu()
        env.sim_params = env.cfg.sim
        env._parse_cfg(env.cfg)
        env.num_envs, env.num_actions, env.device = 4, 12, "cpu"
        env.cfg.noise.add_noise = False
        env._make_buffers()
        env._prepare_reward_function()
        env.default_dof_pos = torch.tensor([[0.0, 0.8, -1.5] * 4])
        env.dof_pos = env.default_dof_pos.repeat(4, 1)
        env.dof_vel = env._zeros(12)
        env.feet_indices = [0, 1, 2, 3]
        env.contact_forces = env._zeros(5, 3)
        env.base_lin_vel = env._zeros(3)
        env.base_ang_vel = env._zeros(3)
        env.base_euler_xyz = env._zeros(3)

    def test_observation_order_history_and_privileged_contact(self):
        env = self.env
        env.commands[:, :3] = torch.tensor([0.3, -0.5, 0.4])
        env.contact_forces[:, [0, 3], 2] = 10
        env.obs_motor_latency_buffer[:, :, 0] = 2
        env.obs_imu_latency_buffer[:, :, 0] = 3
        env.actions.fill_(4)
        env.compute_observations()
        torch.testing.assert_close(env.obs_buf[0, -47:-42], torch.tensor([0.0, 1.0, 0.6, -1.0, 0.1]))
        self.assertEqual(tuple(env.obs_buf.shape), (4, 470))
        self.assertEqual(tuple(env.privileged_obs_buf.shape), (4, 204))
        self.assertTrue(torch.all(env.obs_buf[:, :-47] == 0))
        self.assertTrue(torch.all(env.obs_buf[:, -42:-36] == 3))
        self.assertTrue(torch.all(env.obs_buf[:, -36:-12] == 2))
        self.assertTrue(torch.all(env.obs_buf[:, -12:] == 4))
        torch.testing.assert_close(env.privileged_obs_buf[0, -4:], torch.tensor([1.0, 0, 0, 1]))
        first = env.obs_buf[:, -47:].clone()
        env.episode_length_buf += 1
        env.compute_observations()
        torch.testing.assert_close(env.obs_buf[:, -94:-47], first)

    def test_delayed_torque_and_clipping(self):
        env = self.env
        env.cmd_action_latency_simstep.fill_(1)
        env.actions.fill_(2.0)
        env.p_gains_multiplier.fill_(1)
        env.d_gains_multiplier.fill_(1)
        env.motor_zero_offsets.zero_()
        env.torque_limits = torch.tensor([23.7, 23.7, 35.55] * 4)
        self.assertTrue(torch.all(env.update_cmd_action_latency_buffer() == 0))
        torque = env._compute_torques(env.update_cmd_action_latency_buffer())
        torch.testing.assert_close(torque, torch.full_like(torque, 10.0))
        torch.testing.assert_close(env._compute_torques(env.actions * 100), env.torque_limits.expand_as(torque))

    def test_physics_check_rejects_cpu_state(self):
        env = Mock(device="cuda:0")
        env.robot.root_physx_view.get_dof_positions.return_value = torch.zeros((4, 12))
        with self.assertRaisesRegex(RuntimeError, "PhysX joint data is on cpu"):
            verify_physics(env)

    def test_tracking_rewards_use_each_robots_current_contacts(self):
        env = self.env
        env.cfg.rewards.tracking_requires_gait = True
        env.commands[:2, :3] = torch.tensor([0.8, 0.0, 0.5])
        env.base_lin_vel[:2, 0] = 0.55
        env.base_ang_vel[:2, 2] = 0.5
        env.contact_forces[0, [0, 3], 2] = 10
        env.contact_forces[1, [1, 2], 2] = 10
        env.contact_forces[2, :4, 2] = 10
        expected_linear = torch.exp(torch.tensor(-0.25))
        # Tracking can run before the trot reward and still use this step's contacts.
        torch.testing.assert_close(env._reward_tracking_lin_vel(),
                                   torch.tensor([expected_linear, 0.0, 1.0, 0.0]))
        torch.testing.assert_close(env._reward_tracking_ang_vel(),
                                   torch.tensor([1.0, 0.0, 1.0, 0.0]))
        env.contact_forces[1, :4, 2] = 10
        torch.testing.assert_close(env._reward_tracking_lin_vel(),
                                   torch.tensor([expected_linear, 0.0, 1.0, 0.0]))
        env.contact_forces[0, 3, 2] = 0
        torch.testing.assert_close(env._reward_tracking_lin_vel(),
                                   torch.tensor([0.0, 0.0, 1.0, 0.0]))
        torch.testing.assert_close(env._reward_tracking_ang_vel(),
                                   torch.tensor([0.0, 0.0, 1.0, 0.0]))

    def test_tracking_rewards_and_trot_are_independent_by_default(self):
        env = self.env
        env.commands[:, :3] = torch.tensor([0.8, 0.0, 0.5])
        env.base_lin_vel[:, 0] = 0.55
        env.base_ang_vel[:, 2] = 0.5
        env.contact_forces[0, [0, 3], 2] = 10
        env.contact_forces[1, [1, 2], 2] = 10
        torch.testing.assert_close(env._reward_tracking_lin_vel(), torch.exp(torch.full((4,), -0.25)))
        torch.testing.assert_close(env._reward_tracking_ang_vel(), torch.ones(4))
        self.assertEqual(env._reward_trot().tolist(), [True, False, False, False])
        env.contact_forces.zero_()
        torch.testing.assert_close(env._reward_tracking_lin_vel(), torch.exp(torch.full((4,), -0.25)))
        self.assertFalse(env._reward_trot().any())

    def test_gait_contacts_termination_and_ppo(self):
        env = self.env
        env.commands[:, 0] = 1.0
        env.contact_forces[:, [0, 3], 2] = 6
        self.assertTrue(env._reward_trot().all())
        env.contact_forces[:, 0, 2] = 0
        self.assertFalse(env._reward_trot().any())
        env.termination_contact_indices = [4]
        env.contact_forces[1, 4, 1] = 1.01
        env.episode_length_buf[2] = int(env.max_episode_length) + 1
        env.check_termination()
        self.assertEqual(env.reset_buf.tolist(), [False, True, True, False])
        self.assertEqual(env.time_out_buf.tolist(), [False, False, True, False])
        ppo = class_to_dict(GO2_Trot_PPO_Yu())
        self.assertEqual(env.dt, 0.02)
        self.assertEqual(env.max_episode_length, 1200)
        self.assertTrue(ppo["algorithm"]["sym_loss"])
        self.assertEqual(ppo["runner"]["num_steps_per_env"], 24)


if __name__ == "__main__":
    unittest.main()
