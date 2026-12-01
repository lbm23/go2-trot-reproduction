"""Bridge Isaac Lab's articulated-body state to the original Go2 trot MDP and PPO."""
from collections import deque
import xml.etree.ElementTree as ET

import torch

from original.mdp import OriginalTrotMDP


def joint_spec(urdf):
    joints = [j for j in ET.parse(urdf).getroot().findall("joint") if j.get("type") != "fixed"]
    names = [j.get("name") for j in joints]
    expected = [f"{leg}_{axis}_joint" for leg in ("FL", "FR", "RL", "RR") for axis in ("hip", "thigh", "calf")]
    if names != expected:
        raise ValueError(f"URDF joint order differs from the trot policy: {names}")
    return names, [float(j.find("limit").get("effort")) for j in joints]


class LabTrot(OriginalTrotMDP):
    def __init__(self, cfg, sim, scene, asset_dir):
        from isaaclab.utils.math import euler_xyz_from_quat
        from scene import randomize_physics

        self.euler_xyz = euler_xyz_from_quat
        self.cfg, self.sim, self.scene = cfg, sim, scene
        self.sim_params = cfg.sim
        self._parse_cfg(cfg)
        self.robot = scene["robot"]
        self.device, self.num_envs = sim.device, scene.num_envs
        self.num_obs = cfg.env.num_observations
        self.num_privileged_obs = cfg.env.num_privileged_obs
        self.num_actions = cfg.env.num_actions
        self.all_ids = torch.arange(self.num_envs, device=self.device)
        names, efforts = joint_spec(asset_dir / "urdf/go2.urdf")
        self.joint_ids, resolved = self.robot.find_joints(names, preserve_order=True)
        if resolved != names or self.robot.num_joints != len(names):
            raise ValueError(f"Missing policy joints in the imported URDF: {resolved}")
        self.torque_limits = torch.tensor(efforts, device=self.device)
        self.default_dof_pos = torch.tensor([cfg.init_state.default_joint_angles[n] for n in names],
                                            device=self.device).unsqueeze(0)
        contact_names = self.robot.body_names
        self.feet_indices = [contact_names.index(leg + "_foot") for leg in ("FL", "FR", "RL", "RR")]
        self.termination_contact_indices = [contact_names.index("base")]
        self.penalised_contact_indices = [i for i, name in enumerate(contact_names)
                                         if any(part in name for part in cfg.asset.penalize_contacts_on)]
        if not self.penalised_contact_indices:
            raise ValueError(f"No thigh or calf contact sensors in {contact_names}")
        indices = self.feet_indices + self.termination_contact_indices + self.penalised_contact_indices
        self.ground_contacts = [(i, scene["ground_contact_" + contact_names[i]]) for i in indices]
        self.contact_forces = self._zeros(self.robot.num_bodies, 3)
        self.extras = {}
        self.common_step_counter = 0
        randomize_physics(self.robot, cfg.domain_rand)
        self._make_buffers()
        self._prepare_reward_function()
        print("GO2_URDF_JOINTS", names, "FEET", [contact_names[i] for i in self.feet_indices], flush=True)

    def _zeros(self, *dims, dtype=torch.float32):
        return torch.zeros((self.num_envs, *dims), dtype=dtype, device=self.device)

    def _make_buffers(self):
        cfg, rand = self.cfg, self.cfg.domain_rand
        self.episode_length_buf = self._zeros(dtype=torch.long)
        self.reset_buf = self._zeros(dtype=torch.bool)
        self.time_out_buf = self._zeros(dtype=torch.bool)
        self.rew_buf = self._zeros()
        self.actions = self._zeros(self.num_actions)
        self.torques = torch.zeros_like(self.actions)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.commands = self._zeros(cfg.commands.num_commands)
        self.commands_scale = torch.tensor([self.obs_scales.lin_vel, self.obs_scales.lin_vel,
                                           self.obs_scales.ang_vel], device=self.device)
        self.p_gains = cfg.control.stiffness["joint"]
        self.d_gains = cfg.control.damping["joint"]
        self.p_gains_multiplier = torch.ones_like(self.actions)
        self.d_gains_multiplier = torch.ones_like(self.actions)
        self.motor_zero_offsets = torch.zeros_like(self.actions)
        if rand.randomize_pd_gains:
            self.p_gains_multiplier.uniform_(*rand.stiffness_multiplier_range)
            self.d_gains_multiplier.uniform_(*rand.damping_multiplier_range)
        if rand.randomize_motor_zero_offset:
            self.motor_zero_offsets.uniform_(*rand.motor_zero_offset_range)
        self.noise_scale_vec = self._get_noise_scale_vec(cfg)
        self.obs_history = deque([self._zeros(cfg.env.num_single_obs) for _ in range(cfg.env.frame_stack)],
                                 maxlen=cfg.env.frame_stack)
        self.critic_history = deque([self._zeros(cfg.env.single_num_privileged_obs)
                                     for _ in range(cfg.env.c_frame_stack)], maxlen=cfg.env.c_frame_stack)
        self.cmd_action_latency_buffer = self._zeros(self.num_actions, rand.range_cmd_action_latency[1] + 1)
        self.obs_motor_latency_buffer = self._zeros(self.num_actions * 2, rand.range_obs_motor_latency[1] + 1)
        self.obs_imu_latency_buffer = self._zeros(6, rand.range_obs_imu_latency[1] + 1)
        self.cmd_action_latency_simstep = self._zeros(dtype=torch.long)
        self.obs_motor_latency_simstep = self._zeros(dtype=torch.long)
        self.obs_imu_latency_simstep = self._zeros(dtype=torch.long)

    def _read_joints_and_imu(self):
        data = self.robot.data
        self.dof_pos = data.joint_pos[:, self.joint_ids]
        self.dof_vel = data.joint_vel[:, self.joint_ids]
        self.base_ang_vel = data.root_ang_vel_b
        self.base_euler_xyz = torch.stack(self.euler_xyz(data.root_link_quat_w), dim=-1)

    @staticmethod
    def _push_sample(buffer, sample):
        buffer[:, :, 1:] = buffer[:, :, :-1].clone()
        buffer[:, :, 0] = sample

    def _simulation_step(self):
        delayed = self.update_cmd_action_latency_buffer()
        self.torques = self._compute_torques(delayed)
        self.robot.set_joint_effort_target(self.torques, joint_ids=self.joint_ids)
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(self.cfg.sim.dt)
        self._read_joints_and_imu()
        if self.cfg.domain_rand.randomize_obs_motor_latency:
            q = (self.dof_pos - self.default_dof_pos) * self.obs_scales.dof_pos
            self._push_sample(self.obs_motor_latency_buffer, torch.cat([q, self.dof_vel * self.obs_scales.dof_vel], 1))
        if self.cfg.domain_rand.randomize_obs_imu_latency:
            self._push_sample(self.obs_imu_latency_buffer, torch.cat([self.base_ang_vel * self.obs_scales.ang_vel,
                                                                      self.base_euler_xyz * self.obs_scales.quat], 1))

    def _read_policy_state(self):
        data = self.robot.data
        self.root_states = data.root_state_w
        self.base_lin_vel = data.root_lin_vel_b
        self.projected_gravity = data.projected_gravity_b
        for i, sensor in self.ground_contacts:
            self.contact_forces[:, i] = sensor.data.force_matrix_w[:, 0, 0]
        self.rigid_state = data.body_link_pos_w

    def _reset_ids(self, ids):
        cfg = self.cfg
        if cfg.commands.curriculum and self.common_step_counter % self.max_episode_length == 0:
            self.update_command_curriculum(ids)
        state = self.robot.data.default_root_state[ids].clone()
        state[:, :3] += self.scene.env_origins[ids]
        self.robot.write_root_link_pose_to_sim(state[:, :7], env_ids=ids)
        self.robot.write_root_com_velocity_to_sim(state[:, 7:], env_ids=ids)
        q = self.default_dof_pos + torch.empty((len(ids), self.num_actions), device=self.device).uniform_(-0.1, 0.1)
        self.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=self.joint_ids, env_ids=ids)
        self.scene.reset(ids)
        self._resample_commands(ids)
        self._reset_latency_buffer(ids)
        self.actions[ids] = self.last_actions[ids] = self.last_dof_vel[ids] = 0.0
        self.episode_length_buf[ids] = 0
        for frame in (*self.obs_history, *self.critic_history):
            frame[ids] = 0.0
        episode = {}
        for name, values in self.episode_sums.items():
            episode["rew_" + name] = values[ids].mean() / self.max_episode_length_s
            values[ids] = 0.0
        episode["max_command_x"] = self.command_ranges["lin_vel_x"][1]
        self.extras["episode"] = episode
        self._read_joints_and_imu()
        self._read_policy_state()

    def reset(self):
        self._reset_ids(self.all_ids)
        obs, critic, *_ = self.step(torch.zeros_like(self.actions))
        return obs, critic

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return self.privileged_obs_buf

    def step(self, actions):
        cfg = self.cfg
        self.actions = actions.clamp(-cfg.normalization.clip_actions, cfg.normalization.clip_actions)
        for _ in range(cfg.control.decimation):
            self._simulation_step()
        self.episode_length_buf += 1
        self.common_step_counter += 1
        self._read_policy_state()
        interval = int(cfg.commands.resampling_time / self.dt)
        self._resample_commands((self.episode_length_buf % interval == 0).nonzero().flatten())
        if cfg.domain_rand.push_robots and self.common_step_counter % cfg.domain_rand.push_interval == 0:
            velocity = self.root_states[:, 7:].clone()
            velocity[:, :2].uniform_(-cfg.domain_rand.max_push_vel_xy, cfg.domain_rand.max_push_vel_xy)
            velocity[:, 3:].uniform_(-cfg.domain_rand.max_push_ang_vel, cfg.domain_rand.max_push_ang_vel)
            self.robot.write_root_com_velocity_to_sim(velocity)
        self.check_termination()
        self.compute_reward()
        self.extras = {"time_outs": self.time_out_buf}
        reset_ids = self.reset_buf.nonzero().flatten()
        if len(reset_ids):
            self._reset_ids(reset_ids)
        self.compute_observations()
        clip = cfg.normalization.clip_observations
        self.obs_buf.clamp_(-clip, clip)
        self.privileged_obs_buf.clamp_(-clip, clip)
        self.last_actions.copy_(self.actions)
        self.last_dof_vel.copy_(self.dof_vel)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras
