"""Compare the standing PD controller and a single-joint pulse in the Go2 PhysX scene."""
import argparse
import json
from pathlib import Path


def diagnose(args):
    import torch
    from original.config import GO2_Trot_Cfg_Yu
    from scene import create_scene
    from trot_env import LabTrot, joint_spec

    class StandTrial(LabTrot):
        def _reset_ids(self, ids):
            pass  # Record the full physical outcome without teleporting fallen robots.

        def _resample_commands(self, ids):
            self.commands[ids] = 0

    torch.manual_seed(1)
    torch.cuda.set_device(torch.device(args.device))
    cfg = GO2_Trot_Cfg_Yu()
    cfg.env.num_envs = 5
    cfg.commands.curriculum = cfg.noise.add_noise = False
    rand = cfg.domain_rand
    rand.push_robots = rand.randomize_base_mass = rand.randomize_link_mass = False
    rand.randomize_base_com = rand.randomize_pd_gains = rand.randomize_motor_zero_offset = False
    rand.friction_range = [1.0, 1.0]
    rand.range_cmd_action_latency = rand.range_obs_motor_latency = rand.range_obs_imu_latency = [2, 2]
    sim, scene = create_scene(cfg, args.asset_dir, cfg.env.num_envs, args.device,
                              self_collisions=not args.no_self_collisions)
    env = StandTrial(cfg, sim, scene, args.asset_dir)
    view = env.robot.root_physx_view
    device = env.device
    if view.get_dof_positions().device != torch.device(args.device):
        raise RuntimeError("Standing probe needs the requested GPU PhysX pipeline")
    names, _ = joint_spec(args.asset_dir / "urdf/go2.urdf")
    labels = ("default_nominal", "default_perturbed", "stronger_perturbed", "pulse", "pulse_control")
    state = env.robot.data.default_root_state.clone()
    state[:, :3] += scene.env_origins
    state[3:, 2] = 0.85
    q = env.default_dof_pos.repeat(cfg.env.num_envs, 1)
    q[1:3] += torch.empty((12,), device=device).uniform_(-0.1, 0.1)
    env.robot.write_root_link_pose_to_sim(state[:, :7])
    env.robot.write_root_com_velocity_to_sim(state[:, 7:])
    env.robot.write_joint_state_to_sim(q, torch.zeros_like(q), joint_ids=env.joint_ids)
    env._reset_latency_buffer(env.all_ids)
    env.p_gains_multiplier[2] = 2.0
    env.d_gains_multiplier[2] = 4.0
    env._read_joints_and_imu()
    env._read_policy_state()
    pulse_joint = names.index("FL_thigh_joint")
    action = torch.zeros_like(env.actions)
    record = {k: [] for k in ("height", "up_z", "feet_z", "force_z", "base_force",
                              "joint_q", "joint_dq", "torque", "applied")}
    with torch.inference_mode():
        for step in range(round(args.seconds / env.dt)):
            action[3, pulse_joint] = 1.0 if 1 <= step < 5 else 0.0
            env.step(action)
            data = env.robot.data
            quat = data.root_link_quat_w
            values = (
                data.root_link_pos_w[:, 2], 1 - 2 * (quat[:, 1].square() + quat[:, 2].square()),
                env.rigid_state[:, env.feet_indices, 2],
                env.contact_forces[:, env.feet_indices, 2],
                torch.linalg.vector_norm(env.contact_forces[:, env.termination_contact_indices[0]], dim=1),
                env.dof_pos, env.dof_vel, env.torques, data.applied_torque[:, env.joint_ids],
            )
            for key, value in zip(record, values):
                record[key].append(value.clone())
    arrays = {key: torch.stack(values).cpu().numpy() for key, values in record.items()}
    import numpy as np
    t = np.arange(1, len(arrays["height"]) + 1) * env.dt
    for values in arrays.values():
        if not np.isfinite(values).all():
            raise FloatingPointError("Non-finite standing probe data")
    report = {"device": args.device, "kp": 20.0, "kd": 0.5, "control_dt_s": env.dt,
              "self_collisions": not args.no_self_collisions,
              "joint_names": names, "trials": {}}
    for i, label in enumerate(labels):
        base_touch = np.flatnonzero(arrays["base_force"][:, i] > 1)
        feet = arrays["force_z"][:, i] > 5
        foot_touch = np.flatnonzero(feet.any(axis=1))
        report["trials"][label] = {
            "first_body_contact_s": float(t[base_touch[0]]) if base_touch.size else None,
            "first_foot_contact_s": float(t[foot_touch[0]]) if foot_touch.size else None,
            "final_height_m": float(arrays["height"][-1, i]),
            "max_tilt_deg": float(np.degrees(np.arccos(np.clip(arrays["up_z"][:, i], -1, 1))).max()),
            "max_tilt_first_0p3s_deg": float(np.degrees(np.arccos(
                np.clip(arrays["up_z"][t <= 0.3, i], -1, 1))).max()),
            "four_feet_fraction_after_1s": float(feet[t >= 1].all(axis=1).mean()),
            "max_abs_force_z_feet_above_5cm_n": float(np.abs(
                arrays["force_z"][:, i][arrays["feet_z"][:, i] > 0.05]).max(initial=0.0)),
            "mean_total_upward_force_after_1s_n": float(arrays["force_z"][t >= 1, i].sum(axis=1).mean()),
            "max_abs_requested_torque_nm": float(np.abs(arrays["torque"][:, i]).max()),
            "max_abs_applied_torque_nm": float(np.abs(arrays["applied"][:, i]).max()),
            "torque_discrepancy_nm": float(np.abs(arrays["applied"][:, i] - arrays["torque"][:, i]).max()),
        }
        for time in (0.1, 0.16, 0.22, 0.28, 0.32):
            n = round(time / env.dt) - 1
            print("STAND_FRAME", label, time, "height", round(float(arrays["height"][n, i]), 4),
                  "tilt", round(float(np.degrees(np.arccos(np.clip(arrays["up_z"][n, i], -1, 1)))), 2),
                  "feet_z", arrays["feet_z"][n, i].round(3).tolist(),
                  "force_z", arrays["force_z"][n, i].round(1).tolist(), flush=True)
    j = pulse_joint
    delta_q = arrays["joint_q"][:5, 3, j] - arrays["joint_q"][:5, 4, j]
    delta_dq = arrays["joint_dq"][:5, 3, j] - arrays["joint_dq"][:5, 4, j]
    report["pulse"] = {"joint": names[j], "max_joint_delta_rad": float(np.abs(delta_q).max()),
                       "max_velocity_delta_rad_s": float(np.abs(delta_dq).max())}
    report["effort_limits_by_joint_nm"] = view.get_dof_max_forces()[0, env.joint_ids].cpu().tolist()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "stand.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez_compressed(args.output / "stand.npz", time_s=t, **arrays)
    print("GO2_STAND_DIAGNOSTIC", json.dumps(report, allow_nan=False), flush=True)
    return env


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--no-self-collisions", action="store_true")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 2 <= args.seconds < 24:
        parser.error("Choose a duration from 2 seconds to under 24 seconds")
    launcher = AppLauncher({**vars(args), "multi_gpu": False})
    finished = False
    try:
        env = diagnose(args)
        finished = True
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=finished)


if __name__ == "__main__":
    main()
