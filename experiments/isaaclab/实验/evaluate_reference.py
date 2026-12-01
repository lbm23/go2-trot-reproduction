"""Replay a saved Go2 actor in Isaac Lab and record its physics trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


FEET = ("FL", "FR", "RL", "RR")


def completed_run(directory, checkpoint_index=None):
    """Select the final model by default, or a fully written intermediate snapshot."""
    config = json.loads((directory / "run_config.json").read_text())
    progress = json.loads((directory / "progress.json").read_text())
    target = config["max_iterations"]
    current = progress["iteration"]
    if config["task"] != "go2_trot" or not 0 < current <= target:
        raise ValueError("Invalid Go2 training progress")
    if checkpoint_index is None and current != target:
        raise ValueError("The specified Go2 run has not reached its final iteration")
    runner = config["ppo"]["runner"]
    if progress["samples"] != current * config["num_envs"] * runner["num_steps_per_env"]:
        raise ValueError("Reported sample count does not match the training configuration")
    if checkpoint_index is not None:
        if not 0 <= checkpoint_index < target or checkpoint_index % runner["save_interval"]:
            raise ValueError("Invalid intermediate checkpoint index")
        # The runner logs progress before it writes model_<zero-based loop index>.pt.
        # A subsequent update or the final snapshot confirms that write has finished.
        final_saved = current == target and (directory / f"model_{target}.pt").is_file()
        if current <= checkpoint_index + 1 and not final_saved:
            raise ValueError("Intermediate checkpoint has not finished saving")
    index = target if checkpoint_index is None else checkpoint_index
    checkpoint = directory / f"model_{index}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return config, checkpoint


def checkpoint_updates(config, checkpoint_index, state):
    optimizer = state["optimizer_state_dict"]["state"]
    if not optimizer:
        raise ValueError("Checkpoint has no optimizer state")
    if checkpoint_index is None:
        if state["iter"] != config["max_iterations"]:
            raise ValueError("The selected file is not the completed PPO checkpoint")
        return state["iter"]
    # This runner sets 'iter' only after learn() ends. Adam increments on every minibatch.
    algorithm = config["ppo"]["algorithm"]
    updates = checkpoint_index + 1
    expected_steps = updates * algorithm["num_learning_epochs"] * algorithm["num_mini_batches"]
    if any(float(entry["step"]) != expected_steps for entry in optimizer.values()):
        raise ValueError("Optimizer step count does not match the intermediate checkpoint")
    return updates


def summarize(frames, command_mps=None):
    t = frames["time_s"]
    if t.size < 2 or t[0] != 0 or not np.all(np.diff(t) > 0):
        raise ValueError("Invalid trajectory timestamps")
    for name, arr in frames.items():
        if len(arr) != len(t) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid trajectory field {name}")
    p = frames["root_xyz"]
    q = frames["root_quat_wxyz"]
    if not np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-3):
        raise ValueError("Non-unit base orientation")
    up_z = np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
    term = np.flatnonzero(frames["task_done"])
    # Exclude the first second of drop and acceleration from steady walking metrics.
    steady = (t >= 1.0) if t[-1] > 1.0 else (t > 0)
    feet = frames["foot_force_z"][steady] > 5.0
    fl, fr, rl, rr = feet.T
    a, b = fl & rr & ~fr & ~rl, fr & rl & ~fl & ~rr
    support = np.where(a, 1, np.where(b, 2, 0))
    # Require at least two successive 20 ms observations before counting a switch.
    stable = support[1:][(support[1:] == support[:-1]) & (support[1:] != 0)]
    metrics = {
        "duration_s": float(t[-1]),
        "forward_displacement_m": float(p[-1, 0] - p[0, 0]),
        "lateral_displacement_m": float(p[-1, 1] - p[0, 1]),
        "mean_world_forward_mps": float((p[-1, 0] - p[0, 0]) / t[-1]),
        "steady_mean_body_forward_mps": float(frames["body_velocity"][steady, 0].mean()),
        "min_base_height_m": float(p[:, 2].min()),
        "max_tilt_deg": float(np.rad2deg(np.arccos(up_z)).max()),
        "first_task_termination_s": float(t[term[0]]) if term.size else None,
        "diagonal_only_support_fraction": float((a | b).mean()),
        "fl_rr_only_fraction": float(a.mean()), "fr_rl_only_fraction": float(b.mean()),
        "diagonal_switches": int(np.count_nonzero(np.diff(stable))),
        "foot_support_fraction": dict(zip(FEET, feet.mean(axis=0).tolist())),
    }
    if command_mps is not None:
        error = frames["body_velocity"][steady, 0] - command_mps
        metrics["steady_forward_rmse_mps"] = float(np.sqrt(np.mean(error ** 2)))
    return metrics


def run_trial(args, config, checkpoint):
    import random
    import torch
    import original
    from original.config import GO2_Trot_Cfg_Yu
    from rsl_rl.modules import ActorCritic
    from scene import create_scene
    from trot_env import LabTrot, joint_spec

    class StraightTrial(LabTrot):
        continuous = False

        def _resample_commands(self, ids):
            self.commands[ids] = 0.0
            self.commands[ids, 0] = args.speed

        def _reset_ids(self, ids):
            # Keep physical motion continuous even if the training termination rule fires.
            if not self.continuous:
                super()._reset_ids(ids)

    asset_manifest = Path(original.__file__).resolve().parents[1] / "asset-sha256.json"
    for name, digest in json.loads(asset_manifest.read_text()).items():
        if hashlib.sha256((args.asset_dir / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Robot asset changed: {name}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(torch.device(args.device))
    cfg = GO2_Trot_Cfg_Yu()
    cfg.env.num_envs = 1
    if "tracking_requires_gait" in config:
        cfg.rewards.tracking_requires_gait = config["tracking_requires_gait"]
    cfg.commands.curriculum = cfg.noise.add_noise = False
    rand = cfg.domain_rand
    rand.push_robots = rand.randomize_base_mass = rand.randomize_link_mass = False
    rand.randomize_base_com = rand.randomize_pd_gains = rand.randomize_motor_zero_offset = False
    rand.friction_range = [1.0, 1.0]
    rand.range_cmd_action_latency = rand.range_obs_motor_latency = rand.range_obs_imu_latency = [2, 2]
    sim, scene = create_scene(cfg, args.asset_dir, 1, args.device)
    env = StraightTrial(cfg, sim, scene, args.asset_dir)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    updates = checkpoint_updates(config, args.checkpoint_index, state)
    if not all(torch.isfinite(x).all() for x in state["model_state_dict"].values()):
        raise ValueError("Checkpoint contains non-finite weights")
    actor = ActorCritic(config["actor_obs"], config["critic_obs"], config["actions"], **config["ppo"]["policy"])
    actor.load_state_dict(state["model_state_dict"], strict=True)
    actor.to(args.device).eval()
    if env.robot.root_physx_view.get_dof_positions().device != torch.device(args.device):
        raise RuntimeError("PhysX is not on the requested GPU")

    def observe(done):
        data = env.robot.data
        return {
            "root_xyz": data.root_link_pos_w[0].clone(),
            "root_quat_wxyz": data.root_link_quat_w[0].clone(),
            "joint_q": env.dof_pos[0].clone(),
            "feet_xyz": env.rigid_state[0, env.feet_indices].clone(),
            "foot_force_z": env.contact_forces[0, env.feet_indices, 2].clone(),
            "base_contact_n": torch.linalg.vector_norm(env.contact_forces[0, env.termination_contact_indices[0]]),
            "body_velocity": env.base_lin_vel[0].clone(),
            "task_done": done.clone(),
        }

    with torch.inference_mode():
        obs, _ = env.reset()
        env.continuous = True
        steps = round(args.seconds / env.dt)
        snapshots = [observe(torch.tensor(False, device=args.device))]
        for _ in range(steps):
            action = actor.act_inference(obs)
            if not torch.isfinite(action).all():
                raise FloatingPointError("Non-finite action during evaluation")
            obs, _, _, done, _ = env.step(action)
            snapshots.append(observe(done[0]))

    frames = {k: torch.stack([s[k] for s in snapshots]).cpu().numpy() for k in snapshots[0]}
    frames["time_s"] = np.arange(steps + 1, dtype=np.float64) * env.dt
    metrics = summarize(frames, args.speed)
    joints, _ = joint_spec(args.asset_dir / "urdf/go2.urdf")
    report = {
        "checkpoint": str(checkpoint), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "training_iterations": updates, "training_goal": config["max_iterations"],
        "physics": "Isaac Lab / PhysX", "device": args.device,
        "physics_dt_s": cfg.sim.dt, "policy_dt_s": env.dt, "command_mps": args.speed, "seed": args.seed,
        "fixed_latency_s": 2 * cfg.sim.dt, "friction": 1.0, "random_pushes": False,
        "observation_noise": False, "automatic_resets": False, "foot_order": FEET, "joint_order": joints,
        "metrics": metrics,
    }
    tmp = args.output / "trajectory.tmp"
    with tmp.open("wb") as sink:
        np.savez_compressed(sink, **frames)
    tmp.replace(args.output / "trajectory.npz")
    from train import write_json
    write_json(args.output / "evaluation.json", report)
    print("GO2_EVAL_VERIFIED", json.dumps(report, allow_nan=False), flush=True)
    return env


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-index", type=int, help="Intermediate model filename index (zero based)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=0.8)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--seed", type=int, default=1)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not (0.02 <= args.seconds < 24 and -1 <= args.speed <= 1.5):
        parser.error("Choose an in-range command and a positive trial shorter than the 24 s episode")
    config, checkpoint = completed_run(args.training_dir.resolve(), args.checkpoint_index)
    args.output.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher({**vars(args), "multi_gpu": False})
    finished = False
    try:
        env = run_trial(args, config, checkpoint)  # Keep PhysX handles alive during Kit shutdown.
        finished = True
    finally:
        launcher.app.close(wait_for_replicator=False, skip_cleanup=finished)


if __name__ == "__main__":
    main()
