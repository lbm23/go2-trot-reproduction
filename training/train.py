"""Train the supplied Go2 trot policy with its bundled PPO and Isaac Lab physics."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--max-iterations", type=int, default=15000)
    parser.add_argument("--validate-update", action="store_true")
    parser.add_argument("--tracking-requires-gait", action="store_true",
                        help="Use the previous per-robot gait gate as a comparison baseline.")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.num_envs <= 0 or args.max_iterations <= 0:
        parser.error("num-envs and max-iterations must be positive")
    bundle_dir = Path(__file__).resolve().parent
    expected = json.loads((bundle_dir / "asset-sha256.json").read_text())
    args.asset_dir = args.asset_dir.resolve()
    for relpath, digest in expected.items():
        if hashlib.sha256((args.asset_dir / relpath).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Go2 model checksum mismatch: {relpath}")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    launcher = AppLauncher({**vars(args), "multi_gpu": False})
    run_with_app(args, launcher.app)


def run_with_app(args, app):
    # Keep the scene alive until Kit releases it. Headless runs have no rendering jobs.
    finished = False
    try:
        runner = run_training(args)
        runner.writer.close()
        finished = True
    finally:
        app.close(wait_for_replicator=not args.headless, skip_cleanup=args.headless and finished)


def verify_physics(env):
    """Exercise the actual contact sensors and joints on the selected PhysX device."""
    import torch

    physx_device = env.robot.root_physx_view.get_dof_positions().device
    if physx_device.type != "cuda" or physx_device != torch.device(env.device):
        raise RuntimeError(f"PhysX joint data is on {physx_device}, requested {env.device}")
    with torch.inference_mode():
        start = env.dof_pos.clone()
        touched = torch.zeros(env.num_envs, device=physx_device, dtype=torch.bool)
        maximum_force = torch.zeros((), device=physx_device)
        movement = torch.zeros((), device=physx_device)
        command = torch.zeros_like(env.actions)
        for step in range(32):
            if step == 16:
                command[:, 1] = 0.6
            obs, critic, rewards, *_ = env.step(command)
            force = env.contact_forces[:, env.feet_indices, 2]
            touched |= (force > 5.0).any(dim=1)
            maximum_force = torch.maximum(maximum_force, force.max())
            movement = torch.maximum(movement, (env.dof_pos - start).abs().max())
        if not all(torch.isfinite(value).all() for value in (obs, critic, rewards, maximum_force, movement)):
            raise FloatingPointError("Non-finite simulator state during the contact and joint check")
        if not touched.any() or movement.item() <= 1e-4:
            raise RuntimeError("The robot did not report ground contact and joint motion")
        print(f"GO2_PHYSICS_VERIFIED device={physx_device} contacts={touched.sum().item()}/{env.num_envs}"
              f" peak_vertical_force_N={maximum_force.item():.3f} max_joint_change_rad={movement.item():.4f}",
              flush=True)
        env.reset()


def run_training(args):
    from importlib.metadata import version
    import numpy as np
    import torch
    from original.config import GO2_Trot_Cfg_Yu, GO2_Trot_PPO_Yu
    from original.mdp import class_to_dict
    from rsl_rl.runners import OnPolicyRunner
    from scene import create_scene
    from trot_env import LabTrot

    class CheckedRunner(OnPolicyRunner):
        def log(self, locs, *log_args, **kwargs):
            metrics = {
                "iteration": locs["it"] + 1,
                "samples": (locs["it"] + 1) * self.env.num_envs * self.num_steps_per_env,
                "value_loss": float(locs["mean_value_loss"]),
                "surrogate_loss": float(locs["mean_surrogate_loss"]),
                "symmetry_loss": float(locs["systemloss"]),
            }
            if not all(math.isfinite(x) for x in metrics.values()):
                raise FloatingPointError(f"Non-finite PPO update: {metrics}")
            super().log(locs, *log_args, **kwargs)
            write_json(args.run_dir / "progress.json", metrics)

    cfg = GO2_Trot_Cfg_Yu()
    cfg.env.num_envs = args.num_envs
    cfg.rewards.tracking_requires_gait = args.tracking_requires_gait
    ppo = class_to_dict(GO2_Trot_PPO_Yu())
    seed = ppo["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.set_device(torch.device(args.device))
    sim, scene = create_scene(cfg, args.asset_dir, args.num_envs, args.device)
    env = LabTrot(cfg, sim, scene, args.asset_dir)
    write_json(args.run_dir / "run_config.json", {
        "task": "go2_trot", "num_envs": args.num_envs, "max_iterations": args.max_iterations,
        "actor_obs": env.num_obs, "critic_obs": env.num_privileged_obs, "actions": env.num_actions,
        "tracking_requires_gait": cfg.rewards.tracking_requires_gait,
        "policy_dt": env.dt, "physics_dt": cfg.sim.dt, "ppo": ppo,
        "isaaclab": version("isaaclab"), "isaacsim": version("isaacsim"),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
    })
    runner = CheckedRunner(env, ppo, log_dir=str(args.run_dir), device=args.device)
    if args.validate_update:
        verify_physics(env)
    for tensor, width in ((env.get_observations(), 470), (env.get_privileged_observations(), 204)):
        if tensor.shape != (args.num_envs, width) or not torch.isfinite(tensor).all():
            raise RuntimeError(f"Invalid initial observations: {tensor.shape}")
    print(f"GO2_TRAIN_START envs={args.num_envs} actor=470 critic=204 actions=12 seed={seed}", flush=True)
    if args.validate_update:
        initial = [p.detach().clone() for p in runner.alg.actor_critic.actor.parameters()]
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)
    if args.validate_update:
        checkpoint = args.run_dir / f"model_{args.max_iterations}.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = saved["model_state_dict"]
        if not saved["optimizer_state_dict"]["state"] or not all(torch.isfinite(v).all() for v in weights.values()):
            raise RuntimeError("Invalid saved policy or optimizer")
        if not any(not torch.equal(p, q) for p, q in zip(initial, runner.alg.actor_critic.actor.parameters())):
            raise RuntimeError("The actor parameters did not change")
        print(f"GO2_PPO_VERIFIED checkpoint={checkpoint} bytes={checkpoint.stat().st_size}", flush=True)
    return runner


if __name__ == "__main__":
    main()
