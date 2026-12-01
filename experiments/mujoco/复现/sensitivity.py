"""Single-pose sensitivity checks. No alternate physics profile changes the nominal verdict."""

import argparse, json
from pathlib import Path
import numpy as np
from closed_loop import Go2, settings, trial, write_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", required=True, type=Path)
    p.add_argument("--poses", required=True, type=Path)
    p.add_argument("--archive", required=True, type=Path)
    args = p.parse_args()
    model_dir = args.archive / "模型"
    result_dir = args.archive / "结果"
    cfg, policy, _ = settings(model_dir)
    pose = json.loads(args.poses.read_text(encoding="utf8"))["poses"][0]
    baseline = json.loads(
        (result_dir / "限位与平滑接管" / "metrics.json").read_text(encoding="utf8")
    )["rows"][0]
    rows = []
    for param in ("baseline", "dof_frictionloss", "dof_damping", "dof_armature"):
        robot = Go2(args.project, cfg)
        before = None
        if param != "baseline":
            x = getattr(robot.model, param)
            baseline_values = x[robot.vadr].copy()
            assert np.max(baseline_values) - np.min(baseline_values) < 1e-10
            before = float(baseline_values[0])
            x[robot.vadr] = 0.0
        _, stats = trial(robot, policy, pose, "guarded")
        if param == "baseline":
            np.testing.assert_allclose(
                stats["cruise_forward_mean_mps"],
                baseline["cruise_forward_mean_mps"],
                atol=1e-8,
                rtol=0,
            )
        rows.append(
            {
                "varied": param,
                "original": before,
                "alternative": None if before is None else 0,
                "pose": pose["id"],
                "cruise_mps": stats["cruise_forward_mean_mps"],
                "speed_rmse_mps": stats["cruise_speed_rmse_mps"],
                "stopped": stats["stop_pass"],
                "first_base_contact_s": stats["first_base_ground_s"],
                "diagonal_fraction": stats["cruise_diagonal_fraction"],
                "effective_target_limit_excess_rad": stats["max_requested_joint_limit_excess_rad"],
            }
        )
    write_json(result_dir / "被动关节参数单因素对照.json", rows)
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
