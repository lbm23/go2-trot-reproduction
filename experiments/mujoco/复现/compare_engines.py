"""Compare a matched constant-command trial from the saved Isaac Lab and MuJoCo trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def speed_metrics(times, velocity):
    cruise = (times >= 7.0) & (times < 12.0)
    assert cruise.sum() == 250
    vx = velocity[cruise, 0].astype(np.float64)
    return {
        "samples": len(vx),
        "mean_body_vx_mps": float(np.mean(vx)),
        "rmse_from_0_4_mps": float(np.sqrt(np.mean((vx - 0.4) ** 2))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    reports = args.archive / "结果"
    isaac = args.paired / "结果"
    mujoco = reports / "恒速指令对照"
    mujoco_row = read_json(mujoco / "metrics.json")["rows"][0]
    assert (mujoco_row["mode"], mujoco_row["pose"], mujoco_row["seed"]) == ("direct", "P01", 2)
    paired = read_json(isaac / "trials.json")
    (index,) = [
        i
        for i, r in enumerate(paired)
        if (r["updates"], r["pose"], r["seed"], r["command"]) == (15000, "P01", 2, 0.4)
    ]
    starts = read_json(isaac / "initial_poses.json")
    (initial_index,) = [
        i
        for i, row in enumerate(starts["order"])
        if (row["pose"], row["seed"], row["command"]) == ("P01", 2, 0.4)
    ]
    initial_q = starts["physx_initials_by_checkpoint"]["15000"]["joint_q_rad"][initial_index]
    with (
        np.load(isaac / "trajectories.npz", allow_pickle=False) as isaac_data,
        np.load(mujoco / "trajectories.npz", allow_pickle=False) as mj_data,
    ):
        mujoco_initial_q = mj_data["joint_q"][0, 0]
        np.testing.assert_allclose(initial_q, mujoco_initial_q, atol=1e-6, rtol=0)
        first_sample_difference = float(
            np.max(np.abs(isaac_data["joint_q"][index, 0] - mujoco_initial_q))
        )
        assert np.all(mj_data["command"] == 0.4)
        isaac_result = speed_metrics(isaac_data["time_s"], isaac_data["body_velocity"][index])
        mj_result = speed_metrics(mj_data["times"], mj_data["body_velocity"][0])
    np.testing.assert_allclose(mj_result["mean_body_vx_mps"], mujoco_row["cruise_forward_mean_mps"])
    result = {
        "pose": "P01",
        "seed": 2,
        "checkpoint_iteration": 15000,
        "fixed_command_mps": 0.4,
        "from_s_inclusive": 7.0,
        "to_s_exclusive": 12.0,
        "isaac_lab_physx": isaac_result,
        "mujoco": mj_result,
        "first_logged_joint_sample_difference_rad": first_sample_difference,
        "note": "Initial joint angles were verified at the PhysX reset write and the MuJoCo reset. PhysX advances the simulation during reset before its first trajectory sample; MuJoCo logs its reset position first. Command, body-frame speed metric and cruise window match.",
    }
    output = reports / "P01_双平台恒速对照.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=True))


if __name__ == "__main__":
    main()
