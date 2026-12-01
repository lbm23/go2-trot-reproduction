"""Local-only Go2 start/stop trial. MuJoCo creates all feedback from commanded torques."""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort

DT = 0.005
PERIOD = 0.02
SECONDS = 20.0
STEPS = round(SECONDS / PERIOD)
LEGS = ("FL", "FR", "RL", "RR")
RULES = {
    "cruise_mean_error_max_mps": 0.08,
    "cruise_diagonal_min_fraction": 0.70,
    "cruise_min_switches": 4,
    "handover_first_jump_max_rad": 0.02,
    "handover_largest_target_step_max_rad": 0.15,
    "fall_tilt_deg": 60.0,
    "stopped_planar_rms_max_mps": 0.05,
    "stopped_max_excursion_m": 0.05,
    "stopped_four_foot_min_fraction": 0.90,
    "foot_vertical_N": 5.0,
    "base_ground_contact_N": 1.0,
}


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf8"
    )


def smooth(x):
    u = float(np.clip(x, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def command(t):
    if t < 6:
        return 0.4 * smooth((t - 4.0) / 2.0)
    if t < 12:
        return 0.4
    return 0.4 * (1.0 - smooth((t - 12.0) / 2.0))


def actor_fraction(t, mode):
    if mode == "pd":
        return 0.0
    if mode == "direct":
        return float(t >= PERIOD)
    return smooth(t - 2.0)


def speed_at(t, mode):
    return 0.4 if mode == "direct" else command(t)


def guard_target(request, previous, limits, t):
    bounded = np.clip(request, limits[:, 0], limits[:, 1])
    if 2.0 <= t < 4.0:
        return previous + np.clip(bounded - previous, -0.10, 0.10)
    return bounded


def frame(t, cmd, imu, motor, previous):
    theta = 2 * np.pi * ((t % 0.5) / 0.5)
    return np.concatenate(
        ([np.sin(theta), np.cos(theta), 2.0 * cmd, 0.0, 0.0], imu, motor, previous)
    ).astype(np.float32)


def settings(model_dir):
    contract = json.loads((model_dir / "actor_contract.json").read_text(encoding="utf8"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    path = model_dir / "go2_trot_15000_actor.onnx"
    session = ort.InferenceSession(
        path.read_bytes(), sess_options=options, providers=["CPUExecutionProvider"]
    )
    assert len(session.get_inputs()) == len(session.get_outputs()) == 1
    assert (
        session.get_inputs()[0].name == contract["input"]
        and session.get_inputs()[0].shape[-1] == 470
    )
    assert (
        session.get_outputs()[0].name == contract["raw_output"]
        and session.get_outputs()[0].shape[-1] == 12
    )
    return contract, session, hashlib.sha256(path.read_bytes()).hexdigest()


class Go2:
    def __init__(self, project, contract):
        sys.path.insert(0, str(project.resolve()))
        from run_go2 import load_model, euler_rpy

        self.euler = euler_rpy
        self.contract = contract
        self.model = load_model()
        m = self.model
        if not np.isclose(m.opt.timestep, DT):
            raise ValueError("Incorrect physics timestep")
        self.base = m.body("base_link").id
        self.floor = m.geom("floor").id
        self.imu = m.site("imu").id
        if m.site_bodyid[self.imu] != self.base or not np.allclose(
            m.site_quat[self.imu], [1, 0, 0, 0]
        ):
            raise ValueError("The IMU orientation must match the base frame")
        self.foot_ids = [m.geom(n).id for n in LEGS]
        self.foot_lookup = {k: i for i, k in enumerate(self.foot_ids)}
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == 0 and g != self.floor:
                m.geom_contype[g] = 0
                m.geom_conaffinity[g] = 0
                m.geom_group[g] = 5
        for g in [self.floor, *self.foot_ids]:
            m.geom_friction[g, 0] = 1.0
        names = contract["joint_order"]
        jids = np.array([m.joint(n).id for n in names], dtype=int)
        id_by_joint = {int(m.actuator_trnid[k, 0]): k for k in range(m.nu)}
        if len(jids) != m.nu or set(jids) != set(id_by_joint):
            raise ValueError("Joint/actuator map is not bijective")
        self.motors = np.array([id_by_joint[j] for j in jids], dtype=int)
        if not np.allclose(m.actuator_gear[self.motors, 0], 1.0):
            raise ValueError("Unexpected transmission ratio")
        self.qadr = m.jnt_qposadr[jids]
        self.vadr = m.jnt_dofadr[jids]
        self.joint_limits = m.jnt_range[jids].copy()
        self.q0 = np.array(contract["neutral_q_rad"])
        self.kp = contract["kp"]
        self.kd = contract["kd"]
        urdf = project / "source/resources/robots/go2/urdf/go2.urdf"
        by_name = {
            j.get("name"): float(j.find("limit").get("effort"))
            for j in ET.parse(urdf).findall("joint")
            if j.get("type") != "fixed"
        }
        limits = np.array([by_name[n] for n in names])
        np.testing.assert_allclose(limits, contract["urdf_torque_limits_Nm"])
        self.limits = np.minimum(limits, np.min(abs(m.actuator_ctrlrange[self.motors]), axis=1))
        self.gyro = np.zeros(6)
        self.velocity = np.zeros(6)
        self.contact_wrench = np.zeros(6)
        self.scale = contract["action_scale_rad"]
        self.data = None

    def reset(self, initial):
        m = self.model
        d = mujoco.MjData(m)
        self.data = d
        d.qpos[self.qadr] = initial
        d.qvel[:] = 0.0
        d.ctrl[:] = 0.0
        mujoco.mj_forward(m, d)
        np.testing.assert_allclose(d.qpos[self.qadr], initial, atol=1e-10, rtol=0)

    def sensors(self):
        m, d = self.model, self.data
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, self.imu, self.gyro, 1)
        euler = self.euler(d.xquat[self.base])
        imu = np.r_[self.gyro[:3] * 0.25, euler]
        motor = np.r_[d.qpos[self.qadr] - self.q0, d.qvel[self.vadr] * 0.05]
        return imu, motor

    def contact(self):
        m, d = self.model, self.data
        foot = np.zeros(4)
        chassis = np.zeros(3)
        total_vertical = 0.0
        for i in range(d.ncon):
            c = d.contact[i]
            if c.geom1 == self.floor:
                other, sign = int(c.geom2), 1.0
            elif c.geom2 == self.floor:
                other, sign = int(c.geom1), -1.0
            else:
                continue
            mujoco.mj_contactForce(m, d, i, self.contact_wrench)
            world = sign * (c.frame.reshape(3, 3).T @ self.contact_wrench[:3])
            total_vertical += world[2]
            if other in self.foot_lookup:
                foot[self.foot_lookup[other]] += world[2]
            if m.geom_bodyid[other] == self.base:
                chassis += world
        return foot, float(np.linalg.norm(chassis)), float(total_vertical)

    def state(self):
        m, d = self.model, self.data
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, self.base, self.velocity, 0)
        body_v = d.xmat[self.base].reshape(3, 3).T @ self.velocity[3:]
        feet, chassis, total_vertical = self.contact()
        return {
            "root_xyz": d.xpos[self.base].copy(),
            "root_quat_wxyz": d.xquat[self.base].copy(),
            "body_velocity": body_v,
            "joint_q": d.qpos[self.qadr].copy(),
            "foot_force_z": feet,
            "base_contact_n": chassis,
            "all_floor_vertical_n": total_vertical,
            "other_floor_vertical_n": total_vertical - float(feet.sum()),
        }


def count_switches(contact):
    a = contact[:, 0] & contact[:, 3] & ~contact[:, 1] & ~contact[:, 2]
    b = contact[:, 1] & contact[:, 2] & ~contact[:, 0] & ~contact[:, 3]
    phases = np.where(a, 1, np.where(b, 2, 0))
    stable = phases[1:][(phases[1:] == phases[:-1]) & (phases[1:] != 0)]
    return float((a | b).mean()), int(np.count_nonzero(np.diff(stable)))


def summarize(z, first_base, warnings, tau_hits, max_tau, max_excess, mode):
    t = z["times"]
    xyz = z["root_xyz"]
    v = z["body_velocity"]
    q = z["root_quat_wxyz"]
    tilt = np.rad2deg(np.arccos(np.clip(1 - 2 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1, 1)))
    flags = z["foot_force_z"] > RULES["foot_vertical_N"]
    cruise = (t >= 7) & (t < 12)
    rest = t >= 17
    handover = (t[:-1] >= 2) & (t[:-1] <= 3)
    cdiag, switches = count_switches(flags[cruise])
    req = z["target_q"]
    jumps = np.max(np.abs(np.diff(req, axis=0, prepend=req[:1])), axis=1)
    initial_jump = float(jumps[round(2 / PERIOD)])
    max_jump = float(jumps[handover].max())
    planar_speed = np.linalg.norm(v[:, :2], axis=1)
    rest_delta = xyz[rest, :2] - xyz[rest, :2][0]
    rest_rms = float(np.sqrt(np.mean(planar_speed[rest] ** 2)))
    rest_excursion = float(np.linalg.norm(rest_delta, axis=1).max())
    rest_stance = float(np.all(flags[rest], axis=1).mean())
    cruise_mean = float(v[cruise, 0].mean())
    term_idx = np.flatnonzero(tilt > RULES["fall_tilt_deg"])
    takeover = (
        initial_jump <= RULES["handover_first_jump_max_rad"]
        and max_jump <= RULES["handover_largest_target_step_max_rad"]
    )
    safe = first_base is None and term_idx.size == 0 and warnings == 0
    track = (
        abs(cruise_mean - 0.4) <= RULES["cruise_mean_error_max_mps"]
        and cdiag >= RULES["cruise_diagonal_min_fraction"]
        and switches >= RULES["cruise_min_switches"]
    )
    stopped = (
        rest_rms <= RULES["stopped_planar_rms_max_mps"]
        and rest_excursion <= RULES["stopped_max_excursion_m"]
        and rest_stance >= RULES["stopped_four_foot_min_fraction"]
    )
    return {
        "mode": mode,
        "duration_s": float(t[-1]),
        "first_base_ground_s": first_base,
        "first_tilt_over_60_s": float(t[term_idx[0]]) if term_idx.size else None,
        "max_tilt_deg": float(tilt.max()),
        "min_root_z_m": float(xyz[:, 2].min()),
        "warnings": warnings,
        "handover_first_jump_rad": initial_jump,
        "handover_max_target_step_rad": max_jump,
        "cruise_forward_mean_mps": cruise_mean,
        "cruise_speed_rmse_mps": float(np.sqrt(np.mean((v[cruise, 0] - 0.4) ** 2))),
        "cruise_diagonal_fraction": cdiag,
        "cruise_switches": switches,
        "rest_planar_rms_mps": rest_rms,
        "rest_max_excursion_m": rest_excursion,
        "rest_four_feet_fraction": rest_stance,
        "rest_max_target_step_rad": float(jumps[t[:-1] >= 17].max()),
        "stop_last3_end_displacement_m": float(np.linalg.norm(rest_delta[-1])),
        "end_forward_m": float(xyz[-1, 0] - xyz[0, 0]),
        "end_side_m": float(xyz[-1, 1] - xyz[0, 1]),
        "torque_clipped_joint_samples": int(tau_hits),
        "peak_abs_torque_Nm": float(max_tau),
        "max_requested_joint_limit_excess_rad": float(max_excess),
        "remained_upright": bool(safe),
        "handover_pass": bool(takeover),
        "cruise_pass": bool(track),
        "stop_pass": bool(stopped),
        "complete_pass": bool(safe and takeover and track and stopped),
    }


def trial(robot, session, pose, mode):
    robot.reset(np.asarray(pose["q_rad"]))
    m, d = robot.model, robot.data
    measurements = deque([robot.sensors() for _ in range(3)], maxlen=3)
    act_delay = deque([np.zeros(12) for _ in range(3)], maxlen=3)
    hist = np.zeros((10, 47), dtype=np.float32)
    prev = np.zeros(12, dtype=np.float32)
    states = []
    observations = []
    raw_actions = []
    targets = []
    first_contact = None
    clipped_count = 0
    max_torque = 0.0
    excess = 0.0
    raw_excess = 0.0
    limited_ticks = 0
    bounded_ticks = 0
    previous_target = robot.q0.copy()
    for tick in range(STEPS):
        t = tick * PERIOD
        states.append(robot.state())
        imu, motor = measurements[0]
        f = frame(t, speed_at(t, mode), imu, motor, prev)
        hist[:-1] = hist[1:]
        hist[-1] = f
        raw = session.run(
            ["joint_action"], {"observation": np.clip(hist, -100, 100).reshape(1, 470)}
        )[0][0]
        if not np.all(np.isfinite(raw)):
            raise FloatingPointError("Nonfinite actor action")
        issued = actor_fraction(t, mode) * np.clip(raw, -100, 100)
        target = robot.q0 + robot.scale * issued
        violation = max(
            0.0,
            float(np.max(robot.joint_limits[:, 0] - target)),
            float(np.max(target - robot.joint_limits[:, 1])),
        )
        raw_excess = max(raw_excess, violation)
        if mode == "guarded":
            bounded = np.clip(target, robot.joint_limits[:, 0], robot.joint_limits[:, 1])
            filtered = guard_target(target, previous_target, robot.joint_limits, t)
            limited_ticks += int(np.max(abs(filtered - bounded)) > 1e-8)
            bounded_ticks += int(violation > 1e-8)
            target = filtered
            issued = ((target - robot.q0) / robot.scale).astype(np.float32)
        previous_target = target.copy()
        excess = max(
            excess,
            float(np.max(robot.joint_limits[:, 0] - target)),
            float(np.max(target - robot.joint_limits[:, 1])),
        )
        observations.append(f)
        raw_actions.append(raw.copy())
        targets.append(target)
        for substep in range(4):
            act_delay.append(issued)
            tau = (
                robot.kp * (robot.q0 + robot.scale * act_delay[0] - d.qpos[robot.qadr])
                - robot.kd * d.qvel[robot.vadr]
            )
            applied = np.clip(tau, -robot.limits, robot.limits)
            clipped_count += np.count_nonzero(np.abs(tau) > robot.limits)
            max_torque = max(max_torque, float(abs(applied).max()))
            d.ctrl[robot.motors] = applied
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise FloatingPointError("Invalid MuJoCo state")
            measurements.append(robot.sensors())
            if first_contact is None and robot.contact()[1] > RULES["base_ground_contact_N"]:
                first_contact = (tick * 4 + substep + 1) * DT
        prev = issued
    assert abs(d.time - SECONDS) < 1e-8
    states.append(robot.state())
    z = {k: np.asarray([state[k] for state in states]) for k in states[0]}
    z.update(
        times=np.arange(STEPS + 1) * PERIOD,
        obs_frame=np.stack(observations),
        raw_action=np.stack(raw_actions),
        target_q=np.stack(targets),
        command=np.array([speed_at(i * PERIOD, mode) for i in range(STEPS + 1)]),
    )
    report = summarize(
        z,
        first_contact,
        int(sum(w.number for w in d.warning)),
        clipped_count,
        max_torque,
        excess,
        mode,
    )
    report["pose"] = pose["id"]
    report["seed"] = pose["seed"]
    report.update(
        raw_target_joint_limit_excess_rad=raw_excess,
        position_clamp_ticks=bounded_ticks,
        handover_slew_ticks=limited_ticks,
        release_step_at_4s_rad=float(np.max(abs(z["target_q"][200] - z["target_q"][199]))),
    )
    return z, report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--poses", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--mode", choices=["actor", "pd", "guarded", "direct"], default="actor")
    p.add_argument("--n", type=int, default=10, choices=range(1, 11))
    p.add_argument("--probes", type=Path)
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Use a new or empty result directory")
    args.output.mkdir(parents=True, exist_ok=True)
    contract, session, sha = settings(args.model_dir)
    probes = {}
    if args.probes:
        with np.load(args.probes, allow_pickle=False) as z:
            got = session.run(None, {"observation": z["inputs"]})[0]
            ref = z["original"]
            np.testing.assert_allclose(got, ref, atol=1e-4, rtol=0.0)
            probes = {
                "n": len(ref),
                "raw_action_abs_tolerance": 1e-4,
                "joint_angle_tolerance_rad": 2.5e-5,
                "max_abs_error": float(np.max(np.abs(got - ref))),
            }
    plan = json.loads(args.poses.read_text(encoding="utf8"))
    assert plan["joint_order"] == contract["joint_order"]
    robot = Go2(args.project, contract)
    rows = []
    record = []
    for pose in plan["poses"][: args.n]:
        z, r = trial(robot, session, pose, args.mode)
        rows.append(r)
        record.append(z)
        print(
            pose["id"],
            args.mode,
            "cruise",
            round(r["cruise_forward_mean_mps"], 4),
            "diag",
            round(r["cruise_diagonal_fraction"], 3),
            "end RMS",
            round(r["rest_planar_rms_mps"], 4),
            "4 feet",
            round(r["rest_four_feet_fraction"], 3),
            "first base",
            r["first_base_ground_s"],
            "pass",
            r["complete_pass"],
            flush=True,
        )
    columns = {
        k: (
            record[0][k]
            if k in ("times", "command")
            else np.stack([trial_data[k] for trial_data in record])
        )
        for k in record[0]
    }
    np.savez_compressed(args.output / "trajectories.npz", **columns)
    write_json(
        args.output / "metrics.json",
        {
            "rules": RULES,
            "physics": "MuJoCo",
            "mujoco_version": mujoco.__version__,
            "onnxruntime": ort.__version__,
            "onnx_sha256": sha,
            "probes": probes,
            "mode": args.mode,
            "rows": rows,
            "reset_during_trial": False,
            "policy_hz": 50,
            "physics_hz": 200,
            "command_and_sensor_delay_ms": 10,
            "foot_floor_sliding_friction": 1.0,
            "robot_mass_kg": float(robot.model.body_mass.sum()),
            "limits_Nm": robot.limits.tolist(),
        },
    )


if __name__ == "__main__":
    main()
