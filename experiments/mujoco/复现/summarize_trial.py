"""Independently check the saved trajectories and prepare the result plot and trial table."""

import argparse, csv, json
from pathlib import Path
import numpy as np

MODES = ("Actor独立起停", "限位与平滑接管")
LABELS = ("原始目标角", "限位与接管限速")
COLORS = ("#167570", "#bc5935")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def validate(d):
    report = read(d / "metrics.json")
    rows = report["rows"]
    assert len(rows) == 10 and len({r["pose"] for r in rows}) == 10
    with np.load(d / "trajectories.npz", allow_pickle=False) as z:
        t = z["times"]
        assert len(t) == 1001 and t[-1] == 20.0
        np.testing.assert_allclose(np.diff(t), 0.02, atol=1e-10)
        cruise = (t >= 7) & (t < 12)
        rest = t >= 17
        zero_command_handover = (t >= 2) & (t < 4)
        assert np.all(z["command"][zero_command_handover] == 0)
        cruise_target_steps = (t[1:-1] >= 7) & (t[1:-1] < 12)
        assert z["obs_frame"].shape == (10, 1000, 47) and z["raw_action"].shape == (10, 1000, 12)
        for i, r in enumerate(rows):
            v = z["body_velocity"][i]
            feet = z["foot_force_z"][i] > 5.0
            np.testing.assert_allclose(v[cruise, 0].mean(), r["cruise_forward_mean_mps"], atol=1e-9)
            np.testing.assert_allclose(
                np.sqrt(np.mean(np.sum(v[rest, :2] ** 2, axis=1))),
                r["rest_planar_rms_mps"],
                atol=1e-9,
            )
            np.testing.assert_allclose(
                np.all(feet[rest], axis=1).mean(), r["rest_four_feet_fraction"], atol=1e-9
            )
            fl, fr, rl, rr = feet[cruise].T
            diag = ((fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)).mean()
            np.testing.assert_allclose(diag, r["cruise_diagonal_fraction"])
            positions = z["root_xyz"][i, zero_command_handover, :2]
            r["handover_zero_command_max_excursion_m"] = float(
                np.linalg.norm(positions - positions[0], axis=1).max()
            )
            r["handover_zero_command_peak_planar_mps"] = float(
                np.linalg.norm(v[zero_command_handover, :2], axis=1).max()
            )
            target_steps = np.diff(z["target_q"][i], axis=0)
            r["cruise_max_target_step_rad"] = float(np.abs(target_steps[cruise_target_steps]).max())
            assert np.isfinite(z["target_q"][i]).all() and not np.any(z["base_contact_n"][i] > 1.0)
            if r["mode"] == "guarded":
                assert r["max_requested_joint_limit_excess_rad"] <= 1e-7
        plots = {k: z[k].copy() for k in ("times", "body_velocity", "command", "target_q")}
    return rows, plots


def rolling(v, n):
    padded = np.pad(v, (n - 1, 0), mode="edge")
    return np.convolve(padded, np.ones(n) / n, mode="valid")


def draw(traces, path):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager

    font = Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#95aaac",
            "text.color": "#20353a",
            "axes.labelcolor": "#27464c",
            "xtick.color": "#426066",
            "ytick.color": "#426066",
            "font.size": 10,
        }
    )
    fig, (top, bot) = plt.subplots(
        2, 1, figsize=(9.3, 7.1), gridspec_kw={"height_ratios": [1.25, 1]}
    )
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.12, top=0.84, hspace=0.48)
    fig.text(
        0.09, 0.96, "Go2 在 MuJoCo 中能起停，巡航速度偏低", fontsize=18, weight="bold", va="top"
    )
    fig.text(
        0.09,
        0.899,
        "第 15,000 轮 Actor  ·  每组 10 次  ·  上图显示 0.2 秒移动均值，统计使用原始速度",
        fontsize=10,
        color="#47666c",
    )
    t = traces[0]["times"]
    cmd = traces[0]["command"]
    top.plot(t, cmd, ls="--", color="#222f39", lw=1.6, label="速度指令")
    for tr, color, name in zip(traces, COLORS, LABELS):
        sm = np.stack([rolling(v[:, 0], 10) for v in tr["body_velocity"]])
        top.fill_between(t, sm.min(0), sm.max(0), alpha=0.12, color=color)
        top.plot(t, sm.mean(0), color=color, lw=1.9, label=name)
    top.axvspan(7, 12, color="#eaf3ed", zorder=-3)
    top.axvspan(17, 20, color="#eaf3ed", zorder=-3)
    top.set(xlim=(0, 20), ylim=(-0.35, 0.48), ylabel="机身前向速度（m/s）", xlabel="时间（s）")
    top.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 17, 20])
    top.legend(loc="lower right", bbox_to_anchor=(1, 0.16), frameon=False, ncol=3, fontsize=9)
    top.grid(axis="y", alpha=0.17)
    top.text(9.5, -0.327, "巡航取样", ha="center", fontsize=9, color="#55726a")
    top.text(18.5, -0.327, "停车取样", ha="center", fontsize=9, color="#55726a")
    for tr, color, name in zip(traces, COLORS, LABELS):
        q = tr["target_q"]
        jump = np.max(abs(np.diff(q, axis=1, prepend=q[:, :1])), axis=-1)
        keep = (t[:-1] >= 1.96) & (t[:-1] <= 3.10)
        tt = t[:-1][keep]
        bot.fill_between(tt, jump[:, keep].min(0), jump[:, keep].max(0), color=color, alpha=0.13)
        bot.plot(tt, jump[:, keep].mean(0), color=color, lw=1.8, label=name)
    bot.axhline(0.15, color="#5b6f73", ls="--", lw=1, label="接管测试判据 0.15 rad")
    bot.set(
        xlim=(1.96, 3.1),
        ylim=(0, 0.58),
        xlabel="接管阶段时间（s）",
        ylabel="单步最大目标角变化（rad）",
    )
    bot.legend(loc="upper left", frameon=False, fontsize=9)
    bot.grid(axis="y", alpha=0.17)
    fig.text(
        0.105,
        0.033,
        "下图每 20 ms 取 12 个关节中最大的目标变化，细色带为 10 次的范围。",
        fontsize=9,
        color="#527077",
    )
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("archive", type=Path)
    a = p.parse_args().archive
    R = a / "结果"
    records = []
    traces = []
    groups = []
    for name in MODES:
        rows, trace = validate(R / name)
        records.extend(rows)
        traces.append(trace)
        keys = (
            "cruise_forward_mean_mps",
            "cruise_speed_rmse_mps",
            "cruise_diagonal_fraction",
            "cruise_switches",
            "rest_planar_rms_mps",
            "rest_max_excursion_m",
            "rest_four_feet_fraction",
            "max_tilt_deg",
            "handover_max_target_step_rad",
            "handover_zero_command_max_excursion_m",
            "handover_zero_command_peak_planar_mps",
            "cruise_max_target_step_rad",
            "max_requested_joint_limit_excess_rad",
            "peak_abs_torque_Nm",
            "end_forward_m",
            "end_side_m",
        )
        stats = {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "min": min(r[k] for r in rows),
                "max": max(r[k] for r in rows),
            }
            for k in keys
        }
        counts = {
            k: sum(r[k] for r in rows)
            for k in (
                "remained_upright",
                "handover_pass",
                "cruise_pass",
                "stop_pass",
                "complete_pass",
            )
        }
        groups.append({"name": name, "n": len(rows), "counts": counts, "metrics": stats})
    assert [r["pose"] for r in records[:10]] == [r["pose"] for r in records[10:]]
    fields = sorted(set().union(*(r.keys() for r in records)))
    first = [
        "mode",
        "pose",
        "seed",
        "complete_pass",
        "remained_upright",
        "handover_pass",
        "cruise_pass",
        "stop_pass",
    ]
    with (R / "20次起停成绩.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=first + [k for k in fields if k not in first])
        writer.writeheader()
        writer.writerows(records)
    (R / "汇总.json").write_text(
        json.dumps(groups, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8"
    )
    draw(traces, R / "起停速度与接管曲线.png")
    print("Independent trajectory checks passed for both groups.")
    for g in groups:
        print(g["name"], g["counts"])


if __name__ == "__main__":
    main()
