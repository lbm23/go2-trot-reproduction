"""Render one paired MuJoCo experiment from its computed states, without changing the recorded trial."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from closed_loop import Go2


def label(t):
    if t < 2:
        return "默认 PD 站立"
    if t < 3:
        return "策略接管"
    if t < 4:
        return "零速等待"
    if t < 6:
        return "加速"
    if t < 12:
        return "0.4 m/s 巡航"
    if t < 14:
        return "减速"
    return "零速停车"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    args = p.parse_args()
    R = args.archive / "结果"
    sys.path.insert(0, str(args.project.resolve()))
    from render_isaac_replay import load_font

    c = json.loads((args.archive / "模型" / "actor_contract.json").read_text(encoding="utf8"))
    robot = Go2(args.project, c)
    robot.reset(robot.q0)
    m = robot.model
    d = robot.data
    m.vis.global_.offheight = max(312, m.vis.global_.offheight)
    m.vis.global_.offwidth = max(634, m.vis.global_.offwidth)
    data = []
    for mode in ("Actor独立起停", "限位与平滑接管"):
        j = json.loads((R / mode / "metrics.json").read_text(encoding="utf8"))
        assert j["rows"][0]["pose"] == "P01"
        with np.load(R / mode / "trajectories.npz", allow_pickle=False) as z:
            data.append(
                {
                    k: (z[k] if k in ("times", "command") else z[k][0])
                    for k in [
                        "times",
                        "command",
                        "root_xyz",
                        "root_quat_wxyz",
                        "body_velocity",
                        "joint_q",
                        "target_q",
                        "foot_force_z",
                    ]
                }
            )
    cam = mujoco.MjvCamera()
    cam.distance = 1.1
    cam.azimuth = 111
    cam.elevation = -15
    opt = mujoco.MjvOption()
    opt.geomgroup[5] = 0
    fonts = [load_font(26, True), load_font(20, True), load_font(18), load_font(14)]
    colors = ["#73d3c4", "#f4b18a"]
    fg = "#e8efef"
    muted = "#bfd0d2"
    bg = "#14242d"
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    path = R / "P01_MuJoCo闭环起停.mp4"
    temp = path.with_suffix(".partial.mp4")
    ff_cmd = [
        ff,
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1280x540",
        "-r",
        "20",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temp),
    ]
    with mujoco.Renderer(m, height=312, width=634) as renderer, subprocess.Popen(
        ff_cmd, stdin=subprocess.PIPE
    ) as writer:
        try:
            for num, i in enumerate(np.rint(np.linspace(0, 1000, 400)).astype(int)):
                t = data[0]["times"][i]
                cv = Image.new("RGB", (1280, 540), bg)
                draw = ImageDraw.Draw(cv)
                draw.text((16, 7), "Go2  MuJoCo 闭环起停", font=fonts[0], fill=fg)
                draw.text(
                    (640, 14),
                    f"第 15,000 轮    ·    P01    ·    {t:05.2f} / 20.00 s    ·    {label(t)}",
                    font=fonts[2],
                    fill=muted,
                )
                for j, (series, desc) in enumerate(
                    zip(data, ["原始 Actor 目标角", "加关节限位与接管限速"])
                ):
                    x = 4 + 640 * j
                    xyz = series["root_xyz"][i]
                    d.qpos[:3] = xyz
                    d.qpos[3:7] = series["root_quat_wxyz"][i]
                    d.qpos[robot.qadr] = series["joint_q"][i]
                    mujoco.mj_forward(m, d)
                    cam.lookat[:] = [xyz[0], xyz[1], 0.23]
                    renderer.update_scene(d, camera=cam, scene_option=opt)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                    cv.paste(Image.fromarray(renderer.render()), (x, 78))
                    draw.text((x + 12, 47), desc, font=fonts[1], fill=colors[j])
                    vx = float(series["body_velocity"][max(0, i - 9) : i + 1, 0].mean())
                    cmd = series["command"][i]
                    draw.text(
                        (x + 12, 397),
                        f"速度指令 {cmd:.2f} m/s    实测前向 {vx:+.3f} m/s",
                        font=fonts[2],
                        fill=fg,
                    )
                    draw.text(
                        (x + 12, 427),
                        f"前向位移 {xyz[0]-series['root_xyz'][0,0]:+.2f} m    侧向 {xyz[1]-series['root_xyz'][0,1]:+.2f} m",
                        font=fonts[2],
                        fill=fg,
                    )
                    draw.text((x + 12, 464), "足端触地", font=fonts[3], fill=muted)
                    for k, leg in enumerate(("左前", "右前", "左后", "右后")):
                        xx = x + 97 + 71 * k
                        active = series["foot_force_z"][i, k] > 5.0
                        draw.rounded_rectangle(
                            (xx, 466, xx + 12, 478),
                            radius=2,
                            fill=colors[j] if active else "#354b56",
                        )
                        draw.text((xx + 18, 461), leg, font=fonts[3], fill=fg if active else muted)
                draw.line((16, 505, 1263, 505), fill="#33505b", width=4)
                draw.line((16, 505, 16 + int(t * 1247 / 20), 505), fill="#c0dace", width=4)
                draw.text(
                    (16, 516),
                    "MuJoCo 动力学计算的轨迹  ·  两侧摄像机分别跟随机器人  ·  足端对地竖直力超过 5 N 时亮起",
                    font=fonts[3],
                    fill=muted,
                )
                writer.stdin.write(cv.tobytes())
                if num == 180:
                    cv.save(R / "P01_巡航画面.jpg", quality=93)
        finally:
            writer.stdin.close()
        if writer.wait():
            raise RuntimeError("Encoding failed")
    subprocess.run(
        [ff, "-v", "error", "-xerror", "-i", str(temp), "-map", "0:v:0", "-f", "null", "-"],
        check=True,
    )
    temp.replace(path)
    print("H.264, 400 frames, 20 fps, complete decode verified", path.name)


if __name__ == "__main__":
    main()
