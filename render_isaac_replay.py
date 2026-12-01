"""Render an Isaac Lab trajectory with the project's Go2 visual meshes."""
import argparse
import json
from pathlib import Path
import subprocess

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from run_go2 import load_model


WIDTH, HEIGHT, SCENE_HEIGHT, FPS = 960, 540, 408, 25
LEG_LABELS = ("左前 FL", "右前 FR", "左后 RL", "右后 RR")
LEG_COLORS = ("#67ddc5", "#ffba72", "#ffba72", "#67ddc5")


def load_font(size, bold=False):
    for name in (("msyhbd.ttc" if bold else "msyh.ttc"), "NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class PoseReplay:
    def __init__(self, report, frames):
        self.frames = frames
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.model.vis.global_.offwidth = max(WIDTH, self.model.vis.global_.offwidth)
        self.model.vis.global_.offheight = max(SCENE_HEIGHT, self.model.vis.global_.offheight)
        self.model.geom_group[self.model.geom_type == mujoco.mjtGeom.mjGEOM_HFIELD] = 5
        self.options = mujoco.MjvOption()
        self.options.geomgroup[5] = 0  # The Isaac trial has one flat floor.
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 1.10, 111, -15
        self.qadr = [self.model.jnt_qposadr[self.model.joint(name).id] for name in report["joint_order"]]
        if tuple(report["foot_order"]) != ("FL", "FR", "RL", "RR"):
            raise ValueError("Unexpected foot order in the Isaac Lab recording")
        self.foot_ids = [self.model.body(leg + "_foot").id for leg in report["foot_order"]]
        base = self.model.body("base_link").id
        free_joint = self.model.body_jntadr[base]
        if self.model.jnt_type[free_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError("Expected a floating Go2 base")
        self.base_adr = self.model.jnt_qposadr[free_joint]

    def pose(self, i):
        xyz = self.frames["root_xyz"][i]
        self.data.qpos[self.base_adr:self.base_adr + 3] = xyz
        self.data.qpos[self.base_adr + 3:self.base_adr + 7] = self.frames["root_quat_wxyz"][i]
        self.data.qpos[self.qadr] = self.frames["joint_q"][i]
        mujoco.mj_kinematics(self.model, self.data)
        self.camera.lookat[:] = (xyz[0], xyz[1], 0.235)

    def check_feet(self):
        max_error = 0.0
        for i, expected in enumerate(self.frames["feet_xyz"]):
            self.pose(i)
            error = np.linalg.norm(self.data.xpos[self.foot_ids] - expected, axis=1)
            if not np.isfinite(error).all():
                raise ValueError(f"Non-finite foot coordinates at pose {i}")
            max_error = max(max_error, float(error.max()))
        if max_error > 0.003:
            raise ValueError(f"Visual and recorded foot coordinates disagree: {max_error:.5f} m")
        return max_error


def add_panel(pixels, frames, report, i, fonts):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), "#101a26")
    canvas.paste(Image.fromarray(pixels), (0, 0))
    draw = ImageDraw.Draw(canvas)
    y = SCENE_HEIGHT
    t = frames["time_s"]
    now = t[i]
    draw.text((22, y + 9), "Go2  平地小跑测试", font=fonts["title"], fill="#f1f4f5")
    # Average 0.2 seconds for the speed shown on screen. Metrics use the raw trace.
    begin = np.searchsorted(t, max(0.0, now - 0.2))
    speed = float(frames["body_velocity"][begin:i + 1, 0].mean())
    draw.text((23, y + 45), f'目标 {report["command_mps"]:.2f} m/s     实测 {speed:+.2f} m/s',
              font=fonts["body"], fill="#e4eaed")
    distance = frames["root_xyz"][i, 0] - frames["root_xyz"][0, 0]
    draw.text((23, y + 76), f"{now:05.2f} s     前向位移 {distance:+.2f} m",
              font=fonts["body"], fill="#c0cbd4")
    first = report["metrics"]["first_task_termination_s"]
    if first is not None and now >= first:
        draw.text((23, y + 105), f"机身在 {first:.2f} s 首次达到终止条件", font=fonts["small"], fill="#ffba72")
    draw.text((425, y + 8), "足底接触力 > 5 N", font=fonts["body"], fill="#e4eaed")
    draw.text((851, y + 11), "最近 2 秒", font=fonts["small"], fill="#a6b5c2")
    left, right = 500, WIDTH - 25
    start = now - 2.0
    idx = np.searchsorted(t, start)
    window = frames["foot_force_z"][idx:i + 1] > 5.0
    window_time = t[idx:i + 1]
    dt = report["policy_dt_s"]
    for leg, label in enumerate(LEG_LABELS):
        top = y + 39 + leg * 21
        draw.text((425, top - 5), label, font=fonts["small"], fill="#d4dfe6")
        draw.rectangle((left, top, right, top + 10), fill="#233342")
        for x in np.linspace(left, right, 5):
            draw.line((int(x), top, int(x), top + 10), fill="#405161")
        padded = np.r_[False, window[:, leg], False]
        for a, b in np.flatnonzero(padded[1:] != padded[:-1]).reshape(-1, 2):
            x0 = max(left, round(left + (window_time[a] - start) * (right - left) / 2))
            x1 = min(right, round(left + (window_time[b - 1] + dt - start) * (right - left) / 2))
            draw.rectangle((x0, top, max(x0, x1), top + 10), fill=LEG_COLORS[leg])
    return canvas


def render(directory):
    report = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    with np.load(directory / "trajectory.npz", allow_pickle=False) as data:
        frames = dict(data)
    replay = PoseReplay(report, frames)
    foot_error = replay.check_feet()
    t = frames["time_s"]
    indices = np.rint(np.linspace(0, len(t) - 1, max(2, round(t[-1] * FPS)))).astype(int)
    fonts = {"title": load_font(23, True), "body": load_font(17), "small": load_font(14)}
    output = directory / "go2-trot.mp4"
    temporary = directory / "go2-trot.partial.mp4"
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(temporary)]
    preview = []
    with mujoco.Renderer(replay.model, height=SCENE_HEIGHT, width=WIDTH) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for k, i in enumerate(indices):
                    replay.pose(i)
                    mujoco.mj_forward(replay.model, replay.data)
                    renderer.update_scene(replay.data, camera=replay.camera, scene_option=replay.options)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
                    frame = add_panel(renderer.render(), frames, report, i, fonts)
                    encoder.stdin.write(frame.tobytes())
                    if k % 2 == 0:
                        preview.append(frame.resize((480, 270), Image.Resampling.LANCZOS))
            finally:
                encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("H.264 encoding failed")
    temporary.replace(output)
    preview[0].save(directory / "go2-trot-preview.gif", save_all=True, append_images=preview[1:],
                    duration=round(2000 / FPS), loop=0, optimize=True, disposal=2)
    result = {"video": output.name, "frames": len(indices), "fps": FPS,
              "max_foot_position_error_m": foot_error, "source": "Isaac Lab poses and contacts"}
    (directory / "render.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(render(parser.parse_args().directory), indent=2))
