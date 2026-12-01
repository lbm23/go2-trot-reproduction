"""Shared MuJoCo loader and orientation for the Go2 experiments."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
SCENE = ROOT / "source/resources/robots/go2/go2/scene.xml"

def load_model():
    # A virtual filesystem also handles Chinese Windows paths consistently.
    scene = ET.fromstring(SCENE.read_text(encoding="utf-8"))
    for hfield in scene.findall("./asset/hfield"):
        filename = hfield.get("file")
        if filename and not (SCENE.parent / filename).is_file():
            candidate = SCENE.parent / "assets" / filename
            if not candidate.is_file():
                raise FileNotFoundError(candidate)
            hfield.set("file", "assets/" + filename)
    assets = {p.relative_to(SCENE.parent).as_posix(): p.read_bytes()
              for p in SCENE.parent.rglob("*") if p.is_file()}
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"), assets)
    model.opt.timestep = 0.005
    return model


def euler_rpy(quat):
    w, x, y, z = quat
    return np.array([
        np.arctan2(2 * (w*x + y*z), 1 - 2 * (x*x + y*y)),
        np.arcsin(np.clip(2 * (w*y - z*x), -1, 1)),
        np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z)),
    ])
