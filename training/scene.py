"""Isaac Lab 2.3 physics and asset bindings for the supplied Go2 URDF."""
from pathlib import Path
import xml.etree.ElementTree as ET

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass


@configclass
class Go2SceneCfg(InteractiveSceneCfg):
    ground: AssetBaseCfg = None
    robot: ArticulationCfg = None


def create_scene(cfg, asset_dir: Path, num_envs: int, device: str, *, self_collisions=True):
    physx = cfg.sim.physx
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
        device=device, dt=cfg.sim.dt, render_interval=cfg.control.decimation,
        gravity=tuple(cfg.sim.gravity),
        physx=sim_utils.PhysxCfg(solver_type=physx.solver_type,
                                 bounce_threshold_velocity=physx.bounce_threshold_velocity),
    ))
    scene_cfg = Go2SceneCfg(num_envs=num_envs, env_spacing=cfg.env.env_spacing, replicate_physics=True)
    # A static floor with its top at z=0 avoids downloading a stock ground USD.
    scene_cfg.ground = AssetBaseCfg(
        prim_path="/World/Ground", collision_group=-1,
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.05)),
        spawn=sim_utils.CuboidCfg(size=(1000.0, 1000.0, 0.1),
                                 collision_props=sim_utils.CollisionPropertiesCfg(),
                                 physics_material=sim_utils.RigidBodyMaterialCfg(
                                     static_friction=cfg.terrain.static_friction,
                                     dynamic_friction=cfg.terrain.dynamic_friction,
                                     restitution=cfg.terrain.restitution)),
    )
    drive = sim_utils.UrdfConverterCfg.JointDriveCfg
    scene_cfg.robot = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(asset_dir / "urdf/go2.urdf"),
            usd_dir=str(asset_dir / ("usd" if self_collisions else "usd-no-self-collisions")),
            fix_base=False, merge_fixed_joints=False, replace_cylinders_with_capsules=True,
            self_collision=self_collisions, activate_contact_sensors=True,
            joint_drive=drive(target_type="none", gains=drive.PDGainsCfg(stiffness=0.0, damping=0.0)),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                linear_damping=0.0, angular_damping=0.0,
                max_linear_velocity=cfg.asset.max_linear_velocity,
                max_angular_velocity=cfg.asset.max_angular_velocity,
                max_depenetration_velocity=physx.max_depenetration_velocity),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=physx.contact_offset,
                                                             rest_offset=physx.rest_offset),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=self_collisions, solver_position_iteration_count=physx.num_position_iterations,
                solver_velocity_iteration_count=physx.num_velocity_iterations),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(cfg.init_state.pos),
                                                 joint_pos=cfg.init_state.default_joint_angles),
        # The original task applies its own delayed, randomized PD torque every 5 ms.
        actuators={"motors": ImplicitActuatorCfg(joint_names_expr=[".*_joint"], stiffness=0.0, damping=0.0)},
    )
    # Each Isaac Lab filtered contact sensor monitors one rigid body per environment.
    # Only the floor collider should contribute to support, collision reward, or falls.
    urdf = ET.parse(asset_dir / "urdf/go2.urdf")
    for link in urdf.findall("link"):
        name = link.attrib["name"]
        if name == "base" or name.endswith("_foot") or any(
                part in name for part in cfg.asset.penalize_contacts_on):
            setattr(scene_cfg, "ground_contact_" + name, ContactSensorCfg(
                prim_path="{ENV_REGEX_NS}/Robot/" + name,
                filter_prim_paths_expr=["/World/Ground/geometry/mesh"],
                update_period=0.0, history_length=0,
            ))
    scene = InteractiveScene(scene_cfg)
    sim.reset()
    return sim, scene


def randomize_physics(robot, cfg):
    view = robot.root_physx_view
    env_ids = torch.arange(robot.num_instances, device="cpu")
    base = robot.find_bodies("base")[0][0]
    if cfg.randomize_friction:
        materials = view.get_material_properties()
        buckets = torch.empty(64).uniform_(*cfg.friction_range)
        friction = buckets[torch.randint(64, (len(env_ids), 1, 1))]
        materials[..., :2] = friction
        view.set_material_properties(materials, env_ids)
    masses = view.get_masses()
    factors = torch.ones_like(masses)
    if cfg.randomize_link_mass:
        factors.uniform_(*cfg.multiplied_link_mass_range)
    factors[:, base] = 1.0
    if cfg.randomize_base_mass:
        added = torch.empty_like(masses[:, base]).uniform_(*cfg.added_base_mass_range)
        factors[:, base] += added / masses[:, base]
    view.set_masses(masses * factors, env_ids)
    view.set_inertias(view.get_inertias() * factors.unsqueeze(-1), env_ids)
    if cfg.randomize_base_com:
        coms = view.get_coms().clone()
        coms[:, base, :3] += torch.empty_like(coms[:, base, :3]).uniform_(*cfg.added_base_com_range)
        view.set_coms(coms, env_ids)
