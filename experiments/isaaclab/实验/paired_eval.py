"""Paired deterministic Go2 checkpoint evaluation on the same physical initial states."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import platform
import sys
import time
import numpy as np
from evaluate_reference import checkpoint_updates, completed_run, summarize

HERE=Path(__file__).resolve().parent
REPO = HERE.parents[2]
CHECKPOINTS = REPO / "checkpoints"
ASSETS = REPO / "source/resources/robots/go2"
OUTPUT = Path(os.environ.get("GO2_PAIRED_OUTPUT", REPO / "runs" / "paired")).resolve()
sys.path.insert(0, str(REPO / "training"))
SPEEDS=(.4,.8)
DURATION=20.0

def write_json(path,obj):
    part=path.with_suffix(".pending")
    part.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf8")
    part.replace(path)

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def pose_cases(plan):
    names=plan["joint_order"]; baseline=np.asarray(plan["nominal_q_rad"])
    if len(set(names))!=12 or baseline.shape!=(12,) or len(plan["poses"])!=10:
        raise ValueError("Expected 12 joints and 10 initial states")
    cases=[]
    for speed in SPEEDS:
        for pose in plan["poses"]:
            q=np.asarray(pose["q_rad"])
            if q.shape!=(12,) or not np.isfinite(q).all() or np.max(np.abs(q-baseline))>.1000001:
                raise ValueError("Initial joint state outside the evaluation envelope")
            cases.append({"pose":pose["id"],"seed":pose["seed"],"command":speed,"q_rad":q.tolist()})
    if len({c["pose"] for c in cases})!=10 or len({tuple(c["q_rad"]) for c in cases})!=10:
        raise ValueError("Repeated initial state")
    return cases

def extra_metrics(frames,metrics):
    x=frames["root_xyz"][:,0]-frames["root_xyz"][0,0]
    y=frames["root_xyz"][:,1]-frames["root_xyz"][0,1]
    w,a,b,c=frames["root_quat_wxyz"].T
    heading=np.unwrap(np.arctan2(2*(w*c+a*b),1-2*(b*b+c*c)))
    heading=heading-heading[0]
    steady=frames["time_s"]>=1.
    return {"lateral_abs_per_forward_m":float(abs(y[-1])/x[-1]) if x[-1]>1e-6 else None,
            "max_abs_lateral_m":float(np.max(np.abs(y))),"final_heading_deg":float(np.rad2deg(heading[-1])),
            "max_abs_heading_deg":float(np.rad2deg(np.abs(heading)).max()),
            "steady_mean_body_lateral_mps":float(frames["body_velocity"][steady,1].mean())}

def progress(text):
    with (OUTPUT/"progress.log").open("a",encoding="utf8") as f:f.write(text+"\n")

def perform(args):
    import torch
    import original
    from original.config import GO2_Trot_Cfg_Yu
    from scene import create_scene
    from trot_env import LabTrot, joint_spec
    from rsl_rl.modules import ActorCritic
    from importlib.metadata import version

    plan=json.loads((HERE/"poses.json").read_text());cases=pose_cases(plan)
    names,_=joint_spec(ASSETS/"urdf/go2.urdf")
    if names!=plan["joint_order"]:raise ValueError("Initial state joint order mismatch")
    for name,digest in json.loads((Path(original.__file__).resolve().parents[1]/"asset-sha256.json").read_text()).items():
        if sha(ASSETS/name)!=digest:raise ValueError("Asset hash mismatch: "+name)

    index=10000 if args.updates==10001 else None
    config,checkpoint=completed_run(CHECKPOINTS,index)
    if not config["tracking_requires_gait"]:raise ValueError("Selected wrong training run")
    state=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if checkpoint_updates(config,index,state)!=args.updates:raise ValueError("Checkpoint iteration mismatch")
    if not all(torch.isfinite(x).all() for x in state["model_state_dict"].values()):
        raise ValueError("Nonfinite checkpoint")
    torch.manual_seed(314159);np.random.seed(314159)
    torch.cuda.set_device(torch.device(args.device))
    cfg=GO2_Trot_Cfg_Yu()
    cfg.env.num_envs=len(cases);cfg.env.env_spacing=32.
    cfg.rewards.tracking_requires_gait=config["tracking_requires_gait"]
    cfg.commands.curriculum=cfg.noise.add_noise=False
    rand=cfg.domain_rand
    rand.push_robots=rand.randomize_base_mass=rand.randomize_link_mass=False
    rand.randomize_base_com=rand.randomize_pd_gains=rand.randomize_motor_zero_offset=False
    rand.friction_range=[1.,1.]
    rand.range_cmd_action_latency=rand.range_obs_motor_latency=rand.range_obs_imu_latency=[2,2]
    device=torch.device(args.device)
    target_q=torch.tensor([case["q_rad"] for case in cases],device=device,dtype=torch.float32)
    target_speed=torch.tensor([case["command"] for case in cases],device=device)
    class StraightTrial(LabTrot):
        initialized=False
        def _resample_commands(self,ids):
            self.commands[ids]=0.
            self.commands[ids,0]=target_speed[ids]
        def _reset_ids(self,ids):
            if self.initialized:return
            if len(ids)!=len(cases):raise ValueError("Partial initialization")
            super()._reset_ids(ids)
            q=target_q[ids]
            self.robot.write_joint_state_to_sim(q,torch.zeros_like(q),joint_ids=self.joint_ids,env_ids=ids)
            self._read_joints_and_imu();self._read_policy_state()
            self.initial_q=self.dof_pos.clone()
            self.initial_dq=self.dof_vel.clone()
            self.initial_root=self.robot.data.root_link_pos_w.clone()-self.scene.env_origins
            self.initial_quat=self.robot.data.root_link_quat_w.clone()
            self.initial_root_twist=self.robot.data.root_state_w[:,7:13].clone()
            self.initialized=True

    sim,scene=create_scene(cfg,ASSETS,len(cases),args.device)
    env=StraightTrial(cfg,sim,scene,ASSETS)
    if env.robot.root_physx_view.get_dof_positions().device != device:raise RuntimeError("GPU PhysX unavailable")
    actor=ActorCritic(config["actor_obs"],config["critic_obs"],config["actions"],**config["ppo"]["policy"])
    actor.load_state_dict(state["model_state_dict"],strict=True);actor.to(device).eval()
    def capture(done):
        d=env.robot.data
        return {"root_xyz":(d.root_link_pos_w-env.scene.env_origins).clone(),
                "root_quat_wxyz":d.root_link_quat_w.clone(),"joint_q":env.dof_pos.clone(),
                "feet_xyz":(env.rigid_state[:,env.feet_indices,:]-env.scene.env_origins[:,None,:]).clone(),
                "foot_force_z":env.contact_forces[:,env.feet_indices,2].clone(),
                "base_contact_n":torch.linalg.vector_norm(env.contact_forces[:,env.termination_contact_indices[0]],dim=1),
                "body_velocity":env.base_lin_vel.clone(),"task_done":done.clone()}
    with torch.inference_mode():
        obs,_=env.reset()
        if not torch.allclose(env.initial_q,target_q,atol=1e-6,rtol=0) or env.initial_dq.abs().max()>1e-6:
            raise RuntimeError("PhysX did not apply the 10 planned initial joint poses with zero velocity")
        if torch.any(env.reset_buf):raise RuntimeError("A trial hit termination during initialization")
        if not torch.allclose(env.commands[:,0],target_speed):raise RuntimeError("Command mismatch")
        steps=round(DURATION/env.dt);frames=[capture(env.reset_buf)]
        for step in range(1,steps+1):
            action=actor.act_inference(obs)
            if not torch.isfinite(action).all():raise RuntimeError("Nonfinite policy output")
            obs,_,_,done,_=env.step(action)
            frames.append(capture(done))
            if step%250==0:progress(f"{args.updates} updates: {step}/{steps} steps x {len(cases)} trials")
    stacked={k:torch.stack([item[k] for item in frames],dim=1).cpu().numpy() for k in frames[0]}
    times=np.arange(steps+1,dtype=np.float64)*env.dt
    if len(times)!=1001 or abs(times[-1]-20)>1e-8:raise ValueError("Timing mismatch")
    rows=[]
    for j,case in enumerate(cases):
        series={k:arr[j] for k,arr in stacked.items()};series["time_s"]=times
        m=summarize(series,case["command"]);m.update(extra_metrics(series,m))
        rows.append({"updates":args.updates,"pose":case["pose"],"seed":case["seed"],"command":case["command"],**m})
    out=OUTPUT/str(args.updates);out.mkdir(exist_ok=False)
    np.savez_compressed(out/"trajectories.npz",time_s=times,**stacked)
    write_json(out/"trials.json",rows)
    write_json(out/"initial.json",{"joint_q_rad":env.initial_q.cpu().tolist(),"joint_velocity_radps":env.initial_dq.cpu().tolist(),
        "root_local_xyz_m":env.initial_root.cpu().tolist(),"root_quat_wxyz":env.initial_quat.cpu().tolist(),
        "root_twist":env.initial_root_twist.cpu().tolist(),"origins":scene.env_origins.cpu().tolist()})
    write_json(out/"runtime.json",{"checkpoint":str(checkpoint),"sha256":sha(checkpoint),"updates":args.updates,
        "run":str(CHECKPOINTS),"num_envs":len(cases),"env_spacing_m":cfg.env.env_spacing,"seconds":DURATION,"dt":env.dt,"physics_dt":cfg.sim.dt,
        "torch":torch.__version__,"python":platform.python_version(),"isaaclab":version("isaaclab"),"gpu":torch.cuda.get_device_name(device),
        "friction":1.,"delay_s":2*cfg.sim.dt,"seed_globals":314159,"random_pushes":False,"observation_noise":False,
        "automatic_resets":False,"action_mode":"deterministic actor mean, unmodified Go2 delayed PD and PhysX",
        "poses_sha256":sha(HERE/"poses.json")})
    progress(f"{args.updates} verified, wrote {len(rows)} trials")
    return env

def combine():
    plan=json.loads((HERE/"poses.json").read_text());cases=pose_cases(plan)
    data=[];inits=[];runs=[];blocks=[]
    for update in (10001,15000):
        p=OUTPUT/str(update);data+=json.loads((p/"trials.json").read_text())
        inits.append(json.loads((p/"initial.json").read_text()));runs.append(json.loads((p/"runtime.json").read_text()))
        with np.load(p/"trajectories.npz",allow_pickle=False) as z:blocks.append({k:z[k] for k in z.files})
    for field in inits[0]:
        np.testing.assert_allclose(inits[0][field],inits[1][field],atol=1e-6,rtol=0,err_msg="Paired initial state differs: "+field)
    np.testing.assert_allclose(inits[0]["joint_q_rad"],[c["q_rad"] for c in cases],atol=1e-6,rtol=0)
    np.testing.assert_array_equal(blocks[0]["time_s"],blocks[1]["time_s"])
    for k in ("root_xyz","root_quat_wxyz","body_velocity","joint_q"):
        np.testing.assert_allclose(blocks[0][k][:,0],blocks[1][k][:,0],atol=1e-5,rtol=0,err_msg="Pre-inference state differs: "+k)
    keys={(r["updates"],r["pose"],r["command"]) for r in data}
    if len(data)!=40 or len(keys)!=40 or any(r["duration_s"]!=20 for r in data):raise ValueError("Incomplete paired experiment")
    combined={k:(v if k=="time_s" else np.concatenate([v,blocks[1][k]],axis=0)) for k,v in blocks[0].items()}
    np.savez_compressed(OUTPUT/"trajectories.npz",**combined)
    write_json(OUTPUT/"trials.json",data);write_json(OUTPUT/"initial_poses.json",{"plan":plan,"order":cases,"physx_initials_by_checkpoint":dict(zip(["10001","15000"],inits))})
    write_json(OUTPUT/"runtime.json",{"checkpoints":runs,"pairs_verified":20,"trial_count":40,"samples_per_trial":1001})
    progress("PAIRED_VERIFIED 40/40 trials, 20 paired initial states, 1001 samples per trial")

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:]==["combine"]:
        combine();return
    from isaaclab.app import AppLauncher
    p=argparse.ArgumentParser();p.add_argument("--updates",type=int,choices=[10001,15000],required=True)
    AppLauncher.add_app_launcher_args(p);args=p.parse_args()
    launcher=AppLauncher({**vars(args),"multi_gpu":False});success=False
    try:
        live_env=perform(args);success=True
    finally:
        launcher.app.close(wait_for_replicator=False,skip_cleanup=success)
if __name__=="__main__":main()
