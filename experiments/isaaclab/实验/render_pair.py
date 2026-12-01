"""Visualize the same recorded PhysX trajectories with the original Go2 meshes."""
import argparse
from pathlib import Path
import json,sys,subprocess
import numpy as np
import imageio_ffmpeg
import mujoco
from PIL import Image, ImageDraw, ImageFont

def main():
    p=argparse.ArgumentParser();p.add_argument("project",type=Path);p.add_argument("--speed",type=float,choices=[.4,.8],default=.8);args=p.parse_args()
    sys.path.insert(0,str(args.project.resolve()))
    from render_isaac_replay import PoseReplay,load_font
    R=Path(__file__).resolve().parent.parent/"结果"
    rows=json.loads((R/"trials.json").read_text(encoding="utf8"))
    poses=json.loads((R/"initial_poses.json").read_text(encoding="utf8"))["plan"]
    target=[i for i,r in enumerate(rows) if r["pose"]=="P01" and r["command"]==args.speed]
    if [rows[i]["updates"] for i in target]!=[10001,15000]:raise ValueError("Missing paired case")
    with np.load(R/"trajectories.npz",allow_pickle=False) as blob:
        series=[{k:(blob[k] if k=="time_s" else blob[k][idx]) for k in blob.files} for idx in target]
    replay=PoseReplay({"joint_order":poses["joint_order"],"foot_order":["FL","FR","RL","RR"]},series[0])
    err=[]
    for frames in series:
        replay.frames=frames;err.append(replay.check_feet())
    ff=imageio_ffmpeg.get_ffmpeg_exe()
    video=R/f"P01_{args.speed:.1f}mps_两版模型同步回放.mp4"
    temp=video.with_suffix(".partial.mp4")
    width,height,fps=1280,512,20
    fonts=[load_font(26,True),load_font(21,True),load_font(17),load_font(14)]
    canvas_color="#101d26";fg="#e7eff1";muted="#b7c9ce";palette=["#73d4c0","#ffb397"]
    seq=np.rint(np.linspace(0,1000,20*fps)).astype(int)
    command=[ff,"-nostdin","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1280x512","-r",str(fps),"-i","pipe:0","-an","-c:v","libx264","-crf","19","-pix_fmt","yuv420p","-movflags","+faststart",str(temp)]
    with mujoco.Renderer(replay.model,height=290,width=634) as renderer,subprocess.Popen(command,stdin=subprocess.PIPE) as enc:
        try:
            for frame_id,i in enumerate(seq):
                im=Image.new("RGB",(width,height),canvas_color);draw=ImageDraw.Draw(im)
                draw.text((16,9),"同一起跑姿态下的 Go2 小跑",font=fonts[0],fill=fg)
                draw.text((683,16),f"P01    双侧指令均为 {args.speed:.1f} m/s    |    {i*.02:05.2f} / 20.00 s",font=fonts[2],fill=muted)
                for col,(frames,rowidx) in enumerate(zip(series,target)):
                    replay.frames=frames;replay.pose(i)
                    mujoco.mj_forward(replay.model,replay.data)
                    renderer.update_scene(replay.data,camera=replay.camera,scene_option=replay.options)
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=0
                    left=4+640*col
                    im.paste(Image.fromarray(renderer.render()),(left,84))
                    row=rows[rowidx]
                    draw.text((left+12,50),f'第 {row["updates"]:,} 轮',font=fonts[1],fill=palette[col])
                    lo=max(0,i-9);speed=frames["body_velocity"][lo:i+1,0].mean()
                    dx,dy=frames["root_xyz"][i,:2]-frames["root_xyz"][0,:2]
                    w,x,y,z=frames["root_quat_wxyz"][i];w0,x0,y0,z0=frames["root_quat_wxyz"][0]
                    heading=np.rad2deg(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))-np.arctan2(2*(w0*z0+x0*y0),1-2*(y0*y0+z0*z0)))
                    heading=(heading+180)%360-180
                    draw.text((left+12,382),f"实测前向速度  {speed:.3f} m/s       前进  {dx:.2f} m",font=fonts[2],fill=fg)
                    draw.text((left+12,412),f"侧向位移  {dy:+.3f} m       航向变化  {heading:+.2f}°",font=fonts[2],fill=fg)
                    draw.text((left+12,449),"足底触地",font=fonts[3],fill=muted)
                    for j,leg in enumerate(("左前","右前","左后","右后")):
                        lx=left+95+76*j
                        active=frames["foot_force_z"][i,j]>5.
                        draw.rounded_rectangle((lx,450,lx+13,463),radius=2,fill=palette[col] if active else "#394d56")
                        draw.text((lx+19,446),leg,font=fonts[3],fill=fg if active else muted)
                    term=row["first_task_termination_s"]
                    if term is not None and i*.02>=term:draw.text((left+435,447),"已触发机身碰地",font=fonts[3],fill="#ff9a88")
                draw.text((16,482),"Isaac Lab / PhysX 记录姿态回放   ·   摄像机分别跟随两只 Go2   ·   足端对地竖直力超过 5 N 时方块亮起",font=fonts[3],fill=muted)
                enc.stdin.write(im.tobytes())
                if frame_id==200:im.save(R/f"P01_{args.speed:.1f}mps_回放画面.jpg",quality=94)
        finally:enc.stdin.close()
        if enc.wait()!=0:raise RuntimeError("Video encode failed")
    subprocess.run([ff,"-v","error","-xerror","-i",str(temp),"-map","0:v:0","-f","null","-"],check=True)
    temp.replace(video)
    print("Verified H.264",len(seq),"frames",fps,"fps, max foot reconstruction errors in m",err)
if __name__=="__main__":main()
