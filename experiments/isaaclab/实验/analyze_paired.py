"""Recompute paired Go2 outcomes from the archived CPU-readable raw trajectories."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np
from evaluate_reference import summarize
from paired_eval import extra_metrics
A=Path(__file__).resolve().parent.parent
R=A/"结果"
MODELS=(10001,15000)
SPEEDS=(.4,.8)
def read(name):return json.loads((R/name).read_text(encoding="utf8"))
def hashfile(name):return hashlib.sha256(name.read_bytes()).hexdigest()
def group_stats(rows,speed,updates):
    group=[r for r in rows if r["command"]==speed and r["updates"]==updates]
    assert len(group)==10
    stats={"speed":speed,"updates":updates,"n":len(group),"terminations":sum(r["first_task_termination_s"] is not None for r in group)}
    for key in ["steady_mean_body_forward_mps","steady_forward_rmse_mps","diagonal_only_support_fraction",
                "lateral_displacement_m","lateral_abs_per_forward_m","final_heading_deg","max_abs_heading_deg",
                "max_tilt_deg","max_abs_lateral_m","steady_mean_body_lateral_mps","diagonal_switches","forward_displacement_m"]:
        v=np.array([r[key] for r in group if r[key] is not None],dtype=np.float64)
        if v.size:
            stats[key]={"mean":float(v.mean()),"median":float(np.median(v)),"min":float(v.min()),"max":float(v.max()),"n":int(v.size)}
    stats["abs_final_heading_deg_mean"]=float(np.mean([abs(r["final_heading_deg"]) for r in group]))
    stats["abs_final_lateral_m_mean"]=float(np.mean([abs(r["lateral_displacement_m"]) for r in group]))
    return stats

def compare(rows,speed,metric):
    a={r["pose"]:r[metric] for r in rows if r["command"]==speed and r["updates"]==10001}
    b={r["pose"]:r[metric] for r in rows if r["command"]==speed and r["updates"]==15000}
    differences=np.array([a[k]-b[k] for k in sorted(a) if a[k] is not None and b[k] is not None])
    return {"speed":speed,"metric":metric,"pairs":len(differences),"smaller_10001":int((differences < -1e-8).sum()),
            "smaller_15000":int((differences > 1e-8).sum()),"ties":int((np.abs(differences)<=1e-8).sum()),
            "mean_10001_minus_15000":float(differences.mean()) if differences.size else None}

def audit(rows,runtime,initials,frames):
    assert len(rows)==runtime["trial_count"]==40
    assert runtime["pairs_verified"]==20 and len({(r["command"],r["updates"],r["pose"]) for r in rows})==40
    assert tuple(r["updates"] for r in runtime["checkpoints"])==MODELS
    for record in runtime["checkpoints"]:
        assert record["sha256"]==hashfile(A.parents[1]/"checkpoints"/Path(record["checkpoint"]).name)
    assert np.allclose(frames["time_s"],np.arange(1001)*.02)
    before=initials["physx_initials_by_checkpoint"]
    for key in before["10001"]:np.testing.assert_allclose(before["10001"][key],before["15000"][key],atol=1e-6,rtol=0)
    plan=initials["plan"]["poses"]
    for i,row in enumerate(rows):
        loc=i%20
        assert row["pose"]==plan[loc%10]["id"] and row["seed"]==plan[loc%10]["seed"]
        assert row["command"]==SPEEDS[loc//10] and row["updates"]==MODELS[i//20]
        np.testing.assert_allclose(plan[loc%10]["q_rad"],before[str(row["updates"])]["joint_q_rad"][loc],rtol=0,atol=1e-6)
        series={key:(v if key=="time_s" else v[i]) for key,v in frames.items()}
        observed=summarize(series,row["command"]); observed.update(extra_metrics(series,observed))
        for k,v in observed.items():
            if v is None:assert row[k] is None
            elif isinstance(v,dict):
                for foot in v:np.testing.assert_allclose(v[foot],row[k][foot],atol=1e-7,rtol=1e-6)
            else:np.testing.assert_allclose(v,row[k],rtol=1e-6,atol=1e-6)
    print("Verified 40 x 1001 samples, all reported trial metrics, poses and both checkpoint hashes.")

def plots(rows,frames,groups):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    font=Path("C:/Windows/Fonts/msyh.ttc")
    if font.is_file():font_manager.fontManager.addfont(str(font));plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus":False,"axes.spines.top":False,"axes.spines.right":False,"font.size":10,"text.color":"#19373d","axes.labelcolor":"#27434b","axes.edgecolor":"#a9bbbf","xtick.color":"#34535b","ytick.color":"#34535b"})
    colors=["#007670","#ae4c2a"]
    fig,axs=plt.subplots(2,2,figsize=(10.1,7.1),sharey="col")
    for j,(key,label,factor) in enumerate([("steady_forward_rmse_mps","前向速度均方根误差（m/s）",1),("lateral_abs_per_forward_m","每前进一米的终点侧偏（cm/m）",100)]):
        for i,v in enumerate(SPEEDS):
            ax=axs[i,j]
            pairs=[]
            for idx in range(1,11):
                p="P"+str(idx).zfill(2)
                vals=[next(r[key] for r in rows if r["pose"]==p and r["command"]==v and r["updates"]==u) for u in MODELS]
                if None in vals:continue
                vals=np.array(vals)*factor;pairs.append(vals)
                ax.plot([0,1],vals,color="#a0afb1",alpha=.65,linewidth=.9,zorder=1)
                ax.scatter([0,1],vals,c=colors,alpha=.58,s=21,zorder=2)
            if pairs:
                mean=np.mean(pairs,axis=0);ax.plot([0,1],mean,c="#263f47",lw=2,linestyle="--");ax.scatter([0,1],mean,c=colors,s=80,marker="D",edgecolor="white",zorder=4)
            ax.set(xticks=[0,1],xticklabels=["10,001 轮","15,000 轮"],xlim=(-.25,1.25),ylabel=label)
            ax.set_title(f"{v:.1f} m/s 指令",loc="left",fontsize=12,fontweight="bold",pad=5);ax.grid(axis="y",alpha=.17)
        vals=[factor*r[key] for r in rows if r[key] is not None]
        if vals:axs[0,j].set_ylim(0, max(vals)*1.14)
    fig.subplots_adjust(top=.86,left=.105,right=.97,bottom=.11,hspace=.42,wspace=.34)
    fig.text(.08,.97,"两版 Go2 模型在同一起跑姿态下的表现",va="top",fontsize=19,weight="bold")
    fig.text(.08,.911,"每条细线连接同一姿态下的两次测试，菱形为该组平均值。两项指标均以较低为优。",fontsize=10,color="#4c6268")
    fig.text(.08,.027,"Isaac Lab / PhysX  ·  每档 10 组初始姿态  ·  20 秒平地直行  ·  速度统计剔除起步首秒",fontsize=9,color="#547078")
    fig.savefig(R/"配对指标.png",dpi=170,facecolor="white");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(10.6,4.4),sharey=True)
    for ax,v in zip(axs,SPEEDS):
        ax.axhline(0,c="#334d53",lw=.9,ls="--")
        for j,u in enumerate(MODELS):
            paths=[]
            for idx,r in enumerate(rows):
                if (r["updates"],r["command"])!=(u,v):continue
                p=frames["root_xyz"][idx,:,:2].astype(float);p-=p[0].copy();paths.append(p)
                ax.plot(p[:,0],p[:,1],c=colors[j],lw=.7,alpha=.39)
            mean=np.mean(paths,axis=0);ax.plot(mean[:,0],mean[:,1],c=colors[j],lw=2.4)
        ax.set(xlabel="前进距离（m）");ax.set_title(f"{v:.1f} m/s 指令",loc="left",fontsize=12,fontweight="bold");ax.grid(alpha=.17)
    axs[0].set_ylabel("相对起点的侧向位移（m）")
    fig.subplots_adjust(top=.76,bottom=.17,wspace=.16,left=.087,right=.97)
    fig.text(.075,.96,"40 次直行测试的俯视轨迹",fontsize=18,fontweight="bold",va="top")
    fig.text(.075,.855,"细线是单次轨迹，粗线是同一时刻的组平均。侧向坐标单独缩放，便于观察漂移。",fontsize=9.5,color="#456169")
    axs[0].legend(handles=[Line2D([0],[0],color=c,lw=2.5,label=f"{u:,} 轮") for c,u in zip(colors,MODELS)],loc="best",frameon=False,fontsize=9)
    fig.savefig(R/"俯视轨迹.png",dpi=170,facecolor="white");plt.close(fig)

def main():
    rows=read("trials.json");metadata=read("runtime.json");init=read("initial_poses.json")
    with np.load(R/"trajectories.npz",allow_pickle=False) as z:frames={k:z[k] for k in z.files}
    audit(rows,metadata,init,frames)
    groups=[group_stats(rows,s,u) for s in SPEEDS for u in MODELS]
    comp=[compare(rows,s,k) for s in SPEEDS for k in ["steady_forward_rmse_mps","lateral_abs_per_forward_m"]]
    (R/"summary.json").write_text(json.dumps({"groups":groups,"paired_comparisons":comp},indent=2,allow_nan=False),encoding="utf8")
    fields=["pose","seed","command","updates","duration_s","first_task_termination_s","steady_mean_body_forward_mps","steady_forward_rmse_mps","diagonal_only_support_fraction","diagonal_switches","forward_displacement_m","lateral_displacement_m","lateral_abs_per_forward_m","final_heading_deg","max_abs_heading_deg","max_tilt_deg","steady_mean_body_lateral_mps"]
    with (R/"40次逐组成绩.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");out.writeheader();out.writerows(rows)
    plots(rows,frames,groups)
    for g in groups:
        print(g["updates"],g["speed"],g["terminations"],[(key,round(g[key]["mean"],6)) for key in ("steady_mean_body_forward_mps","steady_forward_rmse_mps","diagonal_only_support_fraction","lateral_abs_per_forward_m","final_heading_deg","max_tilt_deg")], "abs_end_y",round(g["abs_final_lateral_m_mean"],4))
    print(comp)
if __name__=="__main__":main()
