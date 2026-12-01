# Unitree Go2 对角小跑 PPO 复现

本项目将 Go2 对角小跑任务迁移到 Isaac Lab，在 RTX 5090 上训练 PPO 策略，并用 Isaac Lab 和 MuJoCo 分别验证。仓库包含可运行的任务、Go2 机器人资产、两份训练检查点、最终策略的 ONNX 与 TorchScript，以及原始仿真轨迹。

![第 15,000 轮策略在 MuJoCo 中的巡航画面](experiments/mujoco/结果/P01_巡航画面.jpg)

[0.4 m/s 对角小跑视频](videos/01_最终模型_0.4mps_足底接触.mp4) · [4,096 个环境的训练场景](videos/03_并行训练场景_第5001轮.mp4) · [MuJoCo 闭环起停视频](experiments/mujoco/结果/P01_MuJoCo闭环起停.mp4) · [复现技术报告](reports/Go2对角小跑复现技术报告.pdf) · [汇报幻灯片](reports/Go2对角小跑复现汇报.pptx)

## 实验结果

| 正式训练与评估 | 结果 |
|---|---|
| 训练规模 | 4,096 个并行环境，每轮每环境 24 步，15,000 次 PPO 更新，共 1,474,560,000 个环境步 |
| 策略接口 | 最近 10 帧观测，每帧 47 维，输出 12 个关节位置偏移；策略 50 Hz，物理仿真 200 Hz |
| Isaac Lab 平地直行 | 第 15,000 轮在 10 个初始姿态上的均速分别为 0.4286 和 0.8327 m/s，对应指令 0.4 和 0.8 m/s；20 次均未触发机身触地 |
| MuJoCo 平地起停 | 原始指令与限位接管各 10 次，均完成对角小跑和停车；0.4 m/s 指令下均速分别为 0.2375 和 0.2329 m/s |

训练检查点 `model_10000.pt` 对应完成第 10,001 次更新的中途快照，`model_15000.pt` 是正式训练结束时的最终快照。仓库记录的是仿真实验，尚未进行 Go2 EDU 实机验证。[训练配置](checkpoints/run_config.json) · [训练结束记录](checkpoints/progress.json) · [40 次配对推理结果](experiments/isaaclab/推理结果.md) · [MuJoCo 起停结果](experiments/mujoco/测试结果.md)

## 本机运行最终模型

以下命令从仓库根目录执行。使用 Python 3.11，建议激活单独的虚拟环境。安装命令会下载 MuJoCo、NumPy 和 ONNX Runtime。仿真使用 CPU，将受控机器人姿态与指标写入指定的新目录。

```sh
python -m pip install -r requirements-mujoco.txt
python experiments/mujoco/复现/closed_loop.py --project . --model-dir experiments/mujoco/模型 --poses experiments/mujoco/复现/poses.json --mode guarded --n 1 --output runs/mujoco-one
```

这个入口直接使用正式训练导出的 ONNX。每次 20 秒，从 PD 站立过渡到策略控制，再加速、巡航、减速和停车。将 `--n` 改为 `10` 可测试完整姿态组。使用 `--mode actor` 可运行原始指令对照，每次复测使用新的 `--output` 目录。指标保存在 `metrics.json`，原始轨迹保存在 `trajectories.npz`。

运行下面的本地测试可检查观测、关节映射、接管、支撑状态，以及一次真实 ONNX 闭环与存档结果的一致性。

```sh
python -m unittest discover -s experiments/mujoco/复现 -p "test_*.py" -v
python -m unittest discover -s experiments/isaaclab/实验 -p "test_*.py" -v
```

## 在 GPU 上复现正式训练

正式运行使用 Linux、NVIDIA RTX 5090、Isaac Sim 5.1.0、Isaac Lab 2.3.0 和 PyTorch 2.7.0+cu128。先准备匹配的 Isaac Lab Python 环境，并按 NVIDIA 的提示处理许可。训练使用随仓库保存的 RSL-RL 实现。训练前可在该环境中运行下面的 CPU 测试。[Isaac Lab 2.3 安装说明](https://isaac-sim.github.io/IsaacLab/v2.3.0/source/setup/installation/pip_installation.html)

```sh
python -m unittest discover -s training -p "test_*.py" -v
```

以下命令会持续占用 GPU，并在新目录保存训练日志和检查点。正式模型开启 `--tracking-requires-gait`，每个环境按自身步态获得速度跟踪奖励；去掉该参数是项目内用于对照的另一套奖励配置。

```sh
python training/train.py --headless --device cuda:0 --asset-dir source/resources/robots/go2 --run-dir runs/trot-15000 --num-envs 4096 --max-iterations 15000 --tracking-requires-gait --validate-update
```

可直接用随仓库存档的最终权重评估，无需重新训练。以下命令在 Isaac Lab 中运行 12 秒、给定 0.4 m/s 的直行指令并保存真实物理轨迹。要评估新训练结果，将 `--training-dir` 改为新运行目录。

```sh
python training/evaluate.py --headless --device cuda:0 --asset-dir source/resources/robots/go2 --training-dir checkpoints --output runs/isaac-eval-04 --speed 0.4 --seconds 12 --seed 1
```

## 模型与实验文件

| 目录 | 内容 |
|---|---|
| [training](training) | Isaac Lab 任务、PPO 实现、仿真场景、评估入口与回归测试 |
| [checkpoints](checkpoints) | 两份 PyTorch 检查点、正式训练配置、最终迭代记录及 SHA-256 |
| [最终 Actor](experiments/mujoco/模型) | ONNX、TorchScript、关节顺序、观测缩放及控制参数 |
| [Isaac Lab 实验](experiments/isaaclab) | 10 个初始姿态、两档速度、两版策略的 40 条轨迹、配对评估和分析脚本 |
| [MuJoCo 实验](experiments/mujoco) | 闭环评估、导出脚本、校验结果、逐次指标、视频和轨迹 |
| [机器人资产](source/resources/robots/go2) | 验证过哈希的 URDF 与 DAE 网格、MuJoCo 的 MJCF 和渲染网格 |
| [报告](reports) · [视频](videos) | 技术报告、演示文稿、并行训练场景、最终策略和训练阶段对照 |
| [来源与训练快照](provenance) | 实际训练所用任务包、上游版本比对和早期实验记录 |

数值校验以原训练实现的 `act_inference` 为基准。两组各 10,000 帧闭环观测中，ONNX 的最大关节目标角差约为 8.05 × 10⁻⁷ rad。[模型接口](experiments/mujoco/模型/actor_contract.json) · [导出脚本](experiments/mujoco/复现/export_actor.py) · [来源与授权声明](THIRD_PARTY.md)
