# 来源与授权声明

Go2 任务以所提供的 My_unitree_go2_gym 工程为基础，历史对照提交为 `3e6e4265addc1564eb962e1b99f8f6a0a6c80c49`。复现将与对角小跑有关的张量计算、PPO、机器人资源迁移到 Isaac Lab。上游项目列有 MIT 许可及所继承组件的声明。[上游项目与历史版本](https://github.com/yusongmin1/My_unitree_go2_gym/tree/3e6e4265addc1564eb962e1b99f8f6a0a6c80c49) · [保留的上游声明](licenses/upstream-MIT.txt)

- `training/rsl_rl` 保留 RSL-RL 的版权和 BSD 3-Clause 许可。任务的 legged_gym 来源声明也随仓库保存。[RSL-RL 声明](training/rsl_rl/LICENSE) · [legged_gym 声明](licenses/legged-gym.txt)
- Unitree Go2 的描述文件与网格沿用本项目输入版本。保存了 Unitree ROS 和 MuJoCo Menagerie 的对应来源与许可，便于查验。[Unitree ROS](https://github.com/unitreerobotics/unitree_ros) · [Unitree 声明](licenses/unitree-ros.txt) · [MuJoCo Menagerie Go2](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2) · [Menagerie Go2 声明](licenses/menagerie-go2.txt)
- 正式模型是本次 PPO 训练产生的检查点。ONNX 和 TorchScript 来源于 `model_15000.pt`。推理与渲染依赖 MuJoCo、ONNX Runtime；GPU 训练另需依照 NVIDIA 的条款安装 Isaac Sim 和 Isaac Lab。
