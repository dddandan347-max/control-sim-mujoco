# control-sim-mujoco

跨考 816（自动控制原理）复试科研准备项目：**基于 MuJoCo 与 PyTorch 的机器人运动控制、系统辨识与强化学习 Sim2Real 仿真研究**。

## 项目背景与开发环境
- **Python 环境**：Anaconda `control_sim`（Python 3.10）
- **核心依赖**：`mujoco`, `numpy`, `scipy`, `matplotlib`, `osqp`, `casadi`, `scikit-learn`, `torch`, `gymnasium`, `stable-baselines3`, `tensorboard`
- **关联知识库**：`G:\_知识库网页\vault\816复试项目库`

## 目录结构
```text
control-sim-mujoco/
├── assets/          # MuJoCo XML/MJCF 模型文件
├── envs/            # Gymnasium 风格仿真环境封装
├── controllers/     # 控制器实现 (PID / LQR / MPC / PPO)
├── experiments/     # 对比实验与绘图脚本
├── results/         # 实验输出曲线图与演示视频
└── README.md
```

## 实验路线
1. **Stage 1A (Cart-Pole)**：机理建模 vs. ML/MLP 系统辨识 → PID vs. LQR → OSQP 约束 MPC → 手撕 PyTorch PPO
2. **Stage 1B (两轮自平衡 / 轮腿机器人)**：LQR/MPC 迁移对比 → PPO + Domain Randomization（域随机化）极限鲁棒性消融
