import time
import numpy as np
import scipy.linalg as la
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer

# ==========================================
# 1. 定义 MuJoCo 倒立摆小车模型 (XML)
# ==========================================
CARTPOLE_XML = """
<mujoco model="cartpole">
  <option timestep="0.005" gravity="0 0 -9.81"/>

  <default>
    <geom contype="0" conaffinity="0"/>
  </default>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
  </visual>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.9 0.9 0.9 1"/>
    <geom name="rail" type="capsule" fromto="-2.5 0 0.5 2.5 0 0.5" size="0.02" rgba="0.3 0.3 0.3 1"/>

    <!-- 小车 (Mass M = 1.0 kg) -->
    <body name="cart" pos="0 0 0.5">
      <joint name="slider" type="slide" axis="1 0 0" range="-2.4 2.4"/>
      <geom name="cart_geom" type="box" size="0.15 0.1 0.08" rgba="0.2 0.5 0.8 1"/>
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.01 0.01 0.01"/>

      <!-- 摆杆 (集中质量 m = 0.2 kg 在末端 l = 0.5 m 处) -->
      <body name="pole" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0"/>
        <geom name="pole_rod" type="capsule" fromto="0 0 0 0 0 0.5" size="0.02" rgba="0.8 0.3 0.2 1"/>
        <geom name="pole_mass" type="sphere" pos="0 0 0.5" size="0.05" rgba="0.9 0.2 0.2 1"/>
        <inertial pos="0 0 0.5" mass="0.2" diaginertia="1e-6 1e-6 1e-6"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="slide_motor" joint="slider" gear="1" ctrllimited="true" ctrlrange="-30 30"/>
  </actuator>
</mujoco>
"""


# ==========================================
# 2. 计算 LQR 最优反馈增益矩阵 K
# ==========================================
def compute_lqr_gain(M=1.0, m=0.2, l=0.5, g=9.81):
    # 状态向量 x = [p, p_dot, theta, theta_dot]^T
    A = np.array([
        [0, 1, 0, 0],
        [0, 0, -(m * g) / M, 0],
        [0, 0, 0, 1],
        [0, 0, ((M + m) * g) / (M * l), 0],
    ])
    B = np.array([
        [0],
        [1 / M],
        [0],
        [-1 / (M * l)],
    ])

    Q = np.diag([10.0, 1.0, 50.0, 5.0])  # 状态惩罚矩阵
    R = np.array([[0.1]])                # 控制能耗惩罚矩阵

    P = la.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K


# ==========================================
# 3. 运行仿真与数据记录
# ==========================================
def main():
    model = mujoco.MjModel.from_xml_string(CARTPOLE_XML)
    data = mujoco.MjData(model)

    K = compute_lqr_gain()
    print("计算得到的 LQR 增益矩阵 K:", np.round(K, 3))

    data.qpos[0] = 0.0   # 初始位置 (m)
    data.qpos[1] = 0.25  # 初始倾角 (rad, 约 14.3 度)

    t_log, x_log, theta_log, u_log = [], [], [], []
    sim_duration = 6.0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -15
        viewer.cam.azimuth = 90

        while viewer.is_running() and data.time < sim_duration:
            step_start = time.time()

            state = np.array([data.qpos[0], data.qvel[0], data.qpos[1], data.qvel[1]])
            u = -(K @ state)[0]

            # 第 3.0s ~ 3.05s 施加 15N 脉冲扰动
            disturbance = 15.0 if (3.0 <= data.time <= 3.05) else 0.0
            data.ctrl[0] = np.clip(u + disturbance, -30.0, 30.0)

            mujoco.mj_step(model, data)
            viewer.sync()

            t_log.append(data.time)
            x_log.append(state[0])
            theta_log.append(np.rad2deg(state[2]))
            u_log.append(data.ctrl[0])

            time_until_next_step = model.opt.timestep - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)

    fig, axs = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    axs[0].plot(t_log, x_log, label="Cart Position (m)")
    axs[0].axvline(3.0, color="r", linestyle="--", alpha=0.5, label="Disturbance (3.0s)")
    axs[0].set_ylabel("Position (m)")
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(t_log, theta_log, label="Pole Angle (deg)", color="#d62728")
    axs[1].axvline(3.0, color="r", linestyle="--", alpha=0.5)
    axs[1].set_ylabel("Angle (deg)")
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(t_log, u_log, label="Control Force (N)", color="#2ca02c")
    axs[2].axvline(3.0, color="r", linestyle="--", alpha=0.5)
    axs[2].set_ylabel("Force (N)")
    axs[2].set_xlabel("Time (s)")
    axs[2].legend()
    axs[2].grid(True)

    plt.suptitle("Cart-Pole LQR Control Response")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
