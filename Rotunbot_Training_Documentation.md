# Rotunbot 强化学习训练文档

## 概述

Rotunbot 是一个基于强化学习的球形机器人速度跟踪系统。系统通过强化学习策略网络直接输出控制命令，实现主轴电机速度和副轴电机位置的精确控制，通过底层 PID 控制实现高精度运动控制。

## 系统架构

-   **输入**: 速度命令（线速度 + 角速度）
-   **处理**: 强化学习策略网络
-   **输出**: 主轴电机速度 + 副轴电机位置
-   **控制**: PID 底层控制器

## 模块结构

### 速度跟踪模块 (rotunbot_vel)

-   **文件**: `legged_gym/envs/rotunbot/vel_tracking/rotunbot_vel.py`
-   **配置**: `legged_gym/envs/rotunbot/vel_tracking/rotunbot_vel_config.py`
-   **功能**:
    -   高精度速度跟踪
    -   延迟模拟（DOF 延迟 + IMU 延迟）
    -   高级域随机化（质量、摩擦、关节参数等）
    -   PID 底层控制
    -   实时噪声注入

## 主要训练参数

### 环境参数 (env)

```python
class env:
    num_envs = 4096              # 并行环境数量
    num_actions = 2              # 动作维度：[主轴速度, 副轴位置]
    num_observations = 13        # 观测维度
    num_privileged_obs = 20      # 特权观测维度
    episode_length_s = 40        # 每个episode长度(秒)
```

### 控制参数 (control)

```python
class control:
    control_type = 'R'           # 直接力矩控制
    action_scale = 40            # 动作缩放系数
    decimation = 4               # 控制频率倍数
    first_actionScale = 1        # 主轴动作缩放
    second_actionScale = 0.5     # 副轴动作缩放
    torque_limits_1 = 400        # 主轴力矩限制 [N*m]
    torque_limits_2 = 400        # 副轴力矩限制 [N*m]
```

### 命令参数 (commands)

```python
class commands:
    num_commands = 2             # 命令维度：[lin_vel_y, ang_vel_yaw]
    resampling_time = 0.04       # 命令重采样时间间隔 [s]
    heading_command = False      # 不使用航向命令

    class ranges:
        lin_vel_y = [-1.0, 1.0]      # Y轴线速度范围 [m/s]
        ang_vel_yaw = [-0.5, 0.5]    # Yaw轴角速度范围 [rad/s]
```

### 奖励函数参数 (rewards)

```python
class rewards:
    class scales:
        termination = -0.0           # 终止奖励
        tracking_lin_vel = 5.0       # 线速度跟踪奖励
        tracking_ang_vel = 2.5       # 角速度跟踪奖励
        lin_vel_z = -1.0            # Z轴速度惩罚
        ang_vel_xy = -0.1           # XY轴角速度惩罚
        torques = -0.0008           # 力矩惩罚
        dof_acc = -2.5e-5           # 关节加速度惩罚
        action_rate = -0.2          # 动作变化率惩罚

    only_positive_rewards = True     # 只允许正奖励
    tracking_sigma = 0.25           # 跟踪奖励sigma参数

# 奖励计算实现
def _reward_tracking_lin_vel(self):
    """ 线速度跟踪奖励 """
    # 计算命令线速度与实际线速度的误差
    lin_vel_error = torch.sum(torch.square(self.commands[:, 0] - self.base_lin_vel[:, 1]), dim=0)

    # 使用高斯函数计算跟踪奖励
    return torch.exp(-lin_vel_error / self.cfg.rewards.tracking_sigma**2)

def _reward_tracking_ang_vel(self):
    """ 角速度跟踪奖励 """
    # 计算命令角速度与实际角速度的误差
    ang_vel_error = torch.square(self.commands[:, 1] - self.base_ang_vel[:, 2])

    # 使用高斯函数计算跟踪奖励
    return torch.exp(-ang_vel_error / self.cfg.rewards.tracking_sigma**2)

def _reward_lin_vel_z(self):
    """ Z轴线速度惩罚 """
    return torch.square(self.base_lin_vel[:, 2])

def _reward_ang_vel_xy(self):
    """ XY轴角速度惩罚 """
    return torch.sum(torch.square(self.base_ang_vel[:, :2]), dim=1)

def _reward_torques(self):
    """ 力矩惩罚 """
    return torch.sum(torch.square(self.torques), dim=1)

def _reward_dof_acc(self):
    """ 关节加速度惩罚 """
    return torch.sum(torch.square((self.last_dof_vel - self.dof_vel) / self.dt), dim=1)

def _reward_action_rate(self):
    """ 动作变化率惩罚 """
    return torch.sum(torch.square(self.last_actions - self.actions), dim=1)
```

### 观测空间设计

#### 速度跟踪模块观测 (13 维)

```python
def compute_observations(self):
    """ Computes observations for velocity tracking with lag """
    # 计算速度差 (当前速度 - 上一时刻速度)
    lin_vel_diff = self.base_lin_vel - self.last_base_lin_vel
    ang_vel_diff = self.base_ang_vel - self.last_base_ang_vel

    # 转换四元数为欧拉角
    from scipy.spatial.transform import Rotation
    base_ret = Rotation.from_quat(self.base_quat.cpu().numpy())
    self.base_euler_tensor = torch.as_tensor(base_ret.as_euler('xyz'), dtype=torch.float, device=self.device)

    # 处理延迟（如果启用）
    if self.cfg.domain_rand.add_dof_lag:
        if self.cfg.domain_rand.randomize_dof_lag_timesteps_perstep:
            self.dof_lag_timestep = torch.randint(
                self.cfg.domain_rand.dof_lag_timesteps_range[0],
                self.cfg.domain_rand.dof_lag_timesteps_range[1]+1,
                (self.num_envs,), device=self.device)

        self.lagged_dof_pos = self.dof_lag_buffer[torch.arange(self.num_envs), :self.num_actions, self.dof_lag_timestep.long()]
        self.lagged_dof_vel = self.dof_lag_buffer[torch.arange(self.num_envs), -self.num_actions:, self.dof_lag_timestep.long()]
    else:
        self.lagged_dof_pos = self.dof_pos
        self.lagged_dof_vel = self.dof_vel

    # 构建观测向量
    self.obs_buf = torch.cat((
        self.commands,                                          # 速度命令，2个
        self.base_euler_tensor,                                # 欧拉角，3个
        self.base_lin_vel,                                     # 线速度，3个
        self.base_ang_vel,                                     # 角速度，3个
        self.lagged_dof_vel,                                   # 电机速度（带延迟），2个
    ), dim=-1)

    # 添加噪声（如果启用）
    if self.add_noise:
        self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec
```

### 观测归一化参数

```python
class normalization:
    clip_observations = 100.       # 观测值裁剪范围
    clip_actions = 100.           # 动作值裁剪范围

# 注意：速度跟踪模块没有使用obs_scales，直接使用原始观测值
```

## PPO 算法参数

### 网络结构

```python
class policy:
    init_noise_std = 0.2           # 初始噪声标准差
    actor_hidden_dims = [64, 32]   # Actor网络结构（轻量级）
    critic_hidden_dims = [128, 64] # Critic网络结构
    activation = 'elu'             # 激活函数
    # 可选：支持RNN网络
    # rnn_type = 'lstm'
    # rnn_hidden_size = 512
    # rnn_num_layers = 1
```

### 算法参数

```python
class algorithm:
    entropy_coef = 0.01            # 熵系数
    num_mini_batches = 4           # mini batch数量

# 完整的算法配置继承自基础PPO配置
class RotunbotVelCfgPPO(LeggedRobotCfgPPO):
    seed = 2                       # 随机种子
```

### 训练参数

```python
class runner:
    run_name = ''
    experiment_name = 'rotunbot_vel'  # 实验名称
    num_steps_per_env = 200           # 每个环境步数
    max_iterations = 600              # 最大训练轮数
```

## 域随机化参数

### 质量随机化

```python
randomize_base_mass = True
added_mass_range = [-8.0, 8.0]    # 基座质量随机范围
randomize_link_mass = True
added_link_mass_range = [0.9, 1.1] # 连杆质量倍数范围
```

### 摩擦力随机化

```python
randomize_friction = True
friction_range = [0.5, 1.25]       # 摩擦系数范围
restitution_range = [0.0, 0.4]     # 恢复系数范围
```

### 延迟随机化（速度跟踪模块）

```python
add_dof_lag = True                  # 关节延迟
dof_lag_timesteps_range = [2, 15]   # 关节延迟步数范围
add_imu_lag = True                  # IMU延迟
imu_lag_timesteps_range = [2, 15]   # IMU延迟步数范围
```

### 关节参数随机化

```python
randomize_joint_friction = True
joint_friction_range = [0.01, 1.15] # 关节摩擦范围
randomize_torque = True
torque_multiplier_range = [0.8, 1.2] # 力矩倍数范围
```

## 噪声参数

### 观测噪声

```python
class noise_scales:
    quat = 0.01/0.08               # 四元数噪声
    dof_pos = 0.02/0.08            # 关节位置噪声
    dof_vel = 0.5/0.1              # 关节速度噪声
    lin_vel = 0.05/0.15            # 线速度噪声
    ang_vel = 0.05/0.15            # 角速度噪声
    gravity = 0.05                 # 重力噪声
    height_measurements = 0.1      # 高度测量噪声
```

## 控制器实现

### PID 控制器（速度跟踪模块）

```python
class PIDController:
    def __init__(self, kp, ki, kd, num_env):
        """
        初始化PID控制器
        参数:kp (float): 比例增益;ki (float): 积分增益;kd (float): 微分增益
        """
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.last_error = torch.zeros(num_env, device='cuda', dtype=torch.float)
        self.integral = torch.zeros(num_env, device='cuda', dtype=torch.float)

    def compute(self, setpoint, current_value, dt):
        """
        计算PID控制输出
        """
        error = setpoint - current_value
        self.integral += error * dt
        derivative = (error - self.last_error) / dt
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.last_error = error
        return output

    def reset(self, env_ids):
        """
        重置PID控制器状态
        """
        self.last_error[env_ids] = 0.
        self.integral[env_ids] = 0.

# 控制器实例化
def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
    super().__init__(cfg, sim_params, physics_engine, sim_device, headless)

    # 创建PID控制器
    self.PID_FirstAxis = PIDController(35, 0, 0, self.num_envs)      # 主轴PID
    self.PID_SecondAxis = PIDController(200, 20, 120, self.num_envs)  # 副轴PID
```

### 力矩计算

```python
def _compute_torques(self, actions):
    """
    计算控制力矩
    Actions可以被解释为位置/速度目标给PD控制器，或直接作为缩放力矩
    """
    actions_scaled = actions * self.cfg.control.action_scale
    control_type = self.cfg.control.control_type

    if control_type == "P":          # 位置控制
        torques = self.p_gains * (actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains * self.dof_vel

    elif control_type == "V":        # 速度控制
        torques = self.p_gains * (actions_scaled - self.dof_vel) - self.d_gains * (self.dof_vel - self.last_dof_vel) / self.sim_params.dt

    elif control_type == "T":        # 直接力矩控制
        torques = actions_scaled

    elif control_type == "P and V":  # 混合控制（轨迹跟踪模块）
        # 主轴速度控制，副轴位置控制
        actions_scaled[:, 0] = torch.clip(actions[:, 0], -8, 8)                # 主轴速度限制
        actions_scaled[:, 1] = torch.clip(actions[:, 1], -0.5236, 0.5236)      # 副轴位置限制（约30度）

        torques = torch.zeros_like(self.dof_pos)
        # 主轴：速度控制
        torques[:, 0] = self.p_gains[0] * (actions_scaled[:, 0] - self.dof_vel[:, 0]) - \
                       self.d_gains[0] * (self.dof_vel[:, 0] - self.last_dof_vel[:, 0]) / self.sim_params.dt
        # 副轴：位置控制
        torques[:, 1] = self.p_gains[1] * (actions_scaled[:, 1] + self.default_dof_pos[:, 1] - self.dof_pos[:, 1]) - \
                       self.d_gains[1] * self.dof_vel[:, 1]

    elif control_type == "R":        # 直接力矩控制（速度跟踪模块）
        torques = actions_scaled

    else:
        raise NameError(f"Unknown controller type: {control_type}")

    return torch.clip(torques, -self.cfg.normalization.clip_actions, self.cfg.normalization.clip_actions)
```

## 机器人配置

### 配置类定义

```python
from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class RotunbotRoughCfg(LeggedRobotCfg):
    """
    Configuration class for the Rotunbot spherical robot.
    """
    class env(LeggedRobotCfg.env):
        num_envs = 4096
        num_actions = 2
        num_observations = 26
        episode_length_s = 40

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 0.4]  # x,y,z [m]
        default_joint_angles = {
            'joint1': 0.0,
            'joint2': 0.0,
        }

    class asset(LeggedRobotCfg.asset):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/Rotunbot/urdf/Rotunbot.urdf"
        name = "Rotunbot"
        terminate_after_contacts_on = ['base_link']
        penalize_contacts_on = ["base_link"]
        self_collisions = 1

class RotunbotRoughCfgPPO(LeggedRobotCfgPPO):
    seed = 1
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.2
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]
        activation = 'elu'

    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        num_mini_batches = 4

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'rotunbot'
        max_iterations = 800
```

### URDF 文件

-   **路径**: `resources/robots/Rotunbot/urdf/Rotunbot.urdf`
-   **关节**: 2 个关节（joint1: 主轴, joint2: 副轴）
-   **初始位置**: [0.0, 0.0, 0.4] (x, y, z)
-   **初始关节角度**: [0.0, 0.0]

### 物理参数

-   **基座高度目标**: 0.5m
-   **最大接触力**: 500N
-   **碰撞检测**: base_link
-   **自碰撞**: 启用

### 重置和初始化代码

```python
def reset_idx(self, env_ids):
    """ Reset some environments """
    if len(env_ids) == 0:
        return

    # 重置DOF状态
    self.dof_pos[env_ids] = self.default_dof_pos[env_ids]
    self.dof_vel[env_ids] = 0.

    # 重置基座状态
    self.root_states[env_ids] = self.base_init_state
    self.root_states[env_ids, :2] += torch.uniform(-1., 1., size=(len(env_ids), 2), device=self.device)
    self.root_states[env_ids, 7:13] = torch.uniform(-0.5, 0.5, size=(len(env_ids), 6), device=self.device)

    # 设置新状态
    env_ids_int32 = env_ids.to(dtype=torch.int32)
    self.gym.set_actor_root_state_tensor_indexed(self.sim,
                                                 gymtorch.unwrap_tensor(self.root_states),
                                                 gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))
    self.gym.set_dof_state_tensor_indexed(self.sim,
                                         gymtorch.unwrap_tensor(self.dof_state),
                                         gymtorch.unwrap_tensor(env_ids_int32), len(env_ids_int32))

    # 重置缓存
    self.last_actions[env_ids] = 0.
    self.last_dof_vel[env_ids] = 0.
    self.feet_air_time[env_ids] = 0.
    self.episode_length_buf[env_ids] = 0
    self.reset_buf[env_ids] = 1

    # 重置PID控制器（速度跟踪模块）
    if hasattr(self, 'PID_FirstAxis'):
        self.PID_FirstAxis.reset(env_ids)
        self.PID_SecondAxis.reset(env_ids)

def _resample_commands(self, env_ids):
    """ Randomly select commands of some environments """
    if len(env_ids) == 0:
        return

    # 为基础和速度跟踪模块重新采样速度命令
    if hasattr(self.cfg.commands.ranges, 'lin_vel_x'):
        self.commands[env_ids, 0] = torch_rand_float(
            self.cfg.commands.ranges.lin_vel_x[0],
            self.cfg.commands.ranges.lin_vel_x[1],
            (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.cfg.commands.ranges.ang_vel_yaw[0],
            self.cfg.commands.ranges.ang_vel_yaw[1],
            (len(env_ids), 1), device=self.device).squeeze(1)

    # 为轨迹跟踪模块重新采样位置命令
    elif hasattr(self.cfg.commands.ranges, 'position_x'):
        self.commands[env_ids, 0] = torch_rand_float(
            self.cfg.commands.ranges.position_x[0],
            self.cfg.commands.ranges.position_x[1],
            (len(env_ids), 1), device=self.device).squeeze(1)
        self.commands[env_ids, 1] = torch_rand_float(
            self.cfg.commands.ranges.position_y[0],
            self.cfg.commands.ranges.position_y[1],
            (len(env_ids), 1), device=self.device).squeeze(1)
```

## 高级特性实现

### 延迟模拟（速度跟踪模块）

```python
def step(self, actions):
    """ Apply actions with lag simulation """
    self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)

    for _ in range(self.cfg.control.decimation):
        self.torques = self._compute_torques(self.actions).view(self.torques.shape)
        self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
        self.gym.simulate(self.sim)

        # DOF延迟缓冲
        if self.cfg.domain_rand.add_dof_lag:
            q = self.dof_pos
            dq = self.dof_vel
            self.dof_lag_buffer[:,:,1:] = self.dof_lag_buffer[:,:,:self.cfg.domain_rand.dof_lag_timesteps_range[1]].clone()
            self.dof_lag_buffer[:,:,0] = torch.cat((q, dq), 1).clone()

        # IMU延迟缓冲
        if self.cfg.domain_rand.add_imu_lag:
            self.gym.refresh_actor_root_state_tensor(self.sim)
            self.base_quat[:] = self.root_states[:, 3:7]
            self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
            self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])

            base_ret = Rotation.from_quat(self.base_quat.cpu().numpy())
            self.base_euler_tensor = torch.as_tensor(base_ret.as_euler('xyz'), dtype=torch.float, device=self.device)
            self.imu_lag_buffer[:,:,1:] = self.imu_lag_buffer[:,:,:self.cfg.domain_rand.imu_lag_timesteps_range[1]].clone()
            self.imu_lag_buffer[:,:,0] = torch.cat((self.base_lin_vel, self.base_ang_vel, self.base_euler_tensor), 1).clone()
```

### 噪声生成

```python
def _get_noise_scale_vec(self, cfg):
    """ Sets a vector used to scale the noise added to the observations """
    noise_vec = torch.zeros_like(self.obs_buf[0])
    self.add_noise = self.cfg.noise.add_noise
    noise_scales = self.cfg.noise.noise_scales
    noise_level = self.cfg.noise.noise_level

    # 为不同观测分量设置噪声缩放
    noise_vec[:2] = 0.                                      # commands
    noise_vec[2:6] = noise_scales.quat * noise_level       # quaternion
    noise_vec[6:9] = noise_scales.lin_vel * noise_level    # linear velocity
    noise_vec[9:12] = noise_scales.ang_vel * noise_level   # angular velocity
    noise_vec[12:15] = noise_scales.lin_vel * noise_level  # last linear velocity
    noise_vec[15:18] = noise_scales.ang_vel * noise_level  # last angular velocity
    noise_vec[18:19] = noise_scales.dof_pos * noise_level  # dof positions
    noise_vec[19:21] = noise_scales.dof_vel * noise_level  # dof velocities
    noise_vec[21:24] = noise_scales.gravity * noise_level  # projected gravity
    noise_vec[24:26] = 0.                                  # previous actions

    return noise_vec
```

### 欧拉角转换工具函数

```python
def copysign_new(a, b):
    a = torch.tensor(a, device=b.device, dtype=torch.float)
    a = a.expand_as(b)
    return torch.abs(a) * torch.sign(b)

def get_euler_rpy(q):
    qx, qy, qz, qw = 0, 1, 2, 3
    # roll (x-axis rotation)
    sinr_cosp = 2.0 * (q[..., qw] * q[..., qx] + q[..., qy] * q[..., qz])
    cosr_cosp = q[..., qw] * q[..., qw] - q[..., qx] * q[..., qx] - q[..., qy] * q[..., qy] + q[..., qz] * q[..., qz]
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    # pitch (y-axis rotation)
    sinp = 2.0 * (q[..., qw] * q[..., qy] - q[..., qz] * q[..., qx])
    pitch = torch.where(torch.abs(sinp) >= 1, copysign_new(np.pi / 2.0, sinp), torch.asin(sinp))

    # yaw (z-axis rotation)
    siny_cosp = 2.0 * (q[..., qw] * q[..., qz] + q[..., qx] * q[..., qy])
    cosy_cosp = q[..., qw] * q[..., qw] + q[..., qx] * q[..., qx] - q[..., qy] * q[..., qy] - q[..., qz] * q[..., qz]
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    return roll % (2*np.pi), pitch % (2*np.pi), yaw % (2*np.pi)

def get_euler_xyz_tensor(quat):
    r, p, w = get_euler_rpy(quat)
    euler_xyz = torch.stack((r, p, w), dim=-1)
    euler_xyz[euler_xyz > np.pi] -= 2 * np.pi
    return euler_xyz
```

## 训练命令

### 注册的任务

```python
# 在 legged_gym/envs/__init__.py 中注册
task_registry.register("rotunbot", Rotunbot, RotunbotRoughCfg(), RotunbotRoughCfgPPO())
task_registry.register("rotunbot_vel", RotunbotVel, RotunbotVelCfg(), RotunbotVelCfgPPO())
task_registry.register("rotunbot_traj", RotunbotTraj, RotunbotTrajCfg(), RotunbotTrajCfgPPO())
```

### 启动训练

```bash
# 基础速度跟踪
python legged_gym/scripts/train.py --task=rotunbot

# 速度跟踪（高级）
python legged_gym/scripts/train.py --task=rotunbot_vel

# 轨迹跟踪
python legged_gym/scripts/train.py --task=rotunbot_traj
```

## 关键特性

### 1. 多模式控制

-   **P**: 纯位置控制
-   **V**: 纯速度控制
-   **T**: 直接力矩控制
-   **P and V**: 混合控制（主轴速度+副轴位置）
-   **R**: 直接力矩控制（增强版）

### 2. 域随机化

-   质量随机化
-   摩擦力随机化
-   延迟随机化
-   关节参数随机化
-   惯性参数随机化

### 3. 高级特性

-   历史状态存储
-   延迟模拟
-   PID 底层控制
-   多层神经网络
-   实时噪声注入

## 总结

Rotunbot 系统提供了完整的球形机器人强化学习训练框架，支持多种控制模式和丰富的域随机化功能。通过精心设计的奖励函数和观测空间，系统能够有效训练出 robust 的运动控制策略。

### 主要特点：

1. **多模态控制**: 支持位置、速度、力矩和混合控制模式
2. **域随机化**: 包含质量、摩擦、延迟、关节参数等多维度随机化
3. **延迟模拟**: 模拟真实系统中的传感器和执行器延迟
4. **PID 控制**: 底层 PID 控制器确保控制精度
5. **多任务支持**: 支持速度跟踪和轨迹跟踪两种任务模式
6. **观测处理**: 完整的观测空间设计和噪声注入机制

该框架为球形机器人的强化学习研究提供了完整的实验平台

````

## 域随机化参数

### 质量随机化

```python
randomize_base_mass = True
added_mass_range = [-8.0, 8.0]    # 基座质量随机范围
randomize_link_mass = True
added_link_mass_range = [0.9, 1.1] # 连杆质量倍数范围
````

### 摩擦力随机化

```python
randomize_friction = True
friction_range = [0.5, 1.25]       # 摩擦系数范围
restitution_range = [0.0, 0.4]     # 恢复系数范围
```

### 延迟随机化（速度跟踪模块）

```python
add_dof_lag = True                  # 关节延迟
dof_lag_timesteps_range = [2, 15]   # 关节延迟步数范围
add_imu_lag = True                  # IMU延迟
imu_lag_timesteps_range = [2, 15]   # IMU延迟步数范围
```

### 关节参数随机化

```python
randomize_joint_friction = True
joint_friction_range = [0.01, 1.15] # 关节摩擦范围
randomize_torque = True
torque_multiplier_range = [0.8, 1.2] # 力矩倍数范围
```

## 噪声参数

### 观测噪声

```python
class noise_scales:
    quat = 0.01/0.08               # 四元数噪声
    dof_pos = 0.02/0.08            # 关节位置噪声
    dof_vel = 0.5/0.1              # 关节速度噪声
    lin_vel = 0.05/0.15            # 线速度噪声
    ang_vel = 0.05/0.15            # 角速度噪声
    gravity = 0.05                 # 重力噪声
    height_measurements = 0.1      # 高度测量噪声
```

## 控制器实现

### PID 控制器（速度跟踪模块）

```python
class PIDController:
    def __init__(self, kp, ki, kd, num_env):
        self.kp = kp    # 比例增益
        self.ki = ki    # 积分增益
        self.kd = kd    # 微分增益

# 控制器参数
PID_FirstAxis = PIDController(35, 0, 0, num_envs)      # 主轴PID
PID_SecondAxis = PIDController(200, 20, 120, num_envs)  # 副轴PID
```

### 力矩计算

```python
def _compute_torques(self, actions):
    if control_type == "P":          # 位置控制
        torques = p_gains * (target_pos - dof_pos) - d_gains * dof_vel
    elif control_type == "V":        # 速度控制
        torques = p_gains * (target_vel - dof_vel) - d_gains * dof_acc
    elif control_type == "P and V":  # 混合控制
        torques[0] = p_gains[0] * (target_vel[0] - dof_vel[0]) - d_gains[0] * dof_acc[0]  # 主轴速度控制
        torques[1] = p_gains[1] * (target_pos[1] - dof_pos[1]) - d_gains[1] * dof_vel[1] # 副轴位置控制
    elif control_type == "R":        # 直接力矩控制
        torques = actions_scaled
```

## 机器人配置

### URDF 文件

-   **路径**: `resources/robots/Rotunbot/urdf/Rotunbot.urdf`
-   **关节**: 2 个关节（joint1: 主轴, joint2: 副轴）
-   **初始位置**: [0.0, 0.0, 0.4] (x, y, z)
-   **初始关节角度**: [0.0, 0.0]

### 物理参数

-   **基座高度目标**: 0.5m
-   **最大接触力**: 500N
-   **碰撞检测**: base_link
-   **自碰撞**: 启用

## 训练命令

### 注册的任务

```python
# 在 legged_gym/envs/__init__.py 中注册
task_registry.register("rotunbot", Rotunbot, RotunbotRoughCfg(), RotunbotRoughCfgPPO())
task_registry.register("rotunbot_vel", RotunbotVel, RotunbotVelCfg(), RotunbotVelCfgPPO())
task_registry.register("rotunbot_traj", RotunbotTraj, RotunbotTrajCfg(), RotunbotTrajCfgPPO())
```

### 启动训练

```bash
# 基础速度跟踪
python legged_gym/scripts/train.py --task=rotunbot

# 速度跟踪（高级）
python legged_gym/scripts/train.py --task=rotunbot_vel

# 轨迹跟踪
python legged_gym/scripts/train.py --task=rotunbot_traj
```

## 关键特性

### 1. 多模式控制

-   **P**: 纯位置控制
-   **V**: 纯速度控制
-   **T**: 直接力矩控制
-   **P and V**: 混合控制（主轴速度+副轴位置）
-   **R**: 直接力矩控制（增强版）

### 2. 域随机化

-   质量随机化
-   摩擦力随机化
-   延迟随机化
-   关节参数随机化
-   惯性参数随机化

### 3. 高级特性

-   历史状态存储
-   延迟模拟
-   PID 底层控制
-   多层神经网络
-   实时噪声注入

## 总结

1. **多模态控制**: 支持位置、速度、力矩和混合控制模式
2. **域随机化**: 包含质量、摩擦、延迟、关节参数等多维度随机化
3. **延迟模拟**: 模拟真实系统中的传感器和执行器延迟
4. **PID 控制**: 底层 PID 控制器确保控制精度
5. **多任务支持**: 支持速度跟踪和轨迹跟踪两种任务模式
6. **观测处理**: 完整的观测空间设计和噪声注入机制

该框架为球形机器人的强化学习研究提供了完整的实验平台。
