# SPDX-FileCopyrightText: Copyright (c) 2021 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
# 
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#
# Copyright (c) 2021 ETH Zurich, Nikita Rudin

from time import time
import numpy as np
import os

from isaacgym.torch_utils import *
from isaacgym import gymtorch, gymapi, gymutil

import torch
# from torch.tensor import Tensor
from typing import Tuple, Dict

from legged_gym.envs import LeggedRobot
from legged_gym import LEGGED_GYM_ROOT_DIR
from .rotunbot_config import RotunbotRoughCfg

class Rotunbot(LeggedRobot):
    '''
    Rotunbot is a class that represents a custom environment for a spherical robot.

    Args:
        cfg (LeggedRobotCfg): Configuration object for the legged robot.
        sim_params: Parameters for the simulation.
        physics_engine: Physics engine used in the simulation.
        sim_device: Device used for the simulation.
        headless: Flag indicating whether the simulation should be run in headless mode.

    Attributes:
        last_feet_z (float): The z-coordinate of the last feet position.
        feet_height (torch.Tensor): Tensor representing the height of the feet.
        sim (gymtorch.GymSim): The simulation object.
        terrain (Terrain): The terrain object.
        up_axis_idx (int): The index representing the up axis.
        command_input (torch.Tensor): Tensor representing the command input.
        privileged_obs_buf (torch.Tensor): Tensor representing the privileged observations buffer.
        obs_buf (torch.Tensor): Tensor representing the observations buffer.
        obs_history (collections.deque): Deque containing the history of observations.
        critic_history (collections.deque): Deque containing the history of critic observations.

    Methods:
        _push_robots(): Randomly pushes the robots by setting a randomized base velocity.
        _resample_commands():
        _get_phase(): Calculates the phase of the gait cycle.
        _get_stance_mask(): Calculates the gait phase.
        compute_ref_state(): Computes the reference state.
        create_sim(): Creates the simulation, terrain, and environments.
        _get_noise_scale_vec(cfg): Sets a vector used to scale the noise added to the observations.
        step(actions): Performs a simulation step with the given actions.
        compute_observations(): Computes the observations.
        reset_idx(env_ids): Resets the environment for the specified environment IDs.
    '''
    cfg : RotunbotRoughCfg

    def __init__(self, cfg, sim_params, physics_engine, sim_device, headless):
        super().__init__(cfg, sim_params, physics_engine, sim_device, headless)
         # 添加历史状态存储
        self.last_base_lin_vel = torch.zeros_like(self.base_lin_vel)
        self.last_base_ang_vel = torch.zeros_like(self.base_ang_vel)
        self.step_counter = 0
        self.t = 0

    def step(self, actions):
        """ Apply actions, simulate, call self.post_physics_step()

        Args:
            actions (torch.Tensor): Tensor of shape (num_envs, num_actions_per_env)
        """
        #record last state
        self.step_counter += 1
    
        clip_actions = self.cfg.normalization.clip_actions
        self.actions = torch.clip(actions, -clip_actions, clip_actions).to(self.device)
        # step physics and render each frame
        self.render()
        for _ in range(self.cfg.control.decimation):
            self.torques = self._compute_torques(self.actions).view(self.torques.shape)
            self.gym.set_dof_actuation_force_tensor(self.sim, gymtorch.unwrap_tensor(self.torques))
            self.gym.simulate(self.sim)
            if self.device == 'cpu':
                self.gym.fetch_results(self.sim, True)
            self.gym.refresh_dof_state_tensor(self.sim)
        
        self.post_physics_step()
        
        # return clipped obs, clipped states (None), rewards, dones and infos
        clip_obs = self.cfg.normalization.clip_observations
        self.obs_buf = torch.clip(self.obs_buf, -clip_obs, clip_obs)
        if self.privileged_obs_buf is not None:
            self.privileged_obs_buf = torch.clip(self.privileged_obs_buf, -clip_obs, clip_obs)
        return self.obs_buf, self.privileged_obs_buf, self.rew_buf, self.reset_buf, self.extras

    def post_physics_step(self):
        """ check terminations, compute observations and rewards
            calls self._post_physics_step_callback() for common computations 
            calls self._draw_debug_vis() if needed
        """
        self.gym.refresh_actor_root_state_tensor(self.sim)
        self.gym.refresh_net_contact_force_tensor(self.sim)

        self.episode_length_buf += 1
        self.common_step_counter += 1

        # prepare quantities
        self.base_quat[:] = self.root_states[:, 3:7]
        self.base_lin_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 7:10])
        self.base_ang_vel[:] = quat_rotate_inverse(self.base_quat, self.root_states[:, 10:13])
        self.projected_gravity[:] = quat_rotate_inverse(self.base_quat, self.gravity_vec)

        self._post_physics_step_callback()

        # compute observations, rewards, resets, ...
        self.check_termination()
        self.compute_reward()
        env_ids = self.reset_buf.nonzero(as_tuple=False).flatten()
        self.reset_idx(env_ids)
        self.compute_observations() # in some cases a simulation step might be required to refresh some obs (for example body positions)

        self.last_actions[:] = self.actions[:]
        self.last_base_lin_vel = self.base_lin_vel.clone()  # 复制当前线速度
        self.last_base_ang_vel = self.base_ang_vel.clone() # 复制当前角速度
        # self.last_dof_pos = self.dof_pos.clone()
        self.last_dof_vel = self.dof_vel.clone()
        self.last_root_vel[:] = self.root_states[:, 7:13]

        if self.viewer and self.enable_viewer_sync and self.debug_viz:
            self._draw_debug_vis()

    def compute_observations(self):
        """ Computes observations
        """
        obs_list_to_cat = []

        # 1. commands (线速度和角速度)
        # self.obs_scales.command 是列表, e.g., [1.0, 2.0]
        command_scales_tensor = torch.tensor(self.obs_scales.command, device=self.device, dtype=self.commands.dtype)
        scaled_commands = self.commands[:, :2] * command_scales_tensor
        obs_list_to_cat.append(scaled_commands) # 2个

        # 2. base_quat (基座四元数)
        obs_list_to_cat.append(self.base_quat) # 4个

        # 3. base_lin_vel (线速度)
        # self.obs_scales.lin_vel 是列表, e.g., [0.67, 3.33, 20.0]
        lin_vel_scales_tensor = torch.tensor(self.obs_scales.lin_vel, device=self.device, dtype=self.base_lin_vel.dtype)
        scaled_base_lin_vel = self.base_lin_vel * lin_vel_scales_tensor
        obs_list_to_cat.append(scaled_base_lin_vel) # 3个

        # 4. base_ang_vel (角速度)
        # self.obs_scales.ang_vel 是列表, e.g., [1.25, 1.25, 1.43]
        ang_vel_scales_tensor = torch.tensor(self.obs_scales.ang_vel, device=self.device, dtype=self.base_ang_vel.dtype)
        scaled_base_ang_vel = self.base_ang_vel * ang_vel_scales_tensor
        obs_list_to_cat.append(scaled_base_ang_vel) # 3个

        # 5. last_base_lin_vel (上一时刻线速度)
        # 复用上面创建的 lin_vel_scales_tensor
        scaled_last_base_lin_vel = self.last_base_lin_vel * lin_vel_scales_tensor
        obs_list_to_cat.append(scaled_last_base_lin_vel) # 3个

        # 6. last_base_ang_vel (上一时刻角速度)
        # 复用上面创建的 ang_vel_scales_tensor
        scaled_last_base_ang_vel = self.last_base_ang_vel * ang_vel_scales_tensor
        obs_list_to_cat.append(scaled_last_base_ang_vel) # 3个

        # 7. dof_pos (电机角度 - 副轴)
        # self.obs_scales.dof_pos 是标量浮点数, e.g., 2.0
        scaled_dof_pos = (self.dof_pos[:, 1:2] - self.default_dof_pos[:, 1:2]) * self.obs_scales.dof_pos
        obs_list_to_cat.append(scaled_dof_pos) # 1个

        # 8. dof_vel (电机速度)
        # self.obs_scales.dof_vel 是列表, e.g., [0.125, 0.4]
        dof_vel_scales_tensor = torch.tensor(self.obs_scales.dof_vel, device=self.device, dtype=self.dof_vel.dtype)
        scaled_dof_vel = self.dof_vel * dof_vel_scales_tensor
        obs_list_to_cat.append(scaled_dof_vel) # 2个

        # 9. projected_gravity (重力)
        obs_list_to_cat.append(self.projected_gravity) # 如果未定义缩放因子，则不缩放

        # 10. actions (动作输出)
        obs_list_to_cat.append(self.actions) # 如果未定义缩放因子，则不缩放

        # 将所有处理好的观测张量拼接起来
        self.obs_buf = torch.cat(obs_list_to_cat, dim=-1)



        # self.obs_buf = torch.cat((  scaled_commands,   #线速度和角速度，2个
        #                             self.base_quat,     #基座四元数，表示机器人朝向或姿态，4个
        #                             self.base_lin_vel * self.obs_scales.lin_vel,  #线速度，3个
        #                             self.base_ang_vel * self.obs_scales.ang_vel,  #角速度，3个
        #                             self.last_base_lin_vel * self.obs_scales.lin_vel, # 上一时刻球坐标系线速度，3个
        #                             self.last_base_ang_vel * self.obs_scales.ang_vel, # 上一时刻球坐标系角速度，3个
        #                             (self.dof_pos[:, 1:2] - self.default_dof_pos[:, 1:2]) * self.obs_scales.dof_pos,  #电机角度，1个
        #                             self.dof_vel * self.obs_scales.dof_vel,  #电机速度，2个
        #                             self.projected_gravity,  #重力，3个
        #                             self.actions    #动作输出，2个
        #                             ),dim=-1)
        # add perceptive inputs if not blind
        if self.cfg.terrain.measure_heights:
            heights = torch.clip(self.root_states[:, 2].unsqueeze(1) - 0.5 - self.measured_heights, -1, 1.) * self.obs_scales.height_measurements
            self.obs_buf = torch.cat((self.obs_buf, heights), dim=-1)
        # add noise if needed
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec
    
    def _compute_torques(self, actions):
        """ Compute torques from actions.
            Actions can be interpreted as position or velocity targets given to a PD controller, or directly as scaled torques.
            [NOTE]: torques must have the same dimension as the number of DOFs, even if some DOFs are not actuated.

        Args:
            actions (torch.Tensor): Actions

        Returns:
            [torch.Tensor]: Torques sent to the simulation
        """
        #pd controller
        # actions_scaled = actions * self.cfg.control.action_scale
        # actions_scaled[:,0] = torch.clip(actions[:,0], -8, 8)
        # actions_scaled[:,1] = torch.clip(actions[:,1], -0.5236, 0.5236)
        control_type = self.cfg.control.control_type
        if control_type=="P":
            torques = self.p_gains*(actions_scaled + self.default_dof_pos - self.dof_pos) - self.d_gains*self.dof_vel
        elif control_type=="V":
            torques = self.p_gains*(actions_scaled - self.dof_vel) - self.d_gains*(self.dof_vel - self.last_dof_vel)/self.sim_params.dt
        elif control_type=="T":
            torques = actions_scaled
        elif control_type=="P and V":
            actions_scaled = torch.zeros_like(actions) # 或者 actions.clone()
            actions_scaled[:, 0] = actions[:, 0] * self.cfg.control.first_actionScale
            actions_scaled[:, 1] = actions[:, 1] * self.cfg.control.second_actionScale

            torques = torch.zeros_like(self.dof_pos)
            torques[:, 0] = self.p_gains[0] * (actions_scaled[:, 0] - self.dof_vel[:, 0]) - self.d_gains[0] * (self.dof_vel[:, 0] - self.last_dof_vel[:, 0]) / self.sim_params.dt
            torques[:, 1] = self.p_gains[1] * (actions_scaled[:, 1] + self.default_dof_pos[:, 1] - self.dof_pos[:, 1]) - self.d_gains[1] * self.dof_vel[:, 1]
        else:
            raise NameError(f"Unknown controller type: {control_type}")
        return torch.clip(torques, -self.cfg.normalization.clip_actions, self.cfg.normalization.clip_actions)
    
    def _get_noise_scale_vec(self, cfg):
        """ Sets a vector used to scale the noise added to the observations.
            [NOTE]: Must be adapted when changing the observations structure

        Args:
            cfg (Dict): Environment config file

        Returns:
            [torch.Tensor]: Vector of scales used to multiply a uniform distribution in [-1, 1]
        """
        noise_vec = torch.zeros_like(self.obs_buf[0])
        self.add_noise = self.cfg.noise.add_noise
        noise_scales = self.cfg.noise.noise_scales
        noise_level = self.cfg.noise.noise_level
        noise_vec[:2] = 0. # commands
        noise_vec[2:6] = noise_scales.quat * noise_level
        noise_vec[6:9] = noise_scales.lin_vel * noise_level
        noise_vec[9:12] = noise_scales.ang_vel * noise_level
        noise_vec[12:15] = noise_scales.lin_vel * noise_level
        noise_vec[15:18] = noise_scales.ang_vel * noise_level
        noise_vec[18:19] = noise_scales.dof_pos * noise_level
        noise_vec[19:21] = noise_scales.dof_vel * noise_level
        noise_vec[21:26] = 0. # previous actions
        if self.cfg.terrain.measure_heights:
            noise_vec[26:205] = noise_scales.height_measurements* noise_level * self.obs_scales.height_measurements
        return noise_vec
    
    

    def _process_dof_props(self, props, env_id):
        props["driveMode"].fill(gymapi.DOF_MODE_EFFORT)
        props["stiffness"].fill(0.0)
        props["damping"].fill(0.0)
        return props

    def _resample_commands(self, env_ids):
        """ Randommly select commands of some environments

        """
        if self.t<200:
            self.commands[env_ids, 0] = self.t / 200
        else:
            self.commands[env_ids, 0] = 1
        self.t = self.t + 1

        # 目标角速度
        target_ang_vel_yaw = 0

        # 当前角速度
        current_ang_vel_yaw = self.base_ang_vel[env_ids, 2]

        # 限制每次更新的最大变化幅度
        max_delta = 0.1  # 最大变化幅度
        delta = target_ang_vel_yaw - current_ang_vel_yaw
        delta = torch.clamp(delta, min=-max_delta, max=max_delta)  # 限制变化幅度

        # 更新角速度指令
        self.commands[env_ids, 1] = current_ang_vel_yaw + delta

        # self.commands[env_ids, 0] = torch_rand_float(self.command_ranges["lin_vel_x"][0], self.command_ranges["lin_vel_x"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        # self.commands[env_ids, 1] = torch_rand_float(self.command_ranges["ang_vel_yaw"][0], self.command_ranges["ang_vel_yaw"][1], (len(env_ids), 1), device=self.device).squeeze(1)
        # self.commands[env_ids, 0] = 1
        # self.commands[env_ids, 1] = 0
        # set small commands to zero
        # self.commands[env_ids, 0] *= (torch.norm(self.commands[env_ids, 0], dim=1) > 0.2).unsqueeze(1)
        yaw_limit = torch.abs(self.commands[env_ids, 0]/2)
        for i in range(len(env_ids)):
            if self.commands[env_ids[i], 1] > yaw_limit[i]:
                self.commands[env_ids[i], 1] = yaw_limit[i]
            if self.commands[env_ids[i], 1] < -yaw_limit[i]:
                self.commands[env_ids[i], 1] = -yaw_limit[i]

    #------------ reward functions----------------
    def _reward_tracking_lin_vel(self):
        # Tracking of linear velocity commands (xyz axes)

        error_x = self.commands[:, 0] - self.base_lin_vel[:, 0]
        error_y = self.base_lin_vel[:, 1] # 实际侧向速度，目标为0
        error_z = self.base_lin_vel[:, 2] # 实际垂直速度，目标为0 (可选)

        # 计算总的平方误差
        # lin_vel_error = torch.square(error_x) + torch.square(error_y) # 原版
        lin_vel_error = torch.square(error_x) + torch.square(error_y) + torch.square(error_z) # 加上z轴惩罚的版本
        return torch.exp(-lin_vel_error / self.cfg.rewards.tracking_lin_vel_sigma)
    
    def _reward_tracking_ang_vel(self):
        # Tracking of angular velocity commands (yaw)
        target_yaw_vel = self.commands[:, 1]
        actual_yaw_vel = self.base_ang_vel[:, 2]

        ang_vel_error = torch.square(target_yaw_vel - actual_yaw_vel)
        # tracking_sigma_for_ang = self.cfg.rewards.tracking_ang_sigma # 推荐的做法
        tracking_sigma_for_ang = self.cfg.rewards.tracking_ang_vel_sigma # 你当前的做法，但需要确认是否合适

        return torch.exp(-ang_vel_error / tracking_sigma_for_ang)
