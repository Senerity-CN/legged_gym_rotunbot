from legged_gym.envs.base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO

class RotunbotRoughCfg( LeggedRobotCfg ):
    """
    Configuration class for the Rotunbot spherical robot.
    """
    class env( LeggedRobotCfg.env ):
        num_envs = 4096
        num_actions = 2
        num_observations = 26
        episode_length_s = 40 # episode length in seconds
        # frame_stack = 66      #all histroy obs num
        # short_frame_stack = 5   #short history step
        # c_frame_stack = 3  #all histroy privileged obs num
        # num_single_obs = 47
        # num_observations = int(frame_stack * num_single_obs)
        # single_num_privileged_obs = 73
        # single_linvel_index = 53
        # num_privileged_obs = int(c_frame_stack * single_num_privileged_obs)
        # num_actions = 12
        # episode_length_s = 24 #episode length in seconds
        # use_ref_actions = False

        

    class terrain( LeggedRobotCfg.terrain ):
        mesh_type = 'plane'
        measure_heights = False

    class init_state( LeggedRobotCfg.init_state ):
        #initial position
        pos = [0.0, 0.0, 0.4] # x,y,z [m]
        default_joint_angles = {  # = target angles [rad] when action = 0.0
            'joint1': 0.0,
            'joint2': 0.0,
        }

    class control( LeggedRobotCfg.control ):
        # control_type = 'P' # P: position, V: velocity, T: torques
        # # PD Drive parameters:
        # stiffness = {'joint1': 10.0, 'joint2': 10.}  # [N*m/rad]
        # damping = {'joint1': 1.5, 'joint2': 1.5}     # [N*m*s/rad]
        # action scale: target torques = actionScale * action   实际控制力矩 = 强化学习输出原始值 * action_scale

        control_type = 'P and V' # P: position, V: velocity, T: torques
        # PD Drive parameters:
        stiffness = {'joint1': 20.0, 'joint2': 15.}  # [N*m/rad]
        damping = {'joint1': 5.0, 'joint2': 5.0}     # [N*m*s/rad]
        action_scale = 20
        first_actionScale = 8
        second_actionScale = 0.5236
        # decimation: Number of control action updates @ sim DT per policy DT   每个策略时间步（policy DT）内更新decimation次
        decimation = 4

    class commands( LeggedRobotCfg.commands ):
        curriculum = False
        max_curriculum = 1.
        num_commands = 2 # default: lin_vel_x, ang_vel_yaw
        resampling_time = 0.04 # time before command are changed[s]
        # resampling_time = 10. # time before command are changed[s]
        heading_command = False # if true: compute ang vel command from heading error
        class ranges:
            lin_vel_x = [-1.0, 1.0] # min max [m/s]
            ang_vel_yaw = [-0.5, 0.5]    # min max [rad/s]
    
    class asset( LeggedRobotCfg.asset ):
        file = "{LEGGED_GYM_ROOT_DIR}/resources/robots/Rotunbot/urdf/Rotunbot.urdf"
        name = "Rotunbot"

        terminate_after_contacts_on = ['base_link']
        penalize_contacts_on = ["base_link"]
        self_collisions = 1 
        

    class domain_rand( LeggedRobotCfg.domain_rand):
        randomize_base_mass = True
        added_mass_range = [-8., 8.]

        randomize_link_mass = True
        added_link_mass_range = [0.9, 1.1]
  
    class rewards( LeggedRobotCfg.rewards ):
        base_height_target = 0.5
        max_contact_force = 500.
        only_positive_rewards = True
        class scales( LeggedRobotCfg.rewards.scales ):
            pass
    
    # 归一化函数
    class normalization( LeggedRobotCfg.normalization ):
        class obs_scales:
            lin_vel = [0.67, 3.33, 20.0]
            ang_vel = [1.25, 1.25, 1.43]
            dof_pos = 2.0
            dof_vel = [0.125, 0.4]
            command = [1.0, 2.0]
        clip_observations = 100.
        clip_actions = 50.

    class noise:
        add_noise = True
        noise_level = 1.0 # scales other values
        class noise_scales:
            quat = 0.01
            dof_pos = 0.02
            dof_vel = 0.5
            lin_vel = 0.05
            ang_vel = 0.05
            gravity = 0.05
            height_measurements = 0.1

    class rewards:
        class scales:
            termination = -0.0
            tracking_lin_vel = 8.0
            tracking_ang_vel = 3.5
            lin_vel_z = -0.5
            ang_vel_xy = -0.2
            torques = -0.0008
            dof_acc = -0.01  # -2.5e-5
            action_rate = -0.2 

        only_positive_rewards = True # if true negative total rewards are clipped at zero (avoids early termination problems)
        tracking_lin_vel_sigma = 0.25 # tracking reward = exp(-error^2/sigma)
        tracking_ang_vel_sigma = 0.1
        


class RotunbotRoughCfgPPO(LeggedRobotCfgPPO):
    seed = 1
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.2    #1.0
        actor_hidden_dims = [256, 128, 64]
        critic_hidden_dims = [256, 128, 64]
        activation = 'elu' # can be elu, relu, selu, crelu, lrelu, tanh, sigmoid
        
    class algorithm(LeggedRobotCfgPPO.algorithm):
        entropy_coef = 0.01
        num_mini_batches = 4  # mini batch size = num_envs*nsteps / nminibatches

    class runner(LeggedRobotCfgPPO.runner):
        run_name = ''
        experiment_name = 'rotunbot'
        # num_steps_per_env = 200
        max_iterations = 800  # number of policy updates
        
