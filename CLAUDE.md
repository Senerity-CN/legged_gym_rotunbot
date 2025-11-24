# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository provides environments used to train legged robots (like ANYmal and custom robots) to walk on rough terrain using NVIDIA's Isaac Gym. It includes components needed for sim-to-real transfer such as actuator networks, friction & mass randomization, noisy observations, and random pushes during training.

**Important Announcement**: With the shift from Isaac Gym to Isaac Sim at NVIDIA, this repository has migrated all environments to Isaac Lab. This repository will receive limited updates and support. Users are encouraged to migrate to Isaac Lab for new applications.

## Code Structure

1. Each environment is defined by an env file (`legged_robot.py`) and a config file (`legged_robot_config.py`). The config file contains two classes: one containing all environment parameters (`LeggedRobotCfg`) and one for training parameters (`LeggedRobotCfgPPO`).
2. Both env and config classes use inheritance.
3. Each non-zero reward scale specified in `cfg` adds a function with a corresponding name to the list of elements which will be summed to get the total reward.
4. Tasks must be registered using `task_registry.register(name, EnvClass, EnvConfig, TrainConfig)`. This is done in `envs/__init__.py`.

## Common Development Commands

### Installation
1. Create a new python virtual env with python 3.6, 3.7 or 3.8 (3.8 recommended)
2. Install pytorch 1.10 with cuda-11.3:
   - `pip3 install torch==1.10.0+cu113 torchvision==0.11.1+cu113 torchaudio==0.10.0+cu113 -f https://download.pytorch.org/whl/cu113/torch_stable.html`
3. Install Isaac Gym
   - Download and install Isaac Gym Preview 3 (Preview 2 will not work!) from https://developer.nvidia.com/isaac-gym
   - `cd isaacgym/python && pip install -e .`
   - Try running an example `cd examples && python 1080_balls_of_solitude.py`
   - For troubleshooting check docs `isaacgym/docs/index.html`)
4. Install rsl_rl (PPO implementation)
   - Clone https://github.com/leggedrobotics/rsl_rl
   - `cd rsl_rl && git checkout v1.0.2 && pip install -e .` 
5. Install legged_gym
   - Clone this repository
   - `cd legged_gym && pip install -e .`

### Training
```python legged_gym/scripts/train.py --task=anymal_c_flat```
- To run on CPU add following arguments: `--sim_device=cpu`, `--rl_device=cpu` (sim on CPU and rl on GPU is possible).
- To run headless (no rendering) add `--headless`.
- **Important**: To improve performance, once the training starts press `v` to stop the rendering. You can then enable it later to check the progress.
- The trained policy is saved in `issacgym_anymal/logs/<experiment_name>/<date_time>_<run_name>/model_<iteration>.pt`.

### Playing a Trained Policy
```python legged_gym/scripts/play.py --task=anymal_c_flat```
- By default, the loaded policy is the last model of the last run of the experiment folder.

## Key Components

### Task Registry
Located in `legged_gym/utils/task_registry.py`, this manages all registered environments and their configurations.

### Base Environment
- `legged_gym/envs/base/legged_robot.py` - Base environment class
- `legged_gym/envs/base/legged_robot_config.py` - Base configuration class

### Custom Robots
The repository includes implementations for several robots:
- ANYmal C (in `legged_gym/envs/anymal_c/`)
- Custom spherical robot "Rotunbot" (in `legged_gym/envs/rotunbot/`)

### Scripts
- `legged_gym/scripts/train.py` - Training script
- `legged_gym/scripts/play.py` - Policy playback script

## Architecture Overview

The system follows a modular architecture:
1. **Environment Classes**: Define the simulation environment and robot behavior
2. **Configuration Classes**: Define environment parameters and training hyperparameters
3. **Task Registry**: Manages environment registration and instantiation
4. **Training/Playback Scripts**: Entry points for training and evaluating policies
5. **Reward Functions**: Modular reward components that can be enabled/disabled via configuration

Custom robots like Rotunbot extend the base `LeggedRobot` class and override specific methods for:
- Observation computation
- Torque computation
- Command resampling
- Custom reward functions