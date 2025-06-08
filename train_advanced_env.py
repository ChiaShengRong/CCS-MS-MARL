#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用PPO算法训练高级多船环境的示例脚本
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import gymnasium as gym
import os
import argparse
from datetime import datetime
import time
import json
import matplotlib
# Set matplotlib to use English fonts
matplotlib.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Lucida Grande', 'Verdana']
matplotlib.rcParams['axes.unicode_minus'] = False  # Ensure minus sign displays correctly
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
import cv2
import pandas as pd

# 确保必要的目录存在
os.makedirs("data", exist_ok=True)
os.makedirs("video", exist_ok=True)
os.makedirs("model", exist_ok=True)

from envs import AdvancedMultiShipEnv
# 导入新增的经验回放缓冲区类
from envs.components.experience_buffer import ExperienceBuffer

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 超参数
class Args:
    def __init__(self):
        self.seed = 50
        self.num_steps = 2048      # 每轮收集的步数
        self.num_envs = 4         # 并行环境数量
        self.epochs = 10           # 每批次的训练周期数
        self.batch_size = 64       # 批次大小
        self.lr = 3e-4             # 学习率
        self.gamma = 0.99          # 折扣因子
        self.gae_lambda = 0.95     # GAE参数
        self.clip_coef = 0.2       # PPO裁剪系数
        self.value_coef = 0.5      # 价值损失系数
        self.entropy_coef = 0.01   # 熵损失系数
        self.max_grad_norm = 0.5   # 梯度裁剪
        self.target_kl = 0.02      # 目标KL散度
        self.num_updates = 500     # 训练轮次

        # 环境参数
        self.num_ships = 3         # 船只数量
        self.num_obstacles = 5     # 障碍物数量
        self.enable_events = True  # 是否启用环境事件
        self.max_steps = 500       # 每轮最大步数
        self.randomness_level = 1.0  # 障碍物和目标的随机性级别
        
        # 新增参数：地图尺寸和船只半径
        self.map_size = 100        # 地图边长（扩大地图）
        self.ship_radius = 0.5     # 船只半径（缩小船只）

        # 船只速度控制
        self.use_fixed_speed = True  # 是否使用固定速度（不使用速度相关动作）
        self.fixed_speed = 2.0       # 固定的船只速度值

        # 数据保存
        self.save_data = True                 # 是否保存训练数据
        self.data_dir = "data"                # 数据保存目录
        self.save_interval = 10               # 模型保存间隔
        
        # 视频录制
        self.save_video = True                # 是否保存视频
        self.video_dir = "video"              # 视频保存目录
        self.video_interval = 10              # 视频保存间隔（每N次更新保存一次）
        
        # 奖励系统参数
        # 基础奖励参数
        self.target_reward = 15.0             # 接近目标奖励
        self.obstacle_penalty = 10.0          # 障碍物碰撞惩罚
        self.boundary_penalty = 5.0           # 边界接近惩罚
        self.formation_reward_weight = 0.5    # 编队奖励权重
        self.encirclement_reward_weight = 2.0 # 包围奖励权重
        
        # 进阶奖励参数
        self.progress_reward_scale = 0.5      # 进度奖励比例
        self.cooperation_reward_scale = 0.8   # 协作奖励比例
        self.leadership_reward_scale = 0.3    # 领导-跟随者奖励比例
        self.prediction_reward_scale = 1.0    # 预测性包围奖励比例
        self.gap_penalty_scale = 0.7          # 包围缺口惩罚比例
        
        # 调整参数
        self.adaptive_reward_scale = True     # 是否使用自适应奖励权重
        self.reward_normalization = True      # 是否对奖励进行标准化
        
        # 情景分支奖励参数
        self.scenario_reward_scale = 1.0      # 情景分支奖励比例
        
        # 阶段性奖励参数
        self.phase_reward_scale = 0.8         # 阶段性奖励比例
        
        # 基于潜在场的奖励参数
        self.potential_field_scale = 1.2      # 潜在场奖励比例
        self.repulsion_range = 5.0            # 斥力感知范围
        self.max_repulsion = 8.0              # 最大斥力值
        
        # 新增参数：自适应学习与反馈
        self.adaptive_feedback_enabled = True  # 是否启用自适应反馈
        self.sensor_weight = 0.5              # 传感器数据权重
        self.risk_sensitivity = 1.0           # 风险敏感度
        self.feedback_window = 100            # 反馈窗口大小
        
        # 新增参数：经验回放与奖励再构造
        self.use_experience_replay = True     # 是否使用经验回放
        self.experience_capacity = 100000     # 经验缓冲区容量
        self.critical_threshold = 0.2         # 危险状态阈值
        self.correction_factor = 0.5          # 奖励修正系数
        self.replay_batch_size = 128          # 回放批次大小
        self.replay_frequency = 4             # 每收集N步数据执行一次回放
        self.min_replay_samples = 1000        # 开始回放的最小样本数
        self.use_priority_replay = True       # 是否使用优先级回放

# 定义PPO网络
class PPONetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, fixed_speed=False):
        super(PPONetwork, self).__init__()
        
        # 固定速度模式下，只输出角速度一个动作
        self.fixed_speed = fixed_speed
        # 在固定速度模式下，我们只需要输出角速度（一个维度）
        self.actual_action_dim = 1 if fixed_speed else action_dim
        
        # 共享特征提取层
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU()
        )
        
        # 策略网络（均值和标准差）
        self.actor_mean = nn.Linear(128, self.actual_action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(self.actual_action_dim))
        
        # 价值网络
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        print(f"PPONetwork initialized: observation dim={obs_dim}, action dim={action_dim}, actual action output dim={self.actual_action_dim}")
        
    def forward(self, x):
        x = self.shared(x)
        
        # 策略
        mean = self.actor_mean(x)
        std = torch.exp(self.actor_logstd)
        
        # 价值
        value = self.critic(x)
        
        return mean, std, value
    
    def get_action(self, x, deterministic=False):
        mean, std, value = self(x)
        
        if deterministic:
            action_raw = mean
        else:
            dist = Normal(mean, std)
            action_raw = dist.sample()
            
        # 计算日志概率
        if not deterministic:
            dist = Normal(mean, std)
            log_prob = dist.log_prob(action_raw).sum(dim=-1)
        else:
            log_prob = None
            
        # 如果是固定速度模式，将角速度作为唯一输出
        if self.fixed_speed:
            if len(action_raw.shape) > 1:
                # 批量模式：角速度是唯一动作，需要为加速度添加一个0值
                # action_raw包含角速度（第1维）
                # 我们在前面添加一个0值作为加速度占位符（第0维），因为船只使用固定速度
                zeros = torch.zeros(action_raw.shape[0], 1, device=action_raw.device)
                action = torch.cat([zeros, action_raw], dim=1)  # [0, 角速度]
            else:
                # 单样本模式
                action = torch.cat([torch.zeros(1, device=action_raw.device), action_raw])
        else:
            action = action_raw
            
        return action, log_prob, value
    
    def evaluate_actions(self, x, actions):
        mean, std, value = self(x)
        
        # 如果是固定速度模式，只评估角速度部分
        if self.fixed_speed:
            # 在固定速度模式下，actions的形状是 [batch_size, 2]
            # 其中第一维是加速度（fixed_speed模式下被忽略），第二维是角速度
            # 我们只取角速度部分进行评估（第1列）
            eval_actions = actions[:, 1:]  # 只取角速度部分
        else:
            eval_actions = actions
            
        dist = Normal(mean, std)
        log_probs = dist.log_prob(eval_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1).mean()
        
        return log_probs, value.squeeze(-1), entropy

def make_env(args, seed, idx):
    """创建环境实例"""
    def _init():
        # 固定随机种子
        np.random.seed(seed + idx)
        torch.manual_seed(seed + idx)
        
        # 创建奖励系统配置
        reward_config = {
            # 基础奖励参数
            "target_reward": args.target_reward,
            "obstacle_penalty": args.obstacle_penalty,
            "boundary_penalty": args.boundary_penalty,
            "formation_reward_weight": args.formation_reward_weight,
            "encirclement_reward_weight": args.encirclement_reward_weight,
            
            # 进阶奖励参数
            "progress_reward_scale": args.progress_reward_scale,
            "cooperation_reward_scale": args.cooperation_reward_scale,
            "leadership_reward_scale": args.leadership_reward_scale,
            "prediction_reward_scale": args.prediction_reward_scale,
            "gap_penalty_scale": args.gap_penalty_scale,
            
            # 调整参数
            "adaptive_reward_scale": args.adaptive_reward_scale,
            "reward_normalization": args.reward_normalization,
            
            # 情景分支奖励参数
            "scenario_reward_scale": args.scenario_reward_scale,
            
            # 阶段性奖励参数
            "phase_reward_scale": args.phase_reward_scale,
            
            # 基于潜在场的奖励参数
            "potential_field_scale": args.potential_field_scale,
            "repulsion_range": args.repulsion_range,
            "max_repulsion": args.max_repulsion,
            
            # 新增自适应学习与反馈参数
            "adaptive_feedback_enabled": args.adaptive_feedback_enabled,
            "sensor_weight": args.sensor_weight,
            "risk_sensitivity": args.risk_sensitivity,
            "feedback_window": args.feedback_window
        }
        
        # 如果使用固定速度，创建自定义船只配置（使用随机位置）
        if args.use_fixed_speed:
            ship_configs = []
            for i in range(args.num_ships):
                # 使用随机位置
                ship_x = np.random.uniform(args.ship_radius, args.map_size - args.ship_radius)
                ship_y = np.random.uniform(args.ship_radius, args.map_size - args.ship_radius)
                
                ship_config = {
                    "x": ship_x,
                    "y": ship_y,
                    "radius": args.ship_radius,
                    "max_speed": args.fixed_speed,
                    "fixed_speed": args.fixed_speed,
                    "max_angular_vel": 1.0,
                    "ship_id": i,
                    "role": "leader" if i == 0 else "follower"
                }
                ship_configs.append(ship_config)
            
            env = AdvancedMultiShipEnv(
                ship_configs=ship_configs,
                num_obstacles=args.num_obstacles,
                num_targets=1,
                max_steps=args.max_steps,
                enable_events=args.enable_events,
                event_frequency=0.005 if args.enable_events else 0.0,
                randomness_level=args.randomness_level,
                seed=seed + idx,
                num_ships=args.num_ships,
                world_size=args.map_size,
                reward_config=reward_config
            )
            
            # 固定初始朝向（可选：保留或取消）
            for i, ship in enumerate(env.ships):
                angle = i * 2 * np.pi / args.num_ships
                ship.orientation = angle
        else:
            env = AdvancedMultiShipEnv(
                num_ships=args.num_ships,
                num_obstacles=args.num_obstacles,
                num_targets=1,
                max_steps=args.max_steps,
                enable_events=args.enable_events,
                event_frequency=0.005 if args.enable_events else 0.0,
                randomness_level=args.randomness_level,
                seed=seed + idx,
                world_size=args.map_size,
                reward_config=reward_config
            )
            for i, ship in enumerate(env.ships):
                angle = i * 2 * np.pi / args.num_ships
                ship.orientation = angle
        
        env.reset()
        
        for ship in env.ships:
            valid = False
            while not valid:
                new_x = np.random.uniform(args.ship_radius, args.map_size - args.ship_radius)
                new_y = np.random.uniform(args.ship_radius, args.map_size - args.ship_radius)
                valid = True
                for obs in env.obstacles:
                    distance = np.sqrt((new_x - obs.x) ** 2 + (new_y - obs.y) ** 2)
                    if distance < (obs.radius + args.ship_radius):
                        valid = False
                        break
            ship.x = new_x
            ship.y = new_y
            # 同时更新船只半径
            ship.radius = args.ship_radius
        
        return env
    return _init

def collect_rollouts(envs, agent, args):
    """收集轨迹"""
    # 存储轨迹数据
    obs_shape = envs[0].observation_space.shape
    action_dim = envs[0].action_space.shape[1]  # 每艘船的动作维度
    num_ships = args.num_ships  # 使用args中的num_ships而不是硬编码值
    
    # 输出环境观察空间信息，用于调试
    print(f"Environment observation space shape: {obs_shape}")
    
    # 检查所有环境的观察空间维度是否一致
    is_consistent = True
    for i, env in enumerate(envs):
        if env.observation_space.shape != obs_shape:
            print(f"Warning: Environment {i} observation space shape {env.observation_space.shape} does not match environment 0 observation space shape {obs_shape}")
            is_consistent = False
    
    if not is_consistent:
        print("Recreating environments to ensure consistent observation spaces...")
        # 先关闭现有环境
        for env in envs:
            env.close()
        
        # 使用相同的参数和障碍物/目标配置重新创建环境
        print("Recreating environments with same seed and parameters...")
        make_env_fn = make_env(args, args.seed, 0)
        template_env = make_env_fn()
        template_obs_shape = template_env.observation_space.shape
        
        # 基于模板环境的设置复制创建其他环境
        envs = [template_env]
        for i in range(1, args.num_envs):
            clone_env = make_env(args, args.seed, i)()
            if clone_env.observation_space.shape != template_obs_shape:
                print(f"Warning: Cloned environment {i} observation space still does not match, attempting to fix...")
                # 强制匹配观察空间形状
                clone_env.observation_space = template_env.observation_space
            envs.append(clone_env)
        
        # 更新观察空间形状
        obs_shape = template_obs_shape
        print(f"Recreated environment observation space shape: {obs_shape}")
    
    # 初始化存储
    obs = torch.zeros((args.num_steps, args.num_envs, num_ships, obs_shape[1])).to(device)
    actions = torch.zeros((args.num_steps, args.num_envs, num_ships, action_dim)).to(device)
    rewards = torch.zeros((args.num_steps, args.num_envs, num_ships)).to(device)
    dones = torch.zeros((args.num_steps, args.num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.num_envs, num_ships)).to(device)
    log_probs = torch.zeros((args.num_steps, args.num_envs, num_ships)).to(device)
    
    # 获取初始观察
    next_obs = [env.reset() for env in envs]
    
    # 验证观察的形状与预期一致
    for i, o in enumerate(next_obs):
        if o.shape[0] != num_ships:
            print(f"Warning: Environment {i} returned ship count {o.shape[0]} does not match expected {num_ships}")
        
        # 检查观察维度
        if o.shape[1] != obs_shape[1]:
            print(f"Warning: Environment {i} observation dimension {o.shape[1]} does not match expected {obs_shape[1]}")
            # 如果维度不匹配，我们需要调整
            # 可能的方法：裁剪到最小维度，或填充到最大维度
            if o.shape[1] < obs_shape[1]:
                # 填充到匹配维度
                padding = np.zeros((o.shape[0], obs_shape[1] - o.shape[1]))
                next_obs[i] = np.concatenate([o, padding], axis=1)
                print(f"   Adjusted dimension: {next_obs[i].shape}")
            else:
                # 裁剪到匹配维度
                next_obs[i] = o[:, :obs_shape[1]]
                print(f"   Adjusted dimension: {next_obs[i].shape}")
    
    next_obs = [torch.tensor(o, dtype=torch.float32).to(device) for o in next_obs]
    next_done = torch.zeros(args.num_envs).to(device)
    
    # 收集轨迹
    for step in range(args.num_steps):
        obs[step] = torch.stack(next_obs)
        dones[step] = next_done
        
        with torch.no_grad():
            # 对每艘船单独选择动作
            step_actions = []
            step_values = []
            step_log_probs = []
            
            for ship_idx in range(num_ships):
                ship_obs = torch.stack([o[ship_idx] for o in next_obs])
                ship_action, ship_log_prob, ship_value = agent.get_action(ship_obs)
                step_actions.append(ship_action)
                step_log_probs.append(ship_log_prob)
                step_values.append(ship_value.flatten())
            
            # 整合所有船只的动作
            step_actions = torch.stack(step_actions, dim=1)  # [num_envs, num_ships, action_dim]
            step_log_probs = torch.stack(step_log_probs, dim=1)  # [num_envs, num_ships]
            step_values = torch.stack(step_values, dim=1)  # [num_envs, num_ships]
            
        actions[step] = step_actions
        log_probs[step] = step_log_probs
        values[step] = step_values
        
        # 执行动作
        actions_array = step_actions.cpu().numpy()
        
        for i, env in enumerate(envs):
            env_actions = actions_array[i]
            next_obs_step, step_rewards, step_done, step_info = env.step(env_actions)
            
            # 更新观察、奖励和完成状态
            next_obs[i] = torch.tensor(next_obs_step, dtype=torch.float32).to(device)
            rewards[step, i] = torch.tensor(step_rewards, dtype=torch.float32)
            next_done[i] = torch.tensor(step_done, dtype=torch.float32)
        
        # 更新done标记
        dones[step] = next_done
        
        # 添加到经验回放缓冲区（如果启用）
        if args.use_experience_replay:
            for ship_idx in range(num_ships):
                # 提取单个船只的经验数据
                ship_state = obs[ship_idx]
                ship_action = actions_array[ship_idx]
                ship_reward = rewards[step, ship_idx]
                ship_next_state = next_obs[ship_idx]
                ship_done = done
                
                # 提取额外信息，用于风险分析
                ship_info = {}
                if "reward_info" in step_info:
                    reward_components = step_info.get("reward_components", {})
                    if ship_idx in reward_components:
                        ship_reward_info = reward_components[ship_idx]
                        
                        # 检测是否有危险状态指标
                        collision_detected = ship_reward_info.get("obstacle", 0) < -1.0
                        boundary_collision = ship_reward_info.get("boundary", 0) < -1.0
                        high_repulsion = ship_reward_info.get("potential_field", 0) < -5.0
                        
                        ship_info["collision"] = collision_detected
                        ship_info["boundary_collision"] = boundary_collision
                        ship_info["high_repulsion"] = high_repulsion
                
                # 提取船只与障碍物的距离
                if hasattr(env, "ships") and hasattr(env, "obstacles"):
                    ship_entity = env.ships[ship_idx]
                    obstacle_distances = []
                    for obs_entity in env.obstacles:
                        dist = ship_entity.distance_to(obs_entity) - (ship_entity.radius + obs_entity.radius)
                        obstacle_distances.append(dist)
                    ship_info["obstacle_distances"] = obstacle_distances
                
                # 添加到缓冲区
                experience_buffer.add(
                    ship_state, 
                    ship_action, 
                    ship_reward, 
                    ship_next_state, 
                    ship_done, 
                    ship_info
                )
                
            # 更新回放步数计数
            replay_steps += 1
            
            # 如果达到回放频率，执行经验回放训练
            if replay_steps % args.replay_frequency == 0 and len(experience_buffer.buffer) >= args.min_replay_samples:
                # 获取回放批次
                replay_states, replay_actions, replay_rewards, replay_next_states, replay_dones, replay_infos = \
                    experience_buffer.sample(args.replay_batch_size, use_priority=args.use_priority_replay)
                
                # 转换为张量
                replay_states_tensor = torch.tensor(np.array(replay_states), dtype=torch.float32).to(device)
                replay_actions_tensor = torch.tensor(np.array(replay_actions), dtype=torch.float32).to(device)
                replay_rewards_tensor = torch.tensor(np.array(replay_rewards), dtype=torch.float32).to(device)
                replay_next_states_tensor = torch.tensor(np.array(replay_next_states), dtype=torch.float32).to(device)
                replay_dones_tensor = torch.tensor(np.array(replay_dones), dtype=torch.float32).to(device)
                
                # 处理维度，确保适应模型
                if replay_states_tensor.shape[1] != obs_dim:
                    if replay_states_tensor.shape[1] > obs_dim:
                        replay_states_tensor = replay_states_tensor[:, :obs_dim]
                    else:
                        padding = torch.zeros((replay_states_tensor.shape[0], obs_dim - replay_states_tensor.shape[1]), 
                                            device=replay_states_tensor.device)
                        replay_states_tensor = torch.cat([replay_states_tensor, padding], dim=1)
                
                if replay_next_states_tensor.shape[1] != obs_dim:
                    if replay_next_states_tensor.shape[1] > obs_dim:
                        replay_next_states_tensor = replay_next_states_tensor[:, :obs_dim]
                    else:
                        padding = torch.zeros((replay_next_states_tensor.shape[0], obs_dim - replay_next_states_tensor.shape[1]), 
                                            device=replay_next_states_tensor.device)
                        replay_next_states_tensor = torch.cat([replay_next_states_tensor, padding], dim=1)
                
                # 计算当前动作的价值和日志概率
                with torch.no_grad():
                    _, _, replay_values = agent.get_action(replay_states_tensor)
                    replay_values = replay_values.squeeze(-1)
                    
                    # 计算目标值（使用标准TD更新）
                    _, _, next_values = agent.get_action(replay_next_states_tensor)
                    next_values = next_values.squeeze(-1)
                    
                    replay_targets = replay_rewards_tensor + args.gamma * next_values * (1 - replay_dones_tensor)
                    replay_advantages = replay_targets - replay_values
                
                # 执行一次PPO更新
                for _ in range(1):  # 可以根据需要调整更新次数
                    # 评估动作
                    replay_log_probs, replay_new_values, _ = agent.evaluate_actions(replay_states_tensor, replay_actions_tensor)
                    
                    # 计算价值损失（MSE）
                    value_loss = ((replay_new_values - replay_targets) ** 2).mean()
                    
                    # 优化
                    optimizer.zero_grad()
                    value_loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                
                # 记录奖励修正统计
                training_data['replay_corrections'].append(experience_buffer.reward_corrections)
                
                # print(f"经验回放训练: 已处理 {len(experience_buffer.buffer)}/{args.experience_capacity} 样本, "
                #       f"修正奖励: {experience_buffer.reward_corrections}")
        
        # 更新观察
        obs = next_obs
        
        # 更新总步数
        total_steps += 1
    
    # 计算GAE和回报
    next_values = []
    for ship_idx in range(num_ships):
        ship_obs = torch.stack([o[ship_idx] for o in next_obs])
        _, _, ship_value = agent.get_action(ship_obs)
        next_values.append(ship_value.flatten())
    next_values = torch.stack(next_values, dim=1)  # [num_envs, num_ships]
    
    advantages = torch.zeros_like(rewards)
    returns = torch.zeros_like(rewards)
    
    for ship_idx in range(num_ships):
        ship_advantages = torch.zeros((args.num_steps, args.num_envs)).to(device)
        ship_returns = torch.zeros((args.num_steps, args.num_envs)).to(device)
        
        last_gae_lam = 0
        for t in reversed(range(args.num_steps)):
            if t == args.num_steps - 1:
                next_value = next_values[:, ship_idx]
                next_non_terminal = 1.0 - next_done
            else:
                next_value = values[t+1, :, ship_idx]
                next_non_terminal = 1.0 - dones[t+1]
                
            delta = rewards[t, :, ship_idx] + args.gamma * next_value * next_non_terminal - values[t, :, ship_idx]
            last_gae_lam = delta + args.gamma * args.gae_lambda * next_non_terminal * last_gae_lam
            ship_advantages[t] = last_gae_lam
            
        ship_returns = ship_advantages + values[:, :, ship_idx]
        advantages[:, :, ship_idx] = ship_advantages
        returns[:, :, ship_idx] = ship_returns
    
    # 准备训练数据
    batch_obs = obs.reshape((-1, num_ships, obs_shape[1]))
    batch_actions = actions.reshape((-1, num_ships, action_dim))
    batch_log_probs = log_probs.reshape((-1, num_ships))
    batch_returns = returns.reshape((-1, num_ships))
    batch_advantages = advantages.reshape((-1, num_ships))
    batch_values = values.reshape((-1, num_ships))
    
    return batch_obs, batch_actions, batch_log_probs, batch_returns, batch_advantages, batch_values

def train_ppo_simple(args):
    """简化版PPO训练循环，每次只针对一个船只进行训练"""
    # 创建必要的目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"model/advanced_env_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)
    
    if args.save_data:
        data_dir = os.path.join(args.data_dir, f"data_{timestamp}")
        os.makedirs(data_dir, exist_ok=True)
        
    if args.save_video:
        video_dir = os.path.join(args.video_dir, f"video_{timestamp}")
        os.makedirs(video_dir, exist_ok=True)
    
    # 输出训练配置信息
    print(f"\nStarting PPO agent training:")
    print(f"Ship count: {args.num_ships}")
    print(f"Use fixed speed: {args.use_fixed_speed}")
    if args.use_fixed_speed:
        print(f"Fixed speed value: {args.fixed_speed}")
    print(f"Obstacle count: {args.num_obstacles}")
    print(f"Update count: {args.num_updates}")
    print(f"Each update step count: {args.num_steps}")
    print(f"Parallel environment count: {args.num_envs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    
    # 输出自适应学习与经验回放配置
    print(f"\n自适应学习与反馈配置:")
    print(f"自适应反馈启用: {args.adaptive_feedback_enabled}")
    print(f"风险敏感度: {args.risk_sensitivity}")
    
    print(f"\n经验回放与奖励再构造配置:")
    print(f"经验回放启用: {args.use_experience_replay}")
    if args.use_experience_replay:
        print(f"缓冲区容量: {args.experience_capacity}")
        print(f"回放批次大小: {args.replay_batch_size}")
        print(f"回放频率: 每{args.replay_frequency}步")
        print(f"优先级回放: {args.use_priority_replay}\n")
    
    # 创建环境
    print("Creating training environment...")
    env = make_env(args, args.seed, 0)()
    
    # 获取观察和动作维度
    obs_shape = env.observation_space.shape
    action_dim = env.action_space.shape[1]  # 每艘船的动作维度
    obs_dim = obs_shape[1]  # 每艘船的观察维度
    num_ships = args.num_ships
    
    print(f"Environment observation space shape: {obs_shape}")
    
    # 计算期望的观察空间维度（用于检查）
    own_state_dim = 8
    target_info_dim = 6 * env.num_targets
    other_ships_dim = 9 * (env.num_ships - 1)
    obstacles_dim = 6 * env.num_obstacles
    events_dim = 7  # len(EventType)
    expected_obs_dim = own_state_dim + target_info_dim + other_ships_dim + obstacles_dim + events_dim
    
    print(f"Calculated expected observation dimension: {expected_obs_dim}")
    print(f"Actual observation dimension: {obs_dim}")
    
    if obs_dim != expected_obs_dim:
        print(f"Warning: Observation space dimension mismatch! Expected {expected_obs_dim}, Actual {obs_dim}")
        print(f"This could be due to random settings causing obstacle or event count changes")
    
    # 创建PPO网络
    agent = PPONetwork(obs_dim, action_dim, fixed_speed=args.use_fixed_speed).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.lr)
    
    # 创建视频录制器
    if args.save_video:
        video_recorder = VideoRecorder(env.world_size, video_dir)
    
    # 初始化经验回放缓冲区（如果启用）
    experience_buffer = None
    replay_steps = 0  # 初始化回放步数计数器
    if args.use_experience_replay:
        experience_buffer = ExperienceBuffer(
            capacity=args.experience_capacity,
            critical_threshold=args.critical_threshold,
            correction_factor=args.correction_factor,
            priority_alpha=0.6,  # 优先级采样的指数
            min_samples_for_analysis=args.min_replay_samples
        )
        print(f"Experience replay buffer initialized with capacity: {args.experience_capacity}")
    
    # 初始化数据记录
    training_data = {
        'update': [],
        'total_steps': [],
        'avg_reward': [],
        'avg_value_loss': [],
        'avg_policy_loss': [],
        'avg_entropy': [],
        'avg_clip_fraction': [],
        'avg_formation_quality': [],
        'avg_encirclement_quality': [],
        'time_elapsed': [],
        'replay_corrections': [],  # 新增：记录奖励修正次数
        'risk_assessment': []      # 新增：记录风险评估
    }
    
    # 训练循环
    total_steps = 0
    start_time = time.time()
    best_reward = float('-inf')
    
    for update in range(1, args.num_updates + 1):
        update_start_time = time.time()
        
        # 存储所有船只的数据
        all_obs = []
        all_actions = []
        all_log_probs = []
        all_rewards = []
        all_dones = []
        all_values = []
        
        # 收集轨迹
        obs = env.reset()
        done = False
        
        for step in range(args.num_steps):
            if done:
                obs = env.reset()
                done = False
            
            # 转换观察为张量
            obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
            
            # 检查观察维度，如果不匹配，调整适应当前模型
            if obs_tensor.shape[1] != obs_dim:
                print(f"Step {step}: Observation dimension changed from {obs_dim} to {obs_tensor.shape[1]}")
                if obs_tensor.shape[1] > obs_dim:
                    # 截断多余的维度
                    obs_tensor = obs_tensor[:, :obs_dim]
                    print(f"   Adjusted: Truncated to {obs_dim} dimensions")
                else:
                    # 填充缺失的维度
                    padding = torch.zeros((obs_tensor.shape[0], obs_dim - obs_tensor.shape[1]), 
                                          device=obs_tensor.device)
                    obs_tensor = torch.cat([obs_tensor, padding], dim=1)
                    print(f"   Adjusted: Filled to {obs_dim} dimensions")
            
            # 存储观察
            all_obs.append(obs_tensor)
            
            # 获取所有船只的动作
            actions = []
            log_probs = []
            values = []
            
            with torch.no_grad():
                for ship_idx in range(num_ships):
                    ship_obs = obs_tensor[ship_idx].unsqueeze(0)
                    # 确保输入维度与模型匹配
                    if ship_obs.shape[1] != obs_dim:
                        if ship_obs.shape[1] > obs_dim:
                            ship_obs = ship_obs[:, :obs_dim]
                        else:
                            padding = torch.zeros((1, obs_dim - ship_obs.shape[1]), device=ship_obs.device)
                            ship_obs = torch.cat([ship_obs, padding], dim=1)
                    
                    ship_action, ship_log_prob, ship_value = agent.get_action(ship_obs)
                    actions.append(ship_action.squeeze(0).cpu().numpy())
                    log_probs.append(ship_log_prob)
                    values.append(ship_value.squeeze(-1))
            
            # 存储动作、日志概率和价值
            all_actions.append(actions)
            all_log_probs.append(log_probs)
            all_values.append(values)
            
            # 执行动作
            actions_array = np.array(actions)
            next_obs, rewards, done, info = env.step(actions_array)
            
            # 存储奖励和完成状态
            all_rewards.append(rewards)
            all_dones.append(done)
            
            # 添加到经验回放缓冲区（如果启用）
            if args.use_experience_replay:
                for ship_idx in range(num_ships):
                    # 提取单个船只的经验数据
                    ship_state = obs[ship_idx]
                    ship_action = actions_array[ship_idx]
                    ship_reward = rewards[ship_idx]
                    ship_next_state = next_obs[ship_idx]
                    ship_done = done
                    
                    # 提取额外信息，用于风险分析
                    ship_info = {}
                    if "reward_info" in info:
                        reward_components = info.get("reward_components", {})
                        if ship_idx in reward_components:
                            ship_reward_info = reward_components[ship_idx]
                            
                            # 检测是否有危险状态指标
                            collision_detected = ship_reward_info.get("obstacle", 0) < -1.0
                            boundary_collision = ship_reward_info.get("boundary", 0) < -1.0
                            high_repulsion = ship_reward_info.get("potential_field", 0) < -5.0
                            
                            ship_info["collision"] = collision_detected
                            ship_info["boundary_collision"] = boundary_collision
                            ship_info["high_repulsion"] = high_repulsion
                    
                    # 提取船只与障碍物的距离
                    if hasattr(env, "ships") and hasattr(env, "obstacles"):
                        ship_entity = env.ships[ship_idx]
                        obstacle_distances = []
                        for obs_entity in env.obstacles:
                            dist = ship_entity.distance_to(obs_entity) - (ship_entity.radius + obs_entity.radius)
                            obstacle_distances.append(dist)
                        ship_info["obstacle_distances"] = obstacle_distances
                    
                    # 添加到缓冲区
                    experience_buffer.add(
                        ship_state, 
                        ship_action, 
                        ship_reward, 
                        ship_next_state, 
                        ship_done, 
                        ship_info
                    )
                    
                # 更新回放步数计数
                replay_steps += 1
                
                # 如果达到回放频率，执行经验回放训练
                if replay_steps % args.replay_frequency == 0 and len(experience_buffer.buffer) >= args.min_replay_samples:
                    # 获取回放批次
                    replay_states, replay_actions, replay_rewards, replay_next_states, replay_dones, replay_infos = \
                        experience_buffer.sample(args.replay_batch_size, use_priority=args.use_priority_replay)
                    
                    # 转换为张量
                    replay_states_tensor = torch.tensor(np.array(replay_states), dtype=torch.float32).to(device)
                    replay_actions_tensor = torch.tensor(np.array(replay_actions), dtype=torch.float32).to(device)
                    replay_rewards_tensor = torch.tensor(np.array(replay_rewards), dtype=torch.float32).to(device)
                    replay_next_states_tensor = torch.tensor(np.array(replay_next_states), dtype=torch.float32).to(device)
                    replay_dones_tensor = torch.tensor(np.array(replay_dones), dtype=torch.float32).to(device)
                    
                    # 处理维度，确保适应模型
                    if replay_states_tensor.shape[1] != obs_dim:
                        if replay_states_tensor.shape[1] > obs_dim:
                            replay_states_tensor = replay_states_tensor[:, :obs_dim]
                        else:
                            padding = torch.zeros((replay_states_tensor.shape[0], obs_dim - replay_states_tensor.shape[1]), 
                                                device=replay_states_tensor.device)
                            replay_states_tensor = torch.cat([replay_states_tensor, padding], dim=1)
                    
                    if replay_next_states_tensor.shape[1] != obs_dim:
                        if replay_next_states_tensor.shape[1] > obs_dim:
                            replay_next_states_tensor = replay_next_states_tensor[:, :obs_dim]
                        else:
                            padding = torch.zeros((replay_next_states_tensor.shape[0], obs_dim - replay_next_states_tensor.shape[1]), 
                                                device=replay_next_states_tensor.device)
                            replay_next_states_tensor = torch.cat([replay_next_states_tensor, padding], dim=1)
                    
                    # 计算当前动作的价值和日志概率
                    with torch.no_grad():
                        _, _, replay_values = agent.get_action(replay_states_tensor)
                        replay_values = replay_values.squeeze(-1)
                        
                        # 计算目标值（使用标准TD更新）
                        _, _, next_values = agent.get_action(replay_next_states_tensor)
                        next_values = next_values.squeeze(-1)
                        
                        replay_targets = replay_rewards_tensor + args.gamma * next_values * (1 - replay_dones_tensor)
                        replay_advantages = replay_targets - replay_values
                    
                    # 执行一次PPO更新
                    for _ in range(1):  # 可以根据需要调整更新次数
                        # 评估动作
                        replay_log_probs, replay_new_values, _ = agent.evaluate_actions(replay_states_tensor, replay_actions_tensor)
                        
                        # 计算价值损失（MSE）
                        value_loss = ((replay_new_values - replay_targets) ** 2).mean()
                        
                        # 优化
                        optimizer.zero_grad()
                        value_loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                        optimizer.step()
                    
                    # 记录奖励修正统计
                    training_data['replay_corrections'].append(experience_buffer.reward_corrections)
                    
                    # print(f"经验回放训练: 已处理 {len(experience_buffer.buffer)}/{args.experience_capacity} 样本, "
                    #       f"修正奖励: {experience_buffer.reward_corrections}")
            
            # 更新观察
            obs = next_obs
            
            # 更新总步数
            total_steps += 1
        
        # 计算GAE和回报
        # 首先获取最后状态的价值
        last_obs_tensor = torch.tensor(obs, dtype=torch.float32).to(device)
        
        # 检查并调整最后观察的维度
        if last_obs_tensor.shape[1] != obs_dim:
            if last_obs_tensor.shape[1] > obs_dim:
                # 截断多余的维度
                last_obs_tensor = last_obs_tensor[:, :obs_dim]
            else:
                # 填充缺失的维度
                padding = torch.zeros((last_obs_tensor.shape[0], obs_dim - last_obs_tensor.shape[1]), 
                                       device=last_obs_tensor.device)
                last_obs_tensor = torch.cat([last_obs_tensor, padding], dim=1)
        
        last_values = []
        
        with torch.no_grad():
            for ship_idx in range(num_ships):
                ship_obs = last_obs_tensor[ship_idx].unsqueeze(0)
                # 确保输入维度与模型匹配
                if ship_obs.shape[1] != obs_dim:
                    if ship_obs.shape[1] > obs_dim:
                        ship_obs = ship_obs[:, :obs_dim]
                    else:
                        padding = torch.zeros((1, obs_dim - ship_obs.shape[1]), device=ship_obs.device)
                        ship_obs = torch.cat([ship_obs, padding], dim=1)
                
                _, _, ship_value = agent.get_action(ship_obs)
                last_values.append(ship_value.squeeze(-1).item())
        
        # 转换所有数据为张量
        ship_obs_tensors = []
        ship_actions_tensors = []
        ship_log_probs_tensors = []
        ship_returns = []
        ship_advantages = []
        
        for ship_idx in range(num_ships):
            # 提取这艘船的数据
            ship_obs_list = [obs[ship_idx] for obs in all_obs]
            ship_actions_list = [actions[ship_idx] for actions in all_actions]
            ship_log_probs_list = [log_probs[ship_idx].item() if log_probs[ship_idx] is not None else 0 for log_probs in all_log_probs]
            ship_rewards_list = [rewards[ship_idx] for rewards in all_rewards]
            ship_values_list = [values[ship_idx].item() for values in all_values]
            ship_dones_list = all_dones
            
            # 计算GAE
            gae = 0
            returns = []
            for step in reversed(range(len(ship_rewards_list))):
                if step == len(ship_rewards_list) - 1:
                    next_value = last_values[ship_idx]
                    next_non_terminal = 1.0 - float(ship_dones_list[step])
                else:
                    next_value = ship_values_list[step + 1]
                    next_non_terminal = 1.0 - float(ship_dones_list[step + 1])
                
                delta = ship_rewards_list[step] + args.gamma * next_value * next_non_terminal - ship_values_list[step]
                gae = delta + args.gamma * args.gae_lambda * next_non_terminal * gae
                returns.insert(0, gae + ship_values_list[step])
            
            # 转换为张量
            ship_returns.append(torch.tensor(returns, dtype=torch.float32).to(device))
            ship_advantages.append(ship_returns[-1] - torch.tensor(ship_values_list, dtype=torch.float32).to(device))
            
            # 存储观察和动作
            ship_obs_tensors.append(torch.stack(ship_obs_list))
            ship_actions_tensors.append(torch.tensor(np.array(ship_actions_list), dtype=torch.float32).to(device))
            ship_log_probs_tensors.append(torch.tensor(ship_log_probs_list, dtype=torch.float32).to(device))
        
        # 训练每艘船
        epoch_value_losses = []
        epoch_policy_losses = []
        epoch_entropy_values = []
        epoch_approx_kls = []
        epoch_clip_fractions = []
        
        for epoch in range(args.epochs):
            # 单独训练每艘船
            ship_losses = []
            
            for ship_idx in range(num_ships):
                # 准备这艘船的数据
                ship_obs = ship_obs_tensors[ship_idx]
                ship_actions = ship_actions_tensors[ship_idx]
                ship_old_log_probs = ship_log_probs_tensors[ship_idx]
                ship_returns_tensor = ship_returns[ship_idx]
                ship_advantages_tensor = ship_advantages[ship_idx]
                
                # 规范化优势
                ship_advantages_tensor = (ship_advantages_tensor - ship_advantages_tensor.mean()) / (ship_advantages_tensor.std() + 1e-8)
                
                # 创建小批次
                batch_size = min(args.batch_size, len(ship_obs))
                indices = np.random.permutation(len(ship_obs))
                
                for start_idx in range(0, len(ship_obs), batch_size):
                    end_idx = min(start_idx + batch_size, len(ship_obs))
                    minibatch_indices = indices[start_idx:end_idx]
                    
                    mb_obs = ship_obs[minibatch_indices]
                    mb_actions = ship_actions[minibatch_indices]
                    mb_old_log_probs = ship_old_log_probs[minibatch_indices]
                    mb_returns = ship_returns_tensor[minibatch_indices]
                    mb_advantages = ship_advantages_tensor[minibatch_indices]
                    
                    # 确保输入维度一致
                    if mb_obs.shape[1] != obs_dim:
                        if mb_obs.shape[1] > obs_dim:
                            mb_obs = mb_obs[:, :obs_dim]
                        else:
                            padding = torch.zeros((mb_obs.shape[0], obs_dim - mb_obs.shape[1]), 
                                                device=mb_obs.device)
                            mb_obs = torch.cat([mb_obs, padding], dim=1)
                    
                    # 评估动作
                    new_log_probs, values, entropy = agent.evaluate_actions(mb_obs, mb_actions)
                    
                    # 计算比率和裁剪
                    ratio = torch.exp(new_log_probs - mb_old_log_probs)
                    clip_ratio = torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                    
                    # 策略损失
                    policy_loss1 = -mb_advantages * ratio
                    policy_loss2 = -mb_advantages * clip_ratio
                    policy_loss = torch.max(policy_loss1, policy_loss2).mean()
                    
                    # 价值损失
                    value_loss = ((values - mb_returns) ** 2).mean()
                    
                    # 总损失
                    loss = policy_loss + args.value_coef * value_loss - args.entropy_coef * entropy
                    
                    # 优化
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                    optimizer.step()
                    
                    # 记录指标
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - (new_log_probs - mb_old_log_probs)).mean().item()
                        clip_frac = ((ratio - 1.0).abs() > args.clip_coef).float().mean().item()
                    
                    epoch_value_losses.append(value_loss.item())
                    epoch_policy_losses.append(policy_loss.item())
                    epoch_entropy_values.append(entropy.item())
                    epoch_approx_kls.append(approx_kl)
                    epoch_clip_fractions.append(clip_frac)
        
        # 计算平均指标
        avg_value_loss = np.mean(epoch_value_losses)
        avg_policy_loss = np.mean(epoch_policy_losses)
        avg_entropy = np.mean(epoch_entropy_values)
        avg_approx_kl = np.mean(epoch_approx_kls)
        avg_clip_frac = np.mean(epoch_clip_fractions)
        
        # 计算平均奖励
        all_returns = torch.cat(ship_returns)
        avg_reward = all_returns.mean().item()
        
        # 评估当前模型
        if args.save_video and (update % args.video_interval == 0):
            video_recorder.start_recording()
            video_recorder.add_frame(env)
            
            eval_obs = env.reset()
            eval_done = False
            eval_steps = 0
            
            formation_qualities = []
            encirclement_qualities = []
            
            while not eval_done and eval_steps < args.max_steps:
                # 获取动作
                eval_actions = []
                with torch.no_grad():
                    for ship_idx in range(num_ships):
                        ship_obs = torch.tensor(eval_obs[ship_idx], dtype=torch.float32).unsqueeze(0).to(device)
                        ship_action, _, _ = agent.get_action(ship_obs, deterministic=True)
                        eval_actions.append(ship_action.squeeze().cpu().numpy())
                
                # 执行动作
                eval_actions = np.array(eval_actions)
                next_obs, rewards, eval_done, info = env.step(eval_actions)
                
                # 记录质量指标
                if 'formation_quality' in info:
                    formation_qualities.append(info['formation_quality'])
                
                if 'encirclement_qualities' in info and info['encirclement_qualities']:
                    encirclement_qualities.append(np.mean(info['encirclement_qualities']))
                
                # 记录视频帧
                video_recorder.add_frame(env)
                
                eval_obs = next_obs
                eval_steps += 1
            
            # 保存视频
            video_recorder.stop_recording()
            video_name = f"update_{update:04d}.mp4"
            video_recorder.save_video(video_name)
            
            # 计算平均质量指标
            avg_formation_quality = np.mean(formation_qualities) if formation_qualities else 0
            avg_encirclement_quality = np.mean(encirclement_qualities) if encirclement_qualities else 0
        else:
            avg_formation_quality = 0
            avg_encirclement_quality = 0
        
        # 更新时间计算
        update_time = time.time() - update_start_time
        time_elapsed = time.time() - start_time
        
        # 记录训练数据
        training_data['update'].append(update)
        training_data['total_steps'].append(total_steps)
        training_data['avg_reward'].append(avg_reward)
        training_data['avg_value_loss'].append(avg_value_loss)
        training_data['avg_policy_loss'].append(avg_policy_loss)
        training_data['avg_entropy'].append(avg_entropy)
        training_data['avg_clip_fraction'].append(avg_clip_frac)
        training_data['time_elapsed'].append(time_elapsed)
        
        # 记录质量指标
        training_data['avg_formation_quality'].append(avg_formation_quality)
        training_data['avg_encirclement_quality'].append(avg_encirclement_quality)
        
        # 记录自适应学习与经验回放统计
        if args.adaptive_feedback_enabled:
            # 获取风险评估信息
            risk_info = info.get("risk_assessment", {}) if info else {}
            training_data['risk_assessment'].append(risk_info.get("current_risk", 0))
            
            # 记录自适应比例
            if 'adaptive_scales' not in training_data:
                training_data['adaptive_scales'] = []
            adaptive_scales = risk_info.get("adaptive_scales", {})
            training_data['adaptive_scales'].append(adaptive_scales)
            
            # 确保数据长度一致
            training_data = ensure_consistent_data_lengths(training_data)
        
        # 记录经验回放统计数据
        if args.use_experience_replay and experience_buffer:
            replay_stats = experience_buffer.get_statistics()
            
            # 确保对应的列表已初始化
            if 'replay_buffer_size' not in training_data:
                training_data['replay_buffer_size'] = []
            if 'replay_utilization' not in training_data:
                training_data['replay_utilization'] = []
            if 'danger_states_count' not in training_data:
                training_data['danger_states_count'] = []
                
            # 添加统计数据
            training_data['replay_buffer_size'].append(replay_stats.get("buffer_size", 0))
            training_data['replay_utilization'].append(replay_stats.get("utilization", 0))
            training_data['danger_states_count'].append(replay_stats.get("danger_states_count", 0))
            
            # 记录奖励修正次数，如果尚未在之前的回放操作中记录
            if len(training_data['replay_corrections']) < update:
                training_data['replay_corrections'].append(replay_stats.get("reward_corrections", 0))
            
            # 确保数据长度一致
            training_data = ensure_consistent_data_lengths(training_data)
        
        # 打印训练信息
        update_time = time.time() - update_start_time
        remaining_updates = args.num_updates - update
        est_remaining_time = remaining_updates * update_time
        
        print(f"Update {update}/{args.num_updates} | Total Steps: {total_steps}")
        print(f"Avg Reward: {avg_reward:.2f} | Formation Quality: {avg_formation_quality:.2f} | Encirclement Quality: {avg_encirclement_quality:.2f}")
        print(f"Value Loss: {avg_value_loss:.4f} | Policy Loss: {avg_policy_loss:.4f} | Entropy: {avg_entropy:.4f}")
        print(f"Update time: {update_time:.2f}s | Estimated remaining time: {est_remaining_time/60:.2f}m")
        
        # 如果使用自适应学习，输出风险评估信息
        if args.adaptive_feedback_enabled and info and "risk_assessment" in info:
            risk_info = info["risk_assessment"]
            print(f"风险评估 - 当前风险: {risk_info.get('current_risk', 0):.3f}, "
                  f"趋势: {risk_info.get('risk_trend', 0):.3f}")
            
            # 输出船只风险分数
            ship_risks = risk_info.get('ship_risks', {})
            if ship_risks:
                risk_str = " | ".join([f"船{ship_id}: {risk:.2f}" for ship_id, risk in ship_risks.items()])
                print(f"船只风险: {risk_str}")
                
        # 如果使用经验回放，输出回放统计
        if args.use_experience_replay and experience_buffer:
            replay_stats = experience_buffer.get_statistics()
            print(f"经验回放 - 缓冲区: {replay_stats.get('buffer_size', 0)}/{replay_stats.get('capacity', 0)} "
                  f"({replay_stats.get('utilization', 0)*100:.1f}%), "
                  f"危险状态: {replay_stats.get('danger_states_count', 0)}, "
                  f"奖励修正: {replay_stats.get('reward_corrections', 0)}")
        
        print("--------------------------------------")
        
        # 保存训练数据
        if args.save_data and update % args.save_interval == 0:
            # 确保所有数据列的长度一致
            training_data = ensure_consistent_data_lengths(training_data)
            
            df = pd.DataFrame(training_data)
            data_path = os.path.join(data_dir, "training_data.csv")
            df.to_csv(data_path, index=False)
            print(f"Training data saved to {data_path}")
        
        # 定期保存模型
        if update % args.save_interval == 0:
            model_path = os.path.join(save_dir, f"model_{update}.pt")
            torch.save({
                'model_state_dict': agent.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'update': update,
                'total_steps': total_steps,
                'args': vars(args)
            }, model_path)
            print(f"Model saved to {model_path}")
        
        # 保存最佳模型
        if avg_reward > best_reward:
            best_reward = avg_reward
            best_model_path = os.path.join(save_dir, "best_model.pt")
            torch.save({
                'model_state_dict': agent.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'update': update,
                'total_steps': total_steps,
                'avg_reward': avg_reward,
                'args': vars(args)
            }, best_model_path)
            print(f"Best model saved with reward: {avg_reward:.2f}")
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, "model_final.pt")
    torch.save({
        'model_state_dict': agent.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'update': args.num_updates,
        'total_steps': total_steps,
        'args': vars(args)
    }, final_model_path)
    print(f"Final model saved to {final_model_path}")
    
    # 环境清理
    env.close()

def test_agent(args, model_path):
    """测试训练好的智能体"""
    # 创建必要的目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    test_video_dir = os.path.join(args.video_dir, f"test_{timestamp}")
    test_data_dir = os.path.join(args.data_dir, f"test_{timestamp}")
    
    if args.save_video:
        os.makedirs(test_video_dir, exist_ok=True)
    
    if args.save_data:
        os.makedirs(test_data_dir, exist_ok=True)
    
    # 创建环境
    env = AdvancedMultiShipEnv(
        num_ships=args.num_ships,
        num_obstacles=args.num_obstacles,
        num_targets=1,
        max_steps=args.max_steps,
        enable_events=args.enable_events
    )
    
    # 验证环境中的船只数量
    test_obs = env.reset()
    if len(test_obs) != args.num_ships:
        print(f"Warning: Test environment ship count {len(test_obs)} does not match expected {args.num_ships}")
    
    # 获取观察和动作维度
    obs_shape = env.observation_space.shape
    action_dim = env.action_space.shape[1]  # 每艘船的动作维度
    obs_dim = obs_shape[1]  # 每艘船的观察维度
    
    # 创建视频录制器
    if args.save_video:
        video_recorder = VideoRecorder(env.world_size, test_video_dir)
    
    # 创建PPO网络
    agent = PPONetwork(obs_dim, action_dim, fixed_speed=args.use_fixed_speed).to(device)
    
    # 加载模型
    checkpoint = torch.load(model_path)
    
    if 'model_state_dict' in checkpoint:
        agent.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from checkpoint at update {checkpoint.get('update', 'unknown')}")
    else:
        agent.load_state_dict(checkpoint)
        print("Loaded model state dict directly")
    
    agent.eval()
    
    # 初始化测试数据收集
    test_data = {
        'steps': [],
        'rewards': [],
        'formation_quality': [],
        'encirclement_quality': [],
        'ship_positions': [],
        'target_positions': [],
        'ship_orientations': [],
        'ship_velocities': []
    }
    
    # 测试循环
    obs = env.reset()
    total_reward = 0
    done = False
    step = 0
    
    # 开始录制
    if args.save_video:
        video_recorder.start_recording()
        video_recorder.add_frame(env)
    
    print("\nStarting test...")
    
    while not done:
        # 获取动作
        with torch.no_grad():
            ship_actions = []
            for ship_idx in range(args.num_ships):
                ship_obs = torch.tensor(obs[ship_idx], dtype=torch.float32).unsqueeze(0).to(device)
                ship_action = agent.get_action(ship_obs, deterministic=True)[0]
                ship_actions.append(ship_action.squeeze(0).cpu().numpy())
            
            actions = np.array(ship_actions)
        
        # 执行动作
        obs, rewards, done, info = env.step(actions)
        
        # 记录视频帧
        if args.save_video:
            video_recorder.add_frame(env)
        
        # 累计奖励
        step_reward = np.sum(rewards)
        total_reward += step_reward
        step += 1
        
        # 收集测试数据
        test_data['steps'].append(step)
        test_data['rewards'].append(step_reward)
        
        # 收集船只和目标信息
        ship_positions = [(ship.x, ship.y) for ship in env.ships]
        test_data['ship_positions'].append(ship_positions)
        
        target_positions = [(target.x, target.y) for target in env.targets]
        test_data['target_positions'].append(target_positions)
        
        ship_orientations = [ship.orientation for ship in env.ships]
        test_data['ship_orientations'].append(ship_orientations)
        
        ship_velocities = [(ship.vx, ship.vy) for ship in env.ships]
        test_data['ship_velocities'].append(ship_velocities)
        
        # 收集质量指标
        if 'formation_quality' in info:
            test_data['formation_quality'].append(info['formation_quality'])
        else:
            test_data['formation_quality'].append(0)
            
        if 'encirclement_qualities' in info and info['encirclement_qualities']:
            test_data['encirclement_quality'].append(np.mean(info['encirclement_qualities']))
        else:
            test_data['encirclement_quality'].append(0)
        
        # 每20步渲染一次文本
        if step % 20 == 0:
            env.render(mode='text')
            print(f"Step: {step}, Step reward: {step_reward:.2f}, Total reward: {total_reward:.2f}")
    
    # 最终渲染
    env.render(mode='text')
    print(f"\nTest completed! Total steps: {step}, Total reward: {total_reward:.2f}")
    
    # 保存视频
    if args.save_video:
        video_recorder.stop_recording()
        video_recorder.save_video("test_run.mp4")
        print(f"Test video saved to {test_video_dir}/test_run.mp4")
    
    # 保存测试数据
    if args.save_data:
        # 保存基本数据
        basic_data = {
            'steps': test_data['steps'],
            'rewards': test_data['rewards'],
            'formation_quality': test_data['formation_quality'],
            'encirclement_quality': test_data['encirclement_quality']
        }
        df_basic = pd.DataFrame(basic_data)
        df_basic.to_csv(os.path.join(test_data_dir, "test_data.csv"), index=False)
        
        # 保存轨迹数据（较复杂的数据结构）
        with open(os.path.join(test_data_dir, "trajectory_data.json"), 'w') as f:
            trajectory_data = {
                'ship_positions': test_data['ship_positions'],
                'target_positions': test_data['target_positions'],
                'ship_orientations': test_data['ship_orientations'],
                'ship_velocities': test_data['ship_velocities']
            }
            json.dump(trajectory_data, f, indent=4)
        
        # 创建测试图表
        plt.figure(figsize=(12, 10))
        
        plt.subplot(2, 2, 1)
        plt.plot(test_data['steps'], test_data['rewards'])
        plt.title('Rewards')
        plt.xlabel('Step')
        
        plt.subplot(2, 2, 2)
        plt.plot(test_data['steps'], np.cumsum(test_data['rewards']))
        plt.title('Cumulative Reward')
        plt.xlabel('Step')
        
        plt.subplot(2, 2, 3)
        plt.plot(test_data['steps'], test_data['formation_quality'])
        plt.title('Formation Quality')
        plt.xlabel('Step')
        
        plt.subplot(2, 2, 4)
        plt.plot(test_data['steps'], test_data['encirclement_quality'])
        plt.title('Encirclement Quality')
        plt.xlabel('Step')
        
        plt.tight_layout()
        plt.savefig(os.path.join(test_data_dir, "test_results.png"))
        
        print(f"Test data saved to {test_data_dir}")
    
    # 关闭环境
    env.close()

# 视频录制器类
class VideoRecorder:
    """录制环境视频的类"""
    def __init__(self, world_size, video_dir="video"):
        self.world_size = world_size
        self.video_dir = video_dir
        os.makedirs(video_dir, exist_ok=True)
        self.frames = []
        self.fig, self.ax = plt.subplots(figsize=(8, 8))
        self.is_recording = False
        
    def start_recording(self):
        """开始录制"""
        self.frames = []
        self.is_recording = True
        
    def stop_recording(self):
        """停止录制"""
        self.is_recording = False
        
    def add_frame(self, env):
        """添加一帧"""
        if not self.is_recording:
            return
            
        # 清除当前轴
        self.ax.clear()
        self.ax.set_xlim(0, self.world_size)
        self.ax.set_ylim(0, self.world_size)
        self.ax.set_aspect('equal')
        self.ax.set_title(f'Training Step: {env.steps}')
        
        # 绘制边界
        self.ax.plot([0, 0, self.world_size, self.world_size, 0], 
                   [0, self.world_size, self.world_size, 0, 0], 'k-')
        
        # 绘制目标
        for target in env.targets:
            target_circle = Circle((target.x, target.y), target.radius, 
                                color='red', alpha=0.7)
            self.ax.add_patch(target_circle)
            
            # 绘制目标速度向量
            vector_scale = 2.0
            self.ax.arrow(target.x, target.y, 
                        target.vx * vector_scale, target.vy * vector_scale,
                        head_width=0.3, head_length=0.5, fc='red', ec='red')
        
        # 绘制障碍物
        for obs in env.obstacles:
            obs_circle = Circle((obs.x, obs.y), obs.radius, color='gray', alpha=0.7)
            self.ax.add_patch(obs_circle)
        
        # 绘制船只
        colors = plt.cm.jet(np.linspace(0, 1, len(env.ships)))
        for i, ship in enumerate(env.ships):
            # 船身
            ship_circle = Circle((ship.x, ship.y), ship.radius, 
                               color=colors[i], alpha=0.8)
            self.ax.add_patch(ship_circle)
            
            # 方向指示器
            dx = ship.radius * 1.5 * np.cos(ship.orientation)
            dy = ship.radius * 1.5 * np.sin(ship.orientation)
            self.ax.arrow(ship.x, ship.y, dx, dy, 
                        head_width=0.3, head_length=0.5, 
                        fc=colors[i], ec=colors[i])
            
            # 速度向量
            self.ax.arrow(ship.x, ship.y, 
                        ship.vx * vector_scale, ship.vy * vector_scale,
                        head_width=0.2, head_length=0.3, 
                        fc='blue', ec='blue', alpha=0.6)
        
        # 将当前图像保存为帧
        self.fig.canvas.draw()
        image = np.frombuffer(self.fig.canvas.tostring_rgb(), dtype='uint8')
        image = image.reshape(self.fig.canvas.get_width_height()[::-1] + (3,))
        self.frames.append(image)
        
    def save_video(self, filename, fps=10):
        """保存视频"""
        if len(self.frames) == 0:
            print("No frames to save")
            return
            
        filepath = os.path.join(self.video_dir, filename)
        
        # 使用OpenCV保存视频
        height, width, layers = self.frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video = cv2.VideoWriter(filepath, fourcc, fps, (width, height))
        
        for frame in self.frames:
            # 将RGB转换为BGR
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            video.write(frame_bgr)
            
        video.release()
        print(f"Video saved to {filepath}")

# 添加一个辅助函数，确保训练数据列表长度一致
def ensure_consistent_data_lengths(data_dict):
    """确保数据字典中所有列表类型的值具有相同的长度"""
    # 找出所有列表的最大长度
    list_keys = [k for k, v in data_dict.items() if isinstance(v, list)]
    if not list_keys:
        return data_dict
        
    max_len = max([len(data_dict[k]) for k in list_keys])
    
    # 对于每个长度不足的列表，用最后一个值或0进行填充
    for key in list_keys:
        current_len = len(data_dict[key])
        if current_len < max_len:
            if current_len > 0:
                # 使用最后一个值填充
                data_dict[key].extend([data_dict[key][-1]] * (max_len - current_len))
            else:
                # 如果列表为空，用0填充
                data_dict[key].extend([0] * (max_len - current_len))
                
    return data_dict

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="多船协作环境训练脚本")
    
    # 模式选择
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test"],
                       help="运行模式: 训练或测试")
    parser.add_argument("--model", type=str, default=None,
                       help="测试模式下，要加载的模型路径")
    
    # 环境参数
    parser.add_argument("--num_ships", type=int, default=3,
                       help="船只数量")
    parser.add_argument("--num_obstacles", type=int, default=5,
                       help="障碍物数量")
    parser.add_argument("--map_size", type=float, default=100.0,
                       help="地图大小")
    parser.add_argument("--ship_radius", type=float, default=0.5,
                       help="船只半径")
    parser.add_argument("--max_steps", type=int, default=500,
                       help="每轮最大步数")
    
    # 奖励参数
    # 基础奖励参数
    parser.add_argument("--target_reward", type=float, default=30.0,
                       help="目标奖励")
    parser.add_argument("--obstacle_penalty", type=float, default=20.0,
                       help="障碍物惩罚")
    parser.add_argument("--boundary_penalty", type=float, default=50.0,
                       help="边界惩罚")
    parser.add_argument("--formation_reward_weight", type=float, default=0.5,
                       help="编队奖励权重")
    parser.add_argument("--encirclement_reward_weight", type=float, default=2.0,
                       help="包围奖励权重")
    
    # 进阶奖励参数
    parser.add_argument("--progress_reward_scale", type=float, default=0.5,
                       help="进度奖励比例")
    parser.add_argument("--cooperation_reward_scale", type=float, default=0.8,
                       help="协作奖励比例")
    parser.add_argument("--leadership_reward_scale", type=float, default=0.3,
                       help="领导奖励比例")
    parser.add_argument("--prediction_reward_scale", type=float, default=1.0, 
                       help="预测性包围奖励比例")
    parser.add_argument("--gap_penalty_scale", type=float, default=0.7,
                       help="包围缺口惩罚比例")
    
    # 情景奖励参数
    parser.add_argument("--scenario_reward_scale", type=float, default=1.0,
                       help="情景分支奖励比例")
    
    # 阶段性奖励参数
    parser.add_argument("--phase_reward_scale", type=float, default=0.8,
                       help="阶段性奖励比例")
    
    # 潜在场奖励参数
    parser.add_argument("--potential_field_scale", type=float, default=1.2,
                       help="潜在场奖励比例")
    parser.add_argument("--repulsion_range", type=float, default=5.0,
                       help="斥力感知范围")
    parser.add_argument("--max_repulsion", type=float, default=8.0,
                       help="最大斥力值")
                       
    # 自适应学习与反馈参数
    parser.add_argument("--adaptive_feedback_enabled", action="store_true", default=True,
                       help="是否启用自适应反馈")
    parser.add_argument("--sensor_weight", type=float, default=0.5,
                       help="传感器数据权重")
    parser.add_argument("--risk_sensitivity", type=float, default=1.0,
                       help="风险敏感度")
    parser.add_argument("--feedback_window", type=int, default=100,
                       help="反馈窗口大小")
                       
    # 经验回放与奖励再构造参数
    parser.add_argument("--use_experience_replay", action="store_true", default=True,
                       help="是否使用经验回放")
    parser.add_argument("--experience_capacity", type=int, default=100000,
                       help="经验缓冲区容量")
    parser.add_argument("--critical_threshold", type=float, default=0.2,
                       help="危险状态阈值")
    parser.add_argument("--correction_factor", type=float, default=0.5,
                       help="奖励修正系数")
    parser.add_argument("--replay_batch_size", type=int, default=128,
                       help="回放批次大小")
    parser.add_argument("--replay_frequency", type=int, default=4,
                       help="回放频率（每N步）")
    parser.add_argument("--min_replay_samples", type=int, default=1000,
                       help="开始回放的最小样本数")
    parser.add_argument("--use_priority_replay", action="store_true", default=True,
                       help="是否使用优先级回放")
    
    # 训练参数
    parser.add_argument("--num_steps", type=int, default=2048,
                       help="每轮收集的步数")
    parser.add_argument("--num_updates", type=int, default=500,
                       help="训练轮次数")
    parser.add_argument("--num_envs", type=int, default=4,
                       help="并行环境数量")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="批次大小")
    parser.add_argument("--lr", type=float, default=3e-4,
                       help="学习率")
    
    # PPO超参数
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="折扣因子")
    parser.add_argument("--gae_lambda", type=float, default=0.95,
                       help="GAE参数")
    parser.add_argument("--clip_coef", type=float, default=0.2,
                       help="PPO裁剪系数")
    parser.add_argument("--value_coef", type=float, default=0.5,
                       help="价值损失系数")
    parser.add_argument("--entropy_coef", type=float, default=0.01,
                       help="熵损失系数")
    parser.add_argument("--max_grad_norm", type=float, default=0.5,
                       help="梯度裁剪")
    parser.add_argument("--target_kl", type=float, default=0.02,
                       help="目标KL散度")
    parser.add_argument("--epochs", type=int, default=10,
                       help="每批次的训练周期数")
    
    # 环境事件参数
    parser.add_argument("--enable_events", action="store_true", default=True,
                       help="是否启用环境事件")
    parser.add_argument("--event_frequency", type=float, default=0.005,
                       help="环境事件发生频率")
    
    # 随机性控制参数
    parser.add_argument("--randomness_level", type=float, default=1.0,
                       help="障碍物和目标的随机性级别 (0.0-2.0)")
    
    # 船只速度控制参数
    parser.add_argument("--use_fixed_speed", action="store_true",
                       help="是否使用固定船只速度")
    parser.add_argument("--fixed_speed", type=float, default=2.0,
                       help="固定的船只速度值")
    
    # 数据保存参数
    parser.add_argument("--save_data", action="store_true", default=True,
                       help="是否保存训练数据")
    parser.add_argument("--data_dir", type=str, default="data",
                       help="数据保存目录")
    parser.add_argument("--save_interval", type=int, default=10,
                       help="模型保存间隔（每N次更新保存一次）")
    
    # 视频录制参数
    parser.add_argument("--save_video", action="store_true", default=True,
                       help="是否保存视频")
    parser.add_argument("--video_dir", type=str, default="video",
                       help="视频保存目录")
    parser.add_argument("--video_interval", type=int, default=100,
                       help="视频保存间隔（每N次更新保存一次）")
    
    # 随机种子
    parser.add_argument("--seed", type=int, default=42,
                       help="随机种子")
    
    args_parser = parser.parse_args()
    
    # 创建Args实例并更新值
    args = Args()
    
    # 更新从命令行获取的值
    for key, value in vars(args_parser).items():
        if hasattr(args, key) and value is not None:
            setattr(args, key, value)
    
    # 确保目录存在
    if args.save_data:
        os.makedirs(args.data_dir, exist_ok=True)
    
    if args.save_video:
        os.makedirs(args.video_dir, exist_ok=True)
    
    # 运行相应模式
    if args_parser.mode == "train":
        train_ppo_simple(args)
    elif args_parser.mode == "test":
        if args_parser.model is None:
            print("Error: Test mode requires specifying model path, use --model parameter")
        else:
            test_agent(args, args_parser.model)


# 运行示例命令
# 使用示例: uv run train_advanced_env.py --mode train --num_ships 3 --use_fixed_speed --fixed_speed 2.0 --save_video --num_updates 10 --video_interval 1 --adaptive_feedback_enabled --use_experience_replay
