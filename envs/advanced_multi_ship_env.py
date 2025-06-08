import gym
import numpy as np
from gym import spaces
import math
import logging
from typing import List, Dict, Tuple, Optional, Union, Any

# 导入自定义组件
from .components.base_entity import BaseEntity
from .components.ship import Ship
from .components.obstacle import Obstacle, MazeObstacle
from .components.target import Target, MultiTarget
from .components.environment_events import EventManager, EventType, EnvironmentEvent
from .components.reward_system import RewardSystem

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AdvancedMultiShipEnv")

class AdvancedMultiShipEnv(gym.Env):
    """
    高级多船协作环境
    
    特点:
    1. 支持多种类型的船只，包括不同角色和能力
    2. 支持多类型目标，包括智能逃避行为
    3. 支持复杂障碍物，包括静态、动态和智能障碍物
    4. 动态环境事件系统，增加环境变化
    5. 层次化奖励系统，支持协作和适应性奖励
    """
    metadata = {
        'render.modes': ['text', 'rgb_array'],
    }

    def __init__(self,
                 # 基本环境参数
                 num_ships: int = 4,
                 num_obstacles: int = 5,
                 num_targets: int = 1,
                 world_size: float = 50.0,
                 max_steps: int = 1000,
                 dt: float = 0.1,
                 
                 # 实体配置
                 ship_configs: Optional[List[Dict]] = None,
                 obstacle_configs: Optional[List[Dict]] = None,
                 target_configs: Optional[List[Dict]] = None,
                 
                 # 传感器和通信参数
                 communication_range: float = 15.0,
                 sensor_range: float = 20.0,
                 
                 # 事件系统配置
                 enable_events: bool = True,
                 event_frequency: float = 0.005,
                 max_concurrent_events: int = 3,
                 
                 # 随机性控制
                 randomness_level: float = 1.0,  # 控制障碍物和目标随机性的级别，0.0-2.0
                 
                 # 奖励系统配置
                 reward_config: Optional[Dict] = None,
                 
                 # 随机种子
                 seed: Optional[int] = None
                 ):
        super(AdvancedMultiShipEnv, self).__init__()
        
        # 设置随机种子
        if seed is not None:
            np.random.seed(seed)
            
        # 存储基本参数
        self.num_ships = num_ships
        self.num_obstacles = num_obstacles
        self.num_targets = num_targets
        self.world_size = world_size
        self.max_steps = max_steps
        self.dt = dt
        self.communication_range = communication_range
        self.sensor_range = sensor_range
        self.randomness_level = np.clip(randomness_level, 0.0, 2.0)  # 限制随机性级别在0-2之间
        
        # 初始化实体配置
        self.ship_configs = ship_configs if ship_configs is not None else []
        self.obstacle_configs = obstacle_configs if obstacle_configs is not None else []
        self.target_configs = target_configs if target_configs is not None else []
        
        # 初始化事件系统
        self.enable_events = enable_events
        self.event_manager = EventManager(
            event_frequency=event_frequency,
            max_concurrent_events=max_concurrent_events
        )
        self.event_manager.set_world_size(world_size)
        
        # 初始化奖励系统
        if reward_config is not None:
            self.reward_system = RewardSystem(**reward_config)
        else:
            self.reward_system = RewardSystem()
        
        # 初始化实体容器
        self.ships: List[Ship] = []
        self.obstacles: List[Obstacle] = []
        self.targets: List[Target] = []
        self.all_entities: List[BaseEntity] = []
        
        # 环境状态
        self.steps = 0
        self.episode_rewards = []
        self.formation_quality = 0.0
        self.encirclement_qualities = []  # 针对每个目标
        
        # 定义动作空间和观察空间
        self._setup_action_space()
        self._setup_observation_space()
        
        # 初始化环境
        self.reset()
        
    def _setup_action_space(self):
        """设置动作空间"""
        # 每艘船的动作空间为 [线性加速度, 角速度变化]
        self.action_space = spaces.Box(
            low=-1.0, 
            high=1.0, 
            shape=(self.num_ships, 2), 
            dtype=np.float32
        )
        
    def _setup_observation_space(self):
        """设置观察空间"""
        # 计算单个船只的观察维度
        # 船只自身状态: [x, y, vx, vy, orientation_sin, orientation_cos, energy, damage]
        own_state_dim = 8
        
        # 每个目标信息: [rel_x, rel_y, rel_vx, rel_vy, radius, captured]
        target_info_dim = 6 * self.num_targets
        
        # 每个附近船只: [rel_x, rel_y, rel_vx, rel_vy, orientation_sin, orientation_cos, energy, damage, role]
        other_ships_dim = 9 * (self.num_ships - 1)
        
        # 每个障碍物: [rel_x, rel_y, rel_vx, rel_vy, radius, obstacle_type]
        obstacles_dim = 6 * self.num_obstacles
        
        # 环境事件信息: [事件类型1存在, 事件类型2存在, ...]
        events_dim = len(EventType)
        
        # 总观察维度
        obs_dim_per_ship = own_state_dim + target_info_dim + other_ships_dim + obstacles_dim + events_dim
        
        # 定义观察空间
        self.observation_space = spaces.Box(
            low=-float('inf'),
            high=float('inf'),
            shape=(self.num_ships, obs_dim_per_ship),
            dtype=np.float32
        )
        
    def reset(self, random_seed: Optional[int] = None):
        """
        重置环境到初始状态
        
        参数:
            random_seed: 可选的随机种子
            
        返回:
            初始观察结果
        """
        if random_seed is not None:
            np.random.seed(random_seed)
            
        # 重置步数和状态指标
        self.steps = 0
        self.episode_rewards = []
        self.formation_quality = 0.0
        self.encirclement_qualities = [0.0] * self.num_targets
        
        # 清空所有实体
        self.ships.clear()
        self.obstacles.clear()
        self.targets.clear()
        self.all_entities.clear()
        
        # 重置事件管理器
        if self.enable_events:
            self.event_manager = EventManager(
                event_frequency=self.event_manager.event_frequency,
                max_concurrent_events=self.event_manager.max_concurrent_events
            )
            self.event_manager.set_world_size(self.world_size)
            
        # 重置奖励系统
        self.reward_system.new_episode()
        
        # 创建目标
        self._create_targets()
        
        # 创建船只
        self._create_ships()
        
        # 创建障碍物
        self._create_obstacles()
        
        # 更新所有实体列表
        self.all_entities = self.ships + self.obstacles + self.targets
        
        # 获取初始观察结果
        observation = self._get_observation()
        
        return observation
        
    def _create_targets(self):
        """创建目标实体"""
        # 如果有预定义配置，使用它们
        if self.target_configs:
            for config in self.target_configs:
                # 提取行为模式（如果存在）
                behavior_mode = None
                if "behavior_mode" in config:
                    behavior_mode = config.pop("behavior_mode")
                
                if config.get("is_multi_target", False):
                    target = MultiTarget(**config)
                else:
                    target = Target(**config)
                    
                # 设置行为（如果指定）
                if behavior_mode:
                    target.set_behavior(behavior_mode)
                    
                self.targets.append(target)
        else:
            # 否则创建默认目标，增加随机性
            for i in range(self.num_targets):
                # 根据随机性级别确定生成参数
                # 随机性低时更靠近中心，随机性高时分布更广
                min_pos = 5.0 * (2.0 - self.randomness_level) 
                max_pos = self.world_size - min_pos
                
                # 在世界范围内随机创建目标
                target_x = np.random.uniform(min_pos, max_pos)
                target_y = np.random.uniform(min_pos, max_pos)
                
                # 根据随机性级别调整参数
                radius_min = 1.0 
                radius_max = 1.0 + 2.0 * self.randomness_level  # 随机性越高，目标越可能更大
                
                speed_min = 0.5 * self.randomness_level  # 随机性越低，可能静止
                speed_max = 1.0 + 3.0 * self.randomness_level  # 随机性越高，最大速度越高
                
                intel_min = 0.3 + 0.1 * self.randomness_level
                intel_max = 0.7 + 0.2 * self.randomness_level
                
                # 创建目标，使用更多随机参数
                target = Target(
                    x=target_x, 
                    y=target_y,
                    radius=np.random.uniform(radius_min, radius_max),
                    max_speed=np.random.uniform(speed_min, speed_max),
                    intelligence=np.random.uniform(intel_min, intel_max)
                )
                
                # 随机行为模式，随机性越高越倾向于复杂行为
                behavior_modes = ["random", "evasive", "zigzag", "spiral"]
                
                if self.randomness_level < 0.5:
                    # 低随机性更多随机行为
                    behavior_weights = [0.7, 0.1, 0.1, 0.1]
                elif self.randomness_level < 1.0:
                    # 中等随机性
                    behavior_weights = [0.4, 0.3, 0.2, 0.1]
                elif self.randomness_level < 1.5:
                    # 高随机性
                    behavior_weights = [0.1, 0.3, 0.3, 0.3]
                else:
                    # 超高随机性几乎都是复杂行为
                    behavior_weights = [0.05, 0.3, 0.35, 0.3]
                    
                behavior = np.random.choice(behavior_modes, p=behavior_weights)
                
                # 设置行为
                target.set_behavior(behavior)
                
                # 初始速度基于随机性
                min_speed_factor = 0.1 if self.randomness_level < 0.5 else 0.3 * self.randomness_level
                speed = np.random.uniform(min_speed_factor * target.max_speed, target.max_speed)
                angle = np.random.uniform(0, 2 * np.pi)
                target.vx = speed * np.cos(angle)
                target.vy = speed * np.sin(angle)
                
                self.targets.append(target)
                
    def _create_ships(self):
        """创建船只实体"""
        # 如果有预定义配置，使用它们
        if self.ship_configs:
            for i, config in enumerate(self.ship_configs[:self.num_ships]):
                config["ship_id"] = i  # 确保每艘船有唯一ID
                ship = Ship(**config)
                self.ships.append(ship)
        else:
            # 否则创建默认船只
            # 如果有目标，围绕第一个目标放置船只
            if self.targets:
                target = self.targets[0]
                target_x, target_y = target.x, target.y
            else:
                target_x = self.world_size / 2
                target_y = self.world_size / 2
            
            for i in range(self.num_ships):
                # 船只在目标周围成圆形分布
                distance = 5.0 + 3.0  # 目标半径 + 安全距离
                angle = i * 2 * np.pi / self.num_ships
                ship_x = target_x + distance * np.cos(angle)
                ship_y = target_y + distance * np.sin(angle)
                
                # 确保在边界内
                ship_x = np.clip(ship_x, 1.0, self.world_size - 1.0)
                ship_y = np.clip(ship_y, 1.0, self.world_size - 1.0)
                
                # 创建船只
                ship = Ship(
                    x=ship_x,
                    y=ship_y,
                    radius=1.0,
                    max_speed=5.0,
                    max_angular_vel=1.0,
                    ship_id=i,
                    role="follower" if i > 0 else "leader"
                )
                
                # 设置朝向目标
                ship.orientation = np.arctan2(target_y - ship_y, target_x - ship_x)
                
                self.ships.append(ship)
                
    def _create_obstacles(self):
        """创建障碍物实体"""
        # 如果有预定义配置，使用它们
        if self.obstacle_configs:
            for config in self.obstacle_configs[:self.num_obstacles]:
                # 提取特殊配置
                morph_config = None
                aggression = None
                
                if "morph_rate" in config:
                    morph_rate = config.pop("morph_rate")
                    min_scale = config.pop("min_scale", 0.5)
                    max_scale = config.pop("max_scale", 1.5)
                    morph_config = {
                        "morph_rate": morph_rate,
                        "min_scale": min_scale,
                        "max_scale": max_scale
                    }
                
                if "aggression" in config:
                    aggression = config.pop("aggression")
                
                # 创建障碍物实例
                if config.get("is_maze_obstacle", False):
                    obstacle = MazeObstacle(**config)
                else:
                    obstacle = Obstacle(**config)
                
                # 应用额外配置
                if morph_config:
                    obstacle.configure_morphing(**morph_config)
                
                if aggression is not None and hasattr(obstacle, "set_behavior"):
                    behavior = config.get("behavior", "passive")
                    obstacle.set_behavior(behavior, aggression)
                
                self.obstacles.append(obstacle)
        else:
            # 否则创建默认障碍物，根据随机性级别调整
            for _ in range(self.num_obstacles):
                valid_position = False
                attempts = 0
                
                # 根据随机性级别调整参数
                radius_min = 0.8 * (2.0 - self.randomness_level * 0.5)  # 随机性越高，最小尺寸越小
                radius_max = 2.0 + 2.0 * self.randomness_level  # 随机性越高，最大尺寸越大
                
                while not valid_position and attempts < 50:
                    # 随机大小和位置
                    radius = np.random.uniform(radius_min, radius_max)
                    obs_x = np.random.uniform(radius, self.world_size - radius)
                    obs_y = np.random.uniform(radius, self.world_size - radius)
                    
                    # 检查与目标的距离
                    too_close_to_target = False
                    min_distance_factor = 2.0 - 0.5 * self.randomness_level  # 随机性越高，允许更接近
                    
                    for target in self.targets:
                        dist = np.sqrt((obs_x - target.x)**2 + (obs_y - target.y)**2)
                        if dist < target.radius + radius + min_distance_factor:
                            too_close_to_target = True
                            break
                            
                    if too_close_to_target:
                        attempts += 1
                        continue
                        
                    # 检查与船只的距离
                    too_close_to_ship = False
                    for ship in self.ships:
                        dist = np.sqrt((obs_x - ship.x)**2 + (obs_y - ship.y)**2)
                        if dist < ship.radius + radius + min_distance_factor:
                            too_close_to_ship = True
                            break
                            
                    if not too_close_to_ship:
                        valid_position = True
                        
                    attempts += 1
                
                if valid_position:
                    # 根据随机性级别调整障碍物类型概率
                    if self.randomness_level < 0.5:
                        # 低随机性，更多静态障碍物
                        obstacle_type_probs = [0.7, 0.2, 0.1]
                        behavior_probs = [0.8, 0.1, 0.1, 0.0]
                    elif self.randomness_level < 1.0:
                        # 中等随机性
                        obstacle_type_probs = [0.5, 0.3, 0.2]
                        behavior_probs = [0.5, 0.2, 0.2, 0.1]
                    elif self.randomness_level < 1.5:
                        # 高随机性
                        obstacle_type_probs = [0.3, 0.4, 0.3]
                        behavior_probs = [0.2, 0.3, 0.2, 0.3]
                    else:
                        # 超高随机性，更多动态和变形障碍物
                        obstacle_type_probs = [0.1, 0.4, 0.5]
                        behavior_probs = [0.1, 0.4, 0.2, 0.3]
                    
                    # 决定障碍物类型和行为
                    obstacle_type = np.random.choice(["static", "moving", "morphing"], p=obstacle_type_probs)
                    behavior = np.random.choice(["passive", "aggressive", "defensive", "smart"], p=behavior_probs)
                    
                    # 动态障碍物设置
                    vx = vy = 0
                    max_speed = 0
                    
                    if obstacle_type in ["moving", "morphing"]:
                        # 速度范围根据随机性级别调整
                        max_speed_value = 0.5 + 2.0 * self.randomness_level
                        max_speed = np.random.uniform(0.5, max_speed_value)
                        
                        # 确保初始速度不为零，随机性越高初始速度越大
                        min_speed = 0.1 + 0.2 * self.randomness_level
                        speed = np.random.uniform(min_speed, max_speed)
                        angle = np.random.uniform(0, 2 * np.pi)
                        vx = speed * np.cos(angle)
                        vy = speed * np.sin(angle)
                    
                    # 创建障碍物
                    obstacle = Obstacle(
                        x=obs_x,
                        y=obs_y,
                        radius=radius,
                        vx=vx,
                        vy=vy,
                        max_speed=max_speed,
                        obstacle_type=obstacle_type,
                        behavior=behavior
                    )
                    
                    # 变形障碍物配置
                    if obstacle_type == "morphing":
                        # 变形率和范围根据随机性级别调整
                        morph_rate = 0.05 + 0.2 * self.randomness_level
                        min_scale = 0.5 - 0.1 * self.randomness_level  # 随机性越高变形越极端
                        max_scale = 1.5 + 0.3 * self.randomness_level
                        
                        obstacle.configure_morphing(
                            morph_rate=np.random.uniform(0.05, morph_rate),
                            min_scale=min_scale,
                            max_scale=max_scale
                        )
                        
                    # 攻击性障碍物配置
                    if behavior in ["aggressive", "smart"]:
                        # 攻击性根据随机性级别调整
                        min_aggression = 0.3 + 0.1 * self.randomness_level
                        max_aggression = 0.7 + 0.2 * self.randomness_level
                        
                        aggression = np.random.uniform(min_aggression, max_aggression)
                        obstacle.set_behavior(behavior, aggression)
                        
                    self.obstacles.append(obstacle)
                    
    def step(self, actions):
        """
        执行环境的一个步骤
        
        参数:
            actions: 形状为 (num_ships, 2) 的动作数组，
                    每艘船的动作为 [线性加速度, 角速度变化]
                    
        返回:
            observation: 下一个观察结果
            rewards: 每艘船的奖励
            done: 是否完成此轮
            info: 附加信息
        """
        self.steps += 1
        
        # 创建环境状态字典，用于奖励计算和环境事件
        env_state = {
            "ships": self.ships,
            "target": self.targets[0] if self.targets else None,  # 主目标
            "targets": self.targets,
            "obstacles": self.obstacles,
            "world_size": self.world_size,
            "step": self.steps,
            "max_steps": self.max_steps,
            "formation_quality": self.formation_quality
        }
        
        # 应用船只动作
        for i, ship in enumerate(self.ships):
            if i < len(actions):
                ship.apply_action(actions[i], self.dt)
                
        # 更新环境事件
        if self.enable_events:
            self.event_manager.update(self.dt, env_state)
            
            # 处理事件产生的新障碍物
            if env_state.get("spawn_obstacle", False):
                params = env_state.get("obstacle_params", {})
                if params:
                    # 创建新障碍物
                    obstacle = Obstacle(
                        x=params.get("x", 0),
                        y=params.get("y", 0),
                        radius=params.get("radius", 1.0),
                        vx=np.random.uniform(-0.5, 0.5) if params.get("is_moving", False) else 0,
                        vy=np.random.uniform(-0.5, 0.5) if params.get("is_moving", False) else 0,
                        max_speed=1.0 if params.get("is_moving", False) else 0
                    )
                    self.obstacles.append(obstacle)
                    self.all_entities.append(obstacle)
                    
            # 将事件效果应用到所有实体
            self.event_manager.apply_events(self.all_entities)
        
        # 更新所有实体
        for entity in self.all_entities:
            if hasattr(entity, 'update'):
                entity.update(self.dt, env_state)
        
        # 计算环境指标
        self.formation_quality = self._calculate_formation_quality()
        self.encirclement_qualities = self._calculate_encirclement_qualities()
        
        # 更新环境状态
        env_state.update({
            "formation_quality": self.formation_quality,
            "encirclement_qualities": self.encirclement_qualities
        })
        
        # 计算奖励
        rewards, reward_info = self.reward_system.calculate_rewards(env_state)
        self.episode_rewards.append(np.mean(rewards))
        
        # 检查是否完成此轮
        done = self._is_done()
        
        # 获取下一个观察结果
        observation = self._get_observation()
        
        # 准备信息字典
        info = {
            "step": self.steps,
            "reward_info": reward_info,
            "formation_quality": self.formation_quality,
            "encirclement_qualities": self.encirclement_qualities,
            "active_events": self.event_manager.get_active_event_info() if self.enable_events else [],
            "ship_states": [{"x": ship.x, "y": ship.y, "energy": ship.energy, "damage": ship.damage} 
                           for ship in self.ships],
            "targets_captured": [target.captured for target in self.targets]
        }
        
        return observation, rewards, done, info
        
    def _get_observation(self):
        """
        为每艘船构建观察结果
        
        返回:
            observations: 每艘船的观察数组
        """
        observations = []
        
        # 确保观察空间维度固定
        # 计算原始预期长度
        own_state_dim = 8
        target_info_dim = 6 * self.num_targets
        other_ships_dim = 9 * (self.num_ships - 1)
        obstacles_dim = 6 * self.num_obstacles
        events_dim = len(EventType)
        expected_obs_dim = own_state_dim + target_info_dim + other_ships_dim + obstacles_dim + events_dim
        
        for i, ship in enumerate(self.ships):
            # 船只自身状态
            own_state = [
                ship.x / self.world_size,                      # 归一化x坐标
                ship.y / self.world_size,                      # 归一化y坐标
                ship.vx / ship.max_speed,                      # 归一化x速度
                ship.vy / ship.max_speed,                      # 归一化y速度
                np.sin(ship.orientation),                      # 方向sin
                np.cos(ship.orientation),                      # 方向cos
                ship.energy / 100.0,                           # 归一化能量
                ship.damage / 100.0                            # 归一化损伤
            ]
            
            # 目标信息
            targets_info = []
            for target in self.targets:
                rel_x = (target.x - ship.x) / self.sensor_range
                rel_y = (target.y - ship.y) / self.sensor_range
                rel_vx = (target.vx - ship.vx) / ship.max_speed
                rel_vy = (target.vy - ship.vy) / ship.max_speed
                
                # 应用传感器噪声
                if 'sensor_malfunction' in ship.effects:
                    severity = ship.effects['sensor_malfunction'].get('severity', 0.5)
                    rel_x += np.random.normal(0, severity * 0.2)
                    rel_y += np.random.normal(0, severity * 0.2)
                    rel_vx += np.random.normal(0, severity * 0.1)
                    rel_vy += np.random.normal(0, severity * 0.1)
                
                target_info = [
                    rel_x,
                    rel_y,
                    rel_vx,
                    rel_vy,
                    target.radius / 3.0,                         # 归一化半径
                    1.0 if getattr(target, 'captured', False) else 0.0  # 是否被捕获
                ]
                targets_info.extend(target_info)
            
            # 填充目标信息到固定长度
            if len(targets_info) < target_info_dim:
                targets_info.extend([0.0] * (target_info_dim - len(targets_info)))
            elif len(targets_info) > target_info_dim:
                targets_info = targets_info[:target_info_dim]
            
            # 其他船只信息
            other_ships_info = []
            for j, other_ship in enumerate(self.ships):
                if i == j:  # 跳过自己
                    continue
                
                dist = ship.distance_to(other_ship)
                
                if dist <= self.communication_range and ship.communication_quality > 0.2:
                    # 船只在通信范围内
                    rel_x = (other_ship.x - ship.x) / self.communication_range
                    rel_y = (other_ship.y - ship.y) / self.communication_range
                    rel_vx = (other_ship.vx - ship.vx) / ship.max_speed
                    rel_vy = (other_ship.vy - ship.vy) / ship.max_speed
                    
                    # 应用通信质量影响
                    comm_noise = max(0, 1 - ship.communication_quality) * 0.5
                    rel_x += np.random.normal(0, comm_noise)
                    rel_y += np.random.normal(0, comm_noise)
                    rel_vx += np.random.normal(0, comm_noise)
                    rel_vy += np.random.normal(0, comm_noise)
                    
                    other_info = [
                        rel_x,
                        rel_y,
                        rel_vx,
                        rel_vy,
                        np.sin(other_ship.orientation),
                        np.cos(other_ship.orientation),
                        other_ship.energy / 100.0,
                        other_ship.damage / 100.0,
                        1.0 if other_ship.role == "leader" else 0.0  # 角色
                    ]
                else:
                    # 船只超出通信范围，使用占位值
                    other_info = [0.0] * 9
                    
                other_ships_info.extend(other_info)
            
            # 填充船只信息到固定长度
            if len(other_ships_info) < other_ships_dim:
                other_ships_info.extend([0.0] * (other_ships_dim - len(other_ships_info)))
            elif len(other_ships_info) > other_ships_dim:
                other_ships_info = other_ships_info[:other_ships_dim]
            
            # 障碍物信息
            obstacles_info = []
            for obs in self.obstacles:
                dist = ship.distance_to(obs)
                
                if dist <= self.sensor_range:
                    # 障碍物在传感器范围内
                    rel_x = (obs.x - ship.x) / self.sensor_range
                    rel_y = (obs.y - ship.y) / self.sensor_range
                    rel_vx = (obs.vx - ship.vx) / ship.max_speed
                    rel_vy = (obs.vy - ship.vy) / ship.max_speed
                    
                    # 应用传感器质量影响
                    sensor_noise = max(0, 1 - ship.sensor_quality) * 0.3
                    rel_x += np.random.normal(0, sensor_noise)
                    rel_y += np.random.normal(0, sensor_noise)
                    
                    obs_info = [
                        rel_x,
                        rel_y,
                        rel_vx,
                        rel_vy,
                        obs.radius / 3.0,  # 归一化半径
                        1.0 if obs.obstacle_type == "static" else
                        2.0 if obs.obstacle_type == "moving" else
                        3.0   # 障碍物类型编码
                    ]
                else:
                    # 障碍物超出传感器范围，使用占位值
                    obs_info = [0.0] * 6
                    
                obstacles_info.extend(obs_info)
            
            # 填充障碍物信息到固定长度
            if len(obstacles_info) < obstacles_dim:
                obstacles_info.extend([0.0] * (obstacles_dim - len(obstacles_info)))
            elif len(obstacles_info) > obstacles_dim:
                obstacles_info = obstacles_info[:obstacles_dim]
                
            # 环境事件信息
            events_info = []
            if self.enable_events:
                active_events = self.event_manager.events
                # 为每种事件类型创建一个标志位
                for event_type in EventType:
                    # 检查该类型的事件是否存在且影响这艘船
                    try:
                        event_active = any(e.event_type == event_type and e.is_entity_affected(ship) 
                                        for e in active_events)
                        events_info.append(1.0 if event_active else 0.0)
                    except Exception as e:
                        # 处理可能的错误
                        events_info.append(0.0)
            else:
                events_info = [0.0] * len(EventType)
            
            # 确保事件信息的长度正确
            if len(events_info) < events_dim:
                events_info.extend([0.0] * (events_dim - len(events_info)))
            elif len(events_info) > events_dim:
                events_info = events_info[:events_dim]
            
            # 组合所有信息
            ship_obs = np.array(
                own_state + 
                targets_info + 
                other_ships_info + 
                obstacles_info + 
                events_info, 
                dtype=np.float32
            )
            
            # 最终检查观察维度
            if len(ship_obs) != expected_obs_dim:
                print(f"Warning: Observation dimension mismatch. Expected {expected_obs_dim}, actual {len(ship_obs)}")
                # 调整维度
                if len(ship_obs) < expected_obs_dim:
                    ship_obs = np.concatenate([ship_obs, np.zeros(expected_obs_dim - len(ship_obs))])
                else:
                    ship_obs = ship_obs[:expected_obs_dim]
            
            observations.append(ship_obs)
            
        return np.array(observations)
        
    def _is_done(self):
        """检查训练是否完成"""
        # 超过最大步数
        if self.steps >= self.max_steps:
            return True
            
        # 所有目标被捕获
        if self.targets and all(getattr(target, 'captured', False) for target in self.targets):
            return True
            
        # 所有船只损坏
        if self.ships and all(ship.damage >= 100.0 for ship in self.ships):
            return True
            
        return False
        
    def _calculate_formation_quality(self):
        """计算船只编队质量"""
        if len(self.ships) <= 1:
            return 1.0
            
        # 计算船只之间的平均距离
        distances = []
        for i in range(len(self.ships)):
            for j in range(i+1, len(self.ships)):
                dist = self.ships[i].distance_to(self.ships[j])
                distances.append(dist)
                
        if not distances:
            return 0.0
            
        avg_distance = sum(distances) / len(distances)
        
        # 计算距离标准差
        if len(distances) > 1:
            std_dist = np.std(distances)
            uniformity = max(0, 1 - std_dist / avg_distance)
        else:
            uniformity = 1.0
            
        # 检查船只是否太靠近
        too_close_penalty = 0
        min_safe_distance = self.ships[0].radius * 2.5  # 假设所有船只半径相似
        for dist in distances:
            if dist < min_safe_distance:
                too_close_penalty += (min_safe_distance - dist) / min_safe_distance
                
        too_close_penalty = min(too_close_penalty, 1.0)
        
        return max(0, uniformity - too_close_penalty)
        
    def _calculate_encirclement_qualities(self):
        """为每个目标计算包围质量"""
        qualities = []
        
        for target in self.targets:
            if not self.ships:
                qualities.append(0.0)
                continue
                
            # 计算船只围绕目标的角度分布
            angles = []
            for ship in self.ships:
                angle = math.atan2(ship.y - target.y, ship.x - target.x)
                angles.append(angle)
                
            # 使用圆形统计学处理2π周期
            x_sum = sum(np.cos(angle) for angle in angles)
            y_sum = sum(np.sin(angle) for angle in angles)
            
            # 计算平均合成长度（0表示完美分布，1表示所有船只在同一方向）
            mean_resultant_length = np.sqrt(x_sum**2 + y_sum**2) / len(angles)
            
            # 计算角度分布质量（1是完美包围）
            angle_quality = 1 - mean_resultant_length
            
            # 检查船只是否在合适的距离
            good_distance_count = 0
            optimal_distance = target.radius + self.ships[0].radius + 2.0  # 假设所有船只半径相似
            for ship in self.ships:
                dist = ship.distance_to(target)
                if abs(dist - optimal_distance) < self.ships[0].radius:
                    good_distance_count += 1
                    
            distance_quality = good_distance_count / len(self.ships)
            
            # 组合角度分布和距离质量
            quality = 0.6 * angle_quality + 0.4 * distance_quality
            qualities.append(quality)
            
            # 更新目标的捕获进度（如果是MultiTarget）
            if hasattr(target, 'update_capture_progress'):
                target.update_capture_progress(quality)
                
        return qualities
        
    def render(self, mode='text'):
        """
        渲染环境状态
        
        参数:
            mode: 'text'或'rgb_array'
            
        返回:
            如果mode='rgb_array'，返回RGB数组，否则不返回
        """
        if mode == 'text':
            return self._render_text()
        elif mode == 'rgb_array':
            # 这里可以实现完整的可视化渲染
            # 由于需要较复杂的图形库支持，暂时返回空数组
            logger.warning("RGB渲染未实现，请使用文本模式")
            return np.zeros((300, 300, 3), dtype=np.uint8)
        else:
            logger.warning(f"不支持的渲染模式: {mode}，将使用文本模式")
            return self._render_text()
            
    def _render_text(self):
        """文本模式渲染"""
        print("\n========== Advanced Multi-Ship Environment Status ==========")
        print(f"Steps: {self.steps}/{self.max_steps}")
        
        # 目标信息
        print("\n--- Target Information ---")
        for i, target in enumerate(self.targets):
            # 格式化目标信息
            print(f"Target {i}: Position=({target.x:.1f}, {target.y:.1f}), "
                  f"Velocity=({target.vx:.1f}, {target.vy:.1f}), "
                  f"Radius={target.radius:.1f}, "
                  f"Captured={getattr(target, 'captured', False)}")
        
        # 船只信息
        print("\n--- Ship Information ---")
        for ship in self.ships:
            print(f"Ship {ship.ship_id}: Position=({ship.x:.1f}, {ship.y:.1f}), "
                  f"Velocity=({ship.vx:.1f}, {ship.vy:.1f}), "
                  f"Orientation={ship.orientation:.2f}, "
                  f"Energy={ship.energy:.1f}, Damage={ship.damage:.1f}")
        
        # 障碍物统计
        print(f"\n--- Obstacle Information (Total: {len(self.obstacles)}) ---")
        obstacle_types = {}
        for obs in self.obstacles:
            obs_type = getattr(obs, "obstacle_type", "static")
            obstacle_types[obs_type] = obstacle_types.get(obs_type, 0) + 1
        
        for obs_type, count in obstacle_types.items():
            print(f"{obs_type}: {count}")
        
        # 活跃事件
        active_events = self.event_manager.events if self.enable_events else []
        print(f"\n--- Active Events (Total: {len(active_events)}) ---")
        for event in active_events:
            location = "Global" if event.center_x is None else f"Location=({event.center_x:.1f}, {event.center_y:.1f})"
            print(f"{event.event_type.name}: Intensity={event.intensity:.1f}, {location}, Time remaining={event.duration - event.age:.1f}s")
        
        # 性能指标
        print("\n--- Performance Metrics ---")
        print(f"Formation Quality: {self.formation_quality:.2f}")
        for i, quality in enumerate(self.encirclement_qualities):
            print(f"Target {i} Encirclement Quality: {quality:.2f}")
        
        # 奖励信息
        print(f"Recent Average Reward: {np.mean(self.episode_rewards[-10:]):.2f}")
        
        return "Text rendering completed"
        
    def set_ship_configs(self, configs):
        """设置船只配置"""
        self.ship_configs = configs
        
    def set_obstacle_configs(self, configs):
        """设置障碍物配置"""
        self.obstacle_configs = configs
        
    def set_target_configs(self, configs):
        """设置目标配置"""
        self.target_configs = configs
        
    def seed(self, seed=None):
        """设置随机种子"""
        np.random.seed(seed)
        return [seed]
        
    def close(self):
        """关闭环境"""
        pass  # 无资源需要关闭
        
    def get_reward_stats(self):
        """获取奖励系统统计信息"""
        return self.reward_system.get_reward_stats()
        
    def add_obstacle(self, config):
        """动态添加障碍物"""
        if config.get("is_maze_obstacle", False):
            obstacle = MazeObstacle(**config)
        else:
            obstacle = Obstacle(**config)
            
        self.obstacles.append(obstacle)
        self.all_entities.append(obstacle)
        
    def add_target(self, config):
        """动态添加目标"""
        if config.get("is_multi_target", False):
            target = MultiTarget(**config)
        else:
            target = Target(**config)
            
        self.targets.append(target)
        self.all_entities.append(target)
        
    def add_ship(self, config):
        """动态添加船只"""
        ship_id = config.get("ship_id", len(self.ships))
        config["ship_id"] = ship_id
        ship = Ship(**config)
        
        self.ships.append(ship)
        self.all_entities.append(ship)
        
        # 更新动作空间和观察空间
        self.num_ships = len(self.ships)
        self._setup_action_space()
        self._setup_observation_space()
        
def demo_run():
    """Run a demo of the environment with visualizations"""
    env = AdvancedMultiShipEnv(
        num_ships=3, 
        num_obstacles=8,
        enable_events=True,
        event_frequency=0.01
    )
    
    obs = env.reset()
    print(f"Observation space shape: {obs.shape}")
    
    total_reward = 0
    for step in range(200):
        # Random actions for demo
        actions = np.random.uniform(-1, 1, size=(env.num_ships, 2))
        
        # Step the environment
        next_obs, rewards, done, info = env.step(actions)
        
        # Accumulate rewards
        step_reward = sum(rewards)
        total_reward += step_reward
        
        # Render every 5 steps
        if step % 5 == 0:
            env.render(mode='text')
            print(f"Step: {step}, Reward: {rewards}, Total reward: {total_reward:.2f}")
            
            if info.get('active_events'):
                print(f"Active events: {[e['type'] for e in info['active_events']]}")
                
        if done:
            if all(getattr(target, 'captured', False) for target in env.targets):
                print("All targets captured!")
            break
            
    print(f"\nTraining completed! Total steps: {env.steps}, Total reward: {total_reward:.2f}")
    
    # Get reward system statistics
    reward_stats = env.get_reward_stats()
    print(f"\nReward statistics: {reward_stats}")
    
    env.close()
    
    print("\nAdvanced configuration examples:")
    # Ship configurations
    ship_configs = [
        {
            "x": 10.0, "y": 10.0, "radius": 1.0,
            "max_speed": 3.0, "role": "leader",
            "energy": 100.0, "damage": 0.0
        },
        {
            "x": 15.0, "y": 10.0, "radius": 1.0,
            "max_speed": 2.5, "role": "follower"
        }
    ]
    
    # Obstacle configurations
    obstacle_configs = [
        {
            "x": 25.0, "y": 25.0, "radius": 2.0,
            "obstacle_type": "morphing",
            "morph_rate": 0.1, "min_scale": 0.5, "max_scale": 1.5
        },
        {
            "x": 15.0, "y": 30.0, "radius": 2.0,
            "obstacle_type": "moving", "behavior": "aggressive",
            "aggression": 0.7
        },
        {
            "is_maze_obstacle": True,
            "x": 35.0, "y": 15.0, "width": 10.0, "height": 2.0,
            "orientation": 0.7
        }
    ]
    
    # Target configurations
    target_configs = [
        {
            "x": 40.0, "y": 40.0, "radius": 2.0,
            "max_speed": 1.5, "behavior_mode": "evasive"
        },
        {
            "is_multi_target": True,
            "x": 20.0, "y": 40.0, "radius": 3.0,
            "sub_targets": [
                {"offset_x": -1.0, "offset_y": 0.0, "value": 50.0},
                {"offset_x": 1.0, "offset_y": 0.0, "value": 100.0}
            ]
        }
    ]
    
if __name__ == "__main__":
    demo_run() 