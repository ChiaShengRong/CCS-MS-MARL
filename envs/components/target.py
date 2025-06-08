import numpy as np
from .base_entity import BaseEntity

class Target(BaseEntity):
    """
    目标类，可以实现智能逃避行为和高级移动模式
    """
    def __init__(self, x, y, radius=1.5, max_speed=2.0, intelligence=0.5):
        super().__init__(x, y, radius, max_speed, entity_type="target")
        
        # 目标特有属性
        self.intelligence = intelligence  # 智能程度 (0-1)
        self.detection_radius = radius * 15  # 检测半径
        self.evasion_cooldown = 0  # 逃避冷却时间
        self.behavior_mode = "random"  # random, evasive, zigzag, etc.
        
        # 移动模式参数
        self.direction_change_prob = 0.05
        self.zigzag_timer = 0
        self.zigzag_period = 3.0
        self.zigzag_amplitude = 1.0
        self.spiral_angle = 0
        self.spiral_radius = 5.0
        self.spiral_growth = 0.1
        
        # 多目标场景的属性
        self.priority = 1.0  # 目标优先级
        self.captured = False  # 被完全包围
        self.value = 100.0  # 目标价值
        
    def update(self, dt, env_state):
        """更新目标状态"""
        # 检查当前行为模式并更新
        if self.behavior_mode == "random":
            self._random_movement(dt)
        elif self.behavior_mode == "evasive":
            self._evasive_movement(dt, env_state)
        elif self.behavior_mode == "zigzag":
            self._zigzag_movement(dt)
        elif self.behavior_mode == "spiral":
            self._spiral_movement(dt)
            
        # 更新逃避冷却时间
        if self.evasion_cooldown > 0:
            self.evasion_cooldown -= dt
            
        # 应用移动
        super().move(dt)
        
        # 处理边界碰撞
        if "world_size" in env_state:
            self.bounce(env_state["world_size"])
            
    def _random_movement(self, dt):
        """随机移动，偶尔改变方向"""
        # 有一定概率改变方向
        if np.random.random() < self.direction_change_prob:
            angle = np.random.uniform(0, 2 * np.pi)
            speed = np.random.uniform(0, self.max_speed)
            self.vx = speed * np.cos(angle)
            self.vy = speed * np.sin(angle)
            
        # 添加小的随机扰动
        self.vx += np.random.normal(0, 0.1)
        self.vy += np.random.normal(0, 0.1)
        
        # 确保速度不超过最大值
        speed = np.sqrt(self.vx**2 + self.vy**2)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            self.vx *= scale
            self.vy *= scale
            
    def _evasive_movement(self, dt, env_state):
        """智能逃避行为"""
        ships = env_state.get("ships", [])
        
        if not ships or self.evasion_cooldown > 0:
            # 如果没有船只或在冷却中，使用随机移动
            self._random_movement(dt)
            return
            
        # 计算附近船只的平均位置
        nearby_ships = []
        for ship in ships:
            if self.distance_to(ship) < self.detection_radius:
                nearby_ships.append(ship)
                
        if not nearby_ships:
            self._random_movement(dt)
            return
            
        # 根据智能程度，混合随机和逃避行为
        if np.random.random() > self.intelligence:
            self._random_movement(dt)
            return
            
        # 计算船只分布，识别包围模式
        surrounding_directions = {}
        for i in range(8):  # 将周围空间分为8个扇区
            surrounding_directions[i] = 0
            
        for ship in nearby_ships:
            angle = self.angle_to(ship)
            sector = int(((angle + np.pi) / (2 * np.pi) * 8) % 8)
            surrounding_directions[sector] += 1
            
        # 寻找最少船只的扇区
        min_ships = float('inf')
        best_sector = 0
        
        for sector, count in surrounding_directions.items():
            if count < min_ships:
                min_ships = count
                best_sector = sector
                
        # 向最空旷的方向逃跑
        escape_angle = best_sector * 2 * np.pi / 8 - np.pi
        self.vx = self.max_speed * np.cos(escape_angle)
        self.vy = self.max_speed * np.sin(escape_angle)
        
        # 设置逃避冷却时间
        self.evasion_cooldown = np.random.uniform(1.0, 3.0)
        
    def _zigzag_movement(self, dt):
        """Z字形移动模式"""
        # 更新zigzag计时器
        self.zigzag_timer += dt
        
        # 基础方向
        base_angle = self.orientation
        
        # 添加正弦波扰动
        wobble = np.sin(self.zigzag_timer * 2 * np.pi / self.zigzag_period) * self.zigzag_amplitude
        
        # 计算最终方向
        final_angle = base_angle + wobble
        
        # 设置速度
        speed = self.max_speed * 0.8  # 稍微降低速度以便更好控制
        self.vx = speed * np.cos(final_angle)
        self.vy = speed * np.sin(final_angle)
        
    def _spiral_movement(self, dt):
        """螺旋形移动模式"""
        # 更新螺旋角度
        self.spiral_angle += dt
        
        # 计算螺旋半径
        self.spiral_radius += self.spiral_growth * dt
        if self.spiral_radius > 15:
            self.spiral_radius = 5.0  # 重置
            
        # 计算螺旋速度方向
        speed_angle = self.spiral_angle + np.pi/2  # 切线方向
        
        # 设置速度
        self.vx = self.max_speed * np.cos(speed_angle)
        self.vy = self.max_speed * np.sin(speed_angle)
        
    def set_behavior(self, behavior_mode, intelligence=None):
        """设置目标行为模式"""
        self.behavior_mode = behavior_mode
        
        if intelligence is not None:
            self.intelligence = intelligence
            
        # 根据行为模式调整参数
        if behavior_mode == "zigzag":
            self.zigzag_period = np.random.uniform(2.0, 5.0)
            self.zigzag_amplitude = np.random.uniform(0.5, 1.5)
        elif behavior_mode == "spiral":
            self.spiral_radius = np.random.uniform(3.0, 8.0)
            self.spiral_growth = np.random.uniform(0.05, 0.2)
            
class MultiTarget(Target):
    """多目标场景中的目标，具有特殊属性和行为"""
    def __init__(self, x, y, radius=1.5, max_speed=2.0, target_type="standard", value=100.0):
        super().__init__(x, y, radius, max_speed)
        
        # 多目标特有属性
        self.target_type = target_type  # standard, high_value, fast, etc.
        self.value = value  # 捕获目标的价值
        self.capture_progress = 0.0  # 被捕获进度 (0-1)
        self.capture_threshold = 0.8  # 达到此值视为被捕获
        self.is_priority = False  # 是否为当前优先目标
        
        # 根据类型设置属性
        if target_type == "high_value":
            self.value *= 2.0
            self.max_speed *= 0.8  # 更慢
        elif target_type == "fast":
            self.value *= 0.7
            self.max_speed *= 1.5  # 更快
        elif target_type == "small":
            self.radius *= 0.7
            self.value *= 0.8
            
    def update_capture_progress(self, surrounding_quality):
        """更新被捕获进度"""
        # 当船只包围目标时，增加捕获进度
        if surrounding_quality > 0.5:
            self.capture_progress += surrounding_quality * 0.01
        else:
            # 否则缓慢减少
            self.capture_progress = max(0, self.capture_progress - 0.002)
            
        # 检查是否被捕获
        if self.capture_progress >= self.capture_threshold:
            self.captured = True
            
        return self.capture_progress 