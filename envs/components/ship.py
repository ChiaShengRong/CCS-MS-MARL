import numpy as np
from .base_entity import BaseEntity

class Ship(BaseEntity):
    """
    船只类，实现了高级船只能力和行为
    """
    def __init__(self, x, y, radius=1.0, max_speed=5.0, max_angular_vel=1.0, 
                fixed_speed=None, role="follower", ship_id=0):
        super().__init__(x, y, radius, max_speed, entity_type="ship")
        
        # 船只特有属性
        self.ship_id = ship_id
        self.max_angular_vel = max_angular_vel
        self.length = radius * 2.0  # 椭圆形状
        self.width = radius
        self.fixed_speed = fixed_speed  # 固定速度模式
        
        # 高级属性
        self.role = role  # "leader" 或 "follower"
        self.sensor_quality = 1.0  # 传感器质量系数（影响观测噪声）
        self.communication_quality = 1.0  # 通信质量系数
        self.energy = 100.0  # 能量水平 (0-100)
        self.damage = 0.0  # 损伤水平 (0-100)
        
        # 历史和记忆
        self.position_history = []  # 记录最近的位置历史
        self.memory_capacity = 10  # 历史记录最大长度
        
        # 决策变量
        self.target_x = None  # 当前目标位置
        self.target_y = None
        self.current_action = [0, 0]  # 当前执行的动作
        self.recent_rewards = []  # 记录最近奖励
        
    def apply_action(self, action, dt):
        """
        应用控制动作到船只
        
        参数:
            action[0]: 线性加速度 (-1 到 1) 或在固定速度模式下不使用
            action[1]: 角速度变化 (-1 到 1)
        """
        self.current_action = action.copy()
        
        # 转向控制
        angular_vel = action[1] * self.max_angular_vel
        
        # 基于损伤和效果调整控制效率
        control_efficiency = 1.0 - (self.damage / 200.0)  # 损伤降低一半控制效率
        angular_vel *= control_efficiency
        
        # 更新方向
        self.orientation += angular_vel * dt
        self.orientation = self.orientation % (2 * np.pi)  # 标准化到 [0, 2π]
        
        # 速度控制
        if self.fixed_speed is None:
            # 传统模式：使用加速度控制
            linear_accel = action[0] * 2.0 * control_efficiency
            
            # 更新速度大小
            speed = np.sqrt(self.vx**2 + self.vy**2)
            
            # 能量不足时速度受限
            energy_factor = max(0.3, self.energy / 100.0)
            speed += linear_accel * dt
            speed = np.clip(speed, 0, self.max_speed * energy_factor)
        else:
            # 固定速度模式
            energy_factor = max(0.3, self.energy / 100.0)
            speed = self.fixed_speed * energy_factor
        
        # 基于方向和速度更新速度分量
        self.vx = speed * np.cos(self.orientation)
        self.vy = speed * np.sin(self.orientation)
        
        # 更新能量（移动消耗能量）
        speed_ratio = np.sqrt(self.vx**2 + self.vy**2) / self.max_speed
        energy_consumption = 0.05 * speed_ratio + 0.02 * abs(angular_vel) / self.max_angular_vel
        self.energy = max(0, self.energy - energy_consumption)
        
    def update(self, dt, env_state):
        """更新船只状态"""
        # 记录位置历史
        self.position_history.append((self.x, self.y))
        if len(self.position_history) > self.memory_capacity:
            self.position_history.pop(0)
            
        # 模拟传感器噪声和故障
        if 'add_sensor_noise' in env_state and env_state['add_sensor_noise']:
            # 传感器在恶劣条件下更容易出错
            if np.random.random() < 0.05 * (1 - self.sensor_quality):
                # 传感器暂时故障
                self.add_effect('sensor_malfunction', {
                    'duration': np.random.uniform(0.5, 2.0),
                    'severity': np.random.uniform(0.3, 0.8)
                })
                
        # 能量恢复（停止时恢复更快）
        speed = np.sqrt(self.vx**2 + self.vy**2)
        if speed < 0.1 * self.max_speed:
            # 静止状态恢复更快
            self.energy = min(100, self.energy + 0.1)
        else:
            # 移动状态恢复较慢
            self.energy = min(100, self.energy + 0.02)
            
        # 应用移动
        super().move(dt)
        
    def predict_position(self, time_ahead):
        """预测未来位置，用于高级决策"""
        future_x = self.x + self.vx * time_ahead
        future_y = self.y + self.vy * time_ahead
        return future_x, future_y
        
    def calculate_interception_point(self, target, time_horizon=2.0):
        """计算拦截目标的最佳点"""
        # 简单预测目标未来位置
        future_target_x = target.x + target.vx * time_horizon
        future_target_y = target.y + target.vy * time_horizon
        
        # 最大可到达距离
        max_distance = self.max_speed * time_horizon
        
        # 当前到预测点的距离
        to_target_distance = np.sqrt((future_target_x - self.x)**2 + (future_target_y - self.y)**2)
        
        # 如果可以到达，直接返回预测点
        if to_target_distance <= max_distance:
            return future_target_x, future_target_y
            
        # 否则返回朝向预测点方向的最远可达点
        angle = np.arctan2(future_target_y - self.y, future_target_x - self.x)
        return self.x + max_distance * np.cos(angle), self.y + max_distance * np.sin(angle)
        
    def get_formation_position(self, leader, target, formation_radius, ship_index, total_ships):
        """计算编队中的理想位置"""
        # 如果是领导者，保持当前位置
        if self.role == "leader":
            return self.x, self.y
            
        # 基于领导者位置和目标计算编队位置
        leader_to_target_angle = np.arctan2(target.y - leader.y, target.x - leader.x)
        
        # 计算这艘船在编队中的角度偏移
        angle_offset = 2 * np.pi * ship_index / total_ships
        formation_angle = leader_to_target_angle + angle_offset
        
        # 计算编队中的期望位置
        formation_x = leader.x + formation_radius * np.cos(formation_angle)
        formation_y = leader.y + formation_radius * np.sin(formation_angle)
        
        return formation_x, formation_y
        
    def take_damage(self, amount):
        """受到伤害，影响船只性能"""
        self.damage = min(100.0, self.damage + amount)
        if self.damage > 80:
            # 严重损伤时降低最大速度
            self.max_speed *= 0.8
            
    def repair(self, amount):
        """修复伤害"""
        old_damage = self.damage
        self.damage = max(0.0, self.damage - amount)
        
        # 如果从严重损伤状态恢复，恢复最大速度
        if old_damage > 80 and self.damage <= 80:
            self.max_speed /= 0.8
            
    def record_reward(self, reward):
        """记录获得的奖励，用于分析性能"""
        self.recent_rewards.append(reward)
        if len(self.recent_rewards) > 20:
            self.recent_rewards.pop(0)
            
    def get_average_reward(self):
        """获取平均奖励"""
        if not self.recent_rewards:
            return 0.0
        return sum(self.recent_rewards) / len(self.recent_rewards)
        
    def get_speed(self):
        """获取当前速度大小"""
        return np.sqrt(self.vx**2 + self.vy**2) 