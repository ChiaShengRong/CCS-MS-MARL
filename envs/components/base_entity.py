import numpy as np
from abc import ABC, abstractmethod

class BaseEntity(ABC):
    """
    所有环境实体的抽象基类，提供基本的物理特性和行为
    """
    def __init__(self, x, y, radius, max_speed=0.0, entity_type="generic"):
        # 位置和物理属性
        self.x = x
        self.y = y
        self.vx = 0.0
        self.vy = 0.0
        self.radius = radius
        self.max_speed = max_speed
        self.orientation = 0.0  # 方向（弧度）
        
        # 实体类型和状态
        self.entity_type = entity_type
        self.active = True
        self.age = 0  # 实体存在的时间步
        
        # 特殊效果和属性
        self.effects = {}  # 环境效果（如暴风雨减速等）
        self.properties = {}  # 自定义属性
        
    def move(self, dt):
        """基本移动功能，根据当前速度更新位置"""
        if not self.active:
            return
            
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.age += 1
        
        # 应用环境效果
        self._apply_effects(dt)
        
    def _apply_effects(self, dt):
        """应用当前作用于实体的所有效果"""
        # 处理所有激活的效果，例如速度减缓、状态改变等
        to_remove = []
        for effect_name, effect in self.effects.items():
            # 更新效果持续时间
            effect['duration'] -= dt
            
            # 如果效果已经过期，标记为删除
            if effect['duration'] <= 0:
                to_remove.append(effect_name)
                continue
                
            # 应用效果（例如速度修改）
            if 'speed_multiplier' in effect:
                # 减缓或加速
                speed = np.sqrt(self.vx**2 + self.vy**2)
                if speed > 0:
                    direction = np.arctan2(self.vy, self.vx)
                    modified_speed = speed * effect['speed_multiplier']
                    self.vx = modified_speed * np.cos(direction)
                    self.vy = modified_speed * np.sin(direction)
        
        # 移除过期效果
        for effect_name in to_remove:
            del self.effects[effect_name]
            
    def add_effect(self, effect_name, effect_data):
        """向实体添加一个效果"""
        self.effects[effect_name] = effect_data
        
    def set_velocity(self, vx, vy):
        """设置速度，确保不超过最大速度"""
        speed = np.sqrt(vx**2 + vy**2)
        if speed > self.max_speed and speed > 0:
            scale = self.max_speed / speed
            self.vx = vx * scale
            self.vy = vy * scale
        else:
            self.vx = vx
            self.vy = vy
            
    def distance_to(self, other_entity):
        """计算与另一个实体的距离"""
        return np.sqrt((self.x - other_entity.x)**2 + (self.y - other_entity.y)**2)
        
    def is_colliding_with(self, other_entity):
        """检查是否与另一个实体碰撞"""
        return self.distance_to(other_entity) < (self.radius + other_entity.radius)
        
    def angle_to(self, other_entity):
        """计算指向另一个实体的角度"""
        return np.arctan2(other_entity.y - self.y, other_entity.x - self.x)
        
    def bounce(self, world_size):
        """边界反弹处理"""
        bounced = False
        
        # 检查x边界
        if self.x - self.radius < 0:
            self.x = self.radius
            self.vx = abs(self.vx)  # 反向x速度
            bounced = True
        elif self.x + self.radius > world_size:
            self.x = world_size - self.radius
            self.vx = -abs(self.vx)  # 反向x速度
            bounced = True
            
        # 检查y边界
        if self.y - self.radius < 0:
            self.y = self.radius
            self.vy = abs(self.vy)  # 反向y速度
            bounced = True
        elif self.y + self.radius > world_size:
            self.y = world_size - self.radius
            self.vy = -abs(self.vy)  # 反向y速度
            bounced = True
            
        return bounced
        
    @abstractmethod
    def update(self, dt, env_state):
        """
        更新实体状态，需要子类实现
        
        参数:
            dt: 时间步长
            env_state: 包含环境状态的字典
        """
        pass 