import numpy as np
from enum import Enum

class EventType(Enum):
    """环境事件类型"""
    STORM = 1       # 风暴减缓移动速度
    FOG = 2         # 雾气减少视野/通信
    CURRENT = 3     # 水流影响运动方向
    SOLAR_FLARE = 4 # 太阳耀斑干扰通信
    OBSTACLE_SPAWN = 5  # 生成新障碍物
    ENERGY_FIELD = 6    # 能量场，恢复能量
    BONUS_TARGET = 7    # 额外目标出现

class EnvironmentEvent:
    """
    环境事件基类，代表环境中的临时变化
    """
    def __init__(self, event_type, duration, intensity=1.0, 
                 center_x=None, center_y=None, radius=None):
        self.event_type = event_type
        self.duration = duration  # 持续时间（秒）
        self.intensity = intensity  # 强度 (0-1)
        self.age = 0  # 事件已存在的时间
        self.active = True
        
        # 位置相关（有些事件是局部的，有些是全局的）
        self.center_x = center_x  # 如果是None，表示全局事件
        self.center_y = center_y
        self.radius = radius
        
        # 特效参数
        self.effect_params = {}
        
    def update(self, dt):
        """更新事件状态"""
        self.age += dt
        if self.age >= self.duration:
            self.active = False
            
        # 实现具体事件类型的更新逻辑
        if self.event_type == EventType.STORM:
            # 风暴可能会随时间变化强度
            self.intensity = max(0, self.intensity - 0.02 * dt)
        elif self.event_type == EventType.FOG:
            # 雾气可能会扩散
            if self.radius:
                self.radius += 2.0 * dt
                
    def is_entity_affected(self, entity):
        """检查实体是否受到事件影响"""
        # 如果是全局事件，影响所有实体
        if self.center_x is None or self.center_y is None or self.radius is None:
            return True
            
        # 计算实体到事件中心的距离
        distance = np.sqrt((entity.x - self.center_x)**2 + (entity.y - self.center_y)**2)
        
        # 根据距离和半径确定影响
        return distance <= self.radius
        
    def apply_effect(self, entity):
        """将事件效果应用于实体"""
        # 检查实体是否受影响
        try:
            if not self.is_entity_affected(entity):
                return
        except Exception as e:
            # 如果检查失败，默认为不受影响
            print(f"Event effect check error: {e}")
            return
            
        if self.event_type == EventType.STORM:
            # 风暴减缓移动
            entity.add_effect("storm_slow", {
                "duration": 0.5,  # 短期效果，需要持续应用
                "speed_multiplier": max(0.4, 1.0 - self.intensity * 0.6)
            })
        elif self.event_type == EventType.FOG:
            # 雾气减少视野
            if hasattr(entity, "sensor_quality"):
                entity.sensor_quality = max(0.2, 1.0 - self.intensity * 0.8)
        elif self.event_type == EventType.CURRENT:
            # 水流影响方向
            # 计算水流矢量
            flow_angle = self.effect_params.get("flow_angle", 0)
            flow_strength = self.intensity * 2.0  # 水流力度
            
            # 应用漂移效果
            entity.vx += flow_strength * np.cos(flow_angle) * 0.1
            entity.vy += flow_strength * np.sin(flow_angle) * 0.1
        elif self.event_type == EventType.SOLAR_FLARE:
            # 太阳耀斑影响通信
            if hasattr(entity, "communication_quality"):
                entity.communication_quality = max(0.1, 1.0 - self.intensity * 0.9)
        elif self.event_type == EventType.ENERGY_FIELD:
            # 能量场恢复能量
            if hasattr(entity, "energy"):
                entity.energy = min(100, entity.energy + self.intensity * 0.5)

class EventManager:
    """
    管理环境事件的生成、更新和移除
    """
    def __init__(self, event_frequency=0.005, max_concurrent_events=3):
        self.events = []  # 当前活跃的事件
        self.event_frequency = event_frequency  # 每步生成新事件的概率
        self.max_concurrent_events = max_concurrent_events
        self.time_since_last_event = 0
        self.world_size = 50  # 默认世界大小
        
    def set_world_size(self, world_size):
        """设置世界大小，用于事件定位"""
        self.world_size = world_size
        
    def update(self, dt, env_state):
        """更新所有事件，并可能生成新事件"""
        # 更新现有事件
        active_events = []
        for event in self.events:
            event.update(dt)
            if event.active:
                active_events.append(event)
                
        # 移除结束的事件
        self.events = active_events
        
        # 可能生成新事件
        self.time_since_last_event += dt
        if (len(self.events) < self.max_concurrent_events and 
            np.random.random() < self.event_frequency * self.time_since_last_event):
            self._generate_random_event(env_state)
            self.time_since_last_event = 0
            
    def apply_events(self, entities):
        """将所有事件效果应用于实体列表"""
        for entity in entities:
            for event in self.events:
                event.apply_effect(entity)
                
    def _generate_random_event(self, env_state):
        """生成随机环境事件"""
        # 随机选择事件类型
        event_type = np.random.choice(list(EventType))
        
        # 设置事件参数
        duration = np.random.uniform(5.0, 20.0)  # 持续5-20秒
        intensity = np.random.uniform(0.3, 1.0)  # 强度0.3-1.0
        
        # 某些事件是局部的
        is_local = np.random.random() < 0.7  # 70%概率是局部事件
        center_x = center_y = radius = None
        
        if is_local:
            center_x = np.random.uniform(0, self.world_size)
            center_y = np.random.uniform(0, self.world_size)
            radius = np.random.uniform(5.0, 15.0)
        
        # 创建事件
        event = EnvironmentEvent(
            event_type=event_type,
            duration=duration,
            intensity=intensity,
            center_x=center_x,
            center_y=center_y,
            radius=radius
        )
        
        # 设置特定事件类型的参数
        if event_type == EventType.CURRENT:
            event.effect_params["flow_angle"] = np.random.uniform(0, 2 * np.pi)
        elif event_type == EventType.OBSTACLE_SPAWN:
            # 通知环境生成新障碍物
            # 如果是OBSTACLE_SPAWN事件，必须有位置
            if center_x is None or center_y is None:
                center_x = np.random.uniform(0, self.world_size)
                center_y = np.random.uniform(0, self.world_size)
                event.center_x = center_x
                event.center_y = center_y
                event.radius = np.random.uniform(5.0, 15.0)
                
            env_state["spawn_obstacle"] = True
            env_state["obstacle_params"] = {
                "x": center_x,
                "y": center_y,
                "radius": np.random.uniform(1.0, 3.0),
                "is_moving": np.random.random() < 0.5
            }
            
        # 添加到事件列表
        self.events.append(event)
        
        return event
    
    def get_active_event_info(self):
        """获取活跃事件的描述信息"""
        event_info = []
        for event in self.events:
            info = {
                "type": event.event_type.name,
                "duration_left": event.duration - event.age,
                "intensity": event.intensity,
                "is_global": event.center_x is None
            }
            
            if event.center_x is not None:
                info["position"] = (event.center_x, event.center_y)
                info["radius"] = event.radius
                
            event_info.append(info)
            
        return event_info 