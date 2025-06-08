import numpy as np
from .base_entity import BaseEntity

class Obstacle(BaseEntity):
    """障碍物基类，支持静态和动态障碍物"""
    def __init__(self, x, y, radius, vx=0, vy=0, max_speed=1.0, 
                 obstacle_type="static", behavior="passive"):
        super().__init__(x, y, radius, max_speed, entity_type="obstacle")
        
        # 初始化速度
        self.vx = vx
        self.vy = vy
        
        # 障碍物类型和行为
        self.obstacle_type = obstacle_type  # static, moving, morphing, etc.
        self.behavior = behavior  # passive, aggressive, defensive, etc.
        
        # 变形障碍物的属性
        self.original_radius = radius
        self.min_radius = radius * 0.5
        self.max_radius = radius * 1.5
        self.morph_rate = 0.0  # 变形率，0表示不变形
        self.morph_direction = 1  # 1: 增大, -1: 缩小
        
        # 智能障碍物的属性
        self.target_ship = None  # 追踪的目标船只
        self.aggression = 0.0  # 攻击性 (0-1)
        self.detection_radius = radius * 5  # 检测半径
        self.decision_cooldown = 0  # 决策冷却时间
        
    def update(self, dt, env_state):
        """更新障碍物状态"""
        # 处理变形障碍物
        if self.obstacle_type == "morphing" and self.morph_rate > 0:
            self._update_morphing(dt)
            
        # 处理智能移动障碍物
        if self.behavior in ["aggressive", "defensive", "smart"] and self.decision_cooldown <= 0:
            self._update_behavior(env_state)
            self.decision_cooldown = np.random.uniform(0.5, 2.0)  # 设置决策冷却
        else:
            self.decision_cooldown -= dt
        
        # 移动障碍物
        super().move(dt)
        
        # 处理边界碰撞
        if "world_size" in env_state:
            self.bounce(env_state["world_size"])
            
    def _update_morphing(self, dt):
        """更新变形障碍物的大小"""
        # 按照变形方向和速率改变半径
        self.radius += self.morph_direction * self.morph_rate * dt
        
        # 检查是否达到最大/最小半径并反转方向
        if self.radius >= self.max_radius:
            self.radius = self.max_radius
            self.morph_direction = -1
        elif self.radius <= self.min_radius:
            self.radius = self.min_radius
            self.morph_direction = 1
            
    def _update_behavior(self, env_state):
        """更新智能障碍物的行为"""
        ships = env_state.get("ships", [])
        
        if not ships:
            return
            
        if self.behavior == "aggressive":
            # 寻找最近的船只并追踪
            closest_ship = None
            min_dist = float('inf')
            
            for ship in ships:
                dist = self.distance_to(ship)
                if dist < min_dist and dist < self.detection_radius:
                    min_dist = dist
                    closest_ship = ship
                    
            if closest_ship:
                self.target_ship = closest_ship
                self._chase_target()
                
        elif self.behavior == "defensive":
            # 远离所有船只
            avg_x, avg_y = 0, 0
            count = 0
            
            for ship in ships:
                dist = self.distance_to(ship)
                if dist < self.detection_radius:
                    avg_x += ship.x
                    avg_y += ship.y
                    count += 1
                    
            if count > 0:
                avg_x /= count
                avg_y /= count
                # 远离平均位置
                angle = np.arctan2(self.y - avg_y, self.x - avg_x)
                speed = self.max_speed * min(1.0, self.aggression)
                self.vx = speed * np.cos(angle)
                self.vy = speed * np.sin(angle)
                
        elif self.behavior == "smart":
            # 智能行为：阻挡船只接近目标
            target = env_state.get("target")
            if not target:
                return
                
            # 找出离目标最近的船
            closest_ship = None
            min_dist_to_target = float('inf')
            
            for ship in ships:
                dist = ship.distance_to(target)
                if dist < min_dist_to_target:
                    min_dist_to_target = dist
                    closest_ship = ship
                    
            if closest_ship and self.distance_to(closest_ship) < self.detection_radius:
                # 计算船只和目标之间的中点
                intercept_x = (closest_ship.x + target.x) / 2
                intercept_y = (closest_ship.y + target.y) / 2
                
                # 移动到拦截点
                angle = np.arctan2(intercept_y - self.y, intercept_x - self.x)
                speed = self.max_speed
                self.vx = speed * np.cos(angle)
                self.vy = speed * np.sin(angle)
                
    def _chase_target(self):
        """追踪目标船只"""
        if not self.target_ship:
            return
            
        # 计算追踪方向
        angle = self.angle_to(self.target_ship)
        
        # 设置速度
        speed = self.max_speed * min(1.0, self.aggression)
        self.vx = speed * np.cos(angle)
        self.vy = speed * np.sin(angle)
        
    def set_behavior(self, behavior, aggression=0.5):
        """设置障碍物行为"""
        self.behavior = behavior
        self.aggression = aggression
        
        # 根据行为调整最大速度
        if behavior == "passive":
            self.max_speed *= 0.5
        elif behavior == "aggressive":
            self.max_speed *= 1.2
            
    def configure_morphing(self, morph_rate, min_scale=0.5, max_scale=1.5):
        """配置变形障碍物"""
        self.obstacle_type = "morphing"
        self.morph_rate = morph_rate
        self.min_radius = self.original_radius * min_scale
        self.max_radius = self.original_radius * max_scale
        
class MazeObstacle(Obstacle):
    """迷宫型障碍物，可以创建墙壁和通道"""
    def __init__(self, x, y, width, height, orientation=0):
        # 使用最大尺寸作为半径（近似）
        radius = max(width, height) / 2
        super().__init__(x, y, radius, 0, 0, 0, obstacle_type="maze")
        
        # 矩形特有属性
        self.width = width
        self.height = height
        self.orientation = orientation  # 弧度
        
    def is_colliding_with(self, entity):
        """检查矩形障碍物与实体的碰撞"""
        # 转换为障碍物坐标系
        dx = entity.x - self.x
        dy = entity.y - self.y
        
        # 旋转坐标以处理障碍物方向
        rotated_x = dx * np.cos(-self.orientation) - dy * np.sin(-self.orientation)
        rotated_y = dx * np.sin(-self.orientation) + dy * np.cos(-self.orientation)
        
        # 计算最近点
        closest_x = np.clip(rotated_x, -self.width/2, self.width/2)
        closest_y = np.clip(rotated_y, -self.height/2, self.height/2)
        
        # 如果最近点就是实体中心，说明实体在矩形内部
        if closest_x == rotated_x and closest_y == rotated_y:
            return True
            
        # 计算距离
        distance = np.sqrt((rotated_x - closest_x)**2 + (rotated_y - closest_y)**2)
        return distance < entity.radius
        
    def update(self, dt, env_state):
        """迷宫障碍物通常是静态的"""
        # 静态障碍物，不需要更新位置
        pass 