import numpy as np
import math

class RewardSystem:
    """
    高级奖励系统，实现层次化奖励、协作奖励和高级包围策略奖励
    """
    def __init__(
        self,
        # 基础奖励参数
        target_reward=1.0,
        obstacle_penalty=10.0,
        boundary_penalty=5.0,
        formation_reward_weight=0.5,
        encirclement_reward_weight=2.0,
        
        # 进阶奖励参数
        progress_reward_scale=0.5,
        cooperation_reward_scale=0.8,
        leadership_reward_scale=0.3,
        prediction_reward_scale=1.0,
        gap_penalty_scale=0.7,
        
        # 调整参数
        adaptive_reward_scale=True,
        reward_normalization=True,
        
        # 新增参数：情景分支奖励参数
        scenario_reward_scale=1.0,
        
        # 新增参数：阶段性奖励参数
        phase_reward_scale=0.8,
        
        # 新增参数：基于潜在场的奖励参数
        potential_field_scale=1.2,
        repulsion_range=5.0,
        max_repulsion=8.0,
        
        # 新增参数：自适应学习与反馈
        adaptive_feedback_enabled=True,
        sensor_weight=0.5,
        risk_sensitivity=1.0,
        feedback_window=100,
        min_adaptive_scale=0.5,
        max_adaptive_scale=2.0
    ):
        # 基础奖励参数
        self.target_reward = target_reward
        self.obstacle_penalty = obstacle_penalty
        self.boundary_penalty = boundary_penalty
        self.formation_reward_weight = formation_reward_weight
        self.encirclement_reward_weight = encirclement_reward_weight
        
        # 进阶奖励参数
        self.progress_reward_scale = progress_reward_scale
        self.cooperation_reward_scale = cooperation_reward_scale
        self.leadership_reward_scale = leadership_reward_scale
        self.prediction_reward_scale = prediction_reward_scale
        self.gap_penalty_scale = gap_penalty_scale
        
        # 调整参数
        self.adaptive_reward_scale = adaptive_reward_scale
        self.reward_normalization = reward_normalization
        
        # 新增参数：情景分支奖励参数
        self.scenario_reward_scale = scenario_reward_scale
        
        # 新增参数：阶段性奖励参数
        self.phase_reward_scale = phase_reward_scale
        
        # 新增参数：基于潜在场的奖励参数
        self.potential_field_scale = potential_field_scale
        self.repulsion_range = repulsion_range
        self.max_repulsion = max_repulsion
        
        # 新增参数：自适应学习与反馈
        self.adaptive_feedback_enabled = adaptive_feedback_enabled
        self.sensor_weight = sensor_weight
        self.risk_sensitivity = risk_sensitivity
        self.feedback_window = feedback_window
        self.min_adaptive_scale = min_adaptive_scale
        self.max_adaptive_scale = max_adaptive_scale
        
        # 自适应学习数据结构
        self.risk_history = []  # 风险指标历史
        self.density_map = {}   # 障碍物密度图
        self.velocity_risk_map = {}  # 速度风险图
        self.ship_risk_scores = {}  # 每艘船的风险评分
        self.adaptive_scales = {}   # 每种奖励的自适应比例
        
        # 训练进度跟踪
        self.episode_count = 0
        self.max_episodes = 1000  # 预计总训练轮数
        self.episode_progress = 0.0  # 当前轮内进度
        
        # 历史统计
        self.reward_history = []
        self.formation_history = []
        self.encirclement_history = []
        
        # 内部状态
        self.leader_id = None  # 领导船只的ID
        self.leader_selection_cooldown = 0
        
        # 区域划分缓存
        self.region_cache = {}
        
        # 阶段状态信息
        self.current_phase = "initial"  # 初始阶段
        self.phase_transition_times = {}  # 记录阶段转换的步数
        
        # 初始化自适应比例
        self._init_adaptive_scales()
        
    def _init_adaptive_scales(self):
        """初始化各奖励组件的自适应比例"""
        self.adaptive_scales = {
            "obstacle": 1.0,
            "boundary": 1.0,
            "target": 1.0,
            "formation": 1.0,
            "encirclement": 1.0,
            "progress": 1.0,
            "cooperation": 1.0,
            "leadership": 1.0,
            "prediction": 1.0,
            "gap_penalty": 1.0,
            "scenario": 1.0,
            "phase": 1.0,
            "potential_field": 1.0,
            "following": 1.0,            # 添加跟随奖励比例
            "future_position": 1.0,      # 添加未来位置预测奖励比例
            "open_approach_reward": 1.0, # 添加开放接近奖励比例
            "open_speed_reward": 1.0,    # 添加开放速度奖励比例
            "approach_target": 1.0,      # 添加接近目标奖励比例
            "initial_safety": 1.0,       # 添加初始安全奖励比例
            "initial_formation": 1.0,    # 添加初始编队奖励比例
            "approach_efficiency": 1.0,  # 添加接近效率奖励比例
            "encirclement_position": 1.0, # 添加包围位置奖励比例
            "encirclement_spacing": 1.0,  # 添加包围间距奖励比例
            "dense_region_penalty": 1.0,  # 添加密集区域惩罚比例
            "dense_slow_reward": 1.0      # 添加密集区域慢速奖励比例
        }
        
    def calculate_rewards(self, env_state):
        """
        计算当前状态下所有船只的奖励
        
        参数:
            env_state: 包含环境状态的字典，包括船只、目标、障碍物等
            
        返回:
            rewards: 船只奖励数组
            info: 奖励详情字典
        """
        ships = env_state.get("ships", [])
        target = env_state.get("target")
        obstacles = env_state.get("obstacles", [])
        world_size = env_state.get("world_size", 50.0)
        step = env_state.get("step", 0)
        max_steps = env_state.get("max_steps", 1000)
        
        # 更新训练进度
        self.episode_progress = step / max_steps
        
        # 初始化每艘船的奖励
        num_ships = len(ships)
        rewards = np.zeros(num_ships)
        reward_components = {ship.ship_id: {} for ship in ships}
        
        # 更新环境风险评估
        if self.adaptive_feedback_enabled:
            self._update_risk_assessment(ships, obstacles, target, world_size)
        
        # 1. 计算基础奖励
        self._calculate_basic_rewards(rewards, reward_components, ships, target, obstacles, world_size)
        
        # 2. 计算层次化奖励：随任务进度增加的奖励
        self._calculate_progress_rewards(rewards, reward_components, ships, target, step, max_steps)
        
        # 3. 计算自适应奖励权重（根据船只能力调整）
        if self.adaptive_reward_scale:
            self._apply_adaptive_rewards(rewards, reward_components, ships)
            
        # 4. 选择领导者并计算领导-跟随者奖励
        if self.leader_selection_cooldown <= 0:
            self._select_leader(ships, target)
            self.leader_selection_cooldown = 20  # 每20步重新评估领导者
        else:
            self.leader_selection_cooldown -= 1
            
        self._calculate_leadership_rewards(rewards, reward_components, ships, target)
        
        # 5. 计算协作奖励
        self._calculate_cooperation_rewards(rewards, reward_components, ships, target)
        
        # 6. 计算预测性包围奖励
        self._calculate_prediction_rewards(rewards, reward_components, ships, target)
        
        # 7. 计算包围完整性奖励（检测缺口）
        encirclement_quality, gap_penalty = self._calculate_encirclement_completeness(ships, target)
        for i, ship in enumerate(ships):
            reward_components[ship.ship_id]["gap_penalty"] = -gap_penalty * self.gap_penalty_scale * self.adaptive_scales["gap_penalty"]
            rewards[i] -= gap_penalty * self.gap_penalty_scale * self.adaptive_scales["gap_penalty"]
            
        # 新增奖励计算
        # 8. 计算情景分支奖励（区域划分奖励）
        self._calculate_scenario_rewards(rewards, reward_components, ships, obstacles, target, world_size)
        
        # 9. 计算阶段性奖励
        self._calculate_phase_rewards(rewards, reward_components, ships, obstacles, target, step, max_steps)
        
        # 10. 计算基于潜在场的奖励
        self._calculate_potential_field_rewards(rewards, reward_components, ships, obstacles, world_size)
        
        # 11. 应用实时风险反馈奖励调整（仅当启用自适应反馈时）
        if self.adaptive_feedback_enabled:
            self._apply_risk_feedback_rewards(rewards, reward_components, ships, obstacles)
        
        # 奖励标准化（如有必要）
        if self.reward_normalization and num_ships > 0:
            reward_mean = np.mean(rewards)
            reward_std = np.std(rewards)
            if reward_std > 0:
                normalized_rewards = (rewards - reward_mean) / reward_std
                # 保持原始奖励的符号和一定的比例
                rewards = 0.5 * rewards + 0.5 * normalized_rewards
        
        # 汇总奖励详情
        info = {
            "reward_components": reward_components,
            "formation_quality": env_state.get("formation_quality", 0),
            "encirclement_quality": encirclement_quality,
            "leader_id": self.leader_id,
            "current_phase": self.current_phase,  # 添加当前阶段信息
            "region_info": self._get_region_info(ships, world_size),  # 添加区域信息
            "risk_assessment": self._get_risk_assessment_info()  # 添加风险评估信息
        }
        
        # 更新历史统计
        total_reward = np.sum(rewards)
        self.reward_history.append(total_reward)
        self.formation_history.append(env_state.get("formation_quality", 0))
        self.encirclement_history.append(encirclement_quality)
        
        return rewards, info
        
    def _calculate_basic_rewards(self, rewards, reward_components, ships, target, obstacles, world_size):
        """计算基础奖励：接近目标、避开障碍物、保持编队、形成包围"""
        # 检查船只与障碍物的碰撞
        for i, ship in enumerate(ships):
            reward_components[ship.ship_id]["obstacle"] = 0
            reward_components[ship.ship_id]["boundary"] = 0
            reward_components[ship.ship_id]["target"] = 0
            reward_components[ship.ship_id]["formation"] = 0
            reward_components[ship.ship_id]["encirclement"] = 0
            
            # 障碍物碰撞惩罚
            for obs in obstacles:
                if ship.is_colliding_with(obs):
                    penalty = self.obstacle_penalty * self.adaptive_scales["obstacle"]
                    rewards[i] -= penalty
                    reward_components[ship.ship_id]["obstacle"] -= penalty
                    
            # 边界接近惩罚
            boundary_dist = min(
                ship.x - ship.radius, 
                world_size - ship.x - ship.radius,
                ship.y - ship.radius, 
                world_size - ship.y - ship.radius
            )
            
            if boundary_dist < 1.0:
                penalty = self.boundary_penalty * self.adaptive_scales["boundary"] * (1.0 - boundary_dist)
                rewards[i] -= penalty
                reward_components[ship.ship_id]["boundary"] -= penalty
                
            # 接近目标奖励
            if target:
                dist_to_target = ship.distance_to(target)
                optimal_distance = target.radius + ship.radius + 2.0
                dist_diff = abs(dist_to_target - optimal_distance)
                approach_reward = self.target_reward * self.adaptive_scales["target"] * max(0, 1.0 - dist_diff / optimal_distance)
                rewards[i] += approach_reward
                reward_components[ship.ship_id]["target"] = approach_reward
        
        # 计算编队奖励
        formation_quality = self._calculate_formation_quality(ships)
        formation_reward = self.formation_reward_weight * self.adaptive_scales["formation"] * formation_quality
        
        # 计算包围奖励
        encirclement_quality = self._calculate_encirclement_quality(ships, target)
        encirclement_reward = self.encirclement_reward_weight * self.adaptive_scales["encirclement"] * encirclement_quality
        
        # 分配给所有船只
        for i, ship in enumerate(ships):
            rewards[i] += formation_reward
            rewards[i] += encirclement_reward
            reward_components[ship.ship_id]["formation"] = formation_reward
            reward_components[ship.ship_id]["encirclement"] = encirclement_reward
            
    def _calculate_formation_quality(self, ships):
        """计算船只编队质量"""
        if len(ships) <= 1:
            return 1.0
            
        # 计算船只之间的平均距离
        distances = []
        for i in range(len(ships)):
            for j in range(i+1, len(ships)):
                dist = ships[i].distance_to(ships[j])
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
        min_safe_distance = ships[0].radius * 2.5  # 假设所有船只半径相似
        for dist in distances:
            if dist < min_safe_distance:
                too_close_penalty += (min_safe_distance - dist) / min_safe_distance
                
        too_close_penalty = min(too_close_penalty, 1.0)
        
        return max(0, uniformity - too_close_penalty)
        
    def _calculate_encirclement_quality(self, ships, target):
        """计算船只包围目标的质量"""
        if target is None or len(ships) <= 1:
            return 0
            
        # 计算船只围绕目标的角度分布
        angles = []
        for ship in ships:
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
        optimal_distance = target.radius + ships[0].radius + 2.0  # 假设所有船只半径相似
        for ship in ships:
            dist = ship.distance_to(target)
            if abs(dist - optimal_distance) < ships[0].radius:
                good_distance_count += 1
                
        distance_quality = good_distance_count / len(ships)
        
        # 组合角度分布和距离质量
        return 0.6 * angle_quality + 0.4 * distance_quality
        
    def _calculate_progress_rewards(self, rewards, reward_components, ships, target, step, max_steps):
        """计算进度奖励：随着训练进度增加奖励"""
        # 计算总体进度（跨轮次）
        overall_progress = min(1.0, self.episode_count / self.max_episodes)
        
        # 计算当前轮内进度
        episode_progress = step / max_steps
        
        # 组合进度
        combined_progress = 0.7 * episode_progress + 0.3 * overall_progress
        
        # 非线性进度奖励（进度越高奖励越大）
        progress_reward = self.progress_reward_scale * self.adaptive_scales["progress"] * (combined_progress ** 2)
        
        for i, ship in enumerate(ships):
            # 添加进度奖励
            rewards[i] += progress_reward
            reward_components[ship.ship_id]["progress"] = progress_reward
            
            # 随着进度增加对关键行为的奖励
            if target:
                # 进度越高，对良好包围的奖励越大
                encirclement_bonus = self._calculate_encirclement_quality(ships, target) * combined_progress * self.progress_reward_scale * self.adaptive_scales["encirclement"]
                rewards[i] += encirclement_bonus
                reward_components[ship.ship_id]["progress_encirclement"] = encirclement_bonus
                
    def _apply_adaptive_rewards(self, rewards, reward_components, ships):
        """基于船只能力应用自适应奖励权重"""
        for i, ship in enumerate(ships):
            # 根据船只能量和损伤调整奖励
            energy_factor = 0.5 + 0.5 * (ship.energy / 100.0)  # 0.5-1.0范围
            damage_factor = 1.0 - (ship.damage / 200.0)  # 0.5-1.0范围
            
            # 计算综合能力因子
            capability_factor = energy_factor * damage_factor
            
            # 应用能力调整（能力差的船只得到更多奖励）
            inverse_capability = 1.0 + (1.0 - capability_factor)
            rewards[i] *= inverse_capability
            reward_components[ship.ship_id]["capability_adjust"] = rewards[i] * (inverse_capability - 1.0)
            
    def _select_leader(self, ships, target):
        """选择最适合作为领导者的船只"""
        if not ships or not target:
            self.leader_id = None
            return
            
        # 评估每艘船的领导能力
        leadership_scores = []
        
        for ship in ships:
            # 评估标准：能量水平、损伤程度、与目标的距离
            energy_score = ship.energy / 100.0
            damage_score = 1.0 - (ship.damage / 100.0)
            distance_score = 1.0 - min(1.0, ship.distance_to(target) / 20.0)
            
            # 计算综合得分
            score = 0.4 * energy_score + 0.3 * damage_score + 0.3 * distance_score
            leadership_scores.append((ship.ship_id, score))
            
        # 选择得分最高的船只
        if leadership_scores:
            leadership_scores.sort(key=lambda x: x[1], reverse=True)
            self.leader_id = leadership_scores[0][0]
        else:
            self.leader_id = None
            
    def _calculate_leadership_rewards(self, rewards, reward_components, ships, target):
        """计算领导-跟随者奖励"""
        if not ships or not target or self.leader_id is None:
            return
            
        # 找到领导者
        leader = None
        followers = []
        
        for ship in ships:
            if ship.ship_id == self.leader_id:
                leader = ship
                ship.role = "leader"
            else:
                followers.append(ship)
                ship.role = "follower"
                
        if not leader or not followers:
            return
            
        # 计算领导者奖励：基于跟随者表现
        follower_distances = []
        for follower in followers:
            # 计算跟随者与领导者的距离
            dist = follower.distance_to(leader)
            optimal_dist = leader.radius + follower.radius + 2.0
            dist_quality = max(0, 1.0 - abs(dist - optimal_dist) / optimal_dist)
            follower_distances.append(dist_quality)
            
        # 领导者的奖励基于跟随者的表现
        avg_follower_quality = sum(follower_distances) / len(follower_distances)
        leader_index = ships.index(leader)
        leader_reward = self.leadership_reward_scale * self.adaptive_scales["leadership"] * avg_follower_quality
        rewards[leader_index] += leader_reward
        reward_components[leader.ship_id]["leadership"] = leader_reward
        
        # 计算跟随者奖励：基于与领导者的协调
        for i, follower in enumerate(followers):
            follower_index = ships.index(follower)
            follow_quality = follower_distances[i]
            follower_reward = self.leadership_reward_scale * self.adaptive_scales["following"] * 0.7 * follow_quality
            rewards[follower_index] += follower_reward
            reward_components[follower.ship_id]["following"] = follower_reward
            
    def _calculate_cooperation_rewards(self, rewards, reward_components, ships, target):
        """计算基于船只相互协助的协作奖励"""
        if len(ships) <= 1 or not target:
            return
            
        # 计算船只之间的支援关系
        for i, ship1 in enumerate(ships):
            cooperation_reward = 0
            
            # 寻找可能需要帮助的邻近船只
            for j, ship2 in enumerate(ships):
                if i == j:
                    continue
                    
                dist = ship1.distance_to(ship2)
                # 船只靠近但不太近
                if 3.0 < dist < 10.0:
                    # 检查ship2是否处于不利位置（能量低或损伤）
                    needs_help = ship2.energy < 50 or ship2.damage > 30
                    
                    # 检查ship1是否正在接近ship2
                    approaching = False
                    if ship1.position_history and len(ship1.position_history) > 5:
                        old_pos = ship1.position_history[0]
                        old_dist = np.sqrt((old_pos[0] - ship2.x)**2 + (old_pos[1] - ship2.y)**2)
                        approaching = dist < old_dist
                        
                    if needs_help and approaching:
                        help_reward = 0.05 * self.cooperation_reward_scale * self.adaptive_scales["cooperation"]
                        cooperation_reward += help_reward
                        
                    # 检查两船是否共同接近目标
                    ship1_to_target = ship1.angle_to(target)
                    ship2_to_target = ship2.angle_to(target)
                    angle_diff = abs((ship1_to_target - ship2_to_target + np.pi) % (2 * np.pi) - np.pi)
                    
                    # 如果两船以相似角度接近目标
                    if angle_diff < np.pi / 4:  # 45度以内
                        coordination_reward = 0.03 * self.cooperation_reward_scale * self.adaptive_scales["cooperation"]
                        cooperation_reward += coordination_reward
            
            # 应用协作奖励            
            rewards[i] += cooperation_reward
            reward_components[ship1.ship_id]["cooperation"] = cooperation_reward
            
    def _calculate_prediction_rewards(self, rewards, reward_components, ships, target):
        """计算预测性包围奖励，考虑目标移动方向"""
        if not ships or not target:
            return
            
        # 预测目标未来位置（简单线性预测）
        prediction_time = 2.0  # 预测2秒后
        future_x = target.x + target.vx * prediction_time
        future_y = target.y + target.vy * prediction_time
        
        # 奖励船只位于目标移动方向上
        target_direction = np.arctan2(target.vy, target.vx)
        
        for i, ship in enumerate(ships):
            # 计算船只相对于目标的角度
            ship_angle = np.arctan2(ship.y - target.y, ship.x - target.x)
            
            # 计算船只角度与目标移动方向的差异
            angle_diff = abs((ship_angle - target_direction + np.pi) % (2 * np.pi) - np.pi)
            
            # 如果船只在目标移动方向上，给予奖励
            if angle_diff < np.pi / 3:  # 60度以内
                direction_reward = self.prediction_reward_scale * self.adaptive_scales["prediction"] * (1.0 - angle_diff / (np.pi / 3))
                rewards[i] += direction_reward
                reward_components[ship.ship_id]["prediction"] = direction_reward
                
            # 奖励船只接近预测的未来位置
            dist_to_future = np.sqrt((ship.x - future_x)**2 + (ship.y - future_y)**2)
            optimal_dist = target.radius + ship.radius + 2.0
            future_reward = self.prediction_reward_scale * self.adaptive_scales["future_position"] * 0.5 * max(0, 1.0 - abs(dist_to_future - optimal_dist) / optimal_dist)
            rewards[i] += future_reward
            reward_components[ship.ship_id]["future_position"] = future_reward
            
    def _calculate_encirclement_completeness(self, ships, target):
        """计算包围完整性，检测包围圈中的缺口"""
        if not ships or not target or len(ships) < 3:
            return 0, 0
            
        # 计算每艘船围绕目标的角度
        angles = []
        for ship in ships:
            angle = (np.arctan2(ship.y - target.y, ship.x - target.x) + 2 * np.pi) % (2 * np.pi)
            angles.append(angle)
            
        # 对角度进行排序
        angles.sort()
        
        # 添加第一个角度加上2π，形成闭环
        angles.append(angles[0] + 2 * np.pi)
        
        # 检查角度差距，寻找最大缺口
        max_gap = 0
        for i in range(len(angles) - 1):
            gap = angles[i+1] - angles[i]
            max_gap = max(max_gap, gap)
            
        # 理想的角度间隔
        ideal_spacing = 2 * np.pi / len(ships)
        
        # 计算缺口惩罚（缺口越大，惩罚越大）
        gap_penalty = max(0, (max_gap - ideal_spacing * 2) / np.pi) ** 2
        
        # 计算包围完整性（基于最大缺口）
        completeness = 1.0 - max_gap / (2 * np.pi)
        completeness = max(0, min(1, completeness * 1.5))  # 调整范围
        
        return completeness, gap_penalty
        
    def new_episode(self):
        """开始新轮训练，重置相关状态"""
        self.episode_count += 1
        self.episode_progress = 0.0
        self.current_phase = "initial"
        self.phase_transition_times = {}
        
        # 清除上一轮的状态，保留历史统计
        self.risk_history = []
        self.density_map = {}
        self.velocity_risk_map = {}
        self.ship_risk_scores = {}
        
        # 重置自适应比例
        self._init_adaptive_scales()
        
    def get_reward_stats(self):
        """获取奖励统计信息"""
        stats = {
            "episode": self.episode_count,
            "progress": self.episode_progress,
            "recent_rewards": self.reward_history[-10:] if len(self.reward_history) >= 10 else self.reward_history,
            "avg_reward": np.mean(self.reward_history[-100:]) if self.reward_history else 0,
            "avg_formation": np.mean(self.formation_history[-100:]) if self.formation_history else 0,
            "avg_encirclement": np.mean(self.encirclement_history[-100:]) if self.encirclement_history else 0
        }
        return stats 

    def _calculate_scenario_rewards(self, rewards, reward_components, ships, obstacles, target, world_size):
        """
        基于区域划分的情景分支奖励计算
        
        将地图划分为不同区域，并为每个区域设置不同的奖励策略:
        1. 障碍物密集区: 更严格的奖励，惩罚靠近障碍物
        2. 开阔区域: 鼓励靠近目标，给予较高奖励
        """
        if not ships or not obstacles:
            return
            
        # 划分区域（仅在首次或世界尺寸变化时计算）
        cache_key = f"{world_size}_{len(obstacles)}"
        if cache_key not in self.region_cache:
            self.region_cache[cache_key] = self._divide_regions(obstacles, world_size)
            
        regions = self.region_cache[cache_key]
        
        # 为每艘船应用区域奖励
        for i, ship in enumerate(ships):
            # 找出船只所在区域
            ship_region = self._get_ship_region(ship, regions)
            reward_components[ship.ship_id]["region_type"] = ship_region
            
            if ship_region == "dense":
                # 障碍物密集区：更谨慎的行为，更严格的惩罚
                
                # 计算到最近障碍物的距离
                min_dist = float('inf')
                for obs in obstacles:
                    dist = ship.distance_to(obs)
                    min_dist = min(min_dist, dist)
                
                # 在密集区，对靠近障碍物的行为给予更严厉的惩罚
                safe_dist = ship.radius + 3.0
                if min_dist < safe_dist:
                    penalty = self.scenario_reward_scale * 1.5 * self.adaptive_scales["dense_region_penalty"] * (1.0 - min_dist / safe_dist)
                    rewards[i] -= penalty
                    reward_components[ship.ship_id]["dense_region_penalty"] = -penalty
                    
                # 在密集区域保持低速的奖励
                if ship.get_speed() < 0.7 * ship.max_speed:
                    slow_reward = self.scenario_reward_scale * 0.2 * self.adaptive_scales["dense_slow_reward"]
                    rewards[i] += slow_reward
                    reward_components[ship.ship_id]["dense_slow_reward"] = slow_reward
                    
            elif ship_region == "open":
                # 开阔区域：鼓励靠近目标
                if target:
                    dist_to_target = ship.distance_to(target)
                    optimal_dist = target.radius + ship.radius + 2.0
                    approach_quality = max(0, 1.0 - abs(dist_to_target - optimal_dist) / (optimal_dist * 2))
                    
                    # 在开阔区给予更多的接近目标奖励
                    approach_reward = self.scenario_reward_scale * self.adaptive_scales["open_approach_reward"] * approach_quality
                    rewards[i] += approach_reward
                    reward_components[ship.ship_id]["open_approach_reward"] = approach_reward
                    
                    # 在开阔区鼓励更快的速度
                    if ship.get_speed() > 0.6 * ship.max_speed:
                        speed_reward = self.scenario_reward_scale * 0.15 * self.adaptive_scales["open_speed_reward"]
                        rewards[i] += speed_reward
                        reward_components[ship.ship_id]["open_speed_reward"] = speed_reward
                        
            else:  # "normal"区域
                # 正常区域：平衡的奖励策略
                pass  # 使用默认奖励逻辑
    
    def _divide_regions(self, obstacles, world_size):
        """
        将地图划分为不同类型的区域
        
        返回:
            regions: 包含区域信息的字典
        """
        # 检测障碍物密度
        if not obstacles:
            return {"dense": [], "open": [], "normal": [(0, 0, world_size, world_size)]}
            
        grid_size = 5  # 网格大小
        grid_count = int(world_size / grid_size)
        
        # 创建网格
        obstacle_density = np.zeros((grid_count, grid_count))
        
        # 计算每个网格中的障碍物密度
        for obs in obstacles:
            grid_x = min(grid_count - 1, max(0, int(obs.x / grid_size)))
            grid_y = min(grid_count - 1, max(0, int(obs.y / grid_size)))
            
            # 障碍物影响范围（泰森多边形的简化版本）
            influence_range = 2
            for dx in range(-influence_range, influence_range + 1):
                for dy in range(-influence_range, influence_range + 1):
                    nx, ny = grid_x + dx, grid_y + dy
                    if 0 <= nx < grid_count and 0 <= ny < grid_count:
                        # 计算实际距离
                        dist = np.sqrt(dx**2 + dy**2)
                        influence = max(0, 1 - dist / influence_range)
                        obstacle_density[nx, ny] += influence * (obs.radius / 1.5)  # 考虑障碍物大小
        
        # 定义区域类型
        dense_threshold = 1.2
        open_threshold = 0.2
        
        # 识别区域
        dense_regions = []
        open_regions = []
        normal_regions = []
        
        for i in range(grid_count):
            for j in range(grid_count):
                x1, y1 = i * grid_size, j * grid_size
                x2, y2 = min(world_size, (i + 1) * grid_size), min(world_size, (j + 1) * grid_size)
                
                density = obstacle_density[i, j]
                
                if density > dense_threshold:
                    dense_regions.append((x1, y1, x2, y2))
                elif density < open_threshold:
                    open_regions.append((x1, y1, x2, y2))
                else:
                    normal_regions.append((x1, y1, x2, y2))
                    
        return {"dense": dense_regions, "open": open_regions, "normal": normal_regions}
    
    def _get_ship_region(self, ship, regions):
        """判断船只所在的区域类型"""
        for region_type, region_list in regions.items():
            for x1, y1, x2, y2 in region_list:
                if x1 <= ship.x <= x2 and y1 <= ship.y <= y2:
                    return region_type
        return "normal"  # 默认为普通区域
    
    def _get_region_info(self, ships, world_size):
        """获取区域信息统计"""
        if not ships:
            return {}
            
        # 获取区域缓存
        cache_key = list(self.region_cache.keys())[-1] if self.region_cache else None
        if not cache_key:
            return {}
            
        regions = self.region_cache[cache_key]
        
        # 统计每个区域中的船只数量
        ship_counts = {"dense": 0, "open": 0, "normal": 0}
        for ship in ships:
            region = self._get_ship_region(ship, regions)
            ship_counts[region] += 1
            
        return {
            "ship_distribution": ship_counts,
            "region_sizes": {
                "dense": len(regions["dense"]),
                "open": len(regions["open"]),
                "normal": len(regions["normal"])
            }
        }
    
    def _calculate_phase_rewards(self, rewards, reward_components, ships, obstacles, target, step, max_steps):
        """
        计算阶段性奖励
        
        根据任务进度和环境条件，将任务分解为不同阶段:
        1. 初始阶段：远离障碍物，形成基本队形
        2. 接近阶段：导航到目标附近
        3. 包围阶段：围绕目标形成包围圈
        """
        if not ships:
            return
            
        # 获取世界大小（用于计算相对距离）
        world_size = 100.0  # 默认值
        if hasattr(self, 'world_size'):
            world_size = self.world_size
        
        # 更新当前阶段
        self._update_phase(ships, obstacles, target, step, max_steps)
        
        # 为每艘船应用阶段奖励
        for i, ship in enumerate(ships):
            reward_components[ship.ship_id]["current_phase"] = self.current_phase
            
            if self.current_phase == "initial":
                # 初始阶段：重点避开障碍物，建立基本队形
                
                # 1. 避开障碍物奖励
                min_obstacle_dist = float('inf')
                for obs in obstacles:
                    dist = ship.distance_to(obs)
                    min_obstacle_dist = min(min_obstacle_dist, dist)
                
                # 只有在有障碍物的情况下计算安全距离
                if obstacles and min_obstacle_dist != float('inf'):
                    # 使用第一个障碍物的半径作为参考（假设障碍物大小相近）
                    obs_radius = obstacles[0].radius if obstacles else 1.0
                    safe_dist = ship.radius + obs_radius + 3.0
                    if min_obstacle_dist > safe_dist:
                        safety_reward = self.phase_reward_scale * 0.3 * self.adaptive_scales["initial_safety"]
                        rewards[i] += safety_reward
                        reward_components[ship.ship_id]["initial_safety"] = safety_reward
                
                # 2. 基本队形奖励（简化版）
                if len(ships) > 1:
                    ship_dist_sum = 0
                    count = 0
                    for other_ship in ships:
                        if ship != other_ship:
                            ship_dist_sum += ship.distance_to(other_ship)
                            count += 1
                    
                    if count > 0:
                        avg_dist = ship_dist_sum / count
                        optimal_dist = ship.radius * 5
                        formation_quality = max(0, 1 - abs(avg_dist - optimal_dist) / optimal_dist)
                        
                        formation_reward = self.phase_reward_scale * 0.2 * self.adaptive_scales["initial_formation"] * formation_quality
                        rewards[i] += formation_reward
                        reward_components[ship.ship_id]["initial_formation"] = formation_reward
            
            elif self.current_phase == "approach":
                # 接近阶段：重点导航效果
                
                if target:
                    # 1. 接近目标奖励
                    dist_to_target = ship.distance_to(target)
                    approach_quality = max(0, 1 - dist_to_target / (world_size * 0.5))
                    approach_reward = self.phase_reward_scale * 0.4 * self.adaptive_scales["approach_target"] * approach_quality
                    rewards[i] += approach_reward
                    reward_components[ship.ship_id]["approach_target"] = approach_reward
                    
                    # 2. 高效导航奖励
                    if hasattr(ship, 'position_history') and len(ship.position_history) > 10:
                        # 计算实际路径与直线距离的比值
                        start_pos = ship.position_history[0]
                        straight_dist = np.sqrt((ship.x - start_pos[0])**2 + (ship.y - start_pos[1])**2)
                        
                        path_length = 0
                        for j in range(1, len(ship.position_history)):
                            pos1 = ship.position_history[j-1]
                            pos2 = ship.position_history[j]
                            path_length += np.sqrt((pos2[0] - pos1[0])**2 + (pos2[1] - pos1[1])**2)
                        
                        if straight_dist > 0:
                            efficiency = min(1.0, straight_dist / max(straight_dist, path_length))
                            efficiency_reward = self.phase_reward_scale * 0.3 * self.adaptive_scales["approach_efficiency"] * efficiency
                            rewards[i] += efficiency_reward
                            reward_components[ship.ship_id]["approach_efficiency"] = efficiency_reward
            
            elif self.current_phase == "encirclement":
                # 包围阶段：重点是形成有效包围
                
                if target:
                    # 1. 位置奖励：距离目标合适距离
                    dist = ship.distance_to(target)
                    optimal_dist = target.radius + ship.radius + 2.0
                    pos_quality = max(0, 1 - abs(dist - optimal_dist) / optimal_dist)
                    pos_reward = self.phase_reward_scale * 0.3 * self.adaptive_scales["encirclement_position"] * pos_quality
                    rewards[i] += pos_reward
                    reward_components[ship.ship_id]["encirclement_position"] = pos_reward
                    
                    # 2. 角度分布奖励：均匀分布在目标周围
                    if len(ships) > 2:
                        ship_angles = []
                        for s in ships:
                            angle = math.atan2(s.y - target.y, s.x - target.x)
                            ship_angles.append(angle)
                        
                        # 计算此船与其他船的角度间隔
                        my_angle = math.atan2(ship.y - target.y, ship.x - target.x)
                        angle_diffs = []
                        for angle in ship_angles:
                            if angle != my_angle:  # 不与自己比较
                                diff = abs((my_angle - angle + np.pi) % (2 * np.pi) - np.pi)
                                angle_diffs.append(diff)
                        
                        if angle_diffs:
                            # 理想间隔是均匀分布
                            ideal_spacing = 2 * np.pi / len(ships)
                            min_diff = min(angle_diffs)
                            spacing_quality = max(0, 1 - abs(min_diff - ideal_spacing) / ideal_spacing)
                            
                            spacing_reward = self.phase_reward_scale * 0.4 * self.adaptive_scales["encirclement_spacing"] * spacing_quality
                            rewards[i] += spacing_reward
                            reward_components[ship.ship_id]["encirclement_spacing"] = spacing_reward
    
    def _update_phase(self, ships, obstacles, target, step, max_steps):
        """更新当前任务阶段"""
        
        # 记录之前的阶段
        previous_phase = self.current_phase
        
        # 获取进度百分比
        progress = step / max_steps
        
        # 获取世界大小
        world_size = 100.0  # 默认值
        if hasattr(self, 'world_size'):
            world_size = self.world_size
        
        # 计算当前环境状态特征
        if target and ships:
            # 计算平均到目标距离
            avg_dist_to_target = sum(ship.distance_to(target) for ship in ships) / len(ships)
            dist_ratio = avg_dist_to_target / (target.radius + ships[0].radius + 10.0)
            
            # 计算船只分散情况
            if len(ships) > 2:
                ship_positions = [(ship.x, ship.y) for ship in ships]
                center_x = sum(pos[0] for pos in ship_positions) / len(ships)
                center_y = sum(pos[1] for pos in ship_positions) / len(ships)
                avg_dist_to_center = sum(np.sqrt((pos[0] - center_x)**2 + (pos[1] - center_y)**2) for pos in ship_positions) / len(ships)
                formation_tightness = avg_dist_to_center / (ships[0].radius * 5)
            else:
                formation_tightness = 1.0
                
            # 计算包围质量
            encirclement_quality = self._calculate_encirclement_quality(ships, target)
            
            # 根据当前状态确定阶段
            if progress < 0.3 or self.current_phase == "initial":
                if encirclement_quality < 0.4 and (dist_ratio > 1.5 or formation_tightness < 0.5):
                    self.current_phase = "initial"
                else:
                    self.current_phase = "approach"
            
            elif self.current_phase == "approach" or (0.3 <= progress < 0.7):
                if dist_ratio < 1.2:  # 靠近目标
                    self.current_phase = "encirclement"
                else:
                    self.current_phase = "approach"
            
            else:  # progress >= 0.7
                self.current_phase = "encirclement"
        
        else:
            # 默认阶段转换
            if progress < 0.3:
                self.current_phase = "initial"
            elif progress < 0.7:
                self.current_phase = "approach"
            else:
                self.current_phase = "encirclement"
                
        # 记录阶段转换时间
        if previous_phase != self.current_phase:
            self.phase_transition_times[self.current_phase] = step
    
    def _calculate_potential_field_rewards(self, rewards, reward_components, ships, obstacles, world_size):
        """
        基于潜在场（Potential Field）的奖励设计
        
        为船只添加斥力机制，在接近障碍物时产生平滑过渡的惩罚：
        1. 在安全距离外没有惩罚
        2. 随着接近障碍物，惩罚逐渐增加
        3. 非常接近时，惩罚迅速增大
        """
        if not ships or not obstacles:
            return
            
        for i, ship in enumerate(ships):
            total_repulsion = 0
            repulsion_details = {}
            
            # 对每个障碍物计算斥力
            for obs in obstacles:
                dist = ship.distance_to(obs) - (ship.radius + obs.radius)  # 表面间的实际距离
                
                # 只有在感知范围内才计算斥力
                if dist < self.repulsion_range:
                    # 平滑斥力函数：距离越近，斥力越大
                    if dist <= 0:  # 已碰撞
                        repulsion = self.max_repulsion
                    else:
                        # 使用平方反比计算斥力
                        repulsion = self.max_repulsion * ((self.repulsion_range - dist) / self.repulsion_range) ** 2
                    
                    total_repulsion += repulsion
                    repulsion_details[f"obs_{id(obs)}"] = repulsion
            
            # 为边界添加斥力（简化处理）
            boundary_dist = min(
                ship.x - ship.radius,  # 左边界
                world_size - ship.x - ship.radius,  # 右边界
                ship.y - ship.radius,  # 下边界
                world_size - ship.y - ship.radius  # 上边界
            )
            
            if boundary_dist < self.repulsion_range:
                if boundary_dist <= 0:  # 已触及边界
                    boundary_repulsion = self.max_repulsion * 0.8  # 边界斥力略小于障碍物
                else:
                    boundary_repulsion = self.max_repulsion * 0.8 * ((self.repulsion_range - boundary_dist) / self.repulsion_range) ** 2
                    
                total_repulsion += boundary_repulsion
                repulsion_details["boundary"] = boundary_repulsion
            
            # 应用斥力惩罚，乘以系数
            if total_repulsion > 0:
                repulsion_penalty = total_repulsion * self.potential_field_scale * self.adaptive_scales["potential_field"]
                rewards[i] -= repulsion_penalty
                reward_components[ship.ship_id]["potential_field"] = -repulsion_penalty
                
                # 存储详细的斥力分解
                reward_components[ship.ship_id]["repulsion_details"] = repulsion_details 

    def _update_risk_assessment(self, ships, obstacles, target, world_size):
        """
        基于当前环境状态更新风险评估
        
        参数:
            ships: 船只列表
            obstacles: 障碍物列表
            target: 目标对象
            world_size: 世界尺寸
        """
        # 更新障碍物密度图
        self._update_density_map(obstacles, world_size)
        
        # 更新速度风险图
        self._update_velocity_risk_map(ships, obstacles)
        
        # 为每艘船计算风险分数
        for ship in ships:
            ship_risk = self._calculate_ship_risk(ship, obstacles, world_size)
            self.ship_risk_scores[ship.ship_id] = ship_risk
            
        # 调整自适应奖励比例
        self._adjust_adaptive_scales()
        
        # 记录当前全局风险指标
        overall_risk = np.mean(list(self.ship_risk_scores.values())) if self.ship_risk_scores else 0
        self.risk_history.append(overall_risk)
        
        # 保持风险历史在指定窗口大小内
        if len(self.risk_history) > self.feedback_window:
            self.risk_history.pop(0)
    
    def _update_density_map(self, obstacles, world_size):
        """更新障碍物密度图"""
        # 将世界划分为网格
        grid_size = 5.0  # 网格单元大小
        grid_dims = int(np.ceil(world_size / grid_size))
        
        # 初始化/重置密度图
        self.density_map = {}
        
        # 统计每个网格中的障碍物
        for obs in obstacles:
            # 确定障碍物所在的网格
            grid_x = int(obs.x / grid_size)
            grid_y = int(obs.y / grid_size)
            grid_key = (grid_x, grid_y)
            
            # 更新密度计数
            if grid_key in self.density_map:
                self.density_map[grid_key] += 1
            else:
                self.density_map[grid_key] = 1
                
            # 考虑障碍物边缘可能跨越的网格
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                        
                    nx, ny = grid_x + dx, grid_y + dy
                    if 0 <= nx < grid_dims and 0 <= ny < grid_dims:
                        # 检查障碍物是否延伸到这个网格
                        center_x = (nx + 0.5) * grid_size
                        center_y = (ny + 0.5) * grid_size
                        dist = np.sqrt((obs.x - center_x)**2 + (obs.y - center_y)**2)
                        
                        if dist < obs.radius + grid_size:
                            neighbor_key = (nx, ny)
                            if neighbor_key in self.density_map:
                                self.density_map[neighbor_key] += 0.5  # 部分影响
                            else:
                                self.density_map[neighbor_key] = 0.5
    
    def _update_velocity_risk_map(self, ships, obstacles):
        """更新速度风险图"""
        self.velocity_risk_map = {}
        
        # 对于每个移动的障碍物，评估其速度向量的风险
        for obs in obstacles:
            if hasattr(obs, 'vx') and hasattr(obs, 'vy'):
                speed = np.sqrt(obs.vx**2 + obs.vy**2)
                if speed > 0.1:  # 只关注移动的障碍物
                    # 计算速度方向
                    direction = np.arctan2(obs.vy, obs.vx)
                    
                    # 将方向量化为8个主要方向之一
                    quantized_dir = round(direction / (np.pi/4)) % 8
                    
                    # 更新该方向的风险值
                    if quantized_dir in self.velocity_risk_map:
                        self.velocity_risk_map[quantized_dir] += speed
                    else:
                        self.velocity_risk_map[quantized_dir] = speed
    
    def _calculate_ship_risk(self, ship, obstacles, world_size):
        """
        计算单艘船的风险分数
        
        参数:
            ship: 船只对象
            obstacles: 障碍物列表
            world_size: 世界尺寸
            
        返回:
            风险分数 (0.0-1.0)
        """
        risk_score = 0.0
        
        # 1. 基于障碍物接近度的风险
        for obs in obstacles:
            dist = ship.distance_to(obs) - (ship.radius + obs.radius)
            if dist < self.repulsion_range:
                # 距离越近风险越高
                proximity_risk = max(0, (self.repulsion_range - dist) / self.repulsion_range)
                risk_score += proximity_risk * proximity_risk  # 平方使得接近时风险增加更快
                
        # 2. 基于船只位置的障碍物密度风险
        grid_size = 5.0
        grid_x = int(ship.x / grid_size)
        grid_y = int(ship.y / grid_size)
        
        # 检查船只当前网格及周围网格的密度
        local_density = 0
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                grid_key = (grid_x + dx, grid_y + dy)
                if grid_key in self.density_map:
                    # 越近的网格影响越大
                    weight = 1.0 if dx == 0 and dy == 0 else 0.5
                    local_density += self.density_map[grid_key] * weight
        
        density_risk = min(1.0, local_density / 5.0)  # 标准化，最多5个障碍物就算高密度
        
        # 3. 基于相对速度的风险
        velocity_risk = 0.0
        # 计算船只当前航向
        ship_direction = np.arctan2(ship.vy, ship.vx)
        quantized_ship_dir = round(ship_direction / (np.pi/4)) % 8
        
        # 检查是否有障碍物在相似方向上移动
        for dir_key, speed in self.velocity_risk_map.items():
            # 计算方向差，考虑循环性质
            dir_diff = min((dir_key - quantized_ship_dir) % 8, (quantized_ship_dir - dir_key) % 8)
            
            # 如果方向差小，说明船和障碍物正向相似方向移动
            # 如果方向差接近4，说明是对向运动，风险最高
            direction_factor = 1.0 if dir_diff >= 3 and dir_diff <= 5 else (0.5 if dir_diff >= 2 and dir_diff <= 6 else 0.2)
            
            velocity_risk += direction_factor * speed / 5.0  # 归一化
        
        velocity_risk = min(1.0, velocity_risk)
        
        # 4. 边界接近风险
        boundary_dist = min(
            ship.x - ship.radius,  # 左边界
            world_size - ship.x - ship.radius,  # 右边界
            ship.y - ship.radius,  # 下边界
            world_size - ship.y - ship.radius  # 上边界
        )
        
        boundary_risk = max(0, 1.0 - boundary_dist / (0.1 * world_size))
        
        # 组合各类风险，应用风险敏感度
        combined_risk = (0.4 * risk_score + 0.3 * density_risk + 0.2 * velocity_risk + 0.1 * boundary_risk) * self.risk_sensitivity
        
        return min(1.0, combined_risk)  # 确保风险在0-1范围内
    
    def _adjust_adaptive_scales(self):
        """根据风险评估调整自适应奖励比例"""
        if not self.risk_history:
            return
            
        # 计算当前风险水平和趋势
        current_risk = self.risk_history[-1]
        risk_trend = 0
        
        if len(self.risk_history) >= 3:
            # 计算最近几步的风险趋势
            recent_risks = self.risk_history[-3:]
            risk_trend = (recent_risks[2] - recent_risks[0]) / 2
        
        # 根据风险和趋势调整各项奖励比例
        
        # 1. 对障碍物和边界的惩罚 - 风险高时增强
        self.adaptive_scales["obstacle"] = np.clip(
            1.0 + current_risk * 0.5 + risk_trend * 2.0,
            self.min_adaptive_scale,
            self.max_adaptive_scale
        )
        
        self.adaptive_scales["boundary"] = np.clip(
            1.0 + current_risk * 0.3 + risk_trend * 1.5,
            self.min_adaptive_scale,
            self.max_adaptive_scale
        )
        
        # 2. 潜在场奖励 - 风险高时增强，使船只更好地避开障碍物
        self.adaptive_scales["potential_field"] = np.clip(
            1.0 + current_risk * 0.8 + risk_trend * 3.0,
            self.min_adaptive_scale,
            self.max_adaptive_scale
        )
        
        # 3. 目标奖励 - 风险高时适当降低，优先保证安全
        self.adaptive_scales["target"] = np.clip(
            1.0 - current_risk * 0.2 - risk_trend * 0.5,
            self.min_adaptive_scale,
            1.0  # 目标奖励最多保持不变
        )
        
        # 4. 编队和包围奖励 - 根据风险动态调整
        formation_scale = 1.0
        if current_risk > 0.7:  # 高风险时降低编队要求
            formation_scale = 0.7
        elif risk_trend > 0.1:  # 风险上升趋势明显时也降低
            formation_scale = 0.8
            
        self.adaptive_scales["formation"] = np.clip(
            formation_scale,
            self.min_adaptive_scale,
            1.0
        )
        
        self.adaptive_scales["encirclement"] = np.clip(
            1.0 - current_risk * 0.3,
            self.min_adaptive_scale,
            1.0
        )
        
        # 其他奖励项的调整...
        # 对其他奖励项根据需要进行类似调整
    
    def _apply_risk_feedback_rewards(self, rewards, reward_components, ships, obstacles):
        """
        应用实时风险反馈调整奖励
        
        参数:
            rewards: 奖励数组
            reward_components: 奖励组件字典
            ships: 船只列表
            obstacles: 障碍物列表
        """
        for i, ship in enumerate(ships):
            ship_id = ship.ship_id
            
            # 获取该船的风险分数
            risk_score = self.ship_risk_scores.get(ship_id, 0.0)
            
            # 基于风险分数动态调整奖励
            # 1. 对风险显著的船只给予额外的奖励/惩罚
            risk_feedback = 0.0
            
            if risk_score > 0.7:  # 高风险
                # 严重惩罚高风险状态
                risk_feedback = -risk_score * 2.0
            elif risk_score > 0.4:  # 中等风险
                # 中等惩罚
                risk_feedback = -risk_score * 1.0
            elif risk_score < 0.2:  # 低风险
                # 奖励安全行为
                risk_feedback = (1.0 - risk_score) * 0.2
                
            # 应用风险反馈
            rewards[i] += risk_feedback
            
            # 记录风险反馈奖励组件
            reward_components[ship_id]["risk_feedback"] = risk_feedback
            
            # 2. 增加对避险行为的奖励
            # 检查船只是否正在远离危险
            if len(self.risk_history) >= 2 and ship_id in self.ship_risk_scores:
                # 我们需要一种方法来追踪每艘船的历史风险
                # 这里简化处理，假设整体风险下降也反映了该船的风险下降
                overall_risk_decreasing = self.risk_history[-1] < self.risk_history[-2]
                
                if overall_risk_decreasing and risk_score < 0.5:
                    avoidance_reward = 0.2 * self.sensor_weight
                    rewards[i] += avoidance_reward
                    reward_components[ship_id]["risk_avoidance"] = avoidance_reward
    
    def _get_risk_assessment_info(self):
        """获取当前风险评估信息，用于调试和记录"""
        return {
            "current_risk": self.risk_history[-1] if self.risk_history else 0,
            "risk_trend": (self.risk_history[-1] - self.risk_history[-3]) if len(self.risk_history) >= 3 else 0,
            "ship_risks": self.ship_risk_scores,
            "adaptive_scales": self.adaptive_scales
        } 