import numpy as np
import random
from collections import deque

class ExperienceBuffer:
    """
    经验回放缓冲区，用于存储环境交互历史并支持奖励再构造
    
    特点:
    1. 使用高效的deque数据结构存储固定数量的经验样本
    2. 支持按批次随机采样
    3. 提供奖励再构造接口，能根据历史危险状态对特定状态奖励进行调整
    4. 支持优先级采样，关注更重要的经验
    """
    
    def __init__(
        self, 
        capacity=100000,  # 缓冲区最大容量
        critical_threshold=0.2,  # 危险状态阈值
        correction_factor=0.5,  # 奖励修正系数
        priority_alpha=0.6,  # 优先级采样的指数
        min_samples_for_analysis=1000  # 开始分析的最小样本数
    ):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
        self.critical_threshold = critical_threshold
        self.correction_factor = correction_factor
        self.priority_alpha = priority_alpha
        self.min_samples_for_analysis = min_samples_for_analysis
        
        # 用于危险状态分析的字典
        self.danger_states = {}  # 存储导致危险的状态特征
        self.state_counters = {}  # 状态计数器，用于计算风险概率
        
        # 统计信息
        self.insertion_count = 0
        self.retrieval_count = 0
        self.reward_corrections = 0
    
    def add(self, state, action, reward, next_state, done, info=None):
        """
        添加一条经验到缓冲区
        
        参数:
            state: 状态
            action: 动作
            reward: 原始奖励
            next_state: 下一个状态
            done: 是否结束
            info: 附加信息，包含额外的环境数据
        """
        # 提取危险情况指标
        is_danger = self._extract_danger_indicators(state, next_state, reward, info)
        
        # 计算优先级（初始为1.0，将在后续更新）
        priority = 1.0
        
        # 构建经验元组，包含优先级
        experience = {
            'state': state,
            'action': action,
            'reward': reward,
            'next_state': next_state,
            'done': done,
            'info': info if info is not None else {},
            'priority': priority,
            'is_danger': is_danger,
            'time_added': self.insertion_count  # 记录添加时间，用于时间相关分析
        }
        
        self.buffer.append(experience)
        self.insertion_count += 1
        
        # 更新危险状态统计
        if is_danger:
            self._update_danger_statistics(state, action)
    
    def sample(self, batch_size, use_priority=True):
        """
        从缓冲区采样一批经验
        
        参数:
            batch_size: 批次大小
            use_priority: 是否使用优先级采样
            
        返回:
            batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones, batch_infos
        """
        if len(self.buffer) < batch_size:
            # 如果缓冲区样本不足，复制现有样本直到达到batch_size
            sample_indices = [i % len(self.buffer) for i in range(batch_size)]
        elif use_priority and len(self.buffer) > self.min_samples_for_analysis:
            # 使用优先级采样
            priorities = np.array([exp['priority'] for exp in self.buffer])
            probabilities = priorities ** self.priority_alpha
            probabilities /= probabilities.sum()
            sample_indices = np.random.choice(
                len(self.buffer), 
                batch_size, 
                replace=False,
                p=probabilities
            )
        else:
            # 随机均匀采样
            sample_indices = random.sample(range(len(self.buffer)), batch_size)
        
        # 收集样本并应用奖励再构造
        batch_states = []
        batch_actions = []
        batch_rewards = []
        batch_next_states = []
        batch_dones = []
        batch_infos = []
        
        for idx in sample_indices:
            exp = self.buffer[idx]
            
            # 应用奖励再构造
            reconstructed_reward = self._reconstruct_reward(exp)
            
            batch_states.append(exp['state'])
            batch_actions.append(exp['action'])
            batch_rewards.append(reconstructed_reward)
            batch_next_states.append(exp['next_state'])
            batch_dones.append(exp['done'])
            batch_infos.append(exp['info'])
        
        self.retrieval_count += 1
        
        return batch_states, batch_actions, batch_rewards, batch_next_states, batch_dones, batch_infos
    
    def update_priorities(self, indices, priorities):
        """更新指定样本的优先级"""
        for idx, priority in zip(indices, priorities):
            if idx < len(self.buffer):  # 安全检查
                self.buffer[idx]['priority'] = priority
    
    def _extract_danger_indicators(self, state, next_state, reward, info):
        """
        从状态和奖励中提取危险情况指标
        
        参数:
            state: 当前状态
            next_state: 下一个状态
            reward: 奖励
            info: 附加信息
            
        返回:
            布尔值，表示是否是危险状态
        """
        # 1. 根据奖励判断：大幅度负奖励通常意味着危险
        if reward is not None and reward < -self.critical_threshold:
            return True
            
        # 2. 从info中提取碰撞信息
        if info and 'collision' in info and info['collision']:
            return True
            
        # 3. 根据info中的损失信息
        if info and 'damage' in info and info['damage'] > 0:
            return True
        
        # 4. 根据接近障碍物信息
        if info and 'obstacle_distances' in info:
            min_dist = min(info['obstacle_distances']) if info['obstacle_distances'] else float('inf')
            if min_dist < self.critical_threshold:
                return True
                
        # 其他危险指标可以根据具体环境添加
        
        return False
    
    def _update_danger_statistics(self, state, action):
        """
        更新危险状态统计信息
        
        参数:
            state: 导致危险的状态
            action: 在该状态下执行的动作
        """
        # 仅当有足够样本时进行分析
        if self.insertion_count < self.min_samples_for_analysis:
            return
            
        # 提取状态特征，简化为关键维度以减少状态空间
        if hasattr(state, 'shape') and len(state.shape) > 0:
            # 对于数组状态，提取关键特征
            # 这里实现一个简单的特征提取，实际应用中可能需要更复杂的处理
            try:
                # 假设状态包含船只相对障碍物的位置和速度信息
                # 通常这些信息在状态向量的特定位置
                key_features = self._extract_key_features(state)
                
                # 将关键特征转换为可哈希的元组以用作字典键
                feature_key = tuple(np.round(key_features, 2))
                
                # 增加该状态特征的危险计数
                if feature_key in self.danger_states:
                    self.danger_states[feature_key] += 1
                else:
                    self.danger_states[feature_key] = 1
                
                # 增加状态计数，用于计算条件概率
                if feature_key in self.state_counters:
                    self.state_counters[feature_key] += 1
                else:
                    self.state_counters[feature_key] = 1
                    
            except Exception as e:
                # 处理可能的错误，确保不会中断训练
                pass
    
    def _extract_key_features(self, state):
        """
        从完整状态中提取关键特征，用于危险状态分析
        
        参数:
            state: 原始状态
            
        返回:
            key_features: 包含关键特征的向量
        """
        # 这个函数需要根据具体的状态表示进行定制
        # 这里提供一个简化示例
        
        # 假设状态是一个向量，包含位置、速度、相对障碍物距离等
        if isinstance(state, np.ndarray):
            if len(state.shape) == 1:
                # 单船状态
                # 提取可能与危险相关的特征，例如:
                # - 相对障碍物的距离 (假设在索引8-14)
                # - 相对边界的距离 (假设在索引0-1)
                # - 速度 (假设在索引2-3)
                obstacle_distances = state[8:14] if state.shape[0] > 14 else []
                boundary_pos = state[0:2] if state.shape[0] > 1 else []
                velocity = state[2:4] if state.shape[0] > 3 else []
                
                # 组合关键特征
                key_features = np.concatenate([
                    boundary_pos,
                    velocity,
                    obstacle_distances if len(obstacle_distances) > 0 else np.array([])
                ])
                
                return key_features
            elif len(state.shape) == 2:
                # 多船状态，提取第一艘船的特征（简化处理）
                return self._extract_key_features(state[0])
        
        # 如果无法提取特征，返回原始状态
        return np.array(state).flatten()
    
    def _reconstruct_reward(self, experience):
        """
        根据历史数据和危险状态分析重构奖励
        
        参数:
            experience: 经验样本
            
        返回:
            reconstructed_reward: 重构后的奖励
        """
        original_reward = experience['reward']
        state = experience['state']
        
        # 如果样本数不足，不进行重构
        if len(self.buffer) < self.min_samples_for_analysis:
            return original_reward
            
        # 如果已经是标记的危险状态，不需要额外惩罚
        if experience['is_danger']:
            return original_reward
        
        # 提取状态特征并检查是否是高风险状态
        try:
            key_features = self._extract_key_features(state)
            feature_key = tuple(np.round(key_features, 2))
            
            # 计算该状态的风险概率
            danger_count = self.danger_states.get(feature_key, 0)
            state_count = self.state_counters.get(feature_key, 0)
            
            if state_count > 0:
                risk_probability = danger_count / state_count
                
                # 如果风险概率高于阈值，应用惩罚
                if risk_probability > self.critical_threshold:
                    # 根据风险概率调整惩罚力度
                    penalty = self.correction_factor * risk_probability
                    reconstructed_reward = original_reward - penalty
                    self.reward_corrections += 1
                    return reconstructed_reward
        except Exception as e:
            # 处理可能的错误，确保不会中断训练
            pass
            
        # 默认情况下返回原始奖励
        return original_reward
    
    def get_statistics(self):
        """获取缓冲区统计信息"""
        return {
            "buffer_size": len(self.buffer),
            "capacity": self.capacity,
            "insertion_count": self.insertion_count,
            "retrieval_count": self.retrieval_count,
            "reward_corrections": self.reward_corrections,
            "danger_states_count": len(self.danger_states),
            "utilization": len(self.buffer) / self.capacity if self.capacity > 0 else 0
        }
    
    def clear(self):
        """清空缓冲区"""
        self.buffer.clear()
        self.danger_states.clear()
        self.state_counters.clear()
        # 保留计数器以便于跟踪长期统计 