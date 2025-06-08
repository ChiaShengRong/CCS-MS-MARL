import gym
import numpy as np
from gym import spaces
import math

class Entity:
    """Base class for all entities in the environment"""
    def __init__(self, x, y, radius, max_speed):
        self.x = x
        self.y = y
        self.radius = radius
        self.vx = 0
        self.vy = 0
        self.max_speed = max_speed
        self.orientation = 0  # in radians

    def move(self, dt):
        """Move the entity according to its velocity"""
        self.x += self.vx * dt
        self.y += self.vy * dt


class Ship(Entity):
    """Ship entity that can be controlled"""
    def __init__(self, x, y, radius=1.0, max_speed=5.0, max_angular_vel=1.0, fixed_speed=None):
        super().__init__(x, y, radius, max_speed)
        self.max_angular_vel = max_angular_vel
        # Ships have a more elliptical shape
        self.length = radius * 2.0
        self.width = radius
        self.fixed_speed = fixed_speed  # 新增固定速度参数

    def apply_action(self, action, dt):
        """
        Apply control action to the ship
        action[0]: linear acceleration (-1 to 1) or unused if fixed_speed is set
        action[1]: angular velocity change (-1 to 1)
        """
        # Convert action to ship controls
        if self.fixed_speed is None:
            # 传统模式：使用加速度控制
            linear_accel = action[0] * 2.0  # scale to get reasonable acceleration
            
            # 更新速度大小
            speed = np.sqrt(self.vx**2 + self.vy**2)
            speed += linear_accel * dt
            speed = np.clip(speed, 0, self.max_speed)
        else:
            # 固定速度模式：始终使用固定速度
            speed = self.fixed_speed
        
        # 控制转向
        angular_vel = action[1] * self.max_angular_vel

        # 更新方向
        self.orientation += angular_vel * dt
        self.orientation = self.orientation % (2 * np.pi)  # Normalize to [0, 2π]

        # 基于方向和速度更新速度分量
        self.vx = speed * np.cos(self.orientation)
        self.vy = speed * np.sin(self.orientation)


class Obstacle(Entity):
    """Static or moving obstacle"""
    def __init__(self, x, y, radius, vx=0, vy=0, max_speed=1.0):
        super().__init__(x, y, radius, max_speed)
        self.vx = vx
        self.vy = vy


class Target(Entity):
    """Moving target to be surrounded"""
    def __init__(self, x, y, radius=1.5, max_speed=2.0):
        super().__init__(x, y, radius, max_speed)

    def update_movement(self, dt, target_vx=None, target_vy=None):
        """Update target movement, optionally with specific velocity"""
        if target_vx is not None and target_vy is not None:
            self.vx = target_vx
            self.vy = target_vy
        # Ensure speed doesn't exceed max_speed
        speed = np.sqrt(self.vx**2 + self.vy**2)
        if speed > self.max_speed:
            scale = self.max_speed / speed
            self.vx *= scale
            self.vy *= scale


class MultiShipEnv(gym.Env):
    """
    Multi-ship coordination environment where ships need to surround a target while avoiding obstacles
    Simplified version for training without visualization
    """
    metadata = {
        'render.modes': ['text'],
    }

    def __init__(self,
                 num_ships=4,
                 num_obstacles=5,
                 world_size=50.0,
                 max_steps=1000,
                 obstacle_radius_range=(1.0, 3.0),
                 ship_radius=1.0,
                 target_radius=1.5,
                 ship_max_speed=5.0,
                 target_max_speed=2.0,
                 obstacle_max_speed=1.0,
                 ship_fixed_speed=None,  # 新增固定速度参数
                 ship_max_angular_vel=1.0,  # 新增最大角速度参数
                 dt=0.1,  # time step
                 communication_range=15.0,
                 sensor_range=20.0,
                 obstacle_penalty=10.0,
                 boundary_penalty=5.0,
                 target_reward=1.0,
                 formation_reward_weight=0.5,
                 encirclement_reward_weight=2.0):
        super(MultiShipEnv, self).__init__()

        # Environment parameters
        self.num_ships = num_ships
        self.num_obstacles = num_obstacles
        self.world_size = world_size
        self.max_steps = max_steps
        self.obstacle_radius_range = obstacle_radius_range
        self.ship_radius = ship_radius
        self.target_radius = target_radius
        self.ship_max_speed = ship_max_speed
        self.target_max_speed = target_max_speed
        self.obstacle_max_speed = obstacle_max_speed
        self.ship_fixed_speed = ship_fixed_speed  # 新增固定速度参数
        self.ship_max_angular_vel = ship_max_angular_vel  # 新增最大角速度参数
        self.dt = dt
        self.communication_range = communication_range
        self.sensor_range = sensor_range

        # Reward parameters
        self.obstacle_penalty = obstacle_penalty
        self.boundary_penalty = boundary_penalty
        self.target_reward = target_reward
        self.formation_reward_weight = formation_reward_weight
        self.encirclement_reward_weight = encirclement_reward_weight

        # Define action space: [linear_acceleration, angular_velocity] for each ship
        # 如果固定速度，第一个参数将被忽略，但保持接口一致性
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.num_ships, 2), dtype=np.float32)

        # Define observation space:
        # For each ship: [x, y, vx, vy, orientation, target_rel_x, target_rel_y, target_vx, target_vy]
        # Plus for each nearby ship: [rel_x, rel_y, rel_vx, rel_vy]
        # Plus for each nearby obstacle: [rel_x, rel_y, rel_vx, rel_vy]
        # Total per ship: 9 + 4*(num_ships-1) + 4*num_obstacles
        obs_dim_per_ship = 6 + 4 + 4*(num_ships-1) + 4*num_obstacles
        self.observation_space = spaces.Box(
            low=-float('inf'),
            high=float('inf'),
            shape=(self.num_ships, obs_dim_per_ship),
            dtype=np.float32
        )

        # Initialize environment
        self.reset()

    def reset(self, random_seed=None):
        if random_seed is not None:
            np.random.seed(random_seed)

        # Reset step counter
        self.steps = 0

        # Create target at a random position with random velocity
        target_x = np.random.uniform(self.world_size * 0.3, self.world_size * 0.7)
        target_y = np.random.uniform(self.world_size * 0.3, self.world_size * 0.7)
        self.target = Target(target_x, target_y, radius=self.target_radius, max_speed=self.target_max_speed)
        self.target.vx = np.random.uniform(-self.target_max_speed/2, self.target_max_speed/2)
        self.target.vy = np.random.uniform(-self.target_max_speed/2, self.target_max_speed/2)

        # Create ships in random positions around the target
        self.ships = []
        for i in range(self.num_ships):
            # Position ships in a circle around the target at a safe distance
            distance = self.target_radius * 5 + self.ship_radius * 3
            angle = i * 2 * np.pi / self.num_ships
            ship_x = target_x + distance * np.cos(angle)
            ship_y = target_y + distance * np.sin(angle)

            # Make sure ships are inside the world boundaries
            ship_x = np.clip(ship_x, self.ship_radius, self.world_size - self.ship_radius)
            ship_y = np.clip(ship_y, self.ship_radius, self.world_size - self.ship_radius)

            # 使用固定速度参数创建船只
            ship = Ship(ship_x, ship_y, radius=self.ship_radius, 
                      max_speed=self.ship_max_speed, 
                      max_angular_vel=self.ship_max_angular_vel,
                      fixed_speed=self.ship_fixed_speed)
            
            # Initialize orientation toward target
            ship.orientation = np.arctan2(target_y - ship_y, target_x - ship_x)
            
            # 如果使用固定速度，则初始化速度分量
            if self.ship_fixed_speed is not None:
                ship.vx = self.ship_fixed_speed * np.cos(ship.orientation)
                ship.vy = self.ship_fixed_speed * np.sin(ship.orientation)
                
            self.ships.append(ship)

        # Create obstacles at random positions (away from ships and target)
        self.obstacles = []
        for _ in range(self.num_obstacles):
            valid_position = False
            attempts = 0
            while not valid_position and attempts < 50:
                radius = np.random.uniform(*self.obstacle_radius_range)
                obs_x = np.random.uniform(radius, self.world_size - radius)
                obs_y = np.random.uniform(radius, self.world_size - radius)

                # Check distance from target
                target_distance = np.sqrt((obs_x - self.target.x)**2 + (obs_y - self.target.y)**2)
                if target_distance < self.target_radius + radius + 2.0:
                    attempts += 1
                    continue

                # Check distance from ships
                too_close = False
                for ship in self.ships:
                    ship_distance = np.sqrt((obs_x - ship.x)**2 + (obs_y - ship.y)**2)
                    if ship_distance < ship.radius + radius + 2.0:
                        too_close = True
                        break

                if not too_close:
                    valid_position = True
                attempts += 1

            if valid_position:
                # Some obstacles are moving, some are static
                vx = vy = 0
                if np.random.random() < 0.3:  # 30% of obstacles are moving
                    speed = np.random.uniform(0, self.obstacle_max_speed)
                    angle = np.random.uniform(0, 2 * np.pi)
                    vx = speed * np.cos(angle)
                    vy = speed * np.sin(angle)

                self.obstacles.append(Obstacle(obs_x, obs_y, radius, vx, vy))

        # Get initial observation
        observation = self._get_observation()
        return observation

    def step(self, actions):
        """
        Take a step in the environment with the given actions

        Args:
            actions: numpy array of shape (num_ships, 2) containing actions for each ship

        Returns:
            observation: Current observation
            reward: Reward for this step
            done: Whether the episode is done
            info: Additional information
        """
        self.steps += 1

        # Apply actions to ships
        for i, ship in enumerate(self.ships):
            ship.apply_action(actions[i], self.dt)
            ship.move(self.dt)

        # Move target randomly with some persistence in direction
        if np.random.random() < 0.05:  # Change direction occasionally
            angle = np.random.uniform(0, 2 * np.pi)
            speed = np.random.uniform(0, self.target_max_speed)
            self.target.vx = speed * np.cos(angle)
            self.target.vy = speed * np.sin(angle)

        # Apply small random perturbations to target movement
        self.target.vx += np.random.normal(0, 0.1)
        self.target.vy += np.random.normal(0, 0.1)
        self.target.update_movement(self.dt)
        self.target.move(self.dt)

        # Ensure target stays within bounds
        if self.target.x - self.target.radius < 0 or self.target.x + self.target.radius > self.world_size:
            self.target.vx *= -1
            self.target.x = np.clip(self.target.x, self.target.radius, self.world_size - self.target.radius)
        if self.target.y - self.target.radius < 0 or self.target.y + self.target.radius > self.world_size:
            self.target.vy *= -1
            self.target.y = np.clip(self.target.y, self.target.radius, self.world_size - self.target.radius)

        # Move obstacles
        for obs in self.obstacles:
            obs.move(self.dt)

            # Bounce obstacles off walls
            if obs.x - obs.radius < 0 or obs.x + obs.radius > self.world_size:
                obs.vx *= -1
                obs.x = np.clip(obs.x, obs.radius, self.world_size - obs.radius)
            if obs.y - obs.radius < 0 or obs.y + obs.radius > self.world_size:
                obs.vy *= -1
                obs.y = np.clip(obs.y, obs.radius, self.world_size - obs.radius)

        # Check ship collisions with boundaries and adjust
        for ship in self.ships:
            if ship.x - ship.radius < 0 or ship.x + ship.radius > self.world_size or \
               ship.y - ship.radius < 0 or ship.y + ship.radius > self.world_size:
                # Stop ship at boundary
                ship.x = np.clip(ship.x, ship.radius, self.world_size - ship.radius)
                ship.y = np.clip(ship.y, ship.radius, self.world_size - ship.radius)
                # Reduce velocity
                ship.vx *= 0.5
                ship.vy *= 0.5

        # Calculate rewards and check terminal conditions
        rewards = np.zeros(self.num_ships)
        ship_collided = np.zeros(self.num_ships, dtype=bool)

        # Check ship collisions with obstacles
        for i, ship in enumerate(self.ships):
            for obs in self.obstacles:
                dist = np.sqrt((ship.x - obs.x)**2 + (ship.y - obs.y)**2)
                if dist < ship.radius + obs.radius:
                    ship_collided[i] = True
                    rewards[i] -= self.obstacle_penalty

        # Check if ships are near boundaries and penalize
        for i, ship in enumerate(self.ships):
            boundary_dist = min(ship.x - ship.radius, self.world_size - ship.x - ship.radius,
                              ship.y - ship.radius, self.world_size - ship.y - ship.radius)
            if boundary_dist < 1.0:
                rewards[i] -= self.boundary_penalty * (1.0 - boundary_dist)

        # Calculate formation and encirclement rewards
        self._calculate_formation_reward(rewards)
        self._calculate_encirclement_reward(rewards)

        # Check distance to target and reward approaching behavior
        for i, ship in enumerate(self.ships):
            dist_to_target = np.sqrt((ship.x - self.target.x)**2 + (ship.y - self.target.y)**2)
            # Reward being close to target, but not too close (ship should stay at optimal distance)
            optimal_distance = self.target_radius + ship.radius + 2.0
            dist_diff = abs(dist_to_target - optimal_distance)
            approach_reward = self.target_reward * max(0, 1.0 - dist_diff / optimal_distance)
            rewards[i] += approach_reward

        # Check if episode is done
        done = False
        if self.steps >= self.max_steps:
            done = True

        # Prepare information dictionary
        info = {
            "ship_collided": ship_collided,
            "step": self.steps,
            "encirclement_quality": self._calculate_encirclement_quality(),
            "formation_quality": self._calculate_formation_quality(),
            "target_position": (self.target.x, self.target.y),
            "ship_positions": [(ship.x, ship.y) for ship in self.ships]
        }

        # Get observation
        observation = self._get_observation()

        return observation, rewards, done, info

    def _get_observation(self):
        """
        Build observation for each ship
        Each ship observation consists of:
        - Ship's own state (x, y, vx, vy, orientation)
        - Target relative position and velocity
        - Other ships' relative position and velocity (within communication range)
        - Obstacles' relative position and velocity (within sensor range)
        """
        observations = []

        for i, ship in enumerate(self.ships):
            # Ship's own state
            own_state = [
                ship.x / self.world_size,
                ship.y / self.world_size,
                ship.vx / ship.max_speed,
                ship.vy / ship.max_speed,
                np.sin(ship.orientation),
                np.cos(ship.orientation)
            ]

            # Target relative position and velocity
            target_rel_x = (self.target.x - ship.x) / self.sensor_range
            target_rel_y = (self.target.y - ship.y) / self.sensor_range
            target_info = [
                target_rel_x,
                target_rel_y,
                self.target.vx / self.target_max_speed,
                self.target.vy / self.target_max_speed
            ]

            # Other ships relative positions and velocities
            other_ships_info = []
            for j, other_ship in enumerate(self.ships):
                if i == j:  # Skip self
                    continue

                dist = np.sqrt((ship.x - other_ship.x)**2 + (ship.y - other_ship.y)**2)
                if dist <= self.communication_range:
                    # Ship is within communication range
                    other_rel_x = (other_ship.x - ship.x) / self.communication_range
                    other_rel_y = (other_ship.y - ship.y) / self.communication_range
                    other_rel_vx = (other_ship.vx - ship.vx) / ship.max_speed
                    other_rel_vy = (other_ship.vy - ship.vy) / ship.max_speed
                else:
                    # Ship is out of range, use dummy values
                    other_rel_x = 0
                    other_rel_y = 0
                    other_rel_vx = 0
                    other_rel_vy = 0

                other_ships_info.extend([other_rel_x, other_rel_y, other_rel_vx, other_rel_vy])

            # Obstacles relative positions and velocities
            obstacles_info = []
            for obs in self.obstacles:
                dist = np.sqrt((ship.x - obs.x)**2 + (ship.y - obs.y)**2)
                if dist <= self.sensor_range:
                    # Obstacle is within sensor range
                    obs_rel_x = (obs.x - ship.x) / self.sensor_range
                    obs_rel_y = (obs.y - ship.y) / self.sensor_range
                    obs_rel_vx = (obs.vx - ship.vx) / ship.max_speed
                    obs_rel_vy = (obs.vy - ship.vy) / ship.max_speed
                else:
                    # Obstacle is out of range, use dummy values
                    obs_rel_x = 0
                    obs_rel_y = 0
                    obs_rel_vx = 0
                    obs_rel_vy = 0

                obstacles_info.extend([obs_rel_x, obs_rel_y, obs_rel_vx, obs_rel_vy])

            # Combine all information to form ship's observation
            ship_obs = np.array(own_state + target_info + other_ships_info + obstacles_info, dtype=np.float32)
            observations.append(ship_obs)

        return np.array(observations)

    def _calculate_encirclement_reward(self, rewards):
        """Calculate rewards for encircling the target"""
        # Check if the ships form a good encirclement around the target
        encirclement_quality = self._calculate_encirclement_quality()
        encirclement_reward = self.encirclement_reward_weight * encirclement_quality

        # Distribute reward equally to all ships
        for i in range(self.num_ships):
            rewards[i] += encirclement_reward

    def _calculate_encirclement_quality(self):
        """Calculate how well the ships encircle the target"""
        # Calculate the angular distribution of ships around the target
        angles = []
        for ship in self.ships:
            angle = math.atan2(ship.y - self.target.y, ship.x - self.target.x)
            angles.append(angle)

        # Calculate the standard deviation of angles
        if len(angles) <= 1:
            return 0

        # Use circular statistics to handle the 2π wrap-around
        # Convert angles to unit vectors on the circle and average them
        x_sum = sum(np.cos(angle) for angle in angles)
        y_sum = sum(np.sin(angle) for angle in angles)

        # Calculate the mean resultant length (0 for perfectly distributed, 1 for all in same direction)
        mean_resultant_length = np.sqrt(x_sum**2 + y_sum**2) / len(angles)

        # Subtract from 1 to get a measure where 1 is perfect encirclement
        encirclement_quality = 1 - mean_resultant_length

        # Check if ships are at a good distance from the target
        good_distance_count = 0
        optimal_distance = self.target_radius + self.ship_radius + 2.0
        for ship in self.ships:
            dist = np.sqrt((ship.x - self.target.x)**2 + (ship.y - self.target.y)**2)
            if abs(dist - optimal_distance) < self.ship_radius:
                good_distance_count += 1

        distance_quality = good_distance_count / max(1, self.num_ships)

        # Combine angular distribution and distance
        return 0.6 * encirclement_quality + 0.4 * distance_quality

    def _calculate_formation_reward(self, rewards):
        """Calculate rewards for maintaining proper formation"""
        formation_quality = self._calculate_formation_quality()
        formation_reward = self.formation_reward_weight * formation_quality

        # Distribute reward equally to all ships
        for i in range(self.num_ships):
            rewards[i] += formation_reward

    def _calculate_formation_quality(self):
        """Calculate how well the ships maintain proper formation"""
        if self.num_ships <= 1:
            return 1.0

        # Calculate average distance between ships
        distances = []
        for i in range(self.num_ships):
            for j in range(i+1, self.num_ships):
                dist = np.sqrt((self.ships[i].x - self.ships[j].x)**2 +
                             (self.ships[i].y - self.ships[j].y)**2)
                distances.append(dist)

        if not distances:
            return 0.0

        avg_distance = sum(distances) / len(distances)

        # Calculate standard deviation of distances
        if len(distances) > 1:
            std_dist = np.std(distances)
            # Lower standard deviation means more uniform formation
            uniformity = max(0, 1 - std_dist / avg_distance)
        else:
            uniformity = 1.0

        # Check if ships are too close to each other
        too_close_penalty = 0
        min_safe_distance = self.ship_radius * 2.5
        for dist in distances:
            if dist < min_safe_distance:
                too_close_penalty += (min_safe_distance - dist) / min_safe_distance

        too_close_penalty = min(too_close_penalty, 1.0)

        return max(0, uniformity - too_close_penalty)

    def render(self, mode='text'):
        """
        简单的文本渲染，输出环境的基本状态信息
        
        Args:
            mode: 只支持'text'模式
            
        Returns:
            None
        """
        if mode != 'text':
            print("Warning: Only text mode rendering is supported, switching to text mode")
            mode = 'text'
            
        print("\nEnvironment Status Overview:")
        print(f"Time step: {self.steps}")
        print(f"Target position: ({self.target.x:.1f}, {self.target.y:.1f}), velocity: ({self.target.vx:.1f}, {self.target.vy:.1f})")
        
        for i, ship in enumerate(self.ships):
            print(f"Ship {i}: position=({ship.x:.1f}, {ship.y:.1f}), velocity=({ship.vx:.1f}, {ship.vy:.1f}), orientation={ship.orientation:.2f}")
            
        for i, obs in enumerate(self.obstacles):
            print(f"Obstacle {i}: position=({obs.x:.1f}, {obs.y:.1f}), radius={obs.radius:.1f}")
            
        print(f"Encirclement quality: {self._calculate_encirclement_quality():.2f}, Formation quality: {self._calculate_formation_quality():.2f}")

    def close(self):
        """关闭环境"""
        pass  # 无需关闭任何资源