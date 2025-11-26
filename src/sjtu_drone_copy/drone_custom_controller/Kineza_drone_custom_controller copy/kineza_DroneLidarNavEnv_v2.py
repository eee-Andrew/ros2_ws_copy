import gymnasium as gym
import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, PoseStamped, Pose
from std_msgs.msg import Empty
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from gazebo_msgs.msg import ModelStates
from gazebo_msgs.srv import DeleteEntity, SpawnEntity
from std_srvs.srv import Empty as EmptyService
import time
import shutil
import math

GOAL_POS = np.array([5.0, 5.0, 5.0])
GOAL_XY_RANGE = 35.0  # goal sampling range inside 80x80 arena
GOAL_Z = 1.0          # target altitude (keep reachable under MAX_ALTITUDE)
COLLISION_THRESHOLD = 0.2
# Treat obstacles as "near" within 50 cm; anything else is free to fly
NEAR_OBSTACLE_THRESHOLD = 0.8
TAKEOFF_ALTITUDE = 0.8
MAX_ALTITUDE = 4.0  # custom altitude ceiling
# Allow LiDAR to see out to 5 m but only trigger "hit" when closer than NEAR_OBSTACLE_THRESHOLD
MAX_DISTANCE = 5.0
HOVER_ALTITUDE = 2.0
ALT_HOLD_GAIN = 0.8
ALT_HOLD_CLAMP = 0.6
REWARD_SCALE = 50.0  # downscale rewards to keep value targets stable
MAX_SPEED = 3.0
MAX_YAW_DELTA = 0.5  # rad per step
MAX_CLIMB_RATE = 0.5  # m/s

class DroneLidarNavEnv(Node, gym.Env):
    def __init__(self):
        Node.__init__(self, "drone_lidar_env")
        gym.Env.__init__(self)
        
        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/simple_drone/cmd_vel', 10)
        # publisher kept for fallback if keypress emulation fails
        self.takeoff_pub = self.create_publisher(Empty, '/simple_drone/takeoff', 10)
        self.drone_namespace = '/simple_drone'
        
        # Gazebo services for physics control and reset
        self.pause = self.create_client(EmptyService, "/pause_physics")
        self.unpause = self.create_client(EmptyService, "/unpause_physics")
        self.reset_world = self.create_client(EmptyService, "/reset_world")
        
        # Gazebo services for delete and spawn entity
        self.delete_entity_cli = self.create_client(DeleteEntity, "/delete_entity")
        self.spawn_entity_cli = self.create_client(SpawnEntity, "/spawn_entity")
        
        # Subscriptions
        self.scan_sub = self.create_subscription(LaserScan, '/simple_drone/laser_scanner/out', self.scan_callback, 10)
        self.pose_sub = self.create_subscription(Odometry, '/simple_drone/odom', self.pose_callback, 10)
        self.model_states_sub = self.create_subscription(ModelStates, '/gazebo/model_states', self.model_states_callback, 10)
        
        # State variables
        self.lidar_data = np.array([MAX_DISTANCE] * 12)
        self.current_position = np.zeros(3)
        self.lidar_received = False
        self.pose_received = False
        self.near_obs_grace_s = 2.0
        self.near_obs_grace_end = None
        self.alt_hold_enabled = False
        self.goal_pos = GOAL_POS.copy()
        self.goal_marker_name = "goal_flag"
        
        # Episode time tracking
        self.episode_start_time = None
        self.episode_time_limit = 90.0
        self.current_episode_time = 0.0
        
        # Drone model name and initial pose
        self.drone_model_name = "simple_drone"
        self.initial_pose = Pose()
        self.initial_pose.position.x = 0.0
        self.initial_pose.position.y = 0.0
        self.initial_pose.position.z =  0.9
        self.initial_pose.orientation.x = 0.0
        self.initial_pose.orientation.y = 0.0
        self.initial_pose.orientation.z = 0.0
        self.initial_pose.orientation.w = 2.0
        self.current_velocity = 0.0
        self.current_heading = 0.0  # yaw
        self.current_omega = 0.0  # vertical velocity
        with open('/home/eee/ros2_ws/src/sjtu_drone/sjtu_drone_description/models/sjtu_drone/sjtu_drone.sdf', 'r') as f:
            self.drone_model_xml = f.read()
        
        self.observation_space = gym.spaces.Box(
            low=np.array([0.0]*12 + [0.0, -math.pi, -5.0] + [0.0, -100.0, -math.pi, -math.pi], dtype=np.float32),
            high=np.array([MAX_DISTANCE]*12 + [5.0, math.pi, 5.0] + [100.0, 100.0, math.pi, math.pi], dtype=np.float32),
            dtype=np.float32
        )
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Whether to delete and spawn drone on reset
        self.manage_spawn = False  # Respawn every episode to avoid stale high poses
        # Enable near-obstacle reset only after takeoff
        self.near_obs_check_enabled = False
        # Action smoothing/repeat
        self.last_action = np.zeros(3, dtype=np.float32)
        self.action_repeat = 1
        self.repeat_counter = 0
        self.smooth_alpha = 0.1

    def scan_callback(self, msg):
        if len(msg.ranges) >= 12:
            self.lidar_data = np.clip(np.array(msg.ranges[:12]), 0.0, MAX_DISTANCE)
        else:
            self.lidar_data = np.clip(np.array(msg.ranges + [MAX_DISTANCE] * (12 - len(msg.ranges))), 0.0, MAX_DISTANCE)
        self.lidar_received = True
        
    def pose_callback(self, msg):
        pos = msg.pose.pose.position
        self.current_position = np.array([pos.x, pos.y, pos.z])

        # Extract velocity
        vel = msg.twist.twist.linear
        self.current_velocity = np.sqrt(vel.x**2 + vel.y**2)
        self.current_omega = vel.z

        # Extract heading from orientation quaternion
        q = msg.pose.pose.orientation
        siny_cosp = 2 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1 - 2 * (q.y**2 + q.z**2)
        self.current_heading = math.atan2(siny_cosp, cosy_cosp)
        self.pose_received = True
        
    def model_states_callback(self, data):
        try:
            if self.drone_model_name in data.name:
                idx = data.name.index(self.drone_model_name)
                pos = data.pose[idx].position
                self.current_position = np.array([pos.x, pos.y, pos.z])
                self.pose_received = True
        except Exception:
            pass
    
    def get_obs(self):
        # Calculate horizontal and vertical distances
        delta = self.goal_pos - self.current_position
        d_h = np.sqrt(delta[0]**2 + delta[1]**2)  # horizontal distance
        d_v = delta[2]  # vertical distance
        
        # Calculate horizontal and vertical angles
        phi_h = wrap_angle(np.arctan2(delta[1], delta[0]) - self.current_heading)  # horizontal angle
        phi_v = wrap_angle(np.arctan2(delta[2], d_h + 1e-6))  # vertical angle
        
        # Internal state
        s_u = np.array([self.current_velocity, self.current_heading, self.current_omega])
        # Obstacle state
        s_o = self.lidar_data  # 12 values
        # Goal state
        s_g = np.array([d_h, d_v, phi_h, phi_v])  # 4 values
        
        return np.concatenate([s_o, s_u, s_g]).astype(np.float32)  # 12+3+4=19
        
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.get_logger().info("Resetting environment...")
        
        self.episode_start_time = time.time()
        self.current_episode_time = 0.0
        
        # Stop the drone before reset
        self.cmd_pub.publish(Twist())
        
        self._pause_physics()
        self._reset_world()
        
        # Only delete and spawn if managing drone in this env
        self._delete_and_respawn_drone()
        
        self._unpause_physics()

        # Sample a reachable goal inside the arena on each reset
        gx = np.random.uniform(-GOAL_XY_RANGE, GOAL_XY_RANGE)
        gy = np.random.uniform(-GOAL_XY_RANGE, GOAL_XY_RANGE)
        self.goal_pos = np.array([gx, gy, GOAL_Z], dtype=np.float32)
        self.get_logger().info(f"New goal sampled: {self.goal_pos}")
        self._spawn_goal_marker()

        self.takeoff()
        start = time.time()
        while time.time() - start < 3.0 and self.current_position[2] < TAKEOFF_ALTITUDE:
            rclpy.spin_once(self, timeout_sec=0.1)
            time.sleep(0.05)

        self.near_obs_check_enabled = False
        self.near_obs_grace_end = time.time() + self.near_obs_grace_s
        self.alt_hold_enabled = False
        # Reset action filter each episode
        self.last_action[:] = 0.0
        self.repeat_counter = 0
        # Allow control to engage soon after liftoff
        if self.current_position[2] > 0.2:
            self.alt_hold_enabled = True
            self.near_obs_check_enabled = True

        obs = self.get_obs()
        info = {"episode_time": self.current_episode_time}
        return obs, info
    
    def takeoff(self):
        """Emulate pressing ``T`` in the teleop window to take off."""
        import subprocess
        from std_msgs.msg import Empty

        self.get_logger().info("Emulating teleop takeoff keypress...")

        # Try to send the key press to the teleop xterm using xdotool. If this
        # fails (e.g., xdotool not installed or no X server), fall back to
        # publishing directly on the takeoff topic.
        sent = False
        try:
            if shutil.which("xdotool"):
                search = subprocess.run([
                    "xdotool", "search", "--name", "teleop"
                ], capture_output=True, text=True, check=True)
                window_id = search.stdout.splitlines()[0]
                subprocess.run(["xdotool", "windowactivate", "--sync", window_id], check=True)
                subprocess.run(["xdotool", "key", "--window", window_id, "t"], check=True)
                sent = True
            else:
                raise FileNotFoundError("xdotool not found")
        except Exception as e:
            self.get_logger().warning(f"xdotool failed: {e}; falling back to takeoff topic")

        if not sent:
            for _ in range(3):
                self.takeoff_pub.publish(Empty())
                time.sleep(0.6)

        start_time = time.time()
        while time.time() - start_time < 10.0:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.current_position[2] >= TAKEOFF_ALTITUDE:
                break
            if not sent:
                self.takeoff_pub.publish(Empty())
            time.sleep(0.1)

        # Small delay to let the drone stabilize
        time.sleep(1.0)

    def _pause_physics(self):
        while not self.pause.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for pause_physics service...')
        self.pause.call_async(EmptyService.Request())
    
    def _unpause_physics(self):
        while not self.unpause.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for unpause_physics service...')
        self.unpause.call_async(EmptyService.Request())
    
    def _reset_world(self):
        while not self.reset_world.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for reset_world service...')
        self.get_logger().info('Resetting world...')
        self.reset_world.call_async(EmptyService.Request())
        time.sleep(0.5)
    
    def _delete_and_respawn_drone(self):
        if not self.manage_spawn:
            self.get_logger().info("Skipping delete/spawn of drone, managed externally.")
            return  # Skip deleting/spawning since drone managed externally

        # Delete drone entity
        while not self.delete_entity_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for delete_entity service...')
        delete_req = DeleteEntity.Request()
        delete_req.name = self.drone_model_name
        self.get_logger().info('Deleting drone entity...')
        future = self.delete_entity_cli.call_async(delete_req)
        rclpy.spin_until_future_complete(self, future)
        
        # Spawn drone entity
        while not self.spawn_entity_cli.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Waiting for spawn_entity service...')
        spawn_req = SpawnEntity.Request()
        spawn_req.name = self.drone_model_name
        spawn_req.xml = self.drone_model_xml
        spawn_req.initial_pose = self.initial_pose
        self.get_logger().info('Spawning drone entity...')
        self.spawn_entity_cli.call_async(spawn_req)
        time.sleep(1.0)  # Allow some time for spawning
    
    def step(self, action):
        if self.episode_start_time is not None:
            self.current_episode_time = time.time() - self.episode_start_time

        prev_position = self.current_position.copy()
        # Action smoothing + repeat: reuse smoothed action for a few steps
        if self.repeat_counter > 0:
            action = self.last_action.copy()
            self.repeat_counter -= 1
        else:
            action = self.smooth_alpha * action + (1.0 - self.smooth_alpha) * self.last_action
            action = np.clip(action, -2.0, 2.0)
            self.last_action = action.copy()
            self.repeat_counter = self.action_repeat - 1

        # Map actions to speed, yaw change, and climb rate (as in paper)
        speed_cmd = (action[0] + 2.0) * 0.5 * MAX_SPEED  # [0, MAX_SPEED]
        yaw_cmd = wrap_angle(self.current_heading + action[1] * MAX_YAW_DELTA)
        climb_cmd = np.clip(action[2] * MAX_CLIMB_RATE, -MAX_CLIMB_RATE, MAX_CLIMB_RATE)

        cmd = Twist()
        cmd.linear.x = float(speed_cmd * math.cos(yaw_cmd))
        cmd.linear.y = float(speed_cmd * math.sin(yaw_cmd))
        cmd.linear.z = float(climb_cmd)
        obs = self.get_obs()
        curr_position = self.current_position.copy()
        distance_to_goal = np.linalg.norm(self.goal_pos - curr_position)

        terminated = False
        truncated = False

        # --- Reward function as in the paper ---
        r_tag = compute_r_tag(prev_position, curr_position, self.goal_pos, d0=10.0)
        r_obs = compute_r_obs(self.lidar_data, sigma=50.0, Dr=MAX_DISTANCE)
        r_step = -5.0
        reward = r_tag + r_obs + r_step
        # ---------------------------------------

        if (
            not self.near_obs_check_enabled
            and self.near_obs_grace_end is not None
            and time.time() >= self.near_obs_grace_end
            and self.current_position[2] > (TAKEOFF_ALTITUDE + 0.1)
        ):
            self.near_obs_check_enabled = True

        term_cause = None

        if self.near_obs_check_enabled and np.min(self.lidar_data) < NEAR_OBSTACLE_THRESHOLD:
            truncated = True
            reward -= 50.0
            self.get_logger().info("Obstacle too close, restarting episode")
            term_cause = "near_obstacle"

        if self.alt_hold_enabled and self.current_position[2] > MAX_ALTITUDE:
            truncated = True
            self.get_logger().info("Altitude limit exceeded, restarting episode")
            term_cause = "altitude_limit"

        if self.current_episode_time >= self.episode_time_limit:
            truncated = True
            reward -= 10.0
            self.get_logger().info(f"Episode timed out at {self.current_episode_time:.1f}s")
            term_cause = "timeout"

        if np.min(self.lidar_data) < COLLISION_THRESHOLD:
            reward -= 100.0
            terminated = True
            self.get_logger().warn("Collision detected!")
            term_cause = "collision"

        if distance_to_goal < 1.0:
            reward += 100.0
            terminated = True
            self.get_logger().info(f"Goal reached in {self.current_episode_time:.1f}s!")
            term_cause = "goal"

        if abs(self.current_position[0]) > 50 or abs(self.current_position[1]) > 50 or self.current_position[2] < 0.03:
            reward -= 50.0
            terminated = True
            self.get_logger().warn("Out of bounds!")
            term_cause = "out_of_bounds"

        info = {
            "episode_time": self.current_episode_time,
            "distance_to_goal": distance_to_goal,
            "timeout": truncated,
            "done_cause": term_cause
        }

        # Scale rewards down to reduce exploding value targets
        reward /= REWARD_SCALE

        return obs, reward, terminated, truncated, info
    
    def _wait_for_data(self):
        self.get_logger().info("Waiting for sensor data...")
        timeout_count = 0
        max_timeout = 30
        
        while rclpy.ok() and (not self.lidar_received or not self.pose_received):
            rclpy.spin_once(self, timeout_sec=0.033)
            time.sleep(0.1)
            timeout_count += 1
            if timeout_count > max_timeout:
                self.get_logger().warn("Timeout waiting for sensor data, proceeding anyway")
                if not self.pose_received:
                    self.get_logger().warn("Using default position since pose unavailable")
                    self.current_position = np.array([0.0, 0.0, 0.1])
                    self.pose_received = True
                break
        
        self.get_logger().info(f"Current position: {self.current_position}")
        self.get_logger().info(f"LiDAR min/max: {np.min(self.lidar_data):.2f}/{np.max(self.lidar_data):.2f}")
    
    def close(self):
        self.cmd_pub.publish(Twist())
        self.destroy_node()

    def _spawn_goal_marker(self):
        # Red flag marker at current goal position
        marker_sdf = f"""
        <sdf version='1.6'>
          <model name='{self.goal_marker_name}'>
            <static>true</static>
            <pose>{self.goal_pos[0]} {self.goal_pos[1]} {self.goal_pos[2]} 0 0 0</pose>
            <link name='link'>
              <collision name='pole_coll'>
                <geometry><cylinder><radius>0.06</radius><length>8.0</length></cylinder></geometry>
                <pose>0 0 4.0 0 0 0</pose>
              </collision>
              <visual name='pole_vis'>
                <geometry><cylinder><radius>0.06</radius><length>8.0</length></cylinder></geometry>
                <material><ambient>0.5 0.5 0.5 1</ambient><diffuse>0.7 0.7 0.7 1</diffuse></material>
                <pose>0 0 4.0 0 0 0</pose>
              </visual>
              <visual name='flag_vis'>
                <!-- Tall, slimmer flag: mostly height, modest width -->
                <geometry><box><size>1.0 0.12 4.0</size></box></geometry>
                <material><ambient>0.8 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material>
                <pose>0.5 0 5.5 0 0 0</pose>
              </visual>
            </link>
          </model>
        </sdf>
        """
        # Delete previous marker if present
        if self.delete_entity_cli.wait_for_service(timeout_sec=1.0):
            req_del = DeleteEntity.Request()
            req_del.name = self.goal_marker_name
            future = self.delete_entity_cli.call_async(req_del)
            rclpy.spin_until_future_complete(self, future)
        # Spawn new marker synchronously to avoid missing visuals
        if self.spawn_entity_cli.wait_for_service(timeout_sec=2.0):
            req = SpawnEntity.Request()
            req.name = self.goal_marker_name
            req.xml = marker_sdf
            req.robot_namespace = self.drone_namespace
            future = self.spawn_entity_cli.call_async(req)
            rclpy.spin_until_future_complete(self, future)
            self.get_logger().info(f"Spawned goal marker at {self.goal_pos}")

def compute_r_tag(prev_pos, curr_pos, goal_pos, d0=10.0):
    """Equation (11) from paper"""
    d_prev = np.linalg.norm(prev_pos - goal_pos)
    d_curr = np.linalg.norm(curr_pos - goal_pos)
    if d_curr > d0:
        return -30.0
    else:
        delta = d_prev - d_curr
        return delta * np.exp(0.05 * delta)

def compute_r_obs(lidar_data, sigma=50.0, Dr=5.0):  # Dr should match MAX_DISTANCE
    """Equation (12) from paper"""
    d = np.min(lidar_data)
    return sigma * (d / Dr - 1)

def wrap_angle(angle):
    """Wrap angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi
