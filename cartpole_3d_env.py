import math
import os

import gymnasium as gym
import numpy as np
import pybullet as p
import pybullet_data
from gymnasium import spaces

TARGET_ANGLE = math.pi

# the training episode terminates when these are violated
CART_TERMINATE_POSITION = 2.0

INITIAL_ANGLE_REWARD_THRESHOLD = math.radians(30.0)
MIN_ANGLE_REWARD_THRESHOLD = math.radians(1.0) # deviation from TARGET_ANGLE
REDUCTION_STEPS = 60 # steps to reduce INITIAL_ANGLE_REWARD_THRESHOLD to MIN_ANGLE_REWARD_THRESHOLD

ANGLE_REWARD = 1.5
TIP_VELOCITY_REWARD = 1.0
CART_VELOCITY_REWARD = 0.25
POSITION_REWARD = 1.0

MAX_POSITION_PENALTY = 3.0

TERMINATION_PENALTY = 10.0

POLE_TIP_VELOCITY_SCALE = 0.1

# the observation space is normalized to these values
CART_POSITION_OBS = 1.0
CART_VELOCITY_OBS = 1.0
CART_ANGLE_SIN_OBS = 1.0
CART_ANGLE_COS_OBS = 1.0
POLE_TIP_VELOCITY_OBS = 1.0
POLE_TIP_LINEAR_VELOCITY_OBS = 1.0
ANGLE_REWARD_FRACTION_OBS = 1.0

# TIP_VELOCITY_BONUS_MAX = 0.5
# TIP_VELOCITY_BONUS_SCALE = 0.25



class CartPole3DEnv(gym.Env):

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        render_mode = None,
        max_slider_velocity = 10.0,
        slider_force = 2000.0,
        initial_angle_range = (math.radians(0.0), math.radians(360.0)),
        initial_pole_velocity = (-20.0, 20.0),
        initial_slider_range = (-1.5, 1.5),
        time_step = 1.0 / 120.0,
        max_episode_steps = 480,
    ):
        super().__init__()

        self.gui = render_mode == "human"
        self.max_slider_velocity = max_slider_velocity
        self.slider_force = slider_force
        self.initial_angle_range = initial_angle_range
        self.initial_pole_velocity = initial_pole_velocity
        self.initial_slider_range = initial_slider_range
        self.time_step = time_step
        self.max_episode_steps = max_episode_steps
        self.angle_reward_steps = 0
        self.angle_reward_threshold = INITIAL_ANGLE_REWARD_THRESHOLD

        self.urdf_path = os.path.join(
            os.path.dirname(__file__), "cartpole_3d", "cartpole_3d.urdf"
        )

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
        )

        self.observation_space = spaces.Box(
            low=np.array(
                [
                    -CART_POSITION_OBS,
                    -CART_VELOCITY_OBS,
                    -CART_ANGLE_SIN_OBS,
                    -CART_ANGLE_COS_OBS,
                    # -POLE_TIP_LINEAR_VELOCITY_OBS,
                    -POLE_TIP_LINEAR_VELOCITY_OBS,
                    -POLE_TIP_LINEAR_VELOCITY_OBS,
                    0.0,
                ],
                dtype=np.float32,
            ),
            high=np.array(
                [
                    CART_POSITION_OBS,
                    CART_VELOCITY_OBS,
                    CART_ANGLE_SIN_OBS,
                    CART_ANGLE_COS_OBS,
                    # POLE_TIP_LINEAR_VELOCITY_OBS,
                    POLE_TIP_LINEAR_VELOCITY_OBS,
                    POLE_TIP_LINEAR_VELOCITY_OBS,
                    ANGLE_REWARD_FRACTION_OBS,
                ],
                dtype=np.float32,
            ),
            shape=(7,),
            dtype=np.float32,
        )

        self.client = None
        self.robot = None
        self.slider_joint = 0
        self.pole_joint = 1
        self.step_counter = 0

        self._rng = np.random.default_rng()
        self._drag_active = False
        self._last_mouse_x = 0.0
        self._mouse_scale = 0.01
        self._obs_buffer = np.zeros(7, dtype=np.float32)
        self._cart_linear_velocity = np.zeros(3, dtype=np.float32)
        self._tip_linear_velocity = np.zeros(3, dtype=np.float32)
        
    def _get_obs(self, slider_state=None, pole_state=None, cart_link_state=None, tip_state=None):
        if slider_state is None or pole_state is None:
            joint_states = p.getJointStates(
                self.robot,
                [self.slider_joint, self.pole_joint],
                physicsClientId=self.client,
            )
            slider_state = joint_states[0]
            pole_state = joint_states[1]

        if cart_link_state is None or tip_state is None:
            link_states = p.getLinkStates(
                self.robot,
                [self.slider_joint, self.pole_joint],
                computeLinkVelocity=1,
                physicsClientId=self.client,
            )
            cart_link_state, tip_state = link_states

        cart_pos = slider_state[0]
        cart_vel = slider_state[1]
        pole_angle = pole_state[0]

        # angle_error = self._angle_error(pole_angle)
        angle_sin = math.sin(pole_angle)
        angle_cos = math.cos(pole_angle)

        cart_linear_velocity = self._cart_linear_velocity
        cart_linear_velocity[:] = cart_link_state[6]
        tip_linear_velocity = self._tip_linear_velocity
        tip_linear_velocity[:] = tip_state[6]
        tip_linear_velocity -= cart_linear_velocity

        obs = self._obs_buffer
        obs[0] = cart_pos / CART_TERMINATE_POSITION
        obs[1] = cart_vel / self.max_slider_velocity
        obs[2] = angle_sin
        obs[3] = angle_cos
        # obs[4] = tip_linear_velocity[0] * POLE_TIP_VELOCITY_SCALE
        obs[4] = tip_linear_velocity[1] * POLE_TIP_VELOCITY_SCALE
        obs[5] = tip_linear_velocity[2] * POLE_TIP_VELOCITY_SCALE
        
        obs[6] = self.angle_reward_steps / self.max_episode_steps
        np.clip(
            obs,
            self.observation_space.low,
            self.observation_space.high,
            out=obs,
        )
        # if self.gui: print(f"obs: {[f'{x:.2f}' for x in obs]}")
        return obs

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._ensure_client()

        p.resetSimulation(physicsClientId=self.client)
        p.setTimeStep(self.time_step, physicsClientId=self.client)
        p.setGravity(0.0, 0.0, -9.81, physicsClientId=self.client)
        if self.gui:
            p.setAdditionalSearchPath(pybullet_data.getDataPath())
            p.loadURDF("plane.urdf", physicsClientId=self.client)

        start_position = [0.0, 0.0, 0.0]
        start_orientation = p.getQuaternionFromEuler([0.0, 0.0, 0.0])
        self.robot = p.loadURDF(
            self.urdf_path,
            start_position,
            start_orientation,
            useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
            physicsClientId=self.client,
        )


        num_links = p.getNumJoints(self.robot, physicsClientId=self.client)
        for link_index in range(-1, num_links):  # include the base (-1)
            p.setCollisionFilterGroupMask(
                self.robot,
                link_index,
                collisionFilterGroup=0,
                collisionFilterMask=0,
                physicsClientId=self.client,
            )


        p.setJointMotorControl2(
            bodyUniqueId=self.robot,
            jointIndex=self.slider_joint,
            controlMode=p.VELOCITY_CONTROL,
            force=0.0,
            physicsClientId=self.client,
        )
        p.setJointMotorControl2(
            bodyUniqueId=self.robot,
            jointIndex=self.pole_joint,
            controlMode=p.VELOCITY_CONTROL,
            force=0.0,
            physicsClientId=self.client,
        )

        start_slider = self._rng.uniform(*self.initial_slider_range)
        start_angle = self._rng.uniform(*self.initial_angle_range)
        start_pole_velocity = self._rng.uniform(*self.initial_pole_velocity)

        p.resetJointState(
            self.robot,
            self.slider_joint,
            targetValue=start_slider,
            targetVelocity=0.0,
            physicsClientId=self.client,
        )
        p.resetJointState(
            self.robot,
            self.pole_joint,
            targetValue=start_angle,
            targetVelocity=start_pole_velocity,
            physicsClientId=self.client,
        )

        self._drag_active = False
        self._last_mouse_x = 0.0
        self.step_counter = 0
        self.angle_reward_steps = 0
        self.angle_reward_threshold = INITIAL_ANGLE_REWARD_THRESHOLD

        return self._get_obs(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            action = np.clip(action, self.action_space.low, self.action_space.high)

        self._apply_mouse_drag()

        target_velocity = float(action[0]) * self.max_slider_velocity
        p.setJointMotorControl2(
            bodyUniqueId=self.robot,
            jointIndex=self.slider_joint,
            controlMode=p.VELOCITY_CONTROL,
            targetVelocity=target_velocity,
            force=self.slider_force,
            physicsClientId=self.client,
        )

        p.stepSimulation(physicsClientId=self.client)
        self.step_counter += 1

        joint_states = p.getJointStates(
            self.robot,
            [self.slider_joint, self.pole_joint],
            physicsClientId=self.client,
        )
        slider_state, pole_state = joint_states

        link_states = p.getLinkStates(
            self.robot,
            [self.slider_joint, self.pole_joint],
            computeLinkVelocity=1,
            physicsClientId=self.client,
        )
        cart_link_state, tip_state = link_states

        cart_pos = slider_state[0]
        cart_vel = slider_state[1]
        pole_angle = pole_state[0]
        cart_linear_velocity = self._cart_linear_velocity
        cart_linear_velocity[:] = cart_link_state[6]
        tip_linear_velocity = self._tip_linear_velocity
        tip_linear_velocity[:] = tip_state[6]
        tip_linear_velocity -= cart_linear_velocity
        tip_velocity = float(np.linalg.norm(tip_linear_velocity))
        
        angle_error = self._angle_error(pole_angle)

        angle_reward = 0.0
        tip_velocity_reward = 0.0
        speed_reward = 0.0
        position_reward = 0.0
        
        angle_reward += (math.pi - abs(angle_error)) / math.pi
        if abs(angle_error) < self.angle_reward_threshold:
            self.angle_reward_steps += 1
            progress = min(1.0, self.angle_reward_steps / REDUCTION_STEPS)
            self.angle_reward_threshold = (
                INITIAL_ANGLE_REWARD_THRESHOLD * (1.0 - progress)
                + MIN_ANGLE_REWARD_THRESHOLD * progress
            )
            
            reward_scale = math.sqrt(self.angle_reward_steps / self.max_episode_steps)
            angle_reward += ANGLE_REWARD * reward_scale
            # if abs(tip_velocity) < 0.05:
            #     tip_velocity_reward += TIP_VELOCITY_REWARD * reward_scale
            if abs(cart_vel) < 0.01:
                speed_reward += CART_VELOCITY_REWARD
            # if abs(cart_pos) < 0.5:
            #     position_reward += POSITION_REWARD * reward_scale
            
            # tip_velocity_bonus = TIP_VELOCITY_BONUS_MAX / (
            #     1.0 + (abs(tip_velocity) / TIP_VELOCITY_BONUS_SCALE)
            # )
            # angle_reward += tip_velocity_bonus
        else:
            self.angle_reward_steps = 0
            self.angle_reward_threshold = INITIAL_ANGLE_REWARD_THRESHOLD

        position_reward += -MAX_POSITION_PENALTY * (cart_pos / CART_TERMINATE_POSITION) ** 2
        # tip_velocity_reward -= 0.15 * smooth_l1(tip_velocity)

        # speed_reward = - (smooth_l1(cart_vel) / self.max_slider_velocity) + 0.25

        reward = angle_reward + tip_velocity_reward + position_reward + speed_reward

        if self.gui: print(f"reward: {reward:.2f}, angle_err: {angle_error:.2f}, angle_rew: {angle_reward:.2f}, tip_vel_rew: {tip_velocity_reward:.2f}, position_rew: {position_reward:.2f}, speed_rew: {speed_reward:.2f}")

        # terminated = abs(cart_pos) > CART_TERMINATE_POSITION
        terminated = False
        if terminated:
            reward -= TERMINATION_PENALTY

        truncated = (
            self.max_episode_steps is not None
            and self.step_counter >= self.max_episode_steps
        )

        info = {}
        return self._get_obs(
            slider_state=slider_state,
            pole_state=pole_state,
            cart_link_state=cart_link_state,
            tip_state=tip_state,
        ), reward, terminated, truncated, info

    def _angle_error(self, angle):
        return math.atan2(math.sin(angle - TARGET_ANGLE), math.cos(angle - TARGET_ANGLE))

    def render(self):   
        return None

    def close(self):
        if self.client is not None:
            p.disconnect(self.client)
            self.client = None
            self.robot = None

    def _ensure_client(self):
        if self.client is not None:
            return

        connection_mode = p.GUI if self.gui else p.DIRECT
        self.client = p.connect(connection_mode)
        p.setPhysicsEngineParameter(
            numSolverIterations=10,
            numSubSteps=1,
            physicsClientId=self.client,
        )
        if self.gui:
            p.configureDebugVisualizer(
                p.COV_ENABLE_GUI, 0, physicsClientId=self.client
            )
            p.configureDebugVisualizer(
                p.COV_ENABLE_SHADOWS, 0, physicsClientId=self.client
            )
            p.configureDebugVisualizer(
                p.COV_ENABLE_MOUSE_PICKING, 1, physicsClientId=self.client
            )

    def _apply_mouse_drag(self):
        if not self.gui or self.client is None:
            return

        for event in p.getMouseEvents(physicsClientId=self.client):
            event_type, mouse_x, _mouse_y, button, state = event
            if button != 0:
                continue

            if state == p.KEY_WAS_TRIGGERED:
                self._drag_active = True
                self._last_mouse_x = float(mouse_x)
            elif state == p.KEY_WAS_RELEASED:
                self._drag_active = False
            elif state == p.KEY_IS_DOWN and self._drag_active:
                delta = (float(mouse_x) - self._last_mouse_x) * self._mouse_scale
                self._last_mouse_x = float(mouse_x)

                slider_state = p.getJointState(
                    self.robot, self.slider_joint, physicsClientId=self.client
                )
                new_pos = slider_state[0] + delta
                p.resetJointState(
                    self.robot,
                    self.slider_joint,
                    targetValue=new_pos,
                    targetVelocity=0.0,
                    physicsClientId=self.client,
                )


