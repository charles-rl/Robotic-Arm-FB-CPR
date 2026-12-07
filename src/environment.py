"""
Created by Charles Sosmeña charlessosmena0@gmail.com
"""

import numpy as np
import gymnasium
import mujoco
import mujoco.viewer
import mink
import torch
from collections import deque

class SO101BaseEnv(gymnasium.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}
    FRAME_SKIP = 17

    def __init__(self, render_mode=None, reward_type="dense", control_mode="delta_end_effector"):
        self.render_mode = render_mode
        self.reward_type = reward_type

        # MuJoCo Setup
        self.model = mujoco.MjModel.from_xml_path("../simulation/scene.xml")
        self.data = mujoco.MjData(self.model)
        self.viewer = None
        self.renderer = None

        # Mink / IK Setup
        self.configuration = mink.Configuration(self.model)
        self.end_effector_task = mink.FrameTask(
            frame_name="gripperframe",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=0.05,
            lm_damping=1e-6,
        )
        self.posture_task = mink.PostureTask(self.model, cost=1e-2)
        self.mink_tasks = [self.end_effector_task, self.posture_task]
        self.limits = [mink.ConfigurationLimit(model=self.configuration.model)]
        self.mocap_id = self.model.body("target").mocapid[0]
        self.dt_solver = 0.002 * self.FRAME_SKIP

        # Robot Specific Constants
        self.joint_min = self.model.jnt_range[:6, 0]
        self.joint_max = self.model.jnt_range[:6, 1]
        self.gripper_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        self.gripper_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        self.left_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "left_finger_sensor")
        self.right_sensor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, "right_finger_sensor")
        self.cube_a_id = self.model.body("cube_a").id
        self.cube_b_id = self.model.body("cube_b").id
        self.cube_a_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_a_joint")
        self.cube_b_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_b_joint")

        # Control Logic
        control_modes = ("delta_joint_position", "delta_end_effector")
        if control_mode not in control_modes:
            raise ValueError(f"Control mode must be one of {control_modes}")
        self.control_mode = control_modes.index(control_mode)

        self.delta_jnt_scale = np.pi / 20.0
        self.ee_pos_scale = 0.01
        self.ee_rot_scale = np.pi / 150.0
        self.max_iters = 2
        # Set by reset(); step() raises if it is still None (action smoothing needs a prior reset).
        self.last_action_smoothed: np.ndarray | None = None
        self.smoothing_alpha = 0.3
        self.delta_quat = np.zeros(4)
        self.dynamic_goal_pos = np.zeros(3)
        self._arm_start_pos = np.array([
            0.0,
            self.joint_min[1],
            self.joint_max[2],
            0.5,
            np.pi / 2,
            self.joint_min[-1],  # Close gripper
        ], dtype=np.float32)
        # get cube size
        self.table_z_height = float(self.model.body("base").pos[2])
        self.cube_size = float(self.model.geom("cube_a_geom").size[2])
        self.cube_spawn_height = self.table_z_height + self.cube_size
        # TODO: Rescale the positions here to fit according to base pos
        self.cube_start_positions = [
            [-0.25, 0.00, self.cube_spawn_height],  # 1. Center
            [-0.25, 0.15, self.cube_spawn_height],  # 2. Left
            [-0.25, -0.15, self.cube_spawn_height],  # 3. Right
            [-0.10, 0.10, self.cube_spawn_height],  # 4. Far Left
            [-0.10, -0.10, self.cube_spawn_height],  # 5. Far Right
        ]

        # Base Helper Variables
        self.base_pos_world = self.data.body("base").xpos
        self.rot6d_idxs = np.array([0, 3, 6, 1, 4, 7], dtype=np.int32)
        self.robot_state_buffer = np.zeros(29, dtype=np.float64)
        self.fb_obs_buffer = np.zeros(65, dtype=np.float64)
        self.cube_a_buffer = np.zeros(18, dtype=np.float64)
        self.cube_b_buffer = np.zeros(18, dtype=np.float64)
        self.raw_motor_ctrl_buffer = np.zeros(5, dtype=np.float64)
        self.rot6d_mat_obs = np.zeros(9)
        self.timesteps = 0
        self.episode_id = -1
        self.task_types = ("reach", "lift")
        self.task_id = -1
        self.cube_focus_idx = -1
        self.forced_cube_pos_idx = -1

    # Base reset only re-positions physics and clears smoothing; it deliberately returns nothing.
    # The concrete envs (SO101LiftEnv / SO101ReachEnv) return the gymnasium (obs, info) pair.
    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict] | None:  # pyright: ignore[reportIncompatibleMethodOverride]
        super().reset(seed=seed)
        if seed is not None:
            np.random.seed(seed)

        # Reset Physics
        mujoco.mj_resetData(self.model, self.data)

        # Reset Action Smoothing
        if self.action_space.shape is None:
            raise ValueError("action_space must be a Box space with a defined shape")
        self.last_action_smoothed = np.zeros(self.action_space.shape[0])

        return None

    def _get_cube_data(self, buffer, body_id):
        ee_pos_world = self.data.site_xpos[self.gripper_site_id]
        # Cube Relative Position (3 dims)
        buffer[0:3] = self.data.xpos[body_id] - self.base_pos_world
        # End Effector relative to Cube (3 dims)
        buffer[3:6] = ee_pos_world - self.data.xpos[body_id]

        # Orientation -> Rotate6D (6 dims)
        quat = self.data.xquat[body_id]
        mujoco.mju_quat2Mat(self.rot6d_mat_obs, quat)
        buffer[6:12] = self.rot6d_mat_obs[self.rot6d_idxs]

        # Velocity (6 dims)
        # data.cvel returns 6D spatial velocity: [Angular(3), Linear(3)]
        buffer[12:18] = self.data.cvel[body_id]
        return buffer

    def _get_robot_state(self):
        """
        :return: Unnormalized qpos and qvel, must be normalized outside the environment
        """
        # TODO: Maybe apply sin and cos to the 5th joint because the wrist joint is kinda like a circle anyways
        # 1. Joint State (Indices 0-12)
        self.robot_state_buffer[0:6] = self.data.qpos[:6]
        self.robot_state_buffer[6:12] = self.data.qvel[:6]

        # 2. EE Position (Indices 12-15)
        self.robot_state_buffer[12:15] = self.data.site_xpos[self.gripper_site_id] - self.base_pos_world
        # 3. EE Orientation Rotate6D (Indices 15-21)
        self.robot_state_buffer[15:21] = self.data.site_xmat[self.gripper_site_id][self.rot6d_idxs]
        # 4. EE Velocity (Indices 21-27)
        self.robot_state_buffer[21:27] = self.data.cvel[self.gripper_body_id]

        # Heuristic Sensor Logic
        left_jaw_force = self.data.sensordata[self.left_sensor_id]
        right_jaw_force = self.data.sensordata[self.right_sensor_id]
        # Total grip because sometimes in simulation left force = 0 and right force = 50
        # Sometimes it is left force = 50 and right force = 50
        total_force_norm = np.tanh((left_jaw_force + right_jaw_force) / 30.0)
        # To account for this imbalance we include this feature to help the model
        # In my testing, the right jaw force is always bigger than the left one
        balance_norm = np.tanh((right_jaw_force - left_jaw_force) / 30.0)
        self.robot_state_buffer[27:29] = np.array([total_force_norm, balance_norm])

        return self.robot_state_buffer

    def _update_fb_buffer(self):
        self.fb_obs_buffer[0:29] = self._get_robot_state()
        self.fb_obs_buffer[29:47] = self._get_cube_data(self.cube_a_buffer, self.cube_a_id)
        self.fb_obs_buffer[47:65] = self._get_cube_data(self.cube_b_buffer, self.cube_b_id)

    def _apply_action(self, action: np.ndarray):
        """
        Handles the messy details of converting Neural Network output to MuJoCo ctrl.
        """
        # Kinematics Logic
        if self.control_mode == 0:  # Delta Joint
            target_arm_ctrl = self.data.ctrl[:5].copy() + (action[:5] * self.delta_jnt_scale)
            self.data.ctrl[:5] = np.clip(target_arm_ctrl, self.joint_min[:5], self.joint_max[:5])

        elif self.control_mode == 1:  # Delta EE (Mink)
            # Sync Mink with current state
            self.configuration.update(self.data.qpos)

            if self.last_action_smoothed is None:
                raise RuntimeError("call reset() before step(): action smoothing is uninitialised")

            self.last_action_smoothed[:3] = (self.smoothing_alpha * action[:3].copy()) + \
                                            ((1.0 - self.smoothing_alpha) * self.last_action_smoothed[:3].copy())
            self.last_action_smoothed[3:] = action[3:].copy()
            action = self.last_action_smoothed.copy()

            # Update Mocap Target
            current_ee_pos = self.data.site_xpos[self.gripper_site_id].copy()
            new_mocap_pos = current_ee_pos + (action[:3] * self.ee_pos_scale)
            new_mocap_pos[0] = np.clip(new_mocap_pos[0], -0.6 + self.base_pos_world[0],
                                       0.6 + self.base_pos_world[0])  # X
            new_mocap_pos[1] = np.clip(new_mocap_pos[1], -0.6 + self.base_pos_world[1],
                                       0.6 + self.base_pos_world[1])  # Y
            new_mocap_pos[2] = np.clip(new_mocap_pos[2], -0.02 + self.base_pos_world[2],
                                       0.6 + self.base_pos_world[2])  # Z
            self.data.mocap_pos[self.mocap_id] = new_mocap_pos

            # Update Mocap Orientation
            current_xmat = self.data.site_xmat[self.gripper_site_id].copy()
            current_quat = np.zeros(4)
            mujoco.mju_mat2Quat(current_quat, current_xmat)
            self.data.mocap_quat[self.mocap_id] = self._apply_delta_orientation(current_quat, action[3:6])

            # Solve IK
            T_wt = mink.SE3.from_mocap_name(self.model, self.data, "target")
            self.end_effector_task.set_target(T_wt)

            for _ in range(self.max_iters):
                vel = mink.solve_ik(
                    self.configuration,
                    self.mink_tasks,
                    self.dt_solver,
                    solver="daqp",
                    limits=self.limits
                )
                self.configuration.integrate_inplace(vel, self.dt_solver)
            # TODO: Record this for FB training
            self.data.ctrl[:5] = self.configuration.q[:5]

        # 3. Gripper Logic
        self.data.ctrl[5] = self.joint_max[5] if action[-1] > 0.0 else self.joint_min[5]
        self.raw_motor_ctrl_buffer = self.data.ctrl[:6].copy()

    def _apply_delta_orientation(self, current_quat, euler_action):
        scaled_action = euler_action * self.ee_rot_scale
        mujoco.mju_euler2Quat(self.delta_quat, scaled_action, "xyz")
        new_quat = np.zeros(4)
        mujoco.mju_mulQuat(new_quat, current_quat, self.delta_quat)
        return new_quat

    def _check_cube_fallen(self):
        cube_az = self.data.xpos[self.cube_a_id][2]
        cube_bz = self.data.xpos[self.cube_b_id][2]
        has_fallen = False
        if (cube_az < self.base_pos_world[2] - 0.1) or (cube_bz < self.base_pos_world[2] - 0.1):
            has_fallen = True
        return has_fallen

    def _get_info(self):
        """
        Returns dictionary with 'physics' key containing full qpos/qvel state.
        This allows the FB algorithm to reset the sim to this exact moment.
        """
        # Concatenate full qpos and qvel (flattens them into 1D array)
        physics_state = np.concatenate([self.data.qpos.flat, self.data.qvel.flat])
        return {
            "physics": physics_state,
            "raw_motor_ctrl": self.raw_motor_ctrl_buffer.copy(),
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "cube_focus_idx": self.cube_focus_idx,
            "cube_pos_idx": self.forced_cube_pos_idx,
        }

    def set_physics_state(self, state_vector):
        """
        Sets the MuJoCo simulation state from a flattened qpos+qvel vector.
        Used by FB algorithms to reset context for reward inference.
        """
        # 1. Determine split point
        nq = self.model.nq  # Number of position coordinates
        nv = self.model.nv  # Number of velocity coordinates

        # 2. Split the vector
        new_qpos = state_vector[:nq]
        new_qvel = state_vector[nq: nq + nv]

        # 3. Write to MuJoCo data
        self.data.qpos[:] = new_qpos
        self.data.qvel[:] = new_qvel

        # 4. Forward propagate to update kinematics (xpos, xquat, etc.)
        mujoco.mj_forward(self.model, self.data)

    def render(self):
        if self.render_mode == "human":
            # 1. Launch Viewer if it doesn't exist yet
            if self.viewer is None:
                self.viewer = mujoco.viewer.launch_passive(
                    self.model, self.data, show_left_ui=False, show_right_ui=False)

            if self.viewer.is_running():
                self._render_geoms(self.viewer.user_scn)
                self.viewer.sync()
        elif self.render_mode == "rgb_array":
            if self.renderer is None:
                self.renderer = mujoco.Renderer(self.model, height=480, width=640)
                self.renderer.update_scene(self.data, camera="main_cam")
            else:
                self.renderer.update_scene(self.data, camera="main_cam")

            self._render_geoms(self.renderer.scene)
            return self.renderer.render()

    def _render_pads(self, scene):
        scene.ngeom += 2
        # Render left jaw sensor
        left_sensor_pos = self.data.site("left_pad_site").xpos
        left_sensor_mat = self.data.site("left_pad_site").xmat
        mujoco.mjv_initGeom(
            scene.geoms[0],
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=self.model.site("left_pad_site").size,  # Radius 0.02
            pos=left_sensor_pos,  # Position at our target
            mat=left_sensor_mat,  # Identity matrix for orientation
            rgba=[0, 1, 0, 0.3]  # Green color, opaque
        )
        # Render right jaw sensor
        right_sensor_pos = self.data.site("right_pad_site").xpos
        right_sensor_mat = self.data.site("right_pad_site").xmat
        mujoco.mjv_initGeom(
            scene.geoms[1],
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=self.model.site("right_pad_site").size,  # Radius 0.02
            pos=right_sensor_pos,  # Position at our target
            mat=right_sensor_mat,  # Identity matrix for orientation
            rgba=[0, 1, 0, 0.3]  # Green color, opaque
        )

    def _render_geoms(self, scene):
        self._render_pads(scene)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()


POSITIONS = {
    "Center": {
        "air_pos": [-0.25, 0.0, 0.63],
        "air_qpos": np.array([0.0553, -1.5220, 0.9610, 0.5584, 1.6101, 0.4974]),
        "table_pos": [-0.25, 0.0, 0.412],
        "table_qpos": np.array([0.1342, -1.0270, 1.5659, 0.3684, 1.5729, 0.6551]),
        "pretable_pos": [-0.25, 0.0, 0.412],
        "pretable_qpos": np.array([0.0967, -1.5696, 1.5953, 0.6392, 1.5715, 0.5427])
    },
    "Left": {
        "air_pos": [-0.25, 0.15, 0.63],
        "air_qpos": np.array([-0.7155, -0.9421, 0.9299, -0.0953, 1.5903, 0.5242]),
        "table_pos": [-0.25, 0.15, 0.412],
        "table_qpos": np.array([-0.6626, -0.1207, 1.2080, -0.3393, 1.7068, 0.5811]),
        "pretable_pos": [-0.25, 0.15, 0.412],
        "pretable_qpos": np.array([-0.6691, -0.2610, 1.0626, -0.0738, 1.7113, 0.8122])
    },
    "Right": {
        "air_pos": [-0.25, -0.15, 0.63],
        "air_qpos": np.array([0.7965, -0.9694, 0.8854, 0.0442, 1.5839, 0.5733]),
        "table_pos": [-0.25, -0.15, 0.412],
        "table_qpos": np.array([0.8838, -0.0156, 1.2381, -0.5583, 1.6628, 0.7958]),
        "pretable_pos": [-0.25, -0.15, 0.412],
        "pretable_qpos": np.array([0.7918, -0.2752, 1.2336, -0.3534, 1.6589, 0.8531])
    },
    "Far_Left": {
        "air_pos": [-0.1, 0.1, 0.63],
        "air_qpos": np.array([-0.2764, 0.0184, 0.1065, -0.1694, 1.6029, 0.5976]),
        "table_pos": [-0.1, 0.1, 0.412],
        "table_qpos": np.array([-0.2470, 0.9450, 0.2039, -0.9908, 1.5919, 0.8622]),
        "pretable_pos": [-0.1, 0.1, 0.412],
        "pretable_qpos": np.array([-0.2497, 0.7082, 0.3153, -0.8738, 1.5721, 0.7853])
    },
    "Far_Right": {
        "air_pos": [-0.1, -0.1, 0.63],
        "air_qpos": np.array([0.3337, 0.0156, 0.2294, -0.3951, 1.5766, 0.2972]),
        "table_pos": [-0.1, -0.1, 0.412],
        "table_qpos": np.array([0.3884, 0.8641, 0.2971, -0.9048, 1.5714, 0.9882]),
        "pretable_pos": [-0.1, -0.1, 0.412],
        "pretable_qpos": np.array([0.3479, 0.6670, 0.3046, -0.7867, 1.5717, 0.8385])
    },
}


def sigmoid(x, center, steepness):
    """Simple sigmoid function for smooth interpolation."""
    # result is 0.0 when x << center, and 1.0 when x >> center
    return 1.0 / (1.0 + np.exp(-steepness * (x - center)))

def get_curriculum_probs(success_rate):
    """
    To calculate stage probabilities.
    Returns: [Hold, Hoist, Pre-Hoist, Random]
    """
    # 1. Define the anchor distributions (Probability Profiles)
    # Format: [Hold, Hoist, Pre-Hoist, Random]
    p_novice = np.array([0.8, 0.2, 0.0, 0.0])  # Start: Focus on gripping
    p_learner = np.array([0.15, 0.3, 0.5, 0.05])  # Middle: Focus on lifting mechanics
    p_expert = np.array([0.1, 0.1, 0.1, 0.7])  # End: Generalization
    # 2. Mixing Factors
    alpha = sigmoid(success_rate, center=0.05, steepness=12.0)
    beta = sigmoid(success_rate, center=0.4, steepness=12.0)
    # 3. Blending
    # Blend Novice and Learner based on alpha
    intermediate_probs = ((1.0 - alpha) * p_novice) + (alpha * p_learner)
    # Blend with Expert based on beta
    final_probs = ((1.0 - beta) * intermediate_probs) + (beta * p_expert)
    # Return normalized (sums to 1.0)
    return final_probs / np.sum(final_probs)


class SO101LiftEnv(SO101BaseEnv):
    def __init__(self, render_mode=None, reward_type="dense", control_mode="delta_joint_position", fb_train=False, evaluate: bool | str = False, forced_cube_pos_idx=0, forced_cube_focus_idx=-1):
        super().__init__(render_mode, reward_type, control_mode)
        self.fb_train = fb_train
        self.evaluate = evaluate
        self.forced_cube_pos_idx = forced_cube_pos_idx
        self.forced_cube_focus_idx = forced_cube_focus_idx
        self.success_history = deque(maxlen=50)

        self.z_height_achieved = False
        self.target_cube_id = None
        self.object_start_height = None
        self.episode_types = ("hold", "hoist", "prehoist", "default")
        self.task_id = 1

        self.max_episode_steps = 200
        # 64 bit chosen for 64 bit computers

        if self.fb_train:
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(65,), dtype=np.float64)
        else:
            # 65 FB Obs + 6 Task Obs - 18 Distractor Cube States
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(53,), dtype=np.float64)
        actions_dims = 7 if self.control_mode == 1 else 6
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(actions_dims,), dtype=np.float32)
        self.obs_buffer = np.zeros(self.observation_space.shape[0], dtype=np.float64)
        self.task_obs_buffer = np.zeros(6, dtype=np.float64)
        # this is for an asymmetric LPF for the force sensor because it is unstable
        # ONLY used for the reward
        self.smoothed_jaw_forces = np.zeros(2, dtype=np.float64)

    def step(self, action):
        self._apply_action(action)

        for _ in range(self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.timesteps += 1

        truncated = bool(self.timesteps >= self.max_episode_steps)
        reward = self._compute_reward(action)

        has_fallen = self._check_cube_fallen()
        terminated = has_fallen

        cube_z = self.data.xpos[self.target_cube_id][2]
        if not self.z_height_achieved:
            self.z_height_achieved = bool(cube_z > self.base_pos_world[2] + 0.08)
        elif cube_z < self.base_pos_world[2] + 0.05:
            self.z_height_achieved = False

        if has_fallen: reward = -10.0

        obs, info = self._get_obs_info()
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        self._update_fb_buffer()

        self.obs_buffer[0:29] = self.fb_obs_buffer[0:29].copy()
        buffer = self.cube_a_buffer if self.cube_focus_idx == 0 else self.cube_b_buffer
        self.obs_buffer[29:47] = self._get_cube_data(buffer, self.target_cube_id)
        self.obs_buffer[47:53] = self._get_task_state()

        return self.obs_buffer.copy()

    def _get_obs_info(self):
        info = self._get_info()
        if self.fb_train:
            self._get_obs()
            obs = self.fb_obs_buffer.copy()
        else:
            obs = self._get_obs()
            info["fb_obs"] = self.fb_obs_buffer.copy()
        return obs, info

    def _get_task_state(self):
        dynamic_goal_rel = self.dynamic_goal_pos - self.base_pos_world
        self.task_obs_buffer[0:3] = dynamic_goal_rel
        target_cube_id = self.cube_a_id if self.cube_focus_idx == 0 else self.cube_b_id
        target_cube_pos = self.data.xpos[target_cube_id].copy()
        obj_to_goal = self.dynamic_goal_pos - target_cube_pos
        self.task_obs_buffer[3:6] = obj_to_goal
        return self.task_obs_buffer

    def _compute_fb_reward(self, obs, task_ids, episode_ids, cube_focus_idxs, cube_pos_idxs, target_pos_idx):
        """
        Computes the FB inference reward for a batch of transitions.
        Args:
            obs: Torch tensor [B, Obs_Dim]
            cube_focus_idxs: Torch tensor [B, 1]
            cube_pos_idxs: Torch tensor [B, 1]
            target_pos_idx: Int (The specific position we want to evaluate, e.g., 1 for Left)
        """
        # --- CONSTANTS ---
        # The 65-dim fb_obs always carries BOTH cubes (src/environment.py:169-172):
        #   0-29 robot | 29-47 cube A | 47-65 cube B, and each 18-dim cube block starts with the
        #   position relative to base_pos_world (`_get_cube_data`, :123-130), so
        #   cube A z_rel = 29+2 = 31 and cube B z_rel = 47+2 = 49.
        # (The 53-dim `evaluate` obs puts only the focused cube at 29-47 — that is a different layout
        # and is never what reaches this function, which is fed the 65-dim buffer obs.)
        IDX_CUBE_A_X_REL = 29
        IDX_CUBE_A_Y_REL = 30
        IDX_CUBE_A_Z_REL = 31
        IDX_CUBE_B_X_REL = 47
        IDX_CUBE_B_Y_REL = 48
        IDX_CUBE_B_Z_REL = 49

        # --- 1. Height Reward (audit C4, Phase 1) ---
        # The per-episode goal height is start height + U[0.18, 0.23] (`_sample_target` below), i.e.
        # cube_z_rel ~= 0.19-0.24 m depending on the episode, and the exact per-episode goal is not
        # stored in the merged datasets. So instead of the old point target 0.22 m (which scored
        # legitimate 0.19 m / 0.24 m goals at only 0.74 / 0.82), reward the whole reachable band at 1.0
        # and decay exponentially outside it with the same -10 slope.
        goal_band_lo, goal_band_hi = 0.19, 0.24

        # Score whichever cube was actually active for that transition. `cube_focus_idxs` is stored at
        # t+1 by load_data and so is `obs`, so the two agree. Anything other than 1 (including the
        # -1 that reach writes, or a lift chunk that never recorded focus) falls back to cube A, which
        # is always populated. The previous `focus_mask = (cube_focus_idxs == 0)` threw away ~49% of
        # every lift dataset by giving Cube B steps a reward of 0.
        # Audit R10: `None` means "unknown" consistently. No focus recorded -> score cube A
        # (always populated); the xy/mask terms below likewise treat a missing slot as unknown.
        if cube_focus_idxs is None:
            is_b = torch.zeros(obs.shape[0], dtype=torch.bool, device=obs.device)
        else:
            is_b = cube_focus_idxs.reshape(-1) == 1
        active_z = torch.where(is_b, obs[:, IDX_CUBE_B_Z_REL], obs[:, IDX_CUBE_A_Z_REL])
        active_x = torch.where(is_b, obs[:, IDX_CUBE_B_X_REL], obs[:, IDX_CUBE_A_X_REL])
        active_y = torch.where(is_b, obs[:, IDX_CUBE_B_Y_REL], obs[:, IDX_CUBE_A_Y_REL])
        dist_outside_band = torch.clamp(
            torch.maximum(goal_band_lo - active_z, active_z - goal_band_hi), min=0.0
        )
        height_reward = torch.exp(-10.0 * dist_outside_band)

        # --- 1b. XY Reward (audit C4, Phase 1) ---
        # A lifted cube far from its slot start scored 1.0 under the old height-only reward. The goal
        # xy equals the target cube's start xy for its slot, and slot start positions are the constants
        # in `cube_start_positions` (world coords). The fb_obs xy is relative to the base body, whose
        # static model position (`model.body("base").pos`, NOT the live `base_pos_world` view into
        # MuJoCo data, which is [0,0,0] before the first mj_forward) is (-0.45, 0, 0.4), so slot 0's
        # buffer xy is (0.20, 0.00), slot 1's (0.20, 0.15), etc.
        # scale_xy = 0.075 m (audit range 0.05-0.10; recorded here as the one place it is chosen).
        xy_scale = 0.075
        if cube_pos_idxs is None:
            row_slot = torch.full((obs.shape[0],), -1, device=obs.device, dtype=torch.long)
        else:
            row_slot = cube_pos_idxs.reshape(-1)
        valid_slot = (row_slot >= 0) & (row_slot < len(self.cube_start_positions))
        base_xy = torch.tensor(
            self.model.body("base").pos[:2], device=obs.device, dtype=torch.float32
        )
        slot_starts = torch.tensor(
            np.asarray(self.cube_start_positions, dtype=np.float32), device=obs.device
        )[:, :2] - base_xy  # slot xy in fb_obs (base-relative) coordinates
        clamped_slot = torch.clamp(row_slot.to(torch.long), 0, len(self.cube_start_positions) - 1)
        slot_xy = slot_starts[clamped_slot]  # [B, 2]
        active_xy = torch.stack([active_x, active_y], dim=1)
        xy_dist = torch.linalg.norm(active_xy - slot_xy, dim=1)
        # Rows with no recorded slot (-1, e.g. reach/randomised chunks) keep the height-only reward.
        xy_reward = torch.where(
            valid_slot, torch.exp(-xy_dist / xy_scale), torch.ones_like(height_reward)
        )
        height_reward = (height_reward * xy_reward).unsqueeze(1)

        # --- 2. Position Mask ---
        # If we are evaluating "Lift Left", we only want to reward data collected
        # from the "Left" configuration.
        if target_pos_idx != -1 and cube_pos_idxs is not None:
            pos_mask = (cube_pos_idxs == target_pos_idx).float()
        else:
            pos_mask = torch.ones(obs.shape[0], 1, device=obs.device, dtype=torch.float32)

        # --- Combine ---
        final_reward = height_reward * pos_mask

        return final_reward

    def _compute_reward(self, action):
        ee_pos = self.data.site_xpos[self.gripper_site_id]
        cube_pos = self.data.xpos[self.target_cube_id].copy()

        dist_ee_cube = np.linalg.norm(ee_pos - cube_pos)
        dist_from_table = cube_pos[2] - self.object_start_height
        dist_to_goal = np.linalg.norm(cube_pos - self.dynamic_goal_pos)

        is_lifted = dist_from_table > 0.05

        # Audit C5 (success v2): the goal test is the XYZ distance, not |dz| alone. The old z-only
        # `is_goal` counted a cube at goal height but anywhere horizontally (dragged/knocked over the
        # wrong place) as a goal success. Grep verified no in-scope caller trains with
        # reward_type="sparse" for lift (train_rnd/eval_rnd are the stale 2-D env; tdmpc_square is
        # out of scope and keeps its own copy), so this only changes sparse-reward scoring consistency.
        is_goal = dist_to_goal < 0.05

        left_jaw_force = self.data.sensordata[self.left_sensor_id]
        right_jaw_force = self.data.sensordata[self.right_sensor_id]
        curr_raw = np.array([left_jaw_force, right_jaw_force])
        # 1. Identify where we need Fast Attack (Rise) vs Slow Decay (Fall)
        # Mask is True if Raw > Smoothed (Rise)
        is_rising = curr_raw > self.smoothed_jaw_forces
        # 2. Update Logic
        # If rising: Take raw value instantly
        # If falling: Decay (Previous * 0.9 + Current * 0.1)
        # Note: We use np.where for cleaner conditional logic than boolean indexing
        self.smoothed_jaw_forces = np.where(
            is_rising,
            curr_raw,
            (self.smoothed_jaw_forces * 0.9) + (curr_raw * 0.1)
        )
        # 3. Unpack for reward calculation
        left_jaw_force, right_jaw_force = self.smoothed_jaw_forces

        total_force = left_jaw_force + right_jaw_force
        has_force = bool(total_force > 20.0)
        is_near_cube = dist_ee_cube < 0.04
        is_above_table = ee_pos[2] > (self.base_pos_world[2] + 0.008)
        is_grasping = has_force and is_near_cube and is_above_table

        if self.reward_type == "sparse":
            # TODO: Fix this
            reward = 0.0
            # Using has_solid_grip instead of distance check for robustness
            if is_lifted: reward += 0.5
            if is_lifted and is_goal: reward += 0.5
            return reward

        elif self.reward_type == "dense":
            # Will be 1 if within 0.03 or so
            reach_reward = np.clip(1.0 - np.tanh(10.0 * (dist_ee_cube - 0.03)), 0.0, 1.0)

            # Will rise sharply after 20N, so 50N is 0.99
            maximum_jaw_force = max(left_jaw_force, right_jaw_force)
            grasp_signal = 0.5 * (1.0 + np.tanh(0.15 * (maximum_jaw_force - 20.0)))
            near_signal = np.clip(1.0 - np.tanh(15.0 * (dist_ee_cube - 0.03)), 0.0, 1.0)

            grasp_reward = 0.0
            hoist_reward = 0.0
            precision_reward = 0.0
            if ee_pos[2] > (self.base_pos_world[2] + 0.008):
                grasp_reward = 3.0 * grasp_signal * near_signal
                hoist_reward = np.tanh(7.0 * dist_from_table)
                precision_reward = (1.0 - np.tanh(10.0 * dist_to_goal)) + (2.0 * (1.0 - np.tanh(50.0 * dist_to_goal)))

            # print(f"reach: {reach_reward}\tgrasp: {grasp_reward}\thoist: {hoist_reward}\tprecision: {precision_reward}")
            total_reward = reach_reward + grasp_reward + hoist_reward + precision_reward
            return total_reward

        raise ValueError(f"Unknown reward_type {self.reward_type!r}: expected 'sparse' or 'dense'")

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        if self.timesteps > 0:
            current_z = self.data.xpos[self.target_cube_id][2]
            is_success = self.z_height_achieved and (current_z > self.base_pos_world[2] + 0.05)
            self.success_history.append(1 if is_success else 0)

        if len(self.success_history) > 0:
            success_rate = sum(self.success_history) / len(self.success_history)
        else:
            success_rate = 0.0

        stage_probs = get_curriculum_probs(success_rate)

        if self.evaluate == "hold":
            stage_probs = [1.0, 0.0, 0.0, 0.0]
        elif self.evaluate == "hoist":
            stage_probs = [0.0, 1.0, 0.0, 0.0]
        elif self.evaluate == "prehoist":
            stage_probs = [0.0, 0.0, 1.0, 0.0]
        elif self.evaluate is True:
            stage_probs = [0.0, 0.0, 0.0, 1.0]
        stage_roll = np.random.rand()  # Default behavior

        super().reset(seed=seed)


        if self.forced_cube_pos_idx == -1:
            cube_pos_idxs = np.random.choice(np.arange(len(self.cube_start_positions)), size=2, replace=False)
            forced_cube_pos_idx, other_pos_idx = cube_pos_idxs
        else:
            other_pos_idx = int(
                np.random.choice(np.delete(np.arange(len(self.cube_start_positions)), self.forced_cube_pos_idx)))
            forced_cube_pos_idx = self.forced_cube_pos_idx

        # If we have a specific cube to focus then choose that, if not then randomize
        if self.forced_cube_focus_idx == -1:
            active_cube_idx = 0 if np.random.rand() > 0.5 else 1
            self.cube_focus_idx = active_cube_idx
        else:
            self.cube_focus_idx = self.forced_cube_focus_idx
        self.target_cube_id = self.cube_a_id if self.cube_focus_idx == 0 else self.cube_b_id
        active_cube_jnt_id = self.cube_a_jnt_id if self.cube_focus_idx == 0 else self.cube_b_jnt_id
        other_cube_jnt_id = self.cube_b_jnt_id if self.cube_focus_idx == 0 else self.cube_a_jnt_id

        loc_name = list(POSITIONS.keys())[forced_cube_pos_idx]
        loc_data = POSITIONS[loc_name]

        if stage_roll < stage_probs[0]:
            self._set_cube_pos_quat(other_cube_jnt_id, self.cube_start_positions[other_pos_idx], np.array([1, 0, 0, 0]))
            self._set_cube_pos_quat(active_cube_jnt_id, loc_data["air_pos"], np.array([1, 0, 0, 0]))

            qpos = loc_data["air_qpos"].copy()
            self.data.qpos[:6] = qpos
            self.data.qvel[:6] = 0.0
            self.data.ctrl[:6] = qpos
            self.data.ctrl[5] = self.joint_min[5]  # auto close
            self.dynamic_goal_pos = np.array(loc_data["air_pos"])
            self.episode_id = 0  # name in self.episode_types

        elif stage_roll < stage_probs[0] + stage_probs[1]:
            self._set_cube_pos_quat(other_cube_jnt_id, self.cube_start_positions[other_pos_idx], np.array([1, 0, 0, 0]))
            self._set_cube_pos_quat(active_cube_jnt_id, loc_data["table_pos"], np.array([1, 0, 0, 0]))

            qpos = loc_data["table_qpos"].copy()
            self.data.qpos[:6] = qpos
            self.data.qvel[:6] = 0.0
            self.data.ctrl[:6] = qpos
            self.data.ctrl[5] = self.joint_max[5] # open
            self.episode_id = 1  # name in self.episode_types

        elif stage_roll < stage_probs[0] + stage_probs[1] + stage_probs[2]:
            self._set_cube_pos_quat(other_cube_jnt_id, self.cube_start_positions[other_pos_idx], np.array([1, 0, 0, 0]))
            self._set_cube_pos_quat(active_cube_jnt_id, loc_data["pretable_pos"], np.array([1, 0, 0, 0]))

            qpos = loc_data["pretable_qpos"].copy()
            self.data.qpos[:6] = qpos
            self.data.qvel[:6] = 0.0
            self.data.ctrl[:6] = qpos
            self.data.ctrl[5] = self.joint_max[5]  # open
            self.episode_id = 2  # name in self.episode_types
        else:
            other_quat = np.array([1, 0, 0, 0])
            active_quat = np.array([1, 0, 0, 0])
            self._set_cube_pos_quat(other_cube_jnt_id, self.cube_start_positions[other_pos_idx], other_quat)
            self._set_cube_pos_quat(active_cube_jnt_id, self.cube_start_positions[forced_cube_pos_idx], active_quat)

            self.data.qpos[:6] = self._arm_start_pos
            self.data.qvel[:6] = 0.0
            self.data.ctrl[:6] = self._arm_start_pos
            self.data.ctrl[5] = self.joint_max[5]  # open
            self.episode_id = 3  # name in self.episode_types

        # Update Kinematics
        self.configuration.update(self.data.qpos)
        mujoco.mj_forward(self.model, self.data)
        self.posture_task.set_target_from_configuration(self.configuration)
        mink.move_mocap_to_frame(self.model, self.data, "target", "gripperframe", "site")

        # Settle Physics
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.object_start_height = self.base_pos_world[2] + 0.01
        self.z_height_achieved = False

        # Done after physics has settled
        if stage_roll >= stage_probs[0]:
            self._sample_target()

        self.timesteps = 0

        return self._get_obs_info()

    def _set_cube_pos_quat(self, cube_id, pos, quat):
        adr = self.model.jnt_qposadr[cube_id]
        self.data.qpos[adr: adr + 3] = pos
        self.data.qpos[adr + 3: adr + 7] = quat

    def _sample_target(self):
        cube_pos_world = self.data.xpos[self.target_cube_id].copy()
        lift_height = np.random.uniform(0.18, 0.23)
        self.dynamic_goal_pos = cube_pos_world.copy()
        self.dynamic_goal_pos[2] += lift_height

    def _render_geoms(self, scene):
        self._render_pads(scene)
        scene.ngeom += 1
        color = [0.8, 0, 0, 0.3] if self.cube_focus_idx == 0 else [0, 0, 0.8, 0.3]
        # Render target position
        mujoco.mjv_initGeom(
            scene.geoms[2],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.015, 0, 0],
            pos=self.dynamic_goal_pos,
            mat=np.eye(3).flatten(),
            rgba=color
        )

class SO101ReachEnv(SO101BaseEnv):
    def __init__(self, render_mode=None, reward_type="dense", control_mode="delta_joint_position", fb_train=False, evaluate: bool | str = False, forced_cube_pos_idx=-1):
        super().__init__(render_mode, reward_type, control_mode)
        self.fb_train = fb_train
        self.evaluate = evaluate
        self.task_id = 0

        self.max_episode_steps = 100
        # 64 bit chosen for 64 bit computers
        # 29 FB Obs + 6 Task Obs = 35
        if self.fb_train:
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(65,), dtype=np.float64)
        else:
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(35,), dtype=np.float64)
        actions_dims = 7 if self.control_mode == 1 else 6
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(actions_dims,), dtype=np.float32)
        self.obs_buffer = np.zeros(self.observation_space.shape[0], dtype=np.float64)
        self.task_obs_buffer = np.zeros(6, dtype=np.float64)

    def step(self, action):
        self._apply_action(action)

        for _ in range(self.FRAME_SKIP):
            mujoco.mj_step(self.model, self.data)
        self.timesteps += 1

        truncated = bool(self.timesteps >= self.max_episode_steps)
        reward = self._compute_reward(action)

        has_fallen = self._check_cube_fallen()
        terminated = has_fallen

        if has_fallen: reward = -10.0

        obs, info = self._get_obs_info()
        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        self._update_fb_buffer()
        if self.fb_train:
            self.obs_buffer[:65] = self.fb_obs_buffer.copy()
        else:
            self.obs_buffer[:29] = self.fb_obs_buffer[:29].copy()
            self.obs_buffer[29:35] = self._get_task_state()
        return self.obs_buffer.copy()

    def _get_obs_info(self):
        info = self._get_info()
        if self.fb_train:
            self._get_obs()
            obs = self.fb_obs_buffer.copy()
        else:
            obs = self._get_obs()
            info["fb_obs"] = self.fb_obs_buffer.copy()
        return obs, info

    def _get_task_state(self):
        ee_pos_world = self.data.site_xpos[self.gripper_site_id]
        dynamic_goal_rel = self.dynamic_goal_pos - self.base_pos_world
        self.task_obs_buffer[0:3] = dynamic_goal_rel
        # end effector relative to goal position
        self.task_obs_buffer[3:6] = ee_pos_world - self.dynamic_goal_pos
        return self.task_obs_buffer

    def _compute_reward(self, action):
        ee_pos = self.data.site_xpos[self.gripper_site_id]
        distance = np.linalg.norm(ee_pos - self.dynamic_goal_pos)

        if self.reward_type == "sparse":
            # we want gripper to be closed
            is_closed = bool(action[-1] < 0.0)
            return 1.0 if (distance < 0.05 and is_closed) else 0.0
        elif self.reward_type == "dense":
            precise_goal_weight = 1.0 - np.tanh(50.0 * distance)
            gripper_reward = (-0.2 * action[-1]).item() * precise_goal_weight
            dist_reward = (1.0 - np.tanh(3.0 * distance)) + (2.0 * precise_goal_weight)
            action_norm = np.linalg.norm(action[:3])  # Exclude gripper
            action_penalty = -0.05 * action_norm * action_norm * precise_goal_weight # max is 0.35
            return dist_reward + gripper_reward + action_penalty

        raise ValueError(f"Unknown reward_type {self.reward_type!r}: expected 'sparse' or 'dense'")

    def _compute_fb_reward(self, obs, **kwargs):
        """
        Computes reward based on distance to the CURRENT dynamic goal.
        """
        # --- CONSTANTS ---
        # Robot EE Relative Pos is at indices 12, 13, 14
        # (Based on _get_robot_state: 12:15 = site_xpos - base_pos)
        IDX_EE_REL_X = 12
        IDX_EE_REL_Y = 13
        IDX_EE_REL_Z = 14

        # --- 1. Get Batch EE Position ---
        ee_pos_rel = obs[:, IDX_EE_REL_X:IDX_EE_REL_Z + 1]  # [B, 3]

        # --- 2. Get Current Goal (Relative) ---
        # We must convert the Env's numpy goal to a Torch tensor on the same device
        device = obs.device

        # Calculate relative goal: Goal_World - Base_World
        # We assume self.dynamic_goal_pos is set (e.g., during reset)
        goal_rel_np = self.dynamic_goal_pos - self.base_pos_world
        goal_rel = torch.tensor(goal_rel_np, device=device, dtype=torch.float32).unsqueeze(0)  # [1, 3]

        # --- 3. Compute Distance Reward ---
        # Euclidean distance
        dists = torch.norm(ee_pos_rel - goal_rel, dim=1, keepdim=True)

        # Sharp reward for reaching
        reach_reward = torch.exp(-5.0 * dists)

        return reach_reward

    def reset(self, seed=None, options=None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        self.data.qpos[:6] = self._arm_start_pos
        self.data.qvel[:6] = 0.0
        self.data.ctrl[:6] = self._arm_start_pos
        self.data.ctrl[5] = self.joint_min[5]

        cube_pos_idxs = np.random.choice(np.arange(len(self.cube_start_positions)), size=2, replace=False)
        quat = np.array([1, 0, 0, 0])

        adr = self.model.jnt_qposadr[self.cube_a_jnt_id]
        self.data.qpos[adr: adr + 3] = self.cube_start_positions[cube_pos_idxs[0]]
        self.data.qpos[adr + 3: adr + 7] = quat

        adr = self.model.jnt_qposadr[self.cube_b_jnt_id]
        self.data.qpos[adr: adr + 3] = self.cube_start_positions[cube_pos_idxs[1]]
        self.data.qpos[adr + 3: adr + 7] = quat

        # Settle Physics
        for _ in range(10):
            mujoco.mj_step(self.model, self.data)

        self.configuration.update(self.data.qpos)
        mujoco.mj_forward(self.model, self.data)
        self.posture_task.set_target_from_configuration(self.configuration)
        mink.move_mocap_to_frame(self.model, self.data, "target", "gripperframe", "site")

        self._sample_target()

        self.timesteps = 0
        return self._get_obs_info()

    def _sample_target(self):
        # Rho (Radius): Min to avoid hitting self, Max to stay within reach
        min_rho, max_rho = 0.2, 0.4

        # Theta (Azimuth/Yaw): Left-to-Right reach
        # 0 is forward. -pi/2 is right, pi/2 is left.
        min_theta, max_theta = -4 * np.pi / 9, 4 * np.pi / 9

        # Phi (Elevation/Pitch): Up-and-Down reach
        # 0 is horizontal table level, pi/2 is straight up.
        min_phi, max_phi = np.pi / 36, 4 * np.pi / 9

        rho = np.random.uniform(min_rho, max_rho)
        theta = np.random.uniform(min_theta, max_theta)
        phi = np.random.uniform(min_phi, max_phi)

        self.dynamic_goal_pos[0] = rho * np.cos(phi) * np.cos(theta)
        self.dynamic_goal_pos[1] = rho * np.cos(phi) * np.sin(theta)
        self.dynamic_goal_pos[2] = rho * np.sin(phi)

        self.dynamic_goal_pos += self.base_pos_world

    def _render_geoms(self, scene):
        # Call Base for pads
        self._render_pads(scene)

        # Add Goal Sphere
        scene.ngeom += 1
        mujoco.mjv_initGeom(
            scene.geoms[2],
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[0.02, 0, 0],  # 2cm radius
            pos=self.dynamic_goal_pos,
            mat=np.eye(3).flatten(),
            rgba=[1, 0, 0, 0.4]  # Transparent Red
        )

class SO101FBEnv(SO101BaseEnv):
    def __init__(self, render_mode=None, reward_type="dense", control_mode="delta_joint_position", fb_train=False, evaluate: bool | str = False, forced_cube_pos_idx=0):
        super().__init__(render_mode, reward_type, control_mode)
        self.fb_train = fb_train
        self.evaluate = evaluate
        self.forced_cube_pos_idx = forced_cube_pos_idx
        self.success_history = deque(maxlen=50)

        self.z_height_achieved = False
        self.target_cube_id = None
        self.object_start_height = None
        self.episode_types = ("hold", "hoist", "prehoist", "default")
        self.task_type_id = 1

        self.max_episode_steps = 200
        # 64 bit chosen for 64 bit computers

        if self.fb_train:
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(65,), dtype=np.float64)
        else:
            # 65 FB Obs + 6 Task Obs - 18 Distractor Cube States
            self.observation_space = gymnasium.spaces.Box(low=-np.inf, high=np.inf, shape=(53,), dtype=np.float64)
        actions_dims = 7 if self.control_mode == 1 else 6
        self.action_space = gymnasium.spaces.Box(low=-1.0, high=1.0, shape=(actions_dims,), dtype=np.float32)
        self.obs_buffer = np.zeros(self.observation_space.shape[0], dtype=np.float64)
        self.task_obs_buffer = np.zeros(6, dtype=np.float64)

if __name__ == "__main__":
    end_effector_testing = False
    if not end_effector_testing:
        env = SO101LiftEnv(render_mode="human", control_mode="delta_end_effector")
        obs, info = env.reset(seed=0)
        done = False
        while not done:
            action_dim = (env.action_space.shape or (0,))[0]
            action = np.zeros(action_dim)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            env.render()
        env.close()

    else:
        import time

        # Initialize with human rendering to see what's happening
        env = SO101LiftEnv(render_mode="human", control_mode="delta_end_effector", evaluate=True)
        obs, info = env.reset(seed=42)

        print("=== STARTING ACTION TEST ===")


        def run_sequence(action_vec, steps, description):
            print(f"Testing: {description}")
            for _ in range(steps):
                obs, reward, terminated, truncated, info = env.step(action_vec)
                env.render()
                # Sleep slightly to make visual debugging easier (remove for real training)
                time.sleep(0.1)

                # Action definition: [dx, dy, dz, d_roll, d_pitch, d_yaw, gripper]


        # 1. Test Z-Axis (Up/Down)
        # Move Up
        run_sequence(np.array([0, 0, 1.0, 0, 0, 0, 1.0]), 20, "Moving UP")
        # Move Down
        run_sequence(np.array([0, 0, -1.0, 0, 0, 0, 1.0]), 20, "Moving DOWN")

        # 2. Test Y-Axis (Left/Right)
        # Move Left (positive Y usually)
        run_sequence(np.array([0, 1.0, 0, 0, 0, 0, 1.0]), 20, "Moving LEFT")
        # Move Right
        run_sequence(np.array([0, -1.0, 0, 0, 0, 0, 1.0]), 20, "Moving RIGHT")

        # 3. Test X-Axis (Forward/Back)
        # Move Forward
        run_sequence(np.array([1.0, 0, 0, 0, 0, 0, 1.0]), 20, "Moving FORWARD")
        # Move Backward
        run_sequence(np.array([-1.0, 0, 0, 0, 0, 0, 1.0]), 20, "Moving BACKWARD")

        # 4. Test Orientation (Wrist)
        # Roll
        run_sequence(np.array([0, 0, 0, 1.0, 0, 0, 1.0]), 20, "Rolling Wrist (+)")
        run_sequence(np.array([0, 0, 0, -1.0, 0, 0, 1.0]), 20, "Rolling Wrist (-)")

        # Pitch (Up/Down Tilt)
        run_sequence(np.array([0, 0, 0, 0, 1.0, 0, 1.0]), 20, "Pitching Wrist (+)")
        run_sequence(np.array([0, 0, 0, 0, -1.0, 0, 1.0]), 20, "Pitching Wrist (-)")

        # 5. Test Gripper
        # Close
        run_sequence(np.array([0, 0, 0, 0, 0, 0, -1.0]), 30, "Closing Gripper")
        # Open
        run_sequence(np.array([0, 0, 0, 0, 0, 0, 1.0]), 30, "Opening Gripper")

        print("=== TEST COMPLETE ===")
        env.close()
