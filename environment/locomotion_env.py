import copy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml, generate_mesh
from controller.actuation import VoxelActuator
from morphology.validation import validate_robot

class LocomotionEnv(gym.Env):
    # PPO locomotion environment for heterogeneous soft voxel robots
    metadata = {"render_modes": []}

    def __init__(
        self,
        voxel_count=3,
        morphology_seed=42,
        robot=None,
        force_strength=9.0,
        use_slope=True,
        slope_angle=10.0,
        target_distance=2.0,
        simulation_timestep=0.001,
        settle_time=2.5,
        episode_duration=5.0,
        action_repeat=20,
        success_distance=0.15,
        randomize_slope=False,
        randomize_start=False,
        randomize_target=True,
        slope_probability=0.5,
        slope_angle_range=(10.0, 10.0),
        start_position_range=0.0,
        yaw_range=(0.0, 360.0),
        target_distance_range=(2.0, 2.0),
    ):
        super().__init__()

        self.morphology_seed = morphology_seed
        self.force_strength = force_strength
        self.use_slope = use_slope
        self.slope_angle = slope_angle

        self.randomize_slope = randomize_slope
        self.randomize_start = randomize_start
        self.randomize_target = randomize_target

        self.slope_probability = slope_probability
        self.slope_angle_range = slope_angle_range
        self.start_position_range = start_position_range
        self.yaw_range = yaw_range
        self.target_distance_range = target_distance_range

        self.target_distance = target_distance
        self.episode_target_distance = target_distance

        self.simulation_timestep = simulation_timestep
        self.settle_steps = int(settle_time / simulation_timestep)
        self.action_repeat = action_repeat

        self.max_episode_steps = int(
            episode_duration / (simulation_timestep * action_repeat)
        )

        self.success_distance = success_distance
        self.base_start_height = 0.5

        if target_distance <= 0:
            raise ValueError("Target distance must be positive.")

        if simulation_timestep <= 0 or action_repeat < 1:
            raise ValueError("Invalid simulation timestep or action repeat.")

        # Morphology: either use a supplied DEAP-compatible Robot
        # or generate a random robot with at least one active voxel
        if robot is not None:
            errors = validate_robot(robot)

            if errors:
                raise ValueError(
                    "Supplied robot has an invalid morphology:\n"
                    + "\n".join(errors)
                )

            self.robot = copy.deepcopy(robot)

        else:
            self.robot = self._generate_active_robot(
                voxel_count=voxel_count,
                seed=morphology_seed,
            )

        self.voxel_count = self.robot.voxel_count

        self.active_voxel_ids = [
            cube.cube_id for cube in self.robot.active_cubes
        ]

        if not self.active_voxel_ids:
            raise ValueError(
                "Locomotion PPO requires at least one active voxel."
            )

        self.active_voxel_count = len(self.active_voxel_ids)

        self.base_start_position = tuple(
            self.robot.start_position
        )

        # MuJoCo model state
        self.model = None
        self.data = None
        self.actuator = None

        self.voxel_vertex_ids = {}

        self.flex_vertex_start = 0
        self.flex_vertex_count = 0

        self.episode_use_slope = self.use_slope
        self.episode_slope_angle = self.slope_angle
        self.episode_yaw = 0.0

        # PPO action space: active voxels only
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.active_voxel_count,),
            dtype=np.float32,
        )

        # Observation:
        # 3 target-relative coordinates
        # 3 linear velocity coordinates
        # N voxel deformation values
        # A previous activation values
        # 1 normalised target distance
        observation_size = (
            7 + self.voxel_count + self.active_voxel_count
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(observation_size,),
            dtype=np.float32,
        )

        # Episode state
        self.step_count = 0

        self.initial_com = None
        self.previous_com = None
        self.current_com = None
        self.target_position = None

        self.previous_actions = np.zeros(
            self.active_voxel_count,
            dtype=np.float32,
        )

        self.previous_distance = None
        self.reference_positions = None

        self.last_velocity = np.zeros(
            3,
            dtype=np.float64,
        )

        self.last_metrics = {}

        print("\n LOCOMOTION ENVIRONMENT")
        print("Total voxels:", self.voxel_count)
        print("Active voxels:", self.active_voxel_count)
        print("Active voxel IDs:", self.active_voxel_ids)
        print("Material counts:", self.robot.material_counts)
        print("Force strength:", self.force_strength)
        print("Heterogeneous materials: enabled")
        print("Random slope:", self.randomize_slope)
        print("Random starting position:", self.randomize_start)
        print("Random target:", self.randomize_target)
        print("Action dimensions:", self.action_space.shape)
        print("Observation dimensions:", self.observation_space.shape)
        print("Episode steps:", self.max_episode_steps)

    @staticmethod
    def _generate_active_robot(voxel_count, seed):
        # Generate a valid robot containing at least one active voxel
        for attempt in range(100):
            current_seed = (
                None if seed is None else seed + attempt
            )

            robot = generate_random_robot(
                cube_count=voxel_count,
                seed=current_seed,
                voxel_size=0.3,
                count=(4, 4, 4),
            )

            if robot.active_voxel_count > 0:
                return robot

        raise RuntimeError(
            "Could not generate a robot containing an active voxel "
            "after 100 attempts."
        )

    # Environment randomisation
    def randomise_episode(self):
        if not self.use_slope:
            self.episode_use_slope = False
            self.episode_slope_angle = 0.0

        elif self.randomize_slope:

            self.episode_use_slope = (
                self.np_random.random() < self.slope_probability
            )

            if self.episode_use_slope:
                self.episode_slope_angle = float(
                    self.np_random.uniform(*self.slope_angle_range)
                )
            else:
                self.episode_slope_angle = 0.0
        # if else if else if else elif if else
        else:
            self.episode_use_slope = True
            self.episode_slope_angle = self.slope_angle

        if self.randomize_start:
            x = float(
                self.np_random.uniform(
                    -self.start_position_range,
                    self.start_position_range,
                )
            )

            y = float(
                self.np_random.uniform(
                    -self.start_position_range,
                    self.start_position_range,
                )
            )

        else:
            x = self.base_start_position[0]
            y = self.base_start_position[1]

        slope_radians = np.radians(
            self.episode_slope_angle
            if self.episode_use_slope else 0.0
        )

        floor_height = -np.tan(slope_radians) * x

        self.robot.start_position = (
            x,
            y,
            self.base_start_height + floor_height,
        )

        if self.randomize_start:
            self.episode_yaw = float(
                self.np_random.uniform(*self.yaw_range)
            )
        else:
            self.episode_yaw = 0.0

        if self.randomize_target:
            self.episode_target_distance = float(
                self.np_random.uniform(*self.target_distance_range)
            )
        else:
            self.episode_target_distance = self.target_distance

        if self.episode_target_distance <= 0:
            raise ValueError("Randomised target distance must be positive.")

    # MuJoCo model construction
    def build_model(self):
        xml = generate_xml(
            self.robot,
            slope=self.episode_use_slope,
            slope_angle=self.episode_slope_angle,
            rotation=self.episode_yaw,
            heterogeneous=True,
        )

        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)

        self.model.opt.timestep = self.simulation_timestep

        self.actuator = VoxelActuator(
            self.model,
            self.robot,
            force_strength=self.force_strength,
        )

        _, _, voxel_vertex_map, _ = generate_mesh(
            self.robot,
            rotation=self.episode_yaw,
        )

        self.voxel_vertex_ids = {
            cube.cube_id: np.asarray(
                sorted(voxel_vertex_map[cube.cube_id]),
                dtype=int,
            ) + self.model.flex_vertadr[0]
            for cube in self.robot.cubes
        }

        self.flex_vertex_start = self.model.flex_vertadr[0]
        self.flex_vertex_count = self.model.flex_vertnum[0]

        print("\n ACTUATION CONFIGURATION")
        print("Active voxel IDs:", self.active_voxel_ids)
        print("Active voxel count:", self.active_voxel_count)

    # Measurements
    def get_com(self):
        body_ids = np.unique(
            self.model.flex_vertbodyid[
                self.flex_vertex_start:
                self.flex_vertex_start + self.flex_vertex_count
            ]
        )

        body_ids = body_ids[body_ids > 0]

        masses = self.model.body_mass[body_ids]
        total_mass = np.sum(masses)

        if total_mass <= 0:
            positions = self.data.flexvert_xpos[
                self.flex_vertex_start:
                self.flex_vertex_start + self.flex_vertex_count
            ]

            return np.mean(positions, axis=0)

        positions = self.data.xipos[body_ids]

        return np.average(
            positions,
            axis=0,
            weights=masses,
        )

    def get_deformations(self):
        current_positions = self.data.flexvert_xpos
        results = []

        for cube in self.robot.cubes:
            ids = self.voxel_vertex_ids[cube.cube_id]

            reference = self.reference_positions[ids]
            current = current_positions[ids]

            reference_distances = np.linalg.norm(
                reference[:, None, :] - reference[None, :, :],
                axis=2,
            )

            current_distances = np.linalg.norm(
                current[:, None, :] - current[None, :, :],
                axis=2,
            )

            upper = np.triu_indices(len(ids), k=1)

            differences = (
                current_distances[upper]
                - reference_distances[upper]
            )

            deformation = np.sqrt(
                np.mean(differences ** 2)
            )

            results.append(float(deformation))

        return np.asarray(results, dtype=np.float32)

    def get_distance_to_target(self):
        return float(
            np.linalg.norm(
                self.target_position - self.current_com
            )
        )

    # Target generation
    def set_target(self):
        slope_angle = np.radians(
            self.episode_slope_angle
            if self.episode_use_slope else 0.0
        )

        downhill_direction = np.array([
            np.cos(slope_angle),
            0.0,
            -np.sin(slope_angle),
        ])

        lateral_direction = np.array([
            0.0,
            1.0,
            0.0,
        ])

        if self.randomize_target:
            direction_angle = float(
                self.np_random.uniform(0.0, 2.0 * np.pi)
            )
        else:
            direction_angle = 0.0

        direction = (
            np.cos(direction_angle) * downhill_direction
            + np.sin(direction_angle) * lateral_direction
        )

        direction /= np.linalg.norm(direction)

        self.target_position = (
            self.initial_com
            + direction * self.episode_target_distance
        )

    # Observation
    def get_observation(self):
        relative_target = (
            self.target_position - self.current_com
        ) / self.episode_target_distance

        relative_target = np.clip(
            relative_target,
            -5.0,
            5.0,
        )

        velocity = np.clip(
            self.last_velocity / 2.0,
            -5.0,
            5.0,
        )

        deformations = np.clip(
            self.get_deformations() / self.robot.voxel_size,
            0.0,
            5.0,
        )

        distance = (
            self.get_distance_to_target()
            / self.episode_target_distance
        )

        observation = np.concatenate([
            relative_target,
            velocity,
            deformations,
            self.previous_actions,
            np.asarray([distance], dtype=np.float32),
        ])

        return observation.astype(np.float32)

    # Reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.randomise_episode()
        self.build_model()

        for _ in range(self.settle_steps):
            self.data.xfrc_applied[:] = 0.0

            mujoco.mj_step(
                self.model,
                self.data,
            )

        mujoco.mj_forward(
            self.model,
            self.data,
        )

        self.initial_com = self.get_com()
        self.current_com = self.initial_com.copy()
        self.previous_com = self.initial_com.copy()

        self.reference_positions = (
            self.data.flexvert_xpos.copy()
        )

        self.previous_actions = np.zeros(
            self.active_voxel_count,
            dtype=np.float32,
        )

        self.last_velocity = np.zeros(
            3,
            dtype=np.float64,
        )

        self.set_target()

        self.previous_distance = (
            self.get_distance_to_target()
        )

        self.step_count = 0

        observation = self.get_observation()

        info = {
            "initial_position": self.initial_com.tolist(),
            "target_position": self.target_position.tolist(),
            "initial_distance": self.previous_distance,
            "target_distance": self.episode_target_distance,
            "slope_enabled": self.episode_use_slope,
            "slope_angle": self.episode_slope_angle,
            "starting_yaw": self.episode_yaw,
            "voxel_count": self.voxel_count,
            "active_voxel_count": self.active_voxel_count,
            "material_counts": self.robot.material_counts,
            "active_voxel_ids": self.active_voxel_ids,
        }

        return observation, info

    # Step
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        if action.shape != (self.active_voxel_count,):
            raise ValueError(
                f"Expected action shape "
                f"({self.active_voxel_count},), got {action.shape}"
            )

        actions = {
            cube_id: float(action[index])
            for index, cube_id in enumerate(self.active_voxel_ids)
        }

        previous_action = self.previous_actions.copy()
        previous_distance = self.previous_distance

        for _ in range(self.action_repeat):
            self.data.xfrc_applied[:] = 0.0

            self.actuator.apply(
                self.data,
                actions,
            )

            mujoco.mj_step(
                self.model,
                self.data,
            )

        self.previous_com = self.current_com.copy()
        self.current_com = self.get_com()

        elapsed_time = (
            self.action_repeat * self.simulation_timestep
        )

        self.last_velocity = (
            self.current_com - self.previous_com
        ) / elapsed_time

        distance = self.get_distance_to_target()
        deformations = self.get_deformations()

        progress = previous_distance - distance

        # Existing PPO reward: intentionally preserved
        progress_reward = 10.0 * progress

        movement_reward = 0.5 * max(progress, 0.0)

        deformation_penalty = 0.02 * np.mean(
            (deformations / self.robot.voxel_size) ** 2
        )

        action_change_penalty = 0.005 * np.mean(
            (action - previous_action) ** 2
        )

        reward = (
            progress_reward
            + movement_reward
            - deformation_penalty
            - action_change_penalty
        )

        success = distance <= self.success_distance
        terminated = bool(success)

        self.step_count += 1

        truncated = (
            self.step_count >= self.max_episode_steps
        )

        if success:
            reward += 5.0

        self.previous_distance = distance
        self.previous_actions = action.copy()

        observation = self.get_observation()

        info = {
            "distance_to_target": float(distance),
            "progress": float(progress),
            "progress_reward": float(progress_reward),
            "movement_reward": float(movement_reward),
            "deformation_penalty": float(deformation_penalty),
            "action_change_penalty": float(action_change_penalty),
            "success": success,
            "cube_count": self.voxel_count,
            "active_voxel_count": self.active_voxel_count,
            "material_counts": self.robot.material_counts,
            "active_voxel_ids": self.active_voxel_ids,
            "com_position": self.current_com.tolist(),
            "target_position": self.target_position.tolist(),
            "velocity": self.last_velocity.tolist(),
            "mean_deformation": float(np.mean(deformations)),
            "max_deformation": float(np.max(deformations)),
            "mean_activation": float(np.mean(np.abs(action))),
            "actions": action.tolist(),
            "slope_enabled": self.episode_use_slope,
            "slope_angle": self.episode_slope_angle,
            "starting_yaw": self.episode_yaw,
            "target_distance": self.episode_target_distance,
        }

        self.last_metrics = info

        return (
            observation,
            float(reward),
            terminated,
            bool(truncated),
            info,
        )

    def close(self):
        pass
