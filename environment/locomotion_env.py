import copy
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
from morphology.generator import generate_random_robot
from morphology.xml_generator import generate_xml, generate_mesh
from controller.actuation import VoxelActuator
from morphology.validation import validate_robot
from config.genome_config import DEFAULT_GENOME

MAX_VOXELS = DEFAULT_GENOME.max_voxels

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
        #action_repeat=20,
        action_repeat=2,
        success_distance=0.15,
        randomize_slope=False,
        randomize_start=False,
        randomize_target=True,
        slope_probability=0.5,
        slope_angle_range=(10.0, 10.0),
        start_position_range=0.0,
        yaw_range=(0.0, 360.0),
        target_distance_range=(2.0, 2.0),
        morphology_sampler=None,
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
            episode_duration / (simulation_timestep * action_repeat))

        self.success_distance = success_distance
        self.base_start_height = 0.5
 
        self.morphology_sampler = morphology_sampler
        self._initial_morphology_pending = morphology_sampler is not None

        if target_distance <= 0:
            raise ValueError("Target distance must be positive.")

        if simulation_timestep <= 0 or action_repeat < 1:
            raise ValueError("Invalid simulation timestep or action repeat.")

        # Morphology: either use a supplied DEAP-compatible Robot
        # or generate a random robot with at least one active voxel
        # Initialise the robot first
        if robot is not None:
            validate_robot(robot)
            self.robot = copy.deepcopy(robot)

        elif morphology_sampler is not None:
            sampled_robot = morphology_sampler.sample()
            validate_robot(sampled_robot)
            self.robot = copy.deepcopy(sampled_robot)

        else:
            self.robot = self._generate_active_robot(
                voxel_count=voxel_count,
                seed=morphology_seed,
            )

        # Derive morphology information
        self.voxel_count = self.robot.voxel_count

        if self.voxel_count > MAX_VOXELS:
            raise ValueError(
                f"Robot has {self.voxel_count} voxels, "
                f"but the maximum supported is {MAX_VOXELS}."
            )

        self.voxel_slots = {
            cube.cube_id: index
            for index, cube in enumerate(self.robot.cubes)
        }

        self.active_voxel_ids = [
            cube.cube_id for cube in self.robot.active_cubes
        ]

        self.active_voxel_slots = np.asarray(
            [self.voxel_slots[cube_id] for cube_id in self.active_voxel_ids],
            dtype=np.int64,
        )

        self.active_voxel_mask = np.zeros(MAX_VOXELS, dtype=np.float32)
        self.active_voxel_mask[self.active_voxel_slots] = 1.0

        self.active_voxel_count = len(self.active_voxel_ids)

        self.base_start_position = tuple(self.robot.start_position)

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
            shape=(MAX_VOXELS,),
            dtype=np.float32,
        )

        # 7 global values:
        # target-relative position (3)
        # velocity (3)
        # normalised target distance (1)
        # MAX_VOXELS deformation values
        # MAX_VOXELS previous activation values
        # MAX_VOXELS active-voxel mask

        self.observation_size = (
            7
            + 3 * MAX_VOXELS
            + MAX_VOXELS ** 2
            + 3 * MAX_VOXELS
        )

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.observation_size,),
            dtype=np.float32,
        )

        # Episode state
        self.step_count = 0

        self.initial_com = None
        self.previous_com = None
        self.current_com = None
        self.target_position = None

        self.previous_actions = np.zeros(
            MAX_VOXELS,
            dtype=np.float32,
        )

        self.previous_distance = None
        self.reference_positions = None

        self.initial_distance = None
        self.locomotion_discovered = False

        self.locomotion_threshold = 0.1
        self.discovery_bonus = 5.0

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

    def get_material_encoding(self):
        # Return one-hot material encoding for each voxel slot

        encoding = np.zeros(
            (MAX_VOXELS, 3),
            dtype=np.float32,
        )

        material_indices = {
            "structural": 0,
            "soft": 1,
            "active": 2,
        }

        for index, cube in enumerate(self.robot.cubes):
            material = cube.voxel_type.value
            material_index = material_indices[material]

            encoding[index, material_index] = 1.0

        return encoding.flatten()

    def get_connectivity_matrix(self):
        # Return a fixed-size adjacency matrix for the robot morphology

        matrix = np.zeros(
            (MAX_VOXELS, MAX_VOXELS),
            dtype=np.float32,
        )

        voxel_slots = {
            cube.cube_id: index
            for index, cube in enumerate(self.robot.cubes)
        }

        for cube_a, cube_b, _axis in self.robot.connections:
            if cube_a not in voxel_slots or cube_b not in voxel_slots:
                continue

            slot_a = voxel_slots[cube_a]
            slot_b = voxel_slots[cube_b]

            matrix[slot_a, slot_b] = 1.0
            matrix[slot_b, slot_a] = 1.0

        return matrix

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

        materials = self.get_material_encoding()

        # One deformation value per voxel, placed in its assigned slot
        deformations = self.get_deformations()

        padded_deformations = np.zeros(
            MAX_VOXELS,
            dtype=np.float32,
        )

        for index, deformation in enumerate(deformations):
            slot = self.voxel_slots[self.robot.cubes[index].cube_id]

            padded_deformations[slot] = np.clip(
                deformation / self.robot.voxel_size,
                0.0,
                5.0,
            )

        distance = (
            self.get_distance_to_target()
            / self.episode_target_distance
        )

        connectivity = self.get_connectivity_matrix().flatten()

        observation = np.concatenate([
            relative_target,
            velocity,
            padded_deformations,
            self.previous_actions,
            self.active_voxel_mask,
            np.asarray([distance], dtype=np.float32),
            connectivity,
            materials,
        ])

        return observation.astype(np.float32)

    def replace_robot(self, robot):
        # Replace the current robot and refresh its PPO interface

        validate_robot(robot)
        self.robot = copy.deepcopy(robot)

        self.voxel_count = self.robot.voxel_count

        if self.voxel_count > MAX_VOXELS:
            raise ValueError(
                f"Robot has {self.voxel_count} voxels; "
                f"maximum supported is {MAX_VOXELS}."
            )

        self.voxel_slots = {
            cube.cube_id: index
            for index, cube in enumerate(self.robot.cubes)
        }

        self.active_voxel_ids = [
            cube.cube_id for cube in self.robot.active_cubes
        ]

        self.active_voxel_slots = np.asarray(
            [
                self.voxel_slots[cube_id]
                for cube_id in self.active_voxel_ids
            ],
            dtype=np.int64,
        )

        self.active_voxel_count = len(self.active_voxel_ids)

        self.active_voxel_mask = np.zeros(
            MAX_VOXELS,
            dtype=np.float32,
        )

        self.active_voxel_mask[self.active_voxel_slots] = 1.0

        self.previous_actions = np.zeros(
            MAX_VOXELS,
            dtype=np.float32,
        )

    # Reset
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        if self.morphology_sampler is not None:
            if self._initial_morphology_pending:
                self._initial_morphology_pending = False
            else:
                self.replace_robot(self.morphology_sampler.sample())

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
            MAX_VOXELS,
            dtype=np.float32,
        )

        self.last_velocity = np.zeros(
            3,
            dtype=np.float64,
        )

        self.set_target()

        self.initial_distance = self.get_distance_to_target()
        self.previous_distance = self.initial_distance

        self.locomotion_discovered = False
        self.step_count = 0

        observation = self.get_observation()

        info = {
            "initial_position": self.initial_com.tolist(),
            "target_position": self.target_position.tolist(),
            "initial_distance": float(self.initial_distance),
            "target_distance": self.episode_target_distance,
            "slope_enabled": self.episode_use_slope,
            "slope_angle": self.episode_slope_angle,
            "starting_yaw": self.episode_yaw,
            "voxel_count": self.voxel_count,
            "active_voxel_count": self.active_voxel_count,
            "material_counts": self.robot.material_counts,
            "active_voxel_ids": self.active_voxel_ids,
            "net_progress": 0.0,
            "locomotion_discovered": False,
            "discovery_reward": 0.0,
        }

        return observation, info

    # Step
    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)

        if action.shape != (MAX_VOXELS,):
            raise ValueError(
                f"Expected action shape ({MAX_VOXELS},), "
                f"got {action.shape}"
            )

        # Only active voxel slots are passed to the actuator
        actions = {
            cube_id: float(action[slot])
            for cube_id, slot in zip(
                self.active_voxel_ids,
                self.active_voxel_slots,
            )
        }

        previous_action = self.previous_actions.copy()
        previous_distance = self.previous_distance

        max_applied_force = 0.0

        for _ in range(self.action_repeat):
            self.data.xfrc_applied[:] = 0.0

            self.actuator.apply(
                self.data,
                actions,
            )

            # Measure the actual external forces submitted to MuJoCo
            applied_force = float(
                np.linalg.norm(self.data.xfrc_applied[:, :3])
            )

            max_applied_force = max(
                max_applied_force,
                applied_force,
            )

            mujoco.mj_step(
                self.model,
                self.data,
            )

        self.previous_com = self.current_com.copy()
        # Update current centre of mass
        self.current_com = self.get_com()

        elapsed_time = (
            self.action_repeat * self.simulation_timestep
        )

        self.last_velocity = (
            self.current_com - self.previous_com
        ) / elapsed_time

        distance = self.get_distance_to_target()
        deformations = self.get_deformations()

        # Net target-directed progress since the start of the episode
        net_progress = self.initial_distance - distance

        # Award discovery only once per episode
        discovered_now = (
            not self.locomotion_discovered
            and net_progress >= self.locomotion_threshold
        )

        discovery_reward = 0.0

        if discovered_now:
            self.locomotion_discovered = True
            discovery_reward = self.discovery_bonus

        padded_deformations = np.zeros(MAX_VOXELS, dtype=np.float32)
        padded_deformations[:min(len(deformations), MAX_VOXELS)] = (
            deformations[:MAX_VOXELS]
        )
        # Been needing arrays for a while, making use of config files
        padded_activations = np.zeros(MAX_VOXELS, dtype=np.float32)
        padded_activations[:min(len(self.previous_actions), MAX_VOXELS)] = (
            self.previous_actions[:MAX_VOXELS]
        )

        progress = previous_distance - distance

        # Existing PPO reward: intentionally preserved
        #progress_reward = 10.0 * progress
        progress_reward = 25.0 * progress

        #movement_reward = 0.5 * max(progress, 0.0)

        deformation_penalty = 0.02 * np.mean(
            (deformations / self.robot.voxel_size) ** 2
        )

        #action_change_penalty = 0.005 * np.mean((
        #    action[self.active_voxel_slots]
        #    - previous_action[self.active_voxel_slots]
        #    ) ** 2
        #)

        reward = (
            progress_reward
            #+ movement_reward
            - deformation_penalty
            #- action_change_penalty
            + discovery_reward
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
        self.previous_actions[~self.active_voxel_mask.astype(bool)] = 0.0

        observation = self.get_observation()

        info = {
            "distance": float(distance),
            "progress": float(progress),
            "progress_reward": float(progress_reward),
            #"movement_reward": float(movement_reward),
            "deformation_penalty": float(deformation_penalty),
            #"action_change_penalty": float(action_change_penalty),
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
            #"mean_activation": float(np.mean(np.abs(action))),
            "mean_activation": float(np.mean(np.abs(action[self.active_voxel_slots]))),
            "actions": action.tolist(),
            "slope_enabled": self.episode_use_slope,
            "slope_angle": self.episode_slope_angle,
            "starting_yaw": self.episode_yaw,
            "target_distance": self.episode_target_distance,
            "applied_force": max_applied_force,
            "net_progress": float(net_progress),
            "locomotion_discovered": self.locomotion_discovered,
            "discovery_reward": float(discovery_reward),

            "actuator_diagnostics": {
                cube_id: {
                    "activation": values["activation"],
                    "pressure": values["pressure"],
                    "volume_strain": values["volume_strain"],
                    "target_strain": values["target_strain"],
                    "force_magnitude": values["force_magnitude"],
                    "inverted_tetrahedra": values["inverted_tetrahedra"],
                }

                for cube_id, values in self.actuator.diagnostics.items()
            },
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
