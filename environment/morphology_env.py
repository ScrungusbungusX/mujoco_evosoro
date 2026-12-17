import gymnasium as gym
import numpy as np
from gymnasium import spaces
from morphology.generator import generate_random_robot
from evaluation.fitness import calculate_fitness
from evaluation.morphology_evaluator import evaluate_passive_movement

class MorphologyEnv(gym.Env):
    metadata = {"render_modes": []}
    def __init__(self):
        super().__init__()

        self.action_space = spaces.MultiDiscrete([
            5,  # 2-6 voxels
            3,  # Size category (currently retained for compatibility)
            3,  # Stiffness category (currently retained for compatibility)
        ])

        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.stiffness_options = [
            1000.0,
            2000.0,
            3000.0,
        ]

        self.size_options = [
            (0.15, 0.25),
            (0.25, 0.375),
            (0.375, 0.50),
        ]

        self.simulation_steps = 5000
        self.start_step = 1999
        self.cube_penalty = 0.25

        self.last_robot = None
        self.last_metrics = None

    def create_robot(self, action, seed=None):
        action = np.asarray(action, dtype=int)

        cube_count = int(action[0]) + 2

        # Current generator uses a fixed voxel size
        # Size and stiffness actions are retained for compatibility
        # but are not yet connected to the current Cube implementation
        robot = generate_random_robot(
            cube_count=cube_count,
            seed=seed,
            start_position=(0.0, 0.0, 0.5),
            voxel_size=0.3,
            count=(4, 4, 4),
        )

        return robot

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.last_robot = None
        self.last_metrics = None

        observation = np.zeros(1, dtype=np.float32)

        return observation, {}

    def step(self, action):
        action = np.asarray(action, dtype=int)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        generation_seed = int(
            self.np_random.integers(0, 2**31 - 1)
        )

        robot = self.create_robot(
            action,
            seed=generation_seed,
        )

        metrics = evaluate_passive_movement(
            robot,
            simulation_steps=self.simulation_steps,
            start_step=self.start_step,
        )

        cube_count = len(robot.cubes)

        reward = calculate_fitness(
            displacement=metrics["displacement"],
            cube_count=cube_count,
            cube_penalty=self.cube_penalty,
            mean_abs_strain=metrics["mean_abs_strain"],
            p95_abs_strain=metrics["p95_abs_strain"],
            extreme_strain_fraction=metrics["extreme_strain_fraction"],
        )

        self.last_robot = robot
        self.last_metrics = metrics

        observation = np.zeros(1, dtype=np.float32)

        terminated = True
        truncated = False

        info = {
            **metrics,
            "reward": reward,
            "cube_count": cube_count,
            "size_category": int(action[1]),
            "stiffness": self.stiffness_options[int(action[2])],
            "generation_seed": generation_seed,
        }

        return (
            observation,
            float(reward),
            terminated,
            truncated,
            info,
        )
