import gymnasium as gym
import numpy as np
from gymnasium import spaces
from morphology.validation import validate_robot
from evolution.genome import decode_genome, MATERIALS, MIN_VOXELS, MAX_VOXELS
from evolution.fitness import calculate_evolution_fitness
from evaluation.locomotion_evaluator import evaluate_candidate

# PPO-specific coordinate search range
# Each coordinate category maps to an integer from -2 to +2
COORDINATE_MIN = -2
COORDINATE_MAX = 2
COORDINATE_RANGE = COORDINATE_MAX - COORDINATE_MIN + 1

MATERIAL_NAMES = [material.value for material in MATERIALS]

# Face-adjacent voxel positions
DIRECTIONS = (
    (1, 0, 0),
    (-1, 0, 0),
    (0, 1, 0),
    (0, -1, 0),
    (0, 0, 1),
    (0, 0, -1),
)

class PPOMorphologyEnv(gym.Env):
    # This should supercede the now outdated PPO environment with the advancements of DEAP
    # And also because they really need a shared space so I can clean up
    # the project and do mix-match with the two AIs

    # One-step PPO environment for selecting robot morphologies...
    """
    PPO chooses:
      - The requested voxel count (2-8)
      - The root voxel material
      - Position and type for each of the remaining seven slots
    """

    # The resulting genome is repaired into a connected morphology,
    # decoded into a Robot, and evaluated using the same locomotion
    # evaluator and fitness function as the DEAP experiment

    # The original PPO fitness was rather crude and both AIs
    # should be trained under same conditions whenever possible
    # so comparison results aren't tainted

    metadata = {"render_modes": []}

    def __init__(self, evaluator=None):
        super().__init__()

        self.evaluator = evaluator or evaluate_candidate
        action_sizes = [MAX_VOXELS - MIN_VOXELS + 1, len(MATERIAL_NAMES)]

        for _ in range(MAX_VOXELS - 1):
            action_sizes.extend([
                COORDINATE_RANGE,
                COORDINATE_RANGE,
                COORDINATE_RANGE,
                len(MATERIAL_NAMES),
            ])

        self.action_space = spaces.MultiDiscrete(
            np.asarray(action_sizes, dtype=np.int64)
        )

        # Morphology selection is currently a one-step search
        # the policy receives no morphology-specific observation
        self.observation_space = spaces.Box(
            low=0.0,
            high=0.0,
            shape=(1,),
            dtype=np.float32,
        )

        self.last_robot = None
        self.last_metrics = None
        self.last_genome = None

    def _decode_coordinate(self, value):
        return int(value) + COORDINATE_MIN

    def _action_to_genome(self, action):
        action = np.asarray(action, dtype=np.int64).flatten()

        if action.shape != self.action_space.shape:
            raise ValueError(
                f"Expected action shape {self.action_space.shape}, "
                f"received {action.shape}"
            )

        requested_count = int(action[0]) + MIN_VOXELS
        requested_count = min(
            max(requested_count, MIN_VOXELS),
            MAX_VOXELS,
        )

        root_material = MATERIAL_NAMES[int(action[1])]

        genes = [{
            "position": (0, 0, 0),
            "material": root_material,
        }]

        action_index = 2

        for _ in range(MAX_VOXELS - 1):
            x = self._decode_coordinate(action[action_index])
            y = self._decode_coordinate(action[action_index + 1])
            z = self._decode_coordinate(action[action_index + 2])
            material = MATERIAL_NAMES[int(action[action_index + 3])]

            genes.append({
                "position": (x, y, z),
                "material": material,
            })

            action_index += 4

        # Only use the number of genes requested by the count action
        genes = genes[:requested_count]

        return self._repair_genome(genes)

    def _repair_genome(self, genes):
        # Deterministically enforce the same basic genome requirements as DEAP
        # So unique positions, root at the origin, face connectivity,
        # 2-8 voxels, and at least one active voxel

        # Remove duplicate positions while preserving action order
        unique_genes = []
        occupied = set()

        for gene in genes:
            position = tuple(int(v) for v in gene["position"])

            if position in occupied:
                continue

            occupied.add(position)
            unique_genes.append({
                "position": position,
                "material": gene["material"],
            })

        # The root is always at the origin
        root = unique_genes[0]
        root["position"] = (0, 0, 0)

        # Ensure the root is the first and only origin gene
        unique_genes = [
            gene for gene in unique_genes
            if gene["position"] != (0, 0, 0)
        ]
        unique_genes.insert(0, root)

        # Find the face-connected component containing the root
        gene_by_position = {
            gene["position"]: gene for gene in unique_genes
        }

        connected = {(0, 0, 0)}
        frontier = [(0, 0, 0)]

        while frontier:
            current = frontier.pop(0)

            for direction in DIRECTIONS:
                neighbour = tuple(
                    current[i] + direction[i] for i in range(3)
                )

                if neighbour in gene_by_position and neighbour not in connected:
                    connected.add(neighbour)
                    frontier.append(neighbour)

        unique_genes = [
            gene for gene in unique_genes
            if gene["position"] in connected
        ]

        # Add deterministic adjacent voxels if disconnected or duplicate
        # actions left fewer than the minimum required number
        while len(unique_genes) < MIN_VOXELS:
            occupied = {gene["position"] for gene in unique_genes}
            candidates = set()

            for gene in unique_genes:
                x, y, z = gene["position"]

                for dx, dy, dz in DIRECTIONS:
                    position = (x + dx, y + dy, z + dz)

                    if position in occupied:
                        continue

                    if not all(
                        COORDINATE_MIN <= value <= COORDINATE_MAX
                        for value in position
                    ):
                        continue

                    candidates.add(position)

            if not candidates:
                raise ValueError("Could not create a connected minimum-size genome")

            # Fixed ordering makes PPO action conversion reproducible
            new_position = sorted(candidates)[0]

            unique_genes.append({
                "position": new_position,
                "material": MATERIAL_NAMES[0],
            })

        unique_genes = unique_genes[:MAX_VOXELS]

        # Guarantee at least one active voxel
        if not any(gene["material"] == "active" for gene in unique_genes):
            unique_genes[-1]["material"] = "active"

        return unique_genes

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.last_robot = None
        self.last_metrics = None
        self.last_genome = None

        observation = np.zeros(1, dtype=np.float32)
        return observation, {}

    def step(self, action):
        genome = self._action_to_genome(action)

        try:
            robot = decode_genome(genome)
            metrics = self.evaluator(robot)

            fitness = calculate_evolution_fitness(metrics, robot)

            if not np.isfinite(fitness):
                raise ValueError(f"Non-finite fitness returned: {fitness}")

            reward = float(fitness)

            self.last_robot = robot
            self.last_metrics = metrics
            self.last_genome = genome

            info = {
                "fitness": reward,
                "voxel_count": len(genome),
                "active_voxels": sum(
                    gene["material"] == "active" for gene in genome
                ),
                "genome": genome,
                "metrics": metrics,
            }

        except Exception as error:
            reward = -100.0

            info = {
                "fitness": reward,
                "failed": True,
                "error": str(error),
                "voxel_count": len(genome),
                "genome": genome,
            }

        observation = np.zeros(1, dtype=np.float32)

        # One morphology is evaluated per episode
        terminated = True
        truncated = False

        return observation, reward, terminated, truncated, info
