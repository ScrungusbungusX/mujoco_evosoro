import gymnasium as gym
import numpy as np
from gymnasium import spaces

class ToyMorphologyEnv(gym.Env):
    # Deliberately crap task to verify PPO working
    # NOT the final robot environment and does not simulate locomotion
    # ^ famous last words
    # Agent starts with central voxel and chooses adjacent cells to add.
    # Fixed target pattern supplies "learnable placeholder" objective
    # Action 27 means "finish construction"

    metadata = {"render_modes": []}

    GRID_SIZE = 3
    CELL_COUNT = GRID_SIZE ** 3
    FINISH_ACTION = CELL_COUNT
    MAX_CUBES = 5          # includes the starting cube
    MAX_DECISIONS = 8

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(self.CELL_COUNT + 1)
        # 27 occupancy values + normalized cube count + normalized decisions used
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(self.CELL_COUNT + 2,), dtype=np.float32
        )

        # Four cells adjacent to the central starting cell
        self.target_cells = {
            self._index((2, 1, 1)),
            self._index((1, 2, 1)),
            self._index((1, 1, 2)),
            self._index((0, 1, 1)),
        }
        self.occupied = set()
        self.decisions = 0
        self._finished = False

    @classmethod
    def _index(cls, xyz):
        x, y, z = xyz
        return x + cls.GRID_SIZE * y + (cls.GRID_SIZE ** 2) * z

    @classmethod
    def _coords(cls, index):
        x = index % cls.GRID_SIZE
        y = (index // cls.GRID_SIZE) % cls.GRID_SIZE
        z = index // (cls.GRID_SIZE ** 2)
        return x, y, z

    # Alcohol is a great contributor to all this nonsense
    def _adjacent_to_structure(self, candidate):
        cx, cy, cz = self._coords(candidate)
        for existing in self.occupied:
            x, y, z = self._coords(existing)
            if abs(cx - x) + abs(cy - y) + abs(cz - z) == 1:
                return True
        return False

    def _observation(self):
        obs = np.zeros(self.CELL_COUNT + 2, dtype=np.float32)
        for cell in self.occupied:
            obs[cell] = 1.0
        obs[-2] = len(self.occupied) / self.MAX_CUBES
        obs[-1] = self.decisions / self.MAX_DECISIONS
        return obs

    def _terminal_score(self):
        # Synthetic objective solely to test whether PPO can learn
        # Answer yesn't
        # The real objective will be measured from MuJoCo A to B travel
        # That's the no part
        matched = len(self.occupied & self.target_cells)
        cube_cost = 0.25 * len(self.occupied)
        return float(2.0 * matched - cube_cost)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        centre = self._index((1, 1, 1))
        self.occupied = {centre}
        self.decisions = 0
        self._finished = False
        return self._observation(), {}

    def step(self, action):
        if self._finished:
            raise RuntimeError("step() called after episode termination; call reset().")

        action = int(np.asarray(action).item())
        self.decisions += 1
        reward = 0.0
        terminated = False
        truncated = False
        info = {}
        # Stuff I already thought I defined but here you go
        # You can stop whining about it now

        if action == self.FINISH_ACTION:
            terminated = True
            self._finished = True
            reward += self._terminal_score()
        elif action < 0 or action >= self.CELL_COUNT:
            reward = -0.5
        elif action in self.occupied or not self._adjacent_to_structure(action):
            # Invalid placement: small penalty, but allow the episode to continue
            # May as well have my virtual fun if it's gonna fuck me around all the time
            # No seriously stop spawning shit under the floor
            reward = -0.25
        else:
            self.occupied.add(action)
            if len(self.occupied) >= self.MAX_CUBES:
                terminated = True
                self._finished = True
                reward += self._terminal_score()

        if self.decisions >= self.MAX_DECISIONS and not terminated:
            truncated = True
            self._finished = True
            reward += self._terminal_score() - 0.5

        info["cube_count"] = len(self.occupied)
        info["target_cells_matched"] = len(self.occupied & self.target_cells)
        info["terminal_score"] = self._terminal_score() if terminated or truncated else 0.0

        return self._observation(), float(reward), terminated, truncated, info
