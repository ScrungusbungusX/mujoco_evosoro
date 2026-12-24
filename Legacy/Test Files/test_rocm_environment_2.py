import faulthandler
import numpy as np
import torch
import mujoco
from environment.locomotion_env import LocomotionEnv
from environment.morphology_sampler import MorphologySampler
from config.actuation_config import DEFAULT_ACTUATION

faulthandler.enable()

print("PyTorch:", torch.__version__, flush=True)
print("HIP:", torch.version.hip, flush=True)
print("MuJoCo:", mujoco.__version__, flush=True)

print("\nCreating environment...", flush=True)

sampler = MorphologySampler(seed=42)

env = LocomotionEnv(
    morphology_sampler=sampler,
    force_strength=DEFAULT_ACTUATION.force_strength,
    use_slope=False,
    randomize_slope=False,
    randomize_start=False,
    randomize_target=True,
    start_position_range=0.0,
    yaw_range=(0.0, 0.0),
    target_distance_range=(2.0, 2.0),
)

print("\nResetting environment...", flush=True)

obs, info = env.reset(seed=42)

print("Reset successful:", obs.shape, flush=True)

print("\nTaking one simulation step...", flush=True)

action = np.zeros(8, dtype=np.float32)

obs, reward, terminated, truncated, info = env.step(action)

print("Step successful", flush=True)
print("Reward:", reward, flush=True)

env.close()

print("\nEnvironment test passed.", flush=True)
