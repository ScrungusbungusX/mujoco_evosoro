
import faulthandler
import torch

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.locomotion_env import LocomotionEnv
from environment.morphology_sampler import MorphologySampler
from config.actuation_config import DEFAULT_ACTUATION

faulthandler.enable()

MODEL_PATH = "results/ppo/models/ppo_parallel_morphology"

def make_environment():
    sampler = MorphologySampler(seed=42)

    return LocomotionEnv(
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


print("GPU:", torch.cuda.get_device_name(0), flush=True)

print("\n1. Creating environment...", flush=True)

env = DummyVecEnv([make_environment])

print("\n2. Loading PPO checkpoint...", flush=True)

model = PPO.load(
    MODEL_PATH,
    env=env,
    device="cuda",
)

print("PPO loaded successfully.", flush=True)
print("Model device:", model.device, flush=True)
print("Timesteps:", model.num_timesteps, flush=True)

print("\n3. Testing policy prediction...", flush=True)

obs = env.reset()

with torch.no_grad():
    action, _ = model.predict(obs, deterministic=True)

print("Prediction successful:", action, flush=True)

print("\n4. Testing PPO learning...", flush=True)

model.learn(
    total_timesteps=512,
    reset_num_timesteps=False,
)

print("PPO learning successful.", flush=True)

env.close()

print("\nAll tests passed.", flush=True)

