import os
import torch
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from environment.locomotion_env import LocomotionEnv
from environment.morphology_sampler import MorphologySampler
from config.actuation_config import DEFAULT_ACTUATION

# Avoid unnecessary CPU hogging
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(1)

N_ENVS = 4
#TOTAL_TIMESTEPS = 30_000
# Time to waste 5 hours of my life
TOTAL_TIMESTEPS = 250_000

MODEL_PATH = "results/ppo/models/ppo_parallel_morphology"
CHECKPOINT_PATH = "results/ppo/checkpoints"

def make_environment(rank):
    def initialise():
        sampler = MorphologySampler(seed=42 + rank * 10000)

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

        return env

    return initialise

def main():
    os.makedirs("results/ppo/models", exist_ok=True)
    os.makedirs(CHECKPOINT_PATH, exist_ok=True)

    print(f"Creating {N_ENVS} parallel environments...")

    env = SubprocVecEnv(
        [make_environment(i) for i in range(N_ENVS)],
        start_method="forkserver",
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(10_000 // N_ENVS, 1),
        save_path=CHECKPOINT_PATH,
        name_prefix="ppo_threshold",
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        device="cpu",
        verbose=1,
        tensorboard_log="results/ppo/tensorboard",
    )

    print("Starting parallel PPO training...")
    #print("\nStarting variable-morphology PPO training.")

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        progress_bar=True,
        callback=checkpoint_callback,
        tb_log_name="PPO_variable_morphology",
    )

    model.save(MODEL_PATH)

    print(f"Model saved to {MODEL_PATH}")

    env.close()

if __name__ == "__main__":
    main()
