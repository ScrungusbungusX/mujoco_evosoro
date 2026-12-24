import os
# Limit CPU threading to avoid oversubscription across workers
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback
from environment.locomotion_env import LocomotionEnv
from environment.morphology_sampler import MorphologySampler
from config.actuation_config import DEFAULT_ACTUATION

N_ENVS = 4
ADDITIONAL_TIMESTEPS = 100_000

MODEL_PATH = "results/ppo/models/ppo_parallel_morphology"
CHECKPOINT_PATH = "results/ppo/checkpoints"

def make_environment(rank):
    def initialise():
        sampler = MorphologySampler(seed=42 + rank * 10000)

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

    return initialise

def main():
    os.makedirs("results/ppo/models", exist_ok=True)
    os.makedirs(CHECKPOINT_PATH, exist_ok=True)

    torch.set_num_threads(1)

    print(f"Creating {N_ENVS} parallel environments...", flush=True)

    vec_env = SubprocVecEnv(
        [make_environment(rank) for rank in range(N_ENVS)],
        start_method="forkserver",
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(10_000 // N_ENVS, 1),
        save_path=CHECKPOINT_PATH,
        name_prefix="ppo_rocm",
    )

    try:
        # Work around ROCm OpenBLAS crashing during CPU orthogonal initialisation
        original_orthogonal = torch.nn.init.orthogonal_

        try:
            torch.nn.init.orthogonal_ = (
                lambda tensor, *args, **kwargs: tensor
            )

            model = PPO.load(
                MODEL_PATH,
                env=vec_env,
                device="cuda",
            )
        finally:
            torch.nn.init.orthogonal_ = original_orthogonal

        print("PPO checkpoint loaded successfully.", flush=True)

        # Increase GPU workload during PPO optimisation
        print(f"Original minibatch size: {model.batch_size}")

        #model.batch_size = 1024
        model.batch_size = 256

        print(f"New minibatch size: {model.batch_size}")
        print(f"Rollout size: {model.n_steps * N_ENVS}")
        print(f"Resuming from {model.num_timesteps:,} timesteps")
        print(f"Training device: {model.device}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        model.learn(
            total_timesteps=ADDITIONAL_TIMESTEPS,
            reset_num_timesteps=False,
            progress_bar=True,
            callback=checkpoint_callback,
            tb_log_name="PPO_ROCm_benchmark",
        )

        model.save(MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

    finally:
        vec_env.close()

if __name__ == "__main__":
    main()
