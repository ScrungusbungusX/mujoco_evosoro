from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environment.locomotion_env import LocomotionEnv
from stable_baselines3.common.callbacks import CheckpointCallback
checkpoint_callback = CheckpointCallback(
    save_freq=2500,
    save_path="./models/checkpoints/",
    name_prefix="locomotion"
)

env = LocomotionEnv(
    voxel_count=3,
    morphology_seed=42,
    force_strength=9.0,
    use_slope=True,
)

check_env(env, warn=True)

model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,
    n_steps=256,
    batch_size=64,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
    verbose=1,
    device="cpu",
    tensorboard_log="./results/locomotion_tensorboard/",
)

model.learn(
    total_timesteps=30000,
    progress_bar=True,
    callback=checkpoint_callback
)

model.save("models/ppo_locomotion")

env.close()
