from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.callbacks import CheckpointCallback
from environment.locomotion_env import LocomotionEnv

env = LocomotionEnv(
    voxel_count=3,
    morphology_seed=42,
    force_strength=9.0,
    use_slope=False,

    # Only target direction is randomised
    randomize_slope=False,
    randomize_start=False,
    randomize_target=True,

    # Fixed environment conditions
    #slope_angle_range=(0.0, 0.0),
    #slope_angle_range=(10.0, 10.0),
    start_position_range=0.0,
    yaw_range=(0.0, 0.0),
    target_distance_range=(2.0, 2.0),
)

check_env(env, warn=True)

checkpoint_callback = CheckpointCallback(
    save_freq=2500,
    save_path="./results/ppo/models/target_direction_checkpoints/",
    name_prefix="target_direction"
)

# Load previous PPO
model = PPO.load(
    "results/ppo/models/ppo_locomotion",
    env=env,
    device="cpu",
)

print("\nLoaded previous PPO checkpoint.")
print("Fine-tuning for random target directions.")

# Training
model.learn(
    total_timesteps=30000,
    progress_bar=True,
    callback=checkpoint_callback,
    reset_num_timesteps=False,
    tb_log_name="PPO_target_direction",
)

model.save("results/ppo/models/ppo_target_direction")

print("\nSaved fine-tuned policy: results/ppo/models/ppo_target_direction")

env.close()
