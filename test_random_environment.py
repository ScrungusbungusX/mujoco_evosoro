from controller.voxel_visualiser import VoxelVisualiser
from environment.locomotion_env import LocomotionEnv
env = LocomotionEnv()

# For the old fixed-condition setup
#env = LocomotionEnv(
#    randomize_slope=False,
#    randomize_start=False,
#    randomize_target=False,
#)

for episode in range(10):
    observation, info = env.reset()

    print(f"\nEpisode {episode + 1}")
    print("Observation shape:", observation.shape)
    print("Initial position:", info["initial_position"])
    print("Target position:", info["target_position"])
    print("Target distance:", round(info["target_distance"], 3))
    print("Slope enabled:", info["slope_enabled"])
    print("Slope angle:", round(info["slope_angle"], 2))
    print("Starting yaw:", round(info["starting_yaw"], 2))

    assert observation.shape == (13,)

    action = env.action_space.sample()

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    assert observation.shape == (13,)

    print("Reward:", round(reward, 4))

env.close()

print("\nRandom environment test completed.")
