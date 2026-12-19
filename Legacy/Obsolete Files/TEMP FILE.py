import numpy as np

def calculate_reward(
    previous_position,
    current_position,
    velocity,
    target_position,
    dt=0.001,
    progress_weight=10.0,
    velocity_weight=1.0,
    reference_speed=1.0,
    velocity_exponent=2
):
    previous_position = np.asarray(previous_position)
    current_position = np.asarray(current_position)
    velocity = np.asarray(velocity)
    target_position = np.asarray(target_position)

    # Distance to target before and after movement
    previous_distance = np.linalg.norm(
        target_position - previous_position
    )
    current_distance = np.linalg.norm(
        target_position - current_position
    )

    # Reward actual progress towards the target
    progress = previous_distance - current_distance

    # Direction from current position towards target
    direction = target_position - current_position
    direction_norm = np.linalg.norm(direction)

    if direction_norm > 1e-8:
        direction /= direction_norm
        velocity_towards_target = max(
            0.0, np.dot(velocity, direction)
        )
    else:
        velocity_towards_target = 0.0

    # Exponentially reward velocity towards the target
    normalised_velocity = velocity_towards_target / reference_speed
    velocity_reward = (
        normalised_velocity ** velocity_exponent
    ) * dt

    reward = (
        progress_weight * progress
        + velocity_weight * velocity_reward
    )

    return reward
