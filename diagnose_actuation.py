import numpy as np
from stable_baselines3 import PPO
from environment.locomotion_env import LocomotionEnv
MODEL_PATH = "models/ppo_locomotion"
SEED = 42   # magic number at this point

def run_test(env, name, action_function, steps=250):
    obs, _ = env.reset()
    # Huh..?
    start_position = env.get_com().copy()
    target_position = env.target_position.copy()

    initial_distance = np.linalg.norm(
        target_position - start_position
    )

    action_history = []
    max_deformation = 0.0
    total_reward = 0.0

    terminated = False
    truncated = False

    for step in range(steps):
        action = np.asarray(
            action_function(obs, step),
            dtype=np.float32
        )

        action = np.clip(action, -1.0, 1.0)
        action_history.append(action.copy())    # We do love obs
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        deformation = env.get_deformations()

        if len(deformation):
            max_deformation = max(
                max_deformation,
                float(np.max(deformation))
            )

        if terminated or truncated:
            break

    final_position = env.get_com().copy()

    final_distance = np.linalg.norm(
        target_position - final_position
    )

    progress = initial_distance - final_distance
    displacement = np.linalg.norm(final_position - start_position)

    actions = np.asarray(action_history)

    print(f"\n{'=' * 55}")
    print(name) # again what?
    print(f"{'=' * 55}")

    print(f"Target progress:      {progress:.5f} m")
    print(f"Displacement:         {displacement:.5f} m")
    print(f"Final distance:       {final_distance:.5f} m")
    print(f"Maximum deformation:  {max_deformation:.5f} m")
    print(f"Episode reward:       {total_reward:.5f}")

    print(f"Mean signed action:   {np.mean(actions, axis=0)}")
    print(f"Mean absolute action: {np.mean(np.abs(actions), axis=0)}")
    print(f"Action variation:     {np.std(actions, axis=0)}")

    print(f"First action:         {actions[0]}")
    print(f"Last action:          {actions[-1]}")

    return {
        "name": name,
        "progress": progress,
        "displacement": displacement,
        "deformation": max_deformation,
        "reward": total_reward,
    }   # ig I was too lazy to make an array
        # and now I gotta deal with it

def main():
    env = LocomotionEnv()
    model = PPO.load(MODEL_PATH, device="cpu")

    rng = np.random.default_rng(SEED)

    actuator_count = env.action_space.shape[0]

    print(f"Actuators: {actuator_count}")
    print(f"Action space: {env.action_space}")

    tests = []

    # No actuation
    tests.append((
        "NO ACTUATION",
        lambda obs, step: np.zeros(actuator_count)
    ))

    # All actuators moving together
    tests.append((
        "ALL POSITIVE",
        lambda obs, step: np.ones(actuator_count)
    ))

    tests.append((
        "ALL NEGATIVE",
        lambda obs, step: -np.ones(actuator_count)
    ))

    # Alternating actuator directions
    alternating = np.array([
        1.0 if i % 2 == 0 else -1.0
        for i in range(actuator_count)
    ])

    tests.append((
        "ALTERNATING",
        lambda obs, step: alternating
    ))

    # Individual actuator tests
    for i in range(actuator_count):

        action = np.zeros(actuator_count)
        action[i] = 1.0

        tests.append((
            f"ACTUATOR {i} ONLY",
            lambda obs, step, a=action: a
        ))

    # Random commands, held constant for each episode
    random_action = rng.uniform(-1, 1, actuator_count)

    tests.append((
        "RANDOM CONSTANT",
        lambda obs, step: random_action
    ))

    # Random commands changing every action step
    tests.append((
        "RANDOM CHANGING",
        lambda obs, step: rng.uniform(-1, 1, actuator_count)
    ))

    # PPO deterministic
    tests.append((
        "PPO DETERMINISTIC",
        lambda obs, step: model.predict(
            obs,
            deterministic=True
        )[0]
    ))

    # PPO stochastic
    tests.append((
        "PPO STOCHASTIC",
        lambda obs, step: model.predict(
            obs,
            deterministic=False
        )[0]
    ))

    results = []

    try:

        for name, action_function in tests:

            result = run_test(
                env,
                name,
                action_function
            )

            results.append(result)

    finally:
        env.close()

    print("\n\n")
    print("=" * 75)
    print("ACTUATION COMPARISON")
    print("=" * 75)

    print(
        f"{'Test':25s} "
        f"{'Progress':>12s} "
        f"{'Displacement':>14s} "
        f"{'Deformation':>14s}"
    )

    for result in results:

        print(
            f"{result['name']:25s} "
            f"{result['progress']:12.5f} "
            f"{result['displacement']:14.5f} "
            f"{result['deformation']:14.5f}"
        )

if __name__ == "__main__":
    main()
