from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from experiments.ppo_morphology_env import PPOMorphologyEnv

def make_env():
    return PPOMorphologyEnv

def main():
    num_workers = 4 # cores to allocate

    env = SubprocVecEnv(
        [make_env() for _ in range(num_workers)]
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=0.0003,
        n_steps=8,
        batch_size=16,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        device="cpu",
    )

    model.learn(total_timesteps=256)
    model.save("results/ppo/models/ppo_evolved_morphology")
    env.close()

if __name__ == "__main__":
    main()
