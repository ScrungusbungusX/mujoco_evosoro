from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from environment.morphology_env import MorphologyEnv

class PPOAgent:
    def __init__(
        self,
        learning_rate=0.0003,
        n_steps=32,
        batch_size=16,
        n_epochs=10,
        gamma=0.99,
        verbose=1
    ):  # Just gonna stick in some numbers

        self.env = MorphologyEnv()
        # Check out Gymnasium it's cool
        # That being said this AI has cost me so many hours of my life
        check_env(self.env, warn=True)

        self.model = PPO(
            policy="MlpPolicy",
            env=self.env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            batch_size=batch_size,
            n_epochs=n_epochs,
            gamma=gamma,
            verbose=verbose,
            device="cpu"
        )
            # It gets cpu, because I'm AMD, and I dont have a fancy GPU that they list
            # Too bad

    # That's a number yup
    def train(self, total_timesteps=1000, save_path="results/ppo/models/ppo_morphology"):
        print("\nStarting PPO training...")
        print(f"Total timesteps: {total_timesteps}")

        self.model.learn(
            total_timesteps=total_timesteps,
            progress_bar=True
        )

        self.save(save_path)

        print("\nPPO training complete.")

    def save(self, path="results/ppo/models/ppo_morphology"):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        self.model.save(str(path))

        print(f"Model saved to {path}.zip")

    def load(self, path="results/ppo/models/ppo_morphology"):
        self.model = PPO.load(
            str(path),
            env=self.env,
            device="cpu"
        )

        print(f"Model loaded from {path}")

    def predict(self, observation=None, deterministic=True):
        if observation is None:
            observation, _ = self.env.reset()

        action, _ = self.model.predict(
            observation,
            deterministic=deterministic
        )

        return action

    def close(self):
        self.env.close()
