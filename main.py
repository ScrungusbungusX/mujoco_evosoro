import random
import numpy as np
import torch
import matplotlib.pyplot as plt

from config import DEVICE, SEED, OUTPUT_DIR
from environment.robot_env import ToyMorphologyEnv
from agent.trainer import train

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    print(f"PyTorch: {torch.__version__}")
    print(f"Execution device: {DEVICE}")
    print("CUDA available:", torch.cuda.is_available())
    print("Starting placeholder morphology PPO experiment.")

    env = ToyMorphologyEnv()
    logs = train(env)

    rewards = logs["mean_reward"]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(9, 5))
    plt.plot(rewards, label="Mean reward per collection batch")
    plt.xlabel("Training batch")
    plt.ylabel("Mean reward")
    plt.title("PPO placeholder morphology task")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "training_reward.png", dpi=150)
    plt.show()

if __name__ == "__main__":
    main()
