from agent.ppo_agent import PPOAgent

def main():
    agent = PPOAgent()

    agent.train(
        total_timesteps=1000,
        save_path="models/ppo_morphology"
    )

    agent.close()

if __name__ == "__main__":
    main()
