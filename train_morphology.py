from agent.ppo_agent import PPOAgent

def main():

    agent = PPOAgent()

    try:
        agent.train(
            total_timesteps=32,
            save_path="models/ppo_morphology",
        )

    finally:
        agent.close()

if __name__ == "__main__":
    main()
