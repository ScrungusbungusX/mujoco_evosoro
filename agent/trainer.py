from collections import defaultdict
import torch
from torchrl.collectors import Collector
from torchrl.data.replay_buffers import ReplayBuffer
from torchrl.data.replay_buffers.samplers import SamplerWithoutReplacement
from torchrl.data.replay_buffers.storages import LazyTensorStorage
from torchrl.envs.libs.gym import GymWrapper
from torchrl.objectives import ClipPPOLoss
from torchrl.objectives.value import GAE
from tqdm import tqdm
from agent.policy import build_models
from config import (CLIP_EPSILON, ENTROPY_COEFF, FRAMES_PER_BATCH, GAE_LAMBDA, GAMMA, HIDDEN_SIZE, LEARNING_RATE, MAX_GRAD_NORM, MINI_BATCH_SIZE, PPO_EPOCHS, TOTAL_FRAMES, DEVICE, CHECKPOINT_DIR, OUTPUT_DIR,)
# That's gross to look at

def train(gym_env):
    torch.manual_seed(7)
    DEVICE.type  # Make the selected execution device explicit

    env = GymWrapper(gym_env, device=DEVICE)
    actor, critic = build_models(env, HIDDEN_SIZE, DEVICE)

    # Initialise model parameters and check that the wrapped environment runs
    sample = env.reset()
    actor(sample.clone())
    critic(sample.clone())

    actor.eval()
    critic.eval()

    collector = Collector(
        env,
        actor,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=TOTAL_FRAMES,
        split_trajs=False,
        device=DEVICE,
        auto_register_policy_transforms=True,
    )

    replay_buffer = ReplayBuffer(
        storage=LazyTensorStorage(max_size=FRAMES_PER_BATCH),
        sampler=SamplerWithoutReplacement(),
    )

    advantage_module = GAE(
        gamma=GAMMA,
        lmbda=GAE_LAMBDA,
        value_network=critic,
        average_gae=True,
    )

    loss_module = ClipPPOLoss(
        actor_network=actor,
        critic_network=critic,
        clip_epsilon=CLIP_EPSILON,
        entropy_bonus=True,
        entropy_coeff=ENTROPY_COEFF,
        critic_coeff=1.0,
        loss_critic_type="smooth_l1",
    )

    optimizer = torch.optim.Adam(loss_module.parameters(), lr=LEARNING_RATE)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logs = defaultdict(list)
    progress = tqdm(total=TOTAL_FRAMES, desc="PPO training")

    for batch_index, data in enumerate(collector):
        for _ in range(PPO_EPOCHS):
            advantage_module(data)
            replay_buffer.empty()
            replay_buffer.extend(data.reshape(-1).cpu())

            for _ in range(FRAMES_PER_BATCH // MINI_BATCH_SIZE):
                minibatch = replay_buffer.sample(MINI_BATCH_SIZE).to(DEVICE)
                losses = loss_module(minibatch)
                total_loss = (
                    losses["loss_objective"]
                    + losses["loss_critic"]
                    + losses["loss_entropy"]
                )

                optimizer.zero_grad(set_to_none=True)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    loss_module.parameters(), MAX_GRAD_NORM
                )
                optimizer.step()

        mean_reward = data["next", "reward"].mean().item()
        logs["mean_reward"].append(mean_reward)
        progress.update(data.numel())
        progress.set_postfix(mean_batch_reward=f"{mean_reward:.3f}")

        if (batch_index + 1) % 10 == 0:
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "batch": batch_index + 1,
                },
                CHECKPOINT_DIR / "ppo_latest.pt",
            )

    progress.close()
    torch.save(
        {"actor": actor.state_dict(), "critic": critic.state_dict()},
        CHECKPOINT_DIR / "ppo_final.pt",
    )
    collector.shutdown()
    env.close()

    return logs
