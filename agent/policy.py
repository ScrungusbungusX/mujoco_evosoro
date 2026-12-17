import torch.nn as nn
from tensordict.nn import TensorDictModule
from torchrl.modules import ProbabilisticActor, ValueOperator
from torch.distributions import Categorical

# Actor performs task, critic tries to predict rewards from result
# If the actor outperforms what the critic predicted then the AI must have improved
def build_models(env, hidden_size, device):
    obs_size = env.observation_spec["observation"].shape[-1]
    action_count = env.action_spec.space.n

    actor_network = nn.Sequential(
        nn.Linear(obs_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, action_count),
    ).to(device)

    actor_module = TensorDictModule(
        actor_network,
        in_keys=["observation"],
        out_keys=["logits"],
    )

    actor = ProbabilisticActor(
        module=actor_module,
        spec=env.action_spec,
        in_keys=["logits"],
        distribution_class=Categorical,
        return_log_prob=True,
    )

    critic_network = nn.Sequential(
        nn.Linear(obs_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, 1),
    ).to(device)

    critic = ValueOperator(
        module=critic_network,
        in_keys=["observation"],
    )

    return actor, critic
