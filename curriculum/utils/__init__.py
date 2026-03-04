from .wrappers import CurriculumEnvWrapper, CurriculumFlattenEnvWrapper, CurriculumFetchWrapper
from .networks import QNetwork
from .spaces import GoalSpace
import torch.nn as nn
import gym
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

def freeze_network(net: nn.Module) -> None:
    for p in net.parameters():
        p.requires_grad = False

def unfreeze_network(net: nn.Module) -> None:
    for p in net.parameters():
        p.requires_grad = True


# feature extractor to get obs||goal from dict observations in Panda Gym
class GoalConditionedExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int):
        super().__init__(observation_space, features_dim)

    def forward(self, observations) -> torch.Tensor:
        return torch.cat([observations['observation'], observations['desired_goal']], dim=1)
