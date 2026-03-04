from abc import ABC, abstractmethod
from typing import Optional
import gym
import numpy as np
from stable_baselines3.common.logger import Logger

class GoalSampler(ABC):
    """Base class for goal samplers
    
    Parameters
    ----------
    env : gym.Env
        Environment to sample goals from
    name : str
        Short identifier for goal sampling algorithm
    logger : Logger
        Logger object
    """
    def __init__(self, env: gym.Env, name: str, logger: Logger, **kwargs):
        self.env = env
        self.logger = logger
        self.name = name

        del kwargs
    
    @abstractmethod
    def sample(self) -> np.ndarray:
        '''Sample a goal according to a curriculum algorithm'''
    
    @abstractmethod
    def learn(self, agent_info: Optional[object], agent_info_history: Optional[object]):
        '''Learning procedure for curriculum algorithm'''