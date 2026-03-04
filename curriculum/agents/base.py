from abc import ABC, abstractmethod
import numpy as np
import gym

class Agent(ABC):
    '''Abstract base class for defining all algorithms to be used during curriculum learning.

    The concrete implementation of this interface is intended to be used for both wrapping
    algorithms from external libraries (e.g stable-baselines3) and for algorithms that are
    reimplemented from scratch
    '''
    def __init__(self, env: gym.Env) -> None:
        self.env = env

    @abstractmethod
    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return action for the given observation."""

    @abstractmethod
    def learn(self, goal: np.ndarray) -> object:
        '''run algorithm for an episode attempting to reach goal'''