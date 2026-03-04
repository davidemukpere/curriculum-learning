from curriculum.samplers.base import GoalSampler
import gym
import copy
import numpy as np
from .spaces import GoalSpace
from typing import Optional


StepTuple = tuple[np.ndarray, np.float32, bool, dict]

class CurriculumFlattenEnvWrapper(gym.Wrapper):
    """Simple wrapper to adapt environment for curriculum learning

    Useful when using a custom RL algorithm that takes observations as vectors not dicts

    Parameters
    ----------
    env : gym.Env
    name : str, optional
    train_mode : bool, optional
        Used to distinguish if environment is in training mode. Practically for instantiating a goal space needed for curriculum approach
    """
    def __init__(self, env: gym.Env, name: Optional[str] = '', train_mode: Optional[bool] = False) -> None:
        super().__init__(env)
        self.observation_space = gym.spaces.utils.flatten_space(copy.deepcopy(env.observation_space))
        self.name = name.lower()
        if train_mode:
            self.goal_space = GoalSpace(self)
    
    def _format_observation(self, obs: dict) -> np.ndarray:
        return gym.spaces.utils.flatten(self.env.observation_space, obs)

    def reset(self, goal: np.ndarray = None, **kwargs) -> np.ndarray:
        obs = self.env.reset(goal=goal, **kwargs)
        return self._format_observation(obs)

    def step(self, action: np.ndarray) -> StepTuple:
        # maybe do some action checking here
        obs, reward, done, info = self.env.step(action)
        obs = self._format_observation(obs)

        return obs, reward, done, info


class CurriculumEnvWrapper(gym.Wrapper):
    """Simple wrapper to adapt environment for curriculum learning

    Parameters
    ----------
    env : gym.Env
    name : str, optional
    train_mode : bool, optional
        Used to distinguish if environment is in training mode. Practically for instantiating a goal space needed for curriculum approach
    """
    def __init__(self, env: gym.Env, name: Optional[str] = '', train_mode: Optional[bool] = False) -> None:
        super().__init__(env)
        self.name = name.lower()
        if train_mode:
            self.goal_space = GoalSpace(self)


class CurriculumFetchWrapper(gym.Wrapper):
    """Wrapper for gym robotics Fetch envs: goal sampling in reset so all goals use the same
    initial observation (Fetch has no interface to set start position). Used to run VDS on
    the original Fetch environments from the paper.
    """
    def __init__(self, env: gym.Env, name: Optional[str] = '') -> None:
        super().__init__(env)
        self.name = name.lower()
        self._sampler = None

    def reset(self, **kwargs) -> np.ndarray:
        del kwargs

        obs = self.env.reset()
        if self._sampler:
            goal = self._sampler.sample(obs)
            self.unwrapped.goal = goal
            obs['desired_goal'] = goal  # must set so first step is conditioned on same goal

        return obs

    def update_goal_sampler(self, replay: object):
        """Handle goal sampler update."""
        self._sampler.learn(replay)

    @property
    def sampler(self):
        """Goal sampler attached to this env."""
        return self._sampler

    @sampler.setter
    def sampler(self, goal_sampler: GoalSampler):
        self._sampler = goal_sampler