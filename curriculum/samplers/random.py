import gym
import numpy as np
from .base import GoalSampler
from stable_baselines3.common.logger import Logger

class RandomGoalSampler(GoalSampler):
    '''Simple baseline for goal sampling. This sampler proposes goals sampled uniformly over a given goal space.

    Parameters
    ----------
    c.f GoalSampler

    Methods
    -------
    sample()
        Return a random location in the goal space

    learn()
        Does no learning since sampling is uniformly random
    '''
    def __init__(self, env: gym.Env, name: str, logger: Logger, **kwargs) -> None:
        super().__init__(env, name, logger, **kwargs)

        print('Using random sampler')

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        goal = self.env.goal_space.sample()[0]
        init_obs = self.env.reset(goal=goal)
        # first observation has initial position as achieved goal
        return init_obs['achieved_goal'], goal

    def learn(self, agent_info, history) -> None:
        pass
