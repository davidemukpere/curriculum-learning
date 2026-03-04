from .base import GoalSampler
import numpy as np
import gym
from stable_baselines3.common.logger import Logger
from typing import Optional

class IncreasingDistanceGoalSampler(GoalSampler):
    """Simple increasing distance sampling baseline

    Parameters
    ----------
    c.f. GoalSampler

    Methods
    -------
    sample()
        Performs sampling of start -> goal distances proportional to training episode
    """
    def __init__(self, env: gym.Env, name: str, logger: Logger, args: object, **kwargs) -> None:
        super().__init__(env, name, logger, **kwargs)
        
        self._episode_num = 0
        # start training at 1cm beyond distance threshold
        self._min_distance = self.env.task.distance_threshold + 0.01
        self._max_distance = np.linalg.norm(self.env.goal_space.high - self.env.goal_space.low)
        self._current_distance = self._min_distance
        # ensure training on max distance after 80% of episodes
        self._max_distance_training_start = int(0.8 * args.n_episodes)
        self._max_retries = 100

        self._sample_start_location = self._sample_start_location3d if env.name == 'pick_and_place' else self._sample_start_location2d
        print(f'Using {name} sampler (min dist: {self._min_distance:.3f}, max: {self._max_distance:.3f}, max at ep {self._max_distance_training_start})')

    def _is_valid_position(self, point: np.ndarray) -> bool:
        return self.env.goal_space.contains(point)
    
    def _update_distance(self) -> None:
        '''Update current training distance based on training progress i.e. n_episodes'''
        self._current_distance = self._min_distance + (
            (self._max_distance - self._min_distance) * (self._episode_num / self._max_distance_training_start)
            ) if self._episode_num < self._max_distance_training_start else self._max_distance

    def _sample_start_location2d(self, goal: np.ndarray, distance: Optional[float] = None) -> np.ndarray:
        if not distance:
            distance = self._current_distance
        theta = np.random.uniform(0, 2 * np.pi)
        start = (
            goal +
            np.array([distance * np.cos(theta), distance * np.sin(theta), 0.0])
        )

        return start

    def _sample_start_location3d(self, goal: np.ndarray) -> np.ndarray:
        goal_height = goal[2]

        if goal_height == self.env.goal_space.z_offset:
            return self._sample_start_location2d(goal)

        # Goal above table: three cases for (x, y, z=0) start positions at current distance.
        if self._current_distance < goal_height:
            return np.array([-np.inf] * 3)
        if self._current_distance == (goal_height - self.env.goal_space.z_offset):
            return np.array([goal[0], goal[1], self.env.goal_space.z_offset])
        center = np.array([goal[0], goal[1], self.env.goal_space.z_offset])
        radius = np.sqrt((self._current_distance ** 2) - (goal_height ** 2))
        return self._sample_start_location2d(center, radius)

    def _get_start_goal_locations(self) -> np.ndarray:
        '''Compute valid start location at self._current_distance from goal'''
        goal = self.env.goal_space.sample()[0]
        start = self._sample_start_location(goal)
        is_valid = self._is_valid_position(start)

        retries = 0
        while not is_valid and retries < self._max_retries:
            retries += 1
            goal = self.env.goal_space.sample()[0]
            start = self._sample_start_location(goal)
            is_valid = self._is_valid_position(start)

        if is_valid:
            return start, goal
        start = self.env.reset(goal=goal)['achieved_goal']
        return start, goal

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        start, goal = self._get_start_goal_locations()
        self._episode_num += 1
        return start, goal

    def learn(self, info, history) -> None:
        self._update_distance()
