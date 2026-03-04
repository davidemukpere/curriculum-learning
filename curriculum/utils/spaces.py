import numpy as np
import gym

Bounds = tuple[np.ndarray, np.ndarray, float]

def get_goal_space_bounds(env: gym.Env) -> Bounds:
    match env.name:
        case 'reach':
            return env.task.goal_low_range, env.task.goal_high_range, env.task.object_radius / 2
        case 'push':
            return env.task.obj_goal_low_range, env.task.obj_goal_high_range, env.task.object_size / 2
        case 'pick_and_place':
            return env.task.goal_low_range, env.task.goal_high_range, env.task.object_size / 2
        case 'slide':
            return env.task.goal_low_range, env.task.goal_high_range, env.task.object_size / 4
        case _:
            raise NotImplementedError(f'Goal space for env {env.name} has not been implemented yet')

class GoalSpace:
    """Definition of a goal space for curriculum sampling.

    Parameters
    ----------
    env : gym.Env
    """
    def __init__(self, env: gym.Env) -> None:
        self.low, self.high, self.z_offset = get_goal_space_bounds(env)
        self.task = env.name

    def sample(self, n: int = 1) -> np.ndarray:
        '''Return n random samples from [self.low, self.high]'''
        goal = np.random.uniform(self.low, self.high, (n, len(self.low)))
        
        if self.task == 'pick_and_place':
            if np.random.rand() < 0.3: # condition copied from internal goal sampling strategy in Panda Gym
                goal[:, 2] = 0.0
        
        goal += np.array([0.0, 0.0, self.z_offset], dtype=np.float32)

        
        return goal

    def contains(self, point: np.ndarray) -> bool:
        """Check (x, y) within bounds; z is ignored."""
        assert point.shape == self.low.shape, f"Point should have same shape as goal space, {point.shape} != {self.low.shape}"
        return (
            (self.low[0] <= point[0] <= self.high[0]) and
            (self.low[1] <= point[1] <= self.high[1])
        )