import gym
from .samplers import GoalSampler
from .agents import Agent
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from stable_baselines3.common.logger import Logger, Figure
import numpy as np
from typing import Optional

class Trainer:
    '''Class handling orchestration for curriculum learning.

    The overall approach is assumed to involve two entities interacting
    1. A goal sampler selecting goals according to some algorithm
    2. An agent being trained on goals proposed by the sampler

    Parameters
    ----------
    agent : Agent
        A RL algorithm
    goal : GoalSampler
        A curriculum learning algorithm for sampling goals
    n_episodes: int
        Number of episodes to run curriculum training
    logger: Logger
        Logger object
    '''
    def __init__(
        self,
        agent: Agent,
        goal_sampler: GoalSampler,
        n_episodes: int,
        logger: Logger,
        log_path: str,
        n_eval_episodes: int,
        eval_env: gym.Env,
        workspace_size: float,
        seed: Optional[int] = None,
        goalsampler_update_period: int = 1,
        env_class: str = 'panda'
    ) -> None:
        self.agent = agent
        self.goal_sampler = goal_sampler
        self.n_episodes = n_episodes
        self.logger = logger
        self.log_path = log_path
        self.n_eval_episodes = n_eval_episodes
        self.eval_env = eval_env
        self.workspace_size = workspace_size
        self.seed = seed
        self.goalsampler_update_period = goalsampler_update_period

        # choose train function based on Fetch vs PandaGym envs
        self.train = self.train_panda if env_class == 'panda' else self.train_fetch

    def train_panda(self) -> None:
        """Launch training of a curriculum algorithm."""
        eval_freq = 80
        history = [None] * self.n_episodes
        failed_heights = []
        min_success_to_save = 0.3

        for episode in tqdm(range(self.n_episodes), desc='Training...'):
            start, goal = self.goal_sampler.sample()
            self.log_task(start, goal)

            replay, reward = self.agent.learn(goal=goal, init_pos=start)
            history[episode] = (start, goal, reward)

            if episode > 0 and (episode % self.goalsampler_update_period) == 0:
                self.goal_sampler.learn(replay, history[:episode])

            if (episode + 1) % eval_freq == 0:
                mean, success_rate = self.evaluate(failed_heights)
                self.logger.record('eval/ep_rew_mean', mean)
                self.logger.record('eval/success_rate', success_rate)
                self.logger.record('eval/failed_height', failed_heights[-1])

                if success_rate >= min_success_to_save:
                    self.agent.model.save(f'{self.log_path}/model_{success_rate}')
                    min_success_to_save = min(min_success_to_save + 0.15, 1.0)

        self.save_history(np.array(history, dtype=object))
        np.save(f'{self.log_path}/failed_heights', np.array(failed_heights))
        self.agent.model.save(f'{self.log_path}/trained_model')

    def train_fetch(self) -> None:
        """Launch training of a curriculum algorithm."""
        eval_freq = 20
        failed_heights = []
        for episode in tqdm(range(self.n_episodes), desc='Training...'):
            replay, reward = self.agent.learn()
            if self.goal_sampler and episode > 0 and (episode % self.goalsampler_update_period) == 0:
                self.goal_sampler.learn(replay)

            if (episode + 1) % eval_freq == 0:
                mean, success_rate = self.evaluate(failed_heights)
                self.logger.record('eval/ep_rew_mean', mean)
                self.logger.record('eval/success_rate', success_rate)

        self.agent.model.save(f'{self.log_path}/trained_model')

    def log_task(self, start: np.ndarray, goal: np.ndarray):
        self.logger.record('start_goal_distance', np.linalg.norm(start - goal))
        figure = plt.figure()
        ax = figure.add_subplot()
        low = self.goal_sampler.env.goal_space.low
        ax.add_patch(Rectangle(
                        (low[0], low[1]),
                        self.workspace_size, self.workspace_size,
                        linewidth=1, edgecolor='r', facecolor='none')
                    )

        x_vals = [start[0], goal[0]]
        y_vals = [start[1], goal[1]]

        ax.plot(x_vals, y_vals, color='k')
        ax.scatter(start[0], start[1], marker='o', color='k')
        ax.scatter(goal[0], goal[1], marker='X', color='k')
        self.logger.record("task_illustration", Figure(figure, close=True))
        plt.close()
    
    def evaluate(self, failed_heights: list = []) -> tuple[float, float, list]:
        ep_returns = np.zeros(self.n_eval_episodes)
        successes = 0
        
        for ep in range(self.n_eval_episodes):
            done = False
            obs = self.eval_env.reset()
            ag = obs['achieved_goal']
            dg = obs['desired_goal']
            ep_return = 0

            while not done:
                action = self.agent.predict(obs, deterministic=True)
                obs, reward, done, info = self.eval_env.step(action)
                ep_return += reward
            
            ep_returns[ep] = ep_return
            if -50 < ep_return:
                successes += 1
            else:
                failed_heights.append(abs(ag[-1] - dg[-1]))
        
        return np.mean(ep_returns), successes / self.n_eval_episodes

    def save_history(self, history: np.ndarray):
        np.save(f'{self.log_path}/history', history)

    def load_history(self):
        return np.load(f'{self.log_path}/history.npy', allow_pickle=True)