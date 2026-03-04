import math

from curriculum.agents.base import Agent
from ..base import GoalSampler
from ...utils import QNetwork
import torch
import torch.nn.functional as F
import numpy as np
import gym
from stable_baselines3.common.utils import polyak_update
from torch.utils.tensorboard import SummaryWriter

class ValueDisagreementGoalSampler(GoalSampler):
    """Base VDS: Automatic Curriculum through Value Disagreement.

    Uses a flat observation space and a standard (non-HER) replay buffer.
    sample() returns only the chosen goal; the env is reset once per candidate
    goal to evaluate the ensemble. Use this for simple goal-conditioned envs
    with vector observations.

    Parameters
    ----------
    agent : Agent
        Agent being trained according to a curriculum. Needed for action prediction during sampling
    args : Namespace object
        Containing parameters to be used for the algorithm prefixed with vds_
    rest
        c.f. GoalSampler

    Methods
    -------
    sample()
        Performs sampling according to the VDS algorithm; returns chosen goal.
    learn(agent_info)
        Updates value ensemble using agent information (i.e. replay buffer)
    """
    def __init__(self, env: gym.Env, name: str, writer: SummaryWriter, agent: Agent, args: object, **kwargs) -> None:
        super().__init__(env, name, writer, **kwargs)
        self.agent = agent
        self.writer = writer
        self.ensemble_size = args.vds_ensemble_size
        self.n_samples = args.vds_n_samples
        self.batch_size = args.vds_batch_size
        self.buffer_sample_size = self.batch_size * self.ensemble_size
        self.gamma = args.vds_gamma
        self.gradient_steps = args.vds_gradient_steps
        self.lr = args.vds_learning_rate
        self.tau = args.vds_tau
        self._init_ensemble()

        print('Using VDS sampler')

    def _init_ensemble(self) -> None:
        input_size = np.array(self.env.observation_space.shape).prod() + np.prod(self.env.action_space.shape)
        self.qs = tuple(QNetwork(input_size) for _ in range(self.ensemble_size))
        self.q_targets = tuple(QNetwork(input_size) for _ in range(self.ensemble_size))

        for i, target in enumerate(self.q_targets):
            target.load_state_dict(self.qs[i].state_dict())

        self.optimizers = [
            torch.optim.Adam(self.qs[i].parameters(), lr=self.lr) for i in range(self.ensemble_size)
        ]

    def sample(self) -> None:
        #1. sample self.n_samples goals uniformly from goal space
        goals = self.env.goal_space.sample(self.n_samples)

        #2. compute q_values for goals based on current policy
        q_values = np.zeros((self.n_samples, self.ensemble_size), dtype=np.float32)
        for i, goal in enumerate(goals):
            init_obs = self.env.reset(goal=goal).reshape(1, -1)
            init_action = self.agent.predict(init_obs).reshape(1, -1)
            q_values[i, :] = [
                self.qs[j](torch.Tensor(init_obs), torch.Tensor(init_action)).item()
                for j in range(self.ensemble_size)
            ]

        #3. compute sampling distribution based on normalized stds
        # later allow for defining various functions of stds as described in paper
        stds = np.std(q_values, axis=1)
        dist = stds / np.sum(stds)
        assert math.isclose(np.sum(dist), 1.0, rel_tol=1e-6), "The distribution induced must be valid i.e. sum to 1"
        #4. sample a goal from goals weighted by probabilities from normalized stds
        index = np.random.choice(len(goals), p=dist)
        goal = goals[index]
        return goal

        # note: I think here is where we can update the method to combat catastrophic forgetting
        # e.g. by noting which previously sampled goals have decreased performance

    def learn(self, replay_buffer) -> None:
        if replay_buffer.size() >= self.buffer_sample_size:
            for step in range(self.gradient_steps):
                data = replay_buffer.sample(self.batch_size * self.ensemble_size)

                for i in range(self.ensemble_size):
                    start = i * self.batch_size
                    stop = start + self.batch_size
                    
                    with torch.no_grad():
                        next_actions = torch.Tensor(self.agent.predict(data.next_observations[start:stop].cpu().numpy()))
                        next_qs = self.q_targets[i](data.next_observations[start:stop], next_actions)
                        target_qs = data.rewards[start:stop].flatten() + (1 - data.dones[start:stop]).flatten() * self.gamma * next_qs.flatten()

                    current_qs = self.qs[i](data.observations[start:stop], data.actions[start:stop]).flatten()
                    loss = F.mse_loss(current_qs, target_qs)
                    if (step + 1) % self.gradient_steps == 0:
                        self.writer.add_scalar(f'vds_ensemble_loss/Q_{i}', loss.item(), self.agent.num_episodes * 50)

                    self.optimizers[i].zero_grad()
                    loss.backward()
                    self.optimizers[i].step()

                    self._update_targets(i)
    
    def _update_targets(self, index) -> None:
        polyak_update(self.qs[index].parameters(), self.q_targets[index].parameters(), self.tau)
