import math, random
import time
from pprint import pprint
from typing import Tuple

from stable_baselines3 import HerReplayBuffer

from curriculum.agents.base import Agent
from ..base import GoalSampler

import torch
import gpytorch

import numpy as np
import gym

from stable_baselines3.common.type_aliases import ReplayBufferSamples, DictReplayBufferSamples
from stable_baselines3.common.logger import Logger



class ExactGPModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExactGPModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class GPRGoalSampler(GoalSampler):
    '''Goal sampling with Gaussian Process Regression over expected gain.

    Parameters
    ----------
    c.f GoalSampler

    Methods
    -------
    sample()
        Return a GP sampled location in the goal space

    learn()
        Update the GP based on the history of goal and successes
    '''
    def __init__(self, env: gym.Env, name: str, logger: Logger, agent: Agent, args: object, **kwargs) -> None:
        super().__init__(env, name, logger, **kwargs)

        self.n_samples = args.vds_n_samples
        self.buffer_sample_size = args.gpr_buffer_size
        self.device = args.device
        self.training_iter = 100

        self.likelihood = gpytorch.likelihoods.GaussianLikelihood()
        self.model = None
        print('Using GPR sampler')


    def _compute_values(self, goals: np.ndarray, init_pos: np.ndarray) -> np.ndarray:

        assert self.model != None, "GPRSampler: Model not trained yet ..."

        self.model.eval()
        gpr_vals = self.model(torch.Tensor(np.concatenate([goals, np.asarray(init_pos)], axis=1)).to(self.device))

        return gpr_vals


    def sample(self) -> Tuple[np.ndarray, np.ndarray]:

        if self.model == None:
            goal = self.env.goal_space.sample()[0]
            init_obs = self.env.reset(goal=goal)
            init_pos = init_obs['achieved_goal']
            return init_pos, goal

        ## Sample
        # * starting-point
        # * goal-point
        goals = self.env.goal_space.sample(self.n_samples)
        init_positions = [None] * self.n_samples
        for i, goal in enumerate(goals):
            init_obs = self.env.reset(goal=goal)
            init_positions[i] = init_obs['achieved_goal']  # first observation has initial position as achieved goal

        ## Compute expected value for each goal
        _values = self._compute_values(goals, init_positions)

        stds = _values.variance.detach().cpu().numpy()

        dist = stds / np.sum(stds)
        assert math.isclose(np.sum(dist), 1.0, rel_tol=1e-6), "The distribution induced must be valid i.e. sum to 1"

        index = np.random.choice(len(goals), p=dist)
        start, goal = init_positions[index], goals[index]
        return start, goal


    def learn(self, replay_buffer, history, debug=False) -> None:

        # sample data from replay buffer
        orig_data = random.choices(history, k=min([len(history), self.buffer_sample_size]))
        train_x = torch.Tensor(np.asarray([np.concatenate(orig_data_item[0:2]) for orig_data_item in orig_data])).to(self.device)
        train_y = torch.Tensor([orig_data_item[2] for orig_data_item in orig_data]).to(self.device)

        self.model = ExactGPModel(train_x, train_y.squeeze(), self.likelihood).to(self.device)
        self.model.train()
        self.likelihood.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.1)
        mll = gpytorch.mlls.ExactMarginalLogLikelihood(self.likelihood, self.model)

        for i in range(self.training_iter):
            optimizer.zero_grad()
            output = self.model(train_x)
            loss = -mll(output, train_y.squeeze(0)).mean()
            loss.backward()
            optimizer.step()

            if debug:
                print('Iter %d/%d - Loss: %.3f   lengthscale: %.3f   noise: %.3f' % (
                    i + 1, self.training_iter, loss.item(),
                    self.model.covar_module.base_kernel.lengthscale.item(),
                    self.model.likelihood.noise.item()
                ))

