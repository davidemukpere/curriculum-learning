# adapted from CleanRL DDPG found here: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ddpg_continuous_action.py

from .base import Agent
import numpy as np
import gym
from pprint import pprint

import time


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.utils import polyak_update

# ALGO LOGIC: initialize agent here:
from ..utils import QNetwork


class Actor(nn.Module):
    def __init__(self, env):
        super().__init__()
        self.fc1 = nn.Linear(np.array(env.observation_space.shape).prod(), 400)
        self.fc2 = nn.Linear(400, 300)
        self.fc_mu = nn.Linear(300, np.prod(env.action_space.shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc_mu(x))


class DDPGAgent(Agent):
    '''Class for DDPG from cleanrl to fit into Agent interface'''
    def __init__(
        self,
        env: gym.Env,
        writer: object,
        args: object,
        verbose: bool = True,
    ) -> None:
        super().__init__(env)
        self.verbose = verbose
        self.num_episodes = 0
        self.writer = writer
        self._init_model(args)


    def _init_model(self, args: object):
        '''Do model initialization based on args'''
        self.device = args.device
        self.max_action = float(self.env.action_space.high[0])
        self.actor = Actor(self.env).to(self.device)
        self.exploration_noise = args.exploration_noise
        input_size = np.array(self.env.observation_space.shape).prod() + np.prod(self.env.action_space.shape)
        self.qf1 = QNetwork(input_size).to(self.device)
        self.qf1_target = QNetwork(input_size).to(self.device)
        self.target_actor = Actor(self.env).to(self.device)
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.qf1_target.load_state_dict(self.qf1.state_dict())

        self.q_optimizer = optim.Adam(list(self.qf1.parameters()), lr=args.learning_rate)
        self.actor_optimizer = optim.Adam(list(self.actor.parameters()), lr=args.learning_rate)

        self.env.observation_space.dtype = np.float32
        self.rb = ReplayBuffer(args.buffer_size, self.env.observation_space, self.env.action_space, device=self.device)
        self.batch_size = args.batch_size
        self.gamma = args.gamma
        self.tau = args.tau
        self.policy_frequency = args.policy_frequency
        self.start_time = time.time()
        self.learning_starts = args.learning_starts
        self.gradient_steps = args.gradient_steps
        self._n_updates = 0
        
    def predict(self, obs: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return self.actor(torch.Tensor(obs)).cpu().numpy()

    def learn(self, goal: np.ndarray) -> ReplayBuffer:
        obs = self.env.reset(goal=goal)
        done = False
        ep_return = 0
        ep_steps = 0

        while not done:
            if self.num_episodes < self.learning_starts:
                actions = np.array([self.env.action_space.sample()])
            else:
                actions = self.actor(torch.Tensor(obs).to(self.device))
                actions = np.array(
                    [
                        (
                            actions.tolist()[0]
                            + np.random.normal(0, self.max_action * self.exploration_noise, size=self.env.action_space.shape[0])
                        ).clip(self.env.action_space.low, self.env.action_space.high)
                    ]
                )

            next_obs, reward, done, info = self.env.step(actions[0])
            ep_return += reward
            ep_steps += 1
            
            # SB3 buffer expects vectorized env (list of obs); wrap in lists
            self.rb.add([obs], [next_obs], actions, [reward], [done], [info]) 

            obs = next_obs
        
        self.num_episodes += 1

        if self.num_episodes > self.learning_starts:
            self.train()

        self.writer.add_scalar("charts/episodic_return", ep_return, self.num_episodes)
        self.writer.add_scalar("charts/episodic_length", ep_steps, self.num_episodes)
        
        return self.rb 

    def train(self) -> None:
        for _ in range(self.gradient_steps):
            self._n_updates += 1
            
            data = self.rb.sample(self.batch_size)

            with torch.no_grad():
                next_state_actions = (self.target_actor(data.next_observations)).clamp(
                    self.env.action_space.low[0], self.env.action_space.high[0]
                )
                qf1_next_target = self.qf1_target(data.next_observations, next_state_actions)
                next_q_value = data.rewards.flatten() + (1 - data.dones.flatten()) * self.gamma * (qf1_next_target).view(-1)

            qf1_a_values = self.qf1(data.observations, data.actions).view(-1)
            qf1_loss = F.mse_loss(qf1_a_values, next_q_value)

            self.q_optimizer.zero_grad()
            qf1_loss.backward()
            self.q_optimizer.step()

            if self._n_updates % self.policy_frequency == 0:
                actor_loss = -self.qf1(data.observations, self.actor(data.observations)).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()

                # update the target network
                polyak_update(self.qf1.parameters(), self.qf1_target.parameters(), self.tau)
                polyak_update(self.actor.parameters(), self.target_actor.parameters(), self.tau)

            if self._n_updates % self.gradient_steps == 0:
                self.writer.add_scalar("losses/qf1_loss", qf1_loss.item(), self.num_episodes)
                self.writer.add_scalar("losses/actor_loss", actor_loss.item(), self.num_episodes)
                self.writer.add_scalar("losses/qf1_values", qf1_a_values.mean().item(), self.num_episodes)
    