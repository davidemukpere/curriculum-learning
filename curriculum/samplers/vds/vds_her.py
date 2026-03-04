import math

from stable_baselines3 import HerReplayBuffer

from curriculum.agents.base import Agent
from ..base import GoalSampler
from ...utils import QNetwork
import torch
import torch.nn.functional as F
import numpy as np
import gym
from stable_baselines3.common.utils import polyak_update
from stable_baselines3.common.type_aliases import ReplayBufferSamples, DictReplayBufferSamples
from stable_baselines3.common.logger import Logger

class ValueDisagreementHERGoalSampler(GoalSampler):
    """VDS for envs with Dict observation space and HER replay buffer.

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
        Performs VDS sampling; returns (init_pos, goal) for curriculum reset.
    learn(agent_info)
        Updates value ensemble using HER replay buffer (with target clipping).
    """
    def __init__(self, env: gym.Env, name: str, logger: Logger, agent: Agent, args: object, **kwargs) -> None:
        super().__init__(env, name, logger, **kwargs)
        self.agent = agent
        self.ensemble_size = args.vds_ensemble_size
        self.n_samples = args.vds_n_samples
        self.batch_size = args.vds_batch_size
        self.buffer_sample_size = self.batch_size * self.ensemble_size
        self.gamma = args.vds_gamma
        self.gradient_steps = args.vds_gradient_steps
        self.lr = args.vds_learning_rate
        self.tau = args.vds_tau
        self.clip_return = 1 / (1 - self.gamma)
        self.device = args.device
        self._init_ensemble()

        print(f'Using {name} sampler with {self.gradient_steps} grad steps')

    def _init_ensemble(self) -> None:
        input_size = self.env.observation_space['observation'].shape[0] + self.env.observation_space['desired_goal'].shape[0] + np.prod(self.env.action_space.shape)
        self.qs = tuple(QNetwork(input_size).to(self.device) for _ in range(self.ensemble_size))
        self.q_targets = tuple(QNetwork(input_size).to(self.device) for _ in range(self.ensemble_size))

        print(f'Ensemble Q function shape: {self.qs[0]}\n')

        for i, target in enumerate(self.q_targets):
            target.load_state_dict(self.qs[i].state_dict())

        self.optimizers = [
            torch.optim.Adam(self.qs[i].parameters(), lr=self.lr) for i in range(self.ensemble_size)
        ]
    
    def _compute_values_with_agent_critics(self, goals: np.ndarray) -> np.ndarray:
        """Estimate Q-values using the SB3 agent's critics (alternative to internal ensemble)."""
        init_pos = [None] * self.n_samples
        vec_obs_dict = {k: [None] * self.n_samples for k in ['observation', 'achieved_goal', 'desired_goal']}

        for i, goal in enumerate(goals):
            init_obs = self.env.reset(goal=goal)
            init_pos[i] = init_obs['achieved_goal']
            vec_obs_dict['observation'][i] = init_obs['observation']
            vec_obs_dict['achieved_goal'][i] = init_obs['achieved_goal']
            vec_obs_dict['desired_goal'][i] = init_obs['desired_goal']

        with torch.no_grad():
            init_actions = torch.tensor(self.agent.predict(vec_obs_dict)).to(self.device)
            init_observations = {k: torch.from_numpy(np.array(v)).to(self.device) for k, v in vec_obs_dict.items()}
            raw_q_vals = torch.cat(self.agent.model.critic(init_observations, init_actions), dim=1)
            q_vals, _ = torch.min(raw_q_vals, dim=1)
        return q_vals.cpu().numpy(), init_pos
    
    def _compute_values(self, goals: np.ndarray) -> np.ndarray:
        init_pos = [None] * self.n_samples
        init_obs_goal = [None] * self.n_samples
        vec_obs_dict = {k: [None] * self.n_samples for k in ['observation', 'achieved_goal', 'desired_goal']}

        for i, goal in enumerate(goals):
            init_obs = self.env.reset(goal=goal)
            init_pos[i] = init_obs['achieved_goal']
            vec_obs_dict['observation'][i] = init_obs['observation']
            vec_obs_dict['achieved_goal'][i] = init_obs['achieved_goal']
            vec_obs_dict['desired_goal'][i] = init_obs['desired_goal']
            init_obs_goal[i] = np.concatenate([init_obs['observation'], init_obs['desired_goal']], dtype=np.float32)

        with torch.no_grad():
            init_actions = torch.tensor(self.agent.predict(vec_obs_dict)).to(self.device)
            init_observations = torch.tensor(np.array(init_obs_goal)).to(self.device)
            q_vals = np.array([
                q(init_observations, init_actions).squeeze(1).cpu().numpy() for q in self.qs
            ])
            q_vals = q_vals.T
        return q_vals, init_pos

    def sample_median(self) -> tuple[np.ndarray, np.ndarray]:
        """Alternative: select task with median Q-value (uses agent critics)."""
        goals = self.env.goal_space.sample(self.n_samples)
        q_values, init_positions = self._compute_values_with_agent_critics(goals)
        index = np.argsort(q_values)[len(q_values) // 2]
        start, goal = init_positions[index], goals[index]
        return start, goal

    def sample(self) -> tuple[np.ndarray, np.ndarray]:

        #1. sample self.n_samples goals uniformly from goal space
        goals = self.env.goal_space.sample(self.n_samples)
                          
        #2. compute q_values for goals based on current policy
        q_values, init_positions = self._compute_values(goals)
        
        #3. compute sampling distribution based on normalized stds
        stds = np.std(q_values, axis=1)
        dist = stds / np.sum(stds)
        assert math.isclose(np.sum(dist), 1.0, rel_tol=1e-6), "The distribution induced must be valid i.e. sum to 1"
        
        #4. sample a goal from goals weighted by probabilities from normalized stds
        index = np.random.choice(len(goals), p=dist)
        start, goal = init_positions[index], goals[index]
        return start, goal

    def learn(self, replay_buffer, history) -> None:
        for step in range(self.gradient_steps):
            orig_data = replay_buffer.sample(self.batch_size * self.ensemble_size)

            data = ReplayBufferSamples(
                observations=torch.cat([
                    orig_data.observations['observation'], orig_data.observations['desired_goal']] , 1).to(self.device),
                actions=orig_data.actions.to(self.device),
                next_observations=torch.cat([
                    orig_data.next_observations['observation'], orig_data.next_observations['desired_goal']], 1).to(self.device),
                rewards=orig_data.rewards.to(self.device),
                dones=orig_data.dones.to(self.device)
            )
            observations = {k: v.cpu().numpy() for k, v in orig_data.observations.items()}

            with torch.no_grad():
                all_next_actions = self.agent.predict(observations)

            for i in range(self.ensemble_size):
                start = i * self.batch_size
                stop = start + self.batch_size
                with torch.no_grad():
                    next_actions = torch.tensor(all_next_actions[start:stop]).to(self.device)
                    next_qs = self.q_targets[i](data.next_observations[start:stop], next_actions)
                    target_qs = data.rewards[start:stop].flatten() + (1 - data.dones[start:stop]).flatten() * self.gamma * next_qs.flatten()
                    # clip the q value (trick copied from pytorch HER)
                    # to avoid exploding loss in some of the critics disappear
                    target_qs = torch.clamp(target_qs, -self.clip_return, 0)

                current_qs = self.qs[i](data.observations[start:stop], data.actions[start:stop]).flatten()
                loss = F.mse_loss(current_qs, target_qs)
                if (step + 1) % self.gradient_steps == 0:
                    self.logger.record(f'vds_ensemble_loss/Q_{i}', loss.item())
                self.optimizers[i].zero_grad()
                loss.backward()
                self.optimizers[i].step()

        self._update_targets()
    
    def _update_targets(self) -> None:
        for index in range(self.ensemble_size):
            polyak_update(self.qs[index].parameters(), self.q_targets[index].parameters(), self.tau)
