import gym
import numpy as np

from stable_baselines3 import DDPG, TD3, SAC, HerReplayBuffer
from stable_baselines3.common.off_policy_algorithm import OffPolicyAlgorithm
from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.logger import Logger
from typing import Optional

from ..utils import GoalConditionedExtractor
from .base import Agent

Algorithm = OffPolicyAlgorithm | OnPolicyAlgorithm

ALGOS = {
    'ddpg': DDPG,
    'td3': TD3,
    'sac': SAC,
}

class SB3Agent(Agent):
    '''
    Wrapper class to give access to algorithms from stable-baselines3

    Parameters
    ----------
    env - gym environment
    algo - name of algorithm to use
    '''
    def __init__(self, env: gym.Env, args: object, logger: Logger, use_her: bool = True) -> None:
        super().__init__(env)
        self.env = Monitor(env)
        self.learning_rate = args.learning_rate
        self.max_episode_steps = self.env.spec.max_episode_steps
        self.learning_starts = args.learning_starts * self.max_episode_steps
        self.gradient_steps = args.gradient_steps
        self.batch_size = args.batch_size
        self.buffer_size = args.buffer_size
        self.gamma = args.gamma
        self.tau = args.tau
        self.use_her = use_her
        self.device = args.device
        self.model = self._init_model(args.algo, args.seed, [args.hidden_size] * args.n_layers)
        self.model.set_logger(logger)
        self.logger = logger

        print(f'\nUsing SB3 {args.algo.upper()} as RL algorithm')
        print(f'\nReplay buffer is {self.model.replay_buffer} from {self.model.replay_buffer_class}')

        print(f'\nPolicy network shape: {self.model.actor}\n')
        print(f'\nCritic network shape: {self.model.critic}\n')

    def _get_algo_kwargs(self, algo: Algorithm):
        """Get kwargs for model instantiation for an algo."""
        if algo in [DDPG, TD3]:
            return {'gradient_steps': self.gradient_steps}
        
        if algo == SAC:
            return {
                'train_freq': 1,
                'gradient_steps': 1
            }

        return {}

    def _init_model(self, algo_name: str, seed: int, net_arch: list[int]) -> Algorithm:
        if algo_name not in ALGOS:
            raise NotImplementedError(f'{algo_name.upper()} from SB3 hasn\'t been implemented yet')
        
        algo = ALGOS[algo_name]
        algo_kwargs = self._get_algo_kwargs(algo)
        print(f'\nGot kwargs {algo_kwargs}\n')
        policy = 'MultiInputPolicy' if isinstance(self.env.observation_space, gym.spaces.Dict) else 'MlpPolicy'
        
        policy_kwargs = dict(net_arch=net_arch)

        replay_buffer_class, replay_buffer_kwargs = None, None

        if self.use_her:
            replay_buffer_class = HerReplayBuffer
            replay_buffer_kwargs = dict(
                n_sampled_goal=4,
                goal_selection_strategy='future',
                online_sampling=True,
                max_episode_length=self.max_episode_steps,
            )

             # extract GC features obs||goal
            features_dim = self.env.observation_space['observation'].shape[0] + self.env.observation_space['desired_goal'].shape[0]
            features_kwargs = dict(
                features_extractor_class=GoalConditionedExtractor,
                features_extractor_kwargs=dict(features_dim=features_dim),
            )
            policy_kwargs = {**policy_kwargs, **features_kwargs}

        return algo(policy,
            self.env,
            policy_kwargs=policy_kwargs,
            learning_starts=self.learning_starts,
            seed=seed,
            batch_size=self.batch_size,
            buffer_size=self.buffer_size,
            gamma=self.gamma,
            tau=self.tau,
            replay_buffer_class=replay_buffer_class,
            replay_buffer_kwargs=replay_buffer_kwargs,
            device=self.device,
            **algo_kwargs)

    def learn(self, goal: Optional[np.ndarray] = None, init_pos: Optional[np.ndarray] = None) -> ReplayBuffer:
        self.model.learn(
            total_timesteps=self.max_episode_steps,
            log_interval=20,
            goal=goal,
            init_pos=init_pos,
            reset_num_timesteps=False,
        )
        
        return self.model.replay_buffer, self.env.episode_returns[-1]
    
    def predict(self, obs: np.ndarray | dict, deterministic: bool = False) -> np.ndarray:
        action, _state = self.model.predict(obs, deterministic=deterministic)
        return action