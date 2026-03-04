import argparse
import os
from pprint import pprint

from curriculum.trainer import Trainer
from curriculum.agents import Agent, DDPGAgent, SB3Agent
from curriculum.samplers import GoalSampler, RandomGoalSampler, ValueDisagreementGoalSampler, VDSFetchGoalSampler, ValueDisagreementHERGoalSampler, IncreasingDistanceGoalSampler, GPRGoalSampler
from curriculum.utils import CurriculumEnvWrapper, CurriculumFlattenEnvWrapper
from curriculum.utils.wrappers import CurriculumFetchWrapper
from stable_baselines3.common.logger import configure

import random
import numpy as np
import torch
import gym
import panda_gym


SAMPLERS = {
    'random': RandomGoalSampler,
    'vds': ValueDisagreementGoalSampler,
    'vds_her': ValueDisagreementHERGoalSampler,
    'increasing_distance': IncreasingDistanceGoalSampler,
    'gpr': GPRGoalSampler,
}

def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def main(args: object) -> None:
    seed_all(args.seed)

    torch.autograd.set_detect_anomaly(True)
    torch.utils.backcompat.broadcast_warning.enabled=True

    env_name = 'PickAndPlace' if args.env == 'pick_and_place' else args.env.capitalize()

    if args.env_class == 'panda':
        env_id = f'Panda{env_name}-v3'
        wrapper = CurriculumEnvWrapper if args.use_her else CurriculumFlattenEnvWrapper
        env = wrapper(
            gym.make(
                env_id, seed=args.seed, control_type=args.control,
                random_orientation=args.randomize_orientation,
                obj_goal_zone_length=args.workspace_size,
                obj_goal_zone_width=args.workspace_size,
            ),
            args.env,
            train_mode=True,
        )

        print(f'Env is {env}')
        
        eval_env = wrapper(
            gym.make(
                env_id, seed=args.eval_seed, control_type=args.control, render=False,
                random_orientation=args.randomize_orientation,
                obj_goal_zone_length=args.workspace_size,
                obj_goal_zone_width=args.workspace_size,
                # n_substeps=args.n_substeps,
                ),
                args.env,
            )
        orient = 'rand' if args.randomize_orientation else 'fixed'
        vds_details = f'_{args.vds_gradient_steps}grad_steps' if args.sampler == 'vds_her' else ''
        
        log_id = f'logs/{args.algo}_{args.sampler}_sampler{vds_details}_{args.hidden_size}x{args.n_layers}_seed-{args.seed}-{args.n_episodes // 1000}k'
        log_path = os.path.join(f'{args.log_dir}/vds_gradsteps_{args.env}_experiments', log_id)
        log_output_formats = ['tensorboard']
        logger = configure(log_path, log_output_formats)
        
        match args.algo:
            case 'ddpg':
                agent =  SB3Agent(env, args, logger, use_her=args.use_her) if args.use_sb3 else DDPGAgent(env, logger, args)
            case 'td3' | 'sac':
                agent = SB3Agent(env, args, logger, use_her=args.use_her)
            case _:
                raise NotImplementedError(f'agent for {args.algo} is not yet implemented')
    
        goal_sampler: GoalSampler = SAMPLERS[args.sampler](env=env, name=args.sampler, logger=logger, agent=agent, args=args)

    else: # fetch envs
        env_id = f'Fetch{env_name}-v1'
        env = CurriculumFetchWrapper(gym.make(env_id), args.env)

        eval_env = CurriculumFetchWrapper(gym.make(env_id), args.env)

        if args.algo not in ['ddpg', 'td3', 'sac']:
            raise NotImplementedError(f'agent for {args.algo} is not yet implemented')

        vds_details = f'_{args.vds_n_samples}goals_b{args.vds_batch_size}' if args.sampler == 'vds' else ''
        
        log_id = f'logs/{args.algo}_{args.sampler}_sampler_{args.hidden_size}x{args.n_layers}_net_seed-{args.seed}-{args.n_episodes // 1000}k'
        log_path = os.path.join(f'{args.log_dir}/accurate_fetch_{args.env}_experiments', log_id)
        log_output_formats = ['tensorboard']
        logger = configure(log_path, log_output_formats)
        
        agent = SB3Agent(env, args, logger, use_her=args.use_her)
        
        goal_sampler = VDSFetchGoalSampler(env=env, name=args.sampler, logger=logger, agent=agent, args=args) if args.sampler == 'vds' else None
        env.sampler = goal_sampler
    
    
    logger.record(
        'hyperparameters',
        f"|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
    )
    logger.dump()
    
    pprint(args)

    trainer = Trainer(
                    agent, goal_sampler, 
                    args.n_episodes, logger, log_path=log_path,
                    n_eval_episodes=args.n_eval_episodes,
                    eval_env=eval_env, seed=args.seed,
                    workspace_size=args.workspace_size,
                    goalsampler_update_period=args.goalsampler_update_period,
                    env_class=args.env_class
                )

    trainer.train()

    env.close()

    if eval_env:
        eval_env.close()
    
    logger.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=123456)
    parser.add_argument("--eval-seed", type=int, default=250422)
    parser.add_argument('--sampler', type=str, default='random')
    parser.add_argument('--env', type=str, default='push')
    parser.add_argument('--env-class', type=str, default='panda',
        help='environment class: panda (PandaGym) or fetch (gym robotics)')
    parser.add_argument('--randomize-orientation', action='store_true')
    parser.add_argument('--workspace-size', type=float, default=0.3)
    parser.add_argument('--control', type=str, default='ee',
        help='the control mode for the environment (ee or joints)')
    parser.add_argument('--algo', type=str, default='ddpg')
    parser.add_argument('--log-dir', type=str, default='.')
    parser.add_argument('--use-sb3', dest='use_sb3', action='store_true', default=True)
    parser.add_argument('--no-use-sb3', dest='use_sb3', action='store_false',
        help='disable SB3 agent (default: use SB3)')
    parser.add_argument('--use-her', dest='use_her', action='store_true', default=True)
    parser.add_argument('--no-use-her', dest='use_her', action='store_false',
        help='disable HER (default: use HER)')
    parser.add_argument('--n-layers', type=int, default=2,
        help='Number of hidden layers in actor/critic MLPs')
    parser.add_argument('--hidden-size', type=int, default=256,
        help='Size of hidden layer in actor/critic MLPs')
    parser.add_argument("--n-episodes", type=int, default=40_000,
        help="total episodes for training")
    parser.add_argument("--n-eval-episodes", type=int, default=10,
        help="total episodes of the experiments")
    parser.add_argument("--learning-rate", type=float, default=1e-3,
        help="the learning rate of the optimizer")
    parser.add_argument("--buffer-size", type=int, default=int(2e6),
        help="the replay memory buffer size")
    parser.add_argument("--gamma", type=float, default=0.98,
        help="the discount factor gamma")
    parser.add_argument("--tau", type=float, default=0.05,
        help="target smoothing coefficient (default: 0.005)")
    parser.add_argument("--batch-size", type=int, default=512,
        help="the batch size of sample from the replay memory")
    parser.add_argument("--exploration-noise", type=float, default=0.2,
        help="the scale of exploration noise")
    parser.add_argument("--learning-starts", type=int, default=2000,
        help="episode to start learning")
    parser.add_argument("--policy-frequency", type=int, default=1,
        help="the frequency of training policy (delayed)")
    parser.add_argument("--noise-clip", type=float, default=0.5,
        help="noise clip parameter of the Target Policy Smoothing Regularization")
    parser.add_argument("--gradient-steps", type=int, default=50)

    parser.add_argument("--vds-batch-size", type=int, default=1000,
        help="the batch size of sample from the replay memory in VDS training")
    parser.add_argument("--vds-ensemble-size", type=int, default=3,
        help="the ensemble size of of Q functions in VDS training")
    parser.add_argument("--vds-n-samples", type=int, default=1000,
        help="the number of goals sampled for uncertainty estimation in VDS training")
    parser.add_argument("--vds-learning-rate", type=float, default=1e-3)
    parser.add_argument("--vds-gamma", type=float, default=0.98)
    parser.add_argument("--vds-tau", type=float, default=0.05)
    parser.add_argument("--vds-gradient-steps", type=int, default=500)

    parser.add_argument("--gpr_buffer_size", type=int, default=100, help="the number of points sampled for each GPR training iteration")
    parser.add_argument("--goalsampler-update-period", type=int, default=1,
        help="how often to update the goal sampler in episodes. default is every episode")

    parser.add_argument("--slurm-jobid", type=int, default=-1)

    args = parser.parse_args()
    args.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    main(args)