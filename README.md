# curriculum-learning

Light framework for experimenting with curriculum learning algorithms.  
Depends on **stable-baselines3** and **panda_gym**. See [`curriculum/main.py`](curriculum/main.py) for run options.

**Note:** The code was developed against **local forks** of these dependencies. The panda_gym fork extends the standard interface with extra arguments (e.g. workspace, control mode). The stable-baselines3 fork was modified for integration with the curriculum loop. Running the code as-is with the public packages may not work; the repository is primarily for documentation and reference.

## Usage

```bash
python -m curriculum.main --n-episodes 20000 --sampler vds_her --env reach
```

## Code structure

- **`curriculum/main.py`** — Entry point: CLI, env setup, and training orchestration.
- **`curriculum/trainer.py`** — Training engine: runs the agent–sampler loop and evaluation.
- **`curriculum/agents/`** — RL agents (e.g. DDPG, SB3-based). Used as the learner in the curriculum.
- **`curriculum/samplers/`** — Curriculum algorithms: goal samplers that drive the curriculum (see below).
- **`curriculum/utils/`** — Shared helpers: env wrappers, spaces, networks.
- **`scripts/`** — Example scripts, e.g. [`scripts/run_experiment`](scripts/run_experiment) for running training on a cluster with Slurm.

## Implemented algorithms

Curriculum logic lives in the samplers; each sampler implements a goal-sampling strategy.

- **[Automatic Curriculum Learning through Value Disagreement](https://proceedings.neurips.cc/paper/2020/file/566f0ea4f6c2e947f36795c8f58ba901-Paper.pdf)**: [`curriculum/samplers/vds/`](curriculum/samplers/vds/) (VDS, VDS-HER, and Fetch variant).
- **Gaussian Process Regression**: [`curriculum/samplers/gpr/`](curriculum/samplers/gpr/).
- **Increasing distance**: [`curriculum/samplers/increasing_distance.py`](curriculum/samplers/increasing_distance.py) (distance-based curriculum).
- **Random**: [`curriculum/samplers/random.py`](curriculum/samplers/random.py) (uniform random goal baseline).

## Acknowledgments

- [Julien Perez](https://www.linkedin.com/in/julien-perez-5492b883/) — scientific adviser on this project, and implementer of the GPR-based curriculum sampler ([`curriculum/samplers/gpr/`](curriculum/samplers/gpr/)).
