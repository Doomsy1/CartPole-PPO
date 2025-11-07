ENV_ID = "CartPole3D-v0"

# PPO hyperparameters

from utils import make_one_cycle_schedule




PPO_PARAMS = {
    "learning_rate": make_one_cycle_schedule(
        min_lr=2e-5,
        max_lr=5e-5,
        final_lr=0.0,
        pct_warmup=0.2,
    ),
    "n_steps": 2048,
    "batch_size": 64,
    "gamma": 0.98,
}

# Total environment steps to collect during training
TRAIN_TOTAL_TIMESTEPS = 500_000

# How often to evaluate the agent during training
EVAL_FREQ = 10_000

# Number of evaluation episodes each check
EVAL_EPISODES = 5

MODEL_PATH = "models/cartpole_ppo.zip"
