import os
from datetime import datetime

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

import config
from cartpole_3d_env import CartPole3DEnv


def register_cartpole_env(env_id=config.ENV_ID):
    try:
        gym.register(
            id=env_id,
            entry_point="cartpole_3d_env:CartPole3DEnv",
        )
    except Exception:
        pass


def make_monitored_env(render_mode=None, monitor_kwargs=None):
    env = CartPole3DEnv(
        render_mode=render_mode,
    )
    monitor_kwargs = monitor_kwargs or {}
    return Monitor(env, **monitor_kwargs)


def create_eval_callback(
    eval_env,
    eval_freq,
    eval_episodes,
    best_model_dir,
    log_path,
    deterministic=True,
    render=False,
    verbose=1,
):
    os.makedirs(best_model_dir, exist_ok=True)
    os.makedirs(log_path, exist_ok=True)
    return EvalCallback(
        eval_env,
        best_model_save_path=best_model_dir,
        log_path=log_path,
        eval_freq=eval_freq,
        n_eval_episodes=eval_episodes,
        deterministic=deterministic,
        render=render,
        verbose=verbose,
    )


def build_ppo_model(
    env,
    tensorboard_log_dir,
    ppo_params=None,
    load_parameters_path=None,
    verbose=1,
):
    os.makedirs(tensorboard_log_dir, exist_ok=True)
    params = dict(config.PPO_PARAMS)
    if ppo_params:
        params.update(ppo_params)

    model = PPO(
        "MlpPolicy",
        env,
        verbose=verbose,
        tensorboard_log=tensorboard_log_dir,
        **params,
    )

    if load_parameters_path is not None:
        model.set_parameters(load_parameters_path)

    return model


def run_training_session(
    total_timesteps,
    tensorboard_log_dir,
    tensorboard_run_name,
    model_save_path,
    eval_freq,
    eval_episodes,
    eval_log_path,
    ppo_params=None,
    load_parameters_path=None,
    verbose=1,
):
    register_cartpole_env()

    env = make_monitored_env()
    eval_env = make_monitored_env()

    model_save_dir = os.path.dirname(model_save_path)
    os.makedirs(model_save_dir, exist_ok=True)

    model = build_ppo_model(
        env,
        tensorboard_log_dir=tensorboard_log_dir,
        ppo_params=ppo_params,
        load_parameters_path=load_parameters_path,
        verbose=verbose,
    )

    eval_callback = create_eval_callback(
        eval_env,
        eval_freq=eval_freq,
        eval_episodes=eval_episodes,
        best_model_dir=model_save_dir,
        log_path=eval_log_path,
        deterministic=True,
        render=False,
        verbose=verbose,
    )

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=eval_callback,
            tb_log_name=tensorboard_run_name,
        )
        model.save(model_save_path)
    finally:
        env.close()
        eval_env.close()

    return model


def main():
    tensorboard_log_dir = os.path.join("logs", "tensorboard")
    os.makedirs(tensorboard_log_dir, exist_ok=True)
    tensorboard_run_name = datetime.now().strftime("ppo_run_%Y%m%d_%H%M%S")

    run_training_session(
        total_timesteps=config.TRAIN_TOTAL_TIMESTEPS,
        tensorboard_log_dir=tensorboard_log_dir,
        tensorboard_run_name=tensorboard_run_name,
        model_save_path=config.MODEL_PATH,
        eval_freq=config.EVAL_FREQ,
        eval_episodes=config.EVAL_EPISODES,
        load_parameters_path=None,
        eval_log_path="logs",
        verbose=1,
    )


if __name__ == "__main__":
    main()
