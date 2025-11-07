import math
import time
import os

import gymnasium as gym
import numpy as np
import pybullet as p
from stable_baselines3 import PPO
from tkinter import Tk, filedialog

import config


def load_model(path):
    return PPO.load(path)


def reload_model(path, model):
    if os.path.exists(path):
        return load_model(path)
    return model


def select_model_file():
    root_dir = os.getcwd()

    root = Tk()
    root.withdraw()
    root.attributes("-topmost", True)

    file_path = filedialog.askopenfilename(
        initialdir=root_dir,
        title="Select Model File",
        filetypes=[("Model Files", "*.zip"), ("All Files", "*.*")]
    )

    root.destroy()
    return file_path or None


def main():
    """
    Keyboard controls:
        'r': Reset the environment
        'l': Reload the current model from disk
        't': Toggle automatic resets on episode end
        'y': Select a different model file to load
    """
    
    gym.register(
        id=config.ENV_ID,
        entry_point="cartpole_3d_env:CartPole3DEnv",
    )

    env = gym.make(
        config.ENV_ID,
        render_mode="human",
        max_episode_steps=None,
    )
    model_path = "models/best_model.zip"
    model = load_model(model_path)

    obs, _info = env.reset()
    do_resets = True

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, _reward, terminated, truncated, info = env.step(action)

        keys = p.getKeyboardEvents()

        if ord("l") in keys and keys[ord("l")] & p.KEY_WAS_TRIGGERED:
            model = reload_model(model_path, model)
            continue
        if ord("r") in keys and keys[ord("r")] & p.KEY_WAS_TRIGGERED:
            obs, _info = env.reset()
            continue
        
        if ord("t") in keys and keys[ord("t")] & p.KEY_WAS_TRIGGERED:
            do_resets = not do_resets

        if ord("y") in keys and keys[ord("y")] & p.KEY_WAS_TRIGGERED:
            selected_path = select_model_file()
            if selected_path:
                model_path = selected_path
                model = load_model(model_path)

        if do_resets and (terminated or truncated):
            obs, _info = env.reset()
            model = reload_model(model_path, model)

        time.sleep(env.unwrapped.time_step)


if __name__ == "__main__":
    main()


