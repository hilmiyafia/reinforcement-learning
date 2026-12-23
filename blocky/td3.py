import tasks
import numpy
import argparse
import tasks.env
import gymnasium as gym
from stable_baselines3 import TD3
from types import SimpleNamespace
from isaaclab_rl.sb3 import Sb3VecEnvWrapper
from stable_baselines3.common.noise import NormalActionNoise
from isaaclab.app import add_launcher_args, launch_simulation

# uv run --extra ov isaaclab -p blocky/train.py

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--max_iterations", type=int, default=10000)
parser.add_argument("--task", type=str, default="Blocky-Direct-v0")
args = parser.parse_args()

env_cfg = tasks.env.BlockyEnvCfg()
env_cfg.scene.num_envs = args.num_envs

with launch_simulation(SimpleNamespace(sim=env_cfg.sim, scene=env_cfg.scene), args):
  env = gym.make(args.task, cfg=env_cfg)
  env = Sb3VecEnvWrapper(env) # type: ignore

  action_dim = 6
  action_noise = NormalActionNoise(
    mean=numpy.zeros(action_dim),
    sigma=0.3 * numpy.ones(action_dim))
  
  model = TD3(
    policy="MlpPolicy",
    env=env,
    learning_rate=3e-4,
    buffer_size=100000,
    learning_starts=10000,
    batch_size=64,
    gamma=0.99,
    tau=0.005,
    train_freq=1,
    gradient_steps=1,
    policy_delay=2,
    target_policy_noise=0.2,
    target_noise_clip=0.5,
    action_noise=action_noise,
    policy_kwargs=dict(
      net_arch=[256, 128, 128]),
    tensorboard_log="./logs/td3/",
    seed=42,
    device="cuda",
    verbose=1)
  # model.load(r"checkpoints\td3_blocky.zip")
  # model.load_replay_buffer("./checkpoints/td3_blocky_replay.zip")
  model.learn(
    total_timesteps=10000000,
    log_interval=10,
    progress_bar=True)
  model.save("./checkpoints/td3_blocky")
  model.save_replay_buffer("./checkpoints/td3_blocky_replay")
