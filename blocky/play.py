from isaaclab.envs.direct_rl_env import DirectRLEnv
import tasks
import tasks.env
import torch
import argparse
import gymnasium as gym
from types import SimpleNamespace
from agents.ppo import PPORunnerCfg
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.app import add_launcher_args, launch_simulation

# uv run blocky/play.py

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

env_cfg = tasks.env.BlockyEnvCfg()
env_cfg.scene.num_envs = 1

with launch_simulation(SimpleNamespace(sim=env_cfg.sim, scene=env_cfg.scene), args_cli):

  env = gym.make(
    "Blocky-Direct-v0",
    cfg=env_cfg,
    num_envs=1)
  env = RslRlVecEnvWrapper(env) # type: ignore

  obs, info = env.reset()

  agent_cfg = PPORunnerCfg()
  runner = OnPolicyRunner(
    env,
    getattr(agent_cfg, "to_dict")(),
    device="cuda")
  runner.load(r"logs\rsl_rl\blocky\model_1000.pt")
  policy = runner.get_inference_policy(device="cuda")

  while True:
    with torch.inference_mode():
      actions = policy(obs)
      obs, rewards, terminated, truncated = env.step(actions)

  env.close()