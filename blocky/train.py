import os
import torch
import tasks
import argparse
import tasks.env
import gymnasium as gym
from types import SimpleNamespace
from agents.ppo import PPORunnerCfg
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.app import add_launcher_args, launch_simulation

# uv run --extra ov isaaclab -p blocky/train.py

CHECKPOINT_PATH = r"logs\rsl_rl\blocky-3-backward\model_3800.pt"
RESET_STD = 0.3

if RESET_STD is not None:
  checkpoint = torch.load(CHECKPOINT_PATH)
  torch.nn.init.constant_(checkpoint["actor_state_dict"]["distribution.std_param"], RESET_STD)
  torch.save(checkpoint, r"logs\reset.pt")
  CHECKPOINT_PATH = r"logs\reset.pt"

parser = argparse.ArgumentParser()
add_launcher_args(parser)
# parser.set_defaults(visualizer=["newton_gl"])
parser.add_argument("--headless", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--max_iterations", type=int, default=5000)
parser.add_argument("--task", type=str, default="Blocky-Direct-v0")
args = parser.parse_args()

env_cfg = tasks.env.BlockyEnvCfg()
env_cfg.scene.num_envs = args.num_envs

with launch_simulation(SimpleNamespace(sim=env_cfg.sim, scene=env_cfg.scene), args):
  env = gym.make(args.task, cfg=env_cfg)
  env = RslRlVecEnvWrapper(env) # type: ignore

  agent_cfg = PPORunnerCfg()
  agent_cfg.max_iterations = args.max_iterations
  params = getattr(agent_cfg, "to_dict")()
  log_dir = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
  os.makedirs(log_dir, exist_ok=True)
  runner = OnPolicyRunner(env, params, log_dir=log_dir, device="cuda")
  runner.load(
    CHECKPOINT_PATH,
    load_cfg={
        "actor": True,
        "critic": True,
        "optimizer": False,
        "iteration": False,
        "rnd": True})
  runner.learn(
    num_learning_iterations=agent_cfg.max_iterations,
    init_at_random_ep_len=True,)
  env.close()
