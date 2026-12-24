import numpy
import torch
import tasks
import argparse
import tasks.env
import gymnasium as gym
from types import SimpleNamespace
from agents.ppo import PPORunnerCfg
from rsl_rl.runners import OnPolicyRunner
from isaaclab.sim import SimulationContext
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab.app import add_launcher_args, launch_simulation

# uv run --extra ov isaaclab -p blocky/play.py

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

env_cfg = tasks.env.BlockyEnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.playing = True

blocky_direction_options = {"Forward": 1, "Stop": 0, "Backward": -1}
blocky_direction = 0
blocky_reset = False
color_on = (0.2, 0.6, 0.2, 1.0) 
color_off = (0.2, 0.2, 0.2, 1.0) 
def blocky_gui(imgui):
  global blocky_direction, blocky_reset
  if imgui.begin("Blocky Controls"):
    imgui.text("Movement")
    imgui.separator()
    for label, value in blocky_direction_options.items():
      if blocky_direction == value:
        color = color_on
      else:
        color = color_off
      imgui.push_style_color(imgui.Col_.button, color)
      if imgui.button(label):
        blocky_direction = value
      imgui.pop_style_color()
    imgui.separator()
    imgui.text("Simulation")
    imgui.separator()
    if imgui.button("Reset"):
      blocky_reset = True
  imgui.end()
      
with launch_simulation(SimpleNamespace(sim=env_cfg.sim, scene=env_cfg.scene), args_cli):
  env = gym.make("Blocky-Direct-v0", cfg=env_cfg, num_envs=1)
  env = RslRlVecEnvWrapper(env) # type: ignore
  obs, info = env.reset()

  agent_cfg = PPORunnerCfg()
  params = getattr(agent_cfg, "to_dict")()
  runner = OnPolicyRunner(env, params, device="cuda")
  runner.load(r"logs\rsl_rl\blocky\model_4999.pt")
  policy = runner.get_inference_policy(device="cuda")
  policy = policy.eval()

  sim = SimulationContext.instance()
  assert sim is not None
  
  viz = sim.visualizers[0]
  viewer = getattr(viz, "viewer", None) or getattr(viz, "_viewer", None)
  assert viewer is not None
  viewer.register_ui_callback(blocky_gui, position="free")
  
  unwrapped = env.unwrapped
  assert isinstance(unwrapped, tasks.env.BlockyEnv)
  body_id = unwrapped.body_idx
  blocky = unwrapped.scene["blocky"]
  
  cam_distance = 0.4
  cam_height = 0.2
  cam_position = numpy.array((0.0, cam_distance, cam_height))
  cam_target = blocky.data.body_pos_w.torch[0, body_id].cpu().numpy()
  sim.set_camera_view(tuple(cam_position), tuple(cam_target))   
  
  while True:
    with torch.inference_mode():     
      obs["policy"][:, 7] = blocky_direction
      actions = policy(obs)
      obs, rewards, terminated, truncated = env.step(actions)
      if blocky_reset:
        blocky_reset = False
        obs, info = env.reset()
  env.close()
