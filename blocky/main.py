import torch
import argparse
from types import SimpleNamespace
from collections.abc import Callable
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab.utils import clone, instantiate
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.sim import SimulationContext, UsdFileCfg, GroundPlaneCfg, DomeLightCfg, SimulationCfg, create_prim

parser = argparse.ArgumentParser()
add_launcher_args(parser)
parser.set_defaults(visualizer=["newton_gl"])
args_cli = parser.parse_args()

# uv run --extra importers isaaclab -p scripts\tools\convert_urdf.py blocky\urdf\model.urdf blocky\usda
# uv run --extra ov isaaclab -p blocky/main.py --device cuda

BLOCKY_CFG = ArticulationCfg(
  spawn=UsdFileCfg(
    scale=(0.01, 0.01, 0.01),
    usd_path=r"blocky\usda\model\model.usda"),
  init_state=ArticulationCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.105)),
  actuators={
    "joint_group": ImplicitActuatorCfg(
      joint_names_expr=[".*"],
      stiffness=5.0,
      damping=0.5,
      joint_effort_limit=0.12,
      joint_velocity_limit=8)})


def design_scene():
  cfg = GroundPlaneCfg()
  assert isinstance(cfg.func, Callable)
  cfg.func("/World/Ground", cfg)
  
  cfg = DomeLightCfg(intensity=10)
  assert isinstance(cfg.func, Callable)
  cfg.func("/World/Light", cfg)

  origins = [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0]]
  create_prim("/World/Origin1", "Xform", translation=origins[0])
  create_prim("/World/Origin2", "Xform", translation=origins[1])

  blocky_cfg = clone(BLOCKY_CFG)
  blocky_cfg.prim_path = "/World/Origin.*/Robot"
  blocky = instantiate(cfg=blocky_cfg)

  scene_entities = {"blocky": blocky}
  return scene_entities, origins


def run_simulator(sim: SimulationContext, entities: dict[str, Articulation], origins: torch.Tensor):
  robot = entities["blocky"]

  sim_dt = sim.get_physics_dt()
  count = 0
  while sim.is_running():
    if count % 600 == 0:
      count = 0
      
      root_pose = robot.data.default_root_pose.torch.clone()
      root_pose[:, :3] += origins
      robot.write_root_pose_to_sim_index(root_pose=root_pose)
      root_vel = robot.data.default_root_vel.torch.clone()
      robot.write_root_velocity_to_sim_index(root_velocity=root_vel)
      
      joint_pos, joint_vel = (
        robot.data.default_joint_pos.torch.clone(),
        robot.data.default_joint_vel.torch.clone())
      joint_pos += torch.rand_like(joint_pos) * 0.1
      robot.write_joint_position_to_sim_index(position=joint_pos)
      robot.write_joint_velocity_to_sim_index(velocity=joint_vel)
      
      robot.reset()
      print("[INFO]: Resetting robot state...")
      
    efforts = torch.randn_like(robot.data.joint_pos.torch) * 50.0
    robot.actuators.target_command.set_effort_index(value=efforts)
    robot.write_data_to_sim()
    
    sim.step()
    count += 1
    robot.update(sim_dt)


def main():
  sim_cfg = SimulationCfg(physics=OvPhysxCfg(), device=args_cli.device)
  
  scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=0.0)
  scene_cfg.world = AssetBaseCfg(prim_path="/World") # type: ignore
  
  with launch_simulation(SimpleNamespace(sim=sim_cfg, scene=scene_cfg), args_cli):
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view((0.5, 0.0, 0.5), (0.0, 0.0, 0.0))
    
    scene_entities, scene_origins = design_scene()
    scene_origins = torch.tensor(scene_origins, device=sim.device)
    _scene = instantiate(scene_cfg)
    
    sim.reset()
    print("[INFO]: Setup complete...")
    run_simulator(sim, scene_entities, scene_origins)

if __name__ == "__main__":
  main()
