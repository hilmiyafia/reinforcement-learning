
import math
import torch
from collections.abc import Sequence
from isaaclab.sensors import ImuCfg
from isaaclab.utils import configclass
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnvCfg, DirectRLEnv
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg
from isaaclab.utils.math import quat_apply_inverse, sample_uniform
from isaaclab.sim import SimulationCfg, GroundPlaneCfg, UsdFileCfg, DistantLightCfg

LIGHT_ORIENTATION = (
  -0.14644663035869598,
  -0.3535534143447876,
  -0.3535534143447876,
  0.8535533547401428)

@configclass
class BlockySceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/Ground", spawn=GroundPlaneCfg())
  blocky = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=UsdFileCfg(
      scale=(0.01, 0.01, 0.01),
      usd_path=r"blocky\model_usd\model\model.usda"),
    init_state=ArticulationCfg.InitialStateCfg(
      pos=(0.0, 0.0, 0.105)),
    actuators={
      "joint_group": ImplicitActuatorCfg(
        joint_names_expr=[".*"],
        stiffness=0.0,
        damping=10.0,
        joint_effort_limit=0.12,
        joint_velocity_limit=8)})
  light = AssetBaseCfg(
    prim_path="/World/Light",
    spawn=DistantLightCfg(intensity=2000.0),
    init_state=AssetBaseCfg.InitialStateCfg(rot=LIGHT_ORIENTATION))
  imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/Body")

@configclass
class BlockyEnvCfg(DirectRLEnvCfg):
  decimation = 12
  episode_length_s = 10.0
  action_scale = 50.0
  action_space = 6
  observation_space = 24
  state_space = 0
  
  sim = SimulationCfg(
    dt=1 / 120,
    render_interval=decimation,
    physics=OvPhysxCfg(),
    visualizer_cfgs=VisualizerCfg(
      eye=(0.5, 0.0, 0.5),
      max_visible_envs=1))
  joints = [
    "CalfL_joint",
    "CalfR_joint",
    "HipL_joint",
    "HipR_joint",
    "ThighL_joint",
    "ThighR_joint"]
  
  scene = BlockySceneCfg(num_envs=256, env_spacing=1, replicate_physics=True)
  
  min_body_pos = 0.05
  initial_angle_range = [-0.25 * math.pi, 0.25 * math.pi]
  initial_velocity_range = [-0.25 * math.pi, 0.25 * math.pi]
  
  rew_scale_alive = 0.0
  rew_scale_terminated = -2.0
  rew_scale_velocity = 1.0
  rew_scale_height = 1.0
  
  def __post_init__(self):
    self.sim.visualizer_cfgs = VisualizerCfg(
      eye=(0.5, 0.0, 0.5),
      cameras=[
        TrackingCameraCfg(
          eye=(0.5, 0.0, 0.5),
          lookat=(0.0, 0.0, 0.0),
          focal_length=24.0)])

class BlockyEnv(DirectRLEnv):
  cfg: BlockyEnvCfg
  
  def __init__(self, cfg, render_mode: str | None = None, **kwargs):
    super().__init__(cfg, render_mode, **kwargs)
    
    self.blocky = self.scene["blocky"]
    joint_idxs = []
    for name in self.cfg.joints:
      idx, _ = self.blocky.find_joints(name)
      joint_idxs.append(torch.tensor(idx, device=self.device))
    self.joint_idxs = torch.cat(joint_idxs)
    self.action_scale = self.cfg.action_scale
        
    idx, _ = self.blocky.find_bodies("Body")
    self.body_id = torch.tensor(idx, device=self.device)
    
    self.joint_pos = self.blocky.data.joint_pos.torch
    self.joint_vel = self.blocky.data.joint_vel.torch
    
  def _pre_physics_step(self, actions):
    self.actions = self.action_scale * actions
    
  def _apply_action(self):
    self.blocky.set_joint_effort_target_index(
      target=self.actions, 
      joint_ids=self.joint_idxs)
    
  def _get_observations(self):
    orientation = self.blocky.data.root_quat_w.torch
    gravity_w = torch.tensor(
      [0.0, 0.0, -1.0],
      device=orientation.device
    ).expand(orientation.shape[0], -1)
    projected_gravity_b = quat_apply_inverse(
      orientation,
      gravity_w)

    ang_vel = self.blocky.data.root_ang_vel_b.torch
    gravity = projected_gravity_b
    joint_pos_rel = self.joint_pos - self.blocky.data.default_joint_pos.torch
    joint_vel_rel = self.joint_vel - self.blocky.data.default_joint_vel.torch
    
    buffer = [
      gravity,
      ang_vel,
      joint_pos_rel[:, self.joint_idxs],
      joint_vel_rel[:, self.joint_idxs],
      self.actions]
    obs = torch.cat(buffer, -1)
    return {"policy": obs}
  
  def _get_rewards(self):
    return compute_rewards(
      self.cfg.rew_scale_alive,
      self.cfg.rew_scale_terminated,
      self.cfg.rew_scale_velocity,
      self.cfg.rew_scale_height,
      self.blocky.data.body_vel_w[:, self.body_id[0]],
      self.blocky.data.body_pos_w[:, self.body_id[0]],
      self.reset_terminated,
      self.step_dt)
  
  def _get_dones(self):
    self.joint_pos = self.blocky.data.joint_pos.torch
    self.joint_vel = self.blocky.data.joint_vel.torch
    body_pos = self.blocky.data.body_pos_w[:, self.body_id[0]]
    time_out = self.episode_length_buf >= self.max_episode_length
    falling = body_pos[:, 2] < self.cfg.min_body_pos    
    return falling, time_out
  
  def _reset_idx(self, env_ids: Sequence[int] | None):
    if env_ids is None:
      env_ids = self.blocky._ALL_INDICES      
    assert env_ids is not None
      
    survived = self.reset_time_outs[env_ids].float()
    self.extras.setdefault("log", {})["Metrics/success_rate"] = survived.mean()
    
    super()._reset_idx(env_ids)
    
    joint_pos = self.blocky.data.default_joint_pos.torch[env_ids].clone()
    joint_vel = self.blocky.data.default_joint_vel.torch[env_ids].clone()
    for i in self.joint_idxs:
      joint_pos[:, i] += sample_uniform(
        self.cfg.initial_angle_range[0],
        self.cfg.initial_angle_range[1],
        joint_pos[:, i].shape,
        joint_pos.device)
      joint_vel[:, i] += sample_uniform(
        self.cfg.initial_velocity_range[0],
        self.cfg.initial_velocity_range[1],
        joint_vel[:, i].shape,
        joint_vel.device)
      
    joint_pos_limits = self.blocky.data.soft_joint_pos_limits.torch[env_ids]
    joint_pos = joint_pos.clamp_(joint_pos_limits[..., 0], joint_pos_limits[..., 1])
    
    joint_vel_limits = self.blocky.data.soft_joint_vel_limits.torch[env_ids]
    joint_vel = joint_vel.clamp_(-joint_vel_limits, joint_vel_limits)
    
    default_root_pose = self.blocky.data.default_root_pose.torch[env_ids].clone()
    default_root_pose[:, :3] += self.scene.env_origins[env_ids]
    default_root_vel = self.blocky.data.default_root_vel.torch[env_ids].clone()
    
    self.joint_pos[env_ids] = joint_pos
    self.joint_vel[env_ids] = joint_vel
    
    self.blocky.write_root_pose_to_sim_index(root_pose=default_root_pose, env_ids=env_ids)
    self.blocky.write_root_velocity_to_sim_index(root_velocity=default_root_vel, env_ids=env_ids)
    self.blocky.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
    self.blocky.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)
    
def compute_rewards(
  rew_scale_alive,
  rew_scale_terminated,
  rew_scale_velocity,
  rew_scale_height,
  velocity, 
  position,
  terminated, 
  step_dt):
  rew_alive = rew_scale_alive * (1.0 - terminated.float())
  rew_termination = rew_scale_terminated * terminated.float()
  rew_velocity = rew_scale_velocity * velocity[:, 0]
  rew_velocity = torch.nan_to_num(rew_velocity, -2)
  rew_position = rew_scale_height * position[:, 2]
  rew_position = torch.nan_to_num(rew_position, -2)
  total_reward = (rew_alive + rew_termination + rew_velocity + rew_position) * step_dt
  return total_reward
