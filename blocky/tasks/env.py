import torch
from isaaclab.sensors import ImuCfg
from collections.abc import Sequence
from isaaclab.utils import configclass
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import DirectRLEnvCfg, DirectRLEnv
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.utils.math import quat_apply_inverse, quat_apply, sample_uniform
from isaaclab.sim import SimulationCfg, GroundPlaneCfg, UsdFileCfg, DistantLightCfg

@configclass
class BlockySceneCfg(InteractiveSceneCfg):
  ground = AssetBaseCfg(prim_path="/World/Ground", spawn=GroundPlaneCfg(color=(0.1, 0.1, 0.1)))
  blocky = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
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
        joint_velocity_limit=8.0)})
  light = AssetBaseCfg(
    prim_path="/World/Light",
    spawn=DistantLightCfg(intensity=2000.0, angle=0.01),
    init_state=AssetBaseCfg.InitialStateCfg(
      rot=(
        -0.14644663035869598,
        -0.3535534143447876,
        -0.3535534143447876,
        0.8535533547401428)))
  imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/Body")

@configclass
class BlockyEnvCfg(DirectRLEnvCfg):
  decimation = 4
  episode_length_s = 10.0
  action_space = 6
  observation_space = 27
  state_space = 0
  
  sim = SimulationCfg(
    dt=1 / 120,
    render_interval=decimation,
    physics=OvPhysxCfg())
  joints = [
    "HipL_joint",
    "HipR_joint",
    "ThighL_joint",
    "ThighR_joint",
    "CalfL_joint",
    "CalfR_joint",]
  
  scene = BlockySceneCfg(num_envs=256, env_spacing=0.5, replicate_physics=True)
  
  max_walk_speed = 0.03
  max_turn_speed = 0.2
  min_body_pos = 0.05
  initial_angle_range = [-0.05 * torch.pi, 0.05 * torch.pi]
  initial_velocity_range = [-0.05 * torch.pi, 0.05 * torch.pi]
  playing = False

class BlockyEnv(DirectRLEnv):
  cfg: BlockyEnvCfg
  
  @property
  def blocky(self):
    return self.scene["blocky"]
  
  @property
  def joint_pos(self):
    return self.blocky.data.joint_pos.torch
  
  @property
  def joint_vel(self):
    return self.blocky.data.joint_vel.torch
  
  @property
  def angular_vel(self):
    return self.scene["imu"].data.ang_vel_b.torch
  
  @property
  def default_joint_pos(self):
    return self.blocky.data.default_joint_pos.torch
  
  @property
  def default_joint_vel(self):
    return self.blocky.data.default_joint_vel.torch
  
  def __init__(self, cfg, render_mode: str | None = None, **kwargs):
    super().__init__(cfg, render_mode, **kwargs)
    
    joint_idxs = []
    for name in self.cfg.joints:
      idx, _ = self.blocky.find_joints(name)
      joint_idxs.append(torch.tensor(idx, device=self.device))
    self.joint_idxs = torch.cat(joint_idxs)
        
    idx, _ = self.blocky.find_bodies("Body")
    self.body_idx = torch.tensor(idx, device=self.device)[0]
    
    self.actions = self.default_joint_pos.clone()
    self.last_actions = self.default_joint_pos.clone()
    self.last_joint_pos = self.default_joint_pos.clone()
    self.last_joint_vel = self.default_joint_vel.clone()
    
    self.command_turn = torch.zeros(self.num_envs, device=self.device)
    self.command_speed = torch.zeros(self.num_envs, 2, device=self.device)
    
    self.start_position = torch.zeros(self.num_envs, 2, device=self.device)
    self.start_direction = torch.zeros(self.num_envs, 2, device=self.device)
    self.reward_velocity = torch.zeros(self.num_envs, device=self.device)
    self.reward_omega = torch.zeros(self.num_envs, device=self.device)
    self.reward_straight = torch.zeros(self.num_envs, device=self.device)
    self.reward_counter = torch.zeros(self.num_envs, device=self.device)
    
  def _pre_physics_step(self, actions):
    self.last_joint_vel = self.joint_vel.clone()
    self.last_joint_pos = self.joint_pos.clone()
    self.last_actions = self.actions.clone()
    self.actions = self._project_joint_pos(actions.tanh(), self.joint_idxs)
    
  def _apply_action(self):
    self.blocky.actuators.target_command.set_position_index(
      value=self.actions, 
      joint_ids=self.joint_idxs,
      full_data=True)
    self.blocky.write_data_to_sim()
    
  def step(self, action):
    results = super().step(action)
    
    self.reward_velocity += self._rew_track_lin()
    self.reward_omega += self._rew_track_ang()
    self.reward_straight += self._rew_straight()
    self.reward_counter += 1
    
    return results
  
  def _local_2_world(self, vector):
    quaternion = self.blocky.data.body_quat_w[:, self.body_idx]
    vector = torch.tensor(vector, device=quaternion.device).expand(quaternion.shape[0], -1)
    return quat_apply(quaternion, vector)
  
  def _world_2_local(self, vector):
    quaternion = self.blocky.data.body_quat_w[:, self.body_idx]
    vector = torch.tensor(vector, device=quaternion.device).expand(quaternion.shape[0], -1)
    return quat_apply_inverse(quaternion, vector)

  def _get_observations(self):
    gravity = self._world_2_local((0.0, 0.0, -1.0))
    joint_pos_rel = self._normalize_joint_pos(self.joint_pos)
    last_joint_pos_rel = self._normalize_joint_pos(self.last_joint_pos)
    actions = self._normalize_joint_pos(self.actions, self.joint_idxs)
    observation = torch.cat((
      gravity,
      self.angular_vel / self.cfg.max_turn_speed,
      self.command_turn[:, None],
      self.command_speed / self.cfg.max_walk_speed,
      joint_pos_rel[:, self.joint_idxs],
      (joint_pos_rel - last_joint_pos_rel)[:, self.joint_idxs],
      actions), -1)
    return {"policy": observation}
  
  def _normalize_joint_pos(self, joint_pos, idxs=None):
    limit = self.blocky.data.soft_joint_pos_limits.torch
    if idxs is None:
      idxs = torch.arange(limit.shape[1])
    lower = limit[:, idxs, 0]
    higher = limit[:, idxs, 1]
    
    output = joint_pos.clone()
    output = (output - lower) / (higher - lower)
    output = output * 2 - 1
    output[:, 1:] = -output[:, 1:]
    return output
  
  def _project_joint_pos(self, joint_pos, idxs=None):
    limit = self.blocky.data.soft_joint_pos_limits.torch
    if idxs is None:
      idxs = torch.arange(limit.shape[1])
    lower = limit[:, idxs, 0]
    higher = limit[:, idxs, 1]
    
    output = joint_pos.clone()
    output[:, 1:] = -output[:, 1:]
    output = output * 0.5 + 0.5
    return output * (higher - lower) + lower
    
  def _get_dones(self):
    body_pos = self.blocky.data.body_pos_w[:, self.body_idx]
    falling = body_pos[:, 2] < self.cfg.min_body_pos    
    
    if self.cfg.playing:
      time_out = torch.zeros_like(self.episode_length_buf)
    else:
      time_out = self.episode_length_buf >= self.max_episode_length
    return falling, time_out
  
  def _reset_idx(self, env_ids: Sequence[int] | None):
    if env_ids is None:
      env_ids = self.blocky._ALL_INDICES      
    assert env_ids is not None
      
    survived = self.reset_time_outs[env_ids].float()
    self.extras.setdefault("log", {})["Metrics/Success_Rate"] = survived.mean()
    
    velocity = self.reward_velocity[env_ids] / self.reward_counter[env_ids]
    self.extras.setdefault("log", {})["Metrics/Velocity_Reward"] = velocity.mean()
    
    omega = self.reward_omega[env_ids] / self.reward_counter[env_ids]
    self.extras.setdefault("log", {})["Metrics/Omega_Reward"] = omega.mean()
    
    straight = self.reward_straight[env_ids] / self.reward_counter[env_ids]
    self.extras.setdefault("log", {})["Metrics/Straight_Reward"] = straight.mean()
    
    super()._reset_idx(env_ids)
    
    joint_pos = self.default_joint_pos[env_ids].clone()
    joint_vel = self.default_joint_vel[env_ids].clone()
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
    
    self.actions[env_ids] = joint_pos.clone()
    self.last_actions[env_ids] = joint_pos.clone()
    self.last_joint_pos[env_ids] = joint_pos.clone()
    self.last_joint_vel[env_ids] = joint_vel.clone()
    
    command_turn = torch.zeros_like(self.command_turn) * self.cfg.max_turn_speed
    command_speed = torch.randint_like(self.command_speed, -1, 2) * self.cfg.max_walk_speed
    command_speed[:, 1] = 0
    self.command_turn[env_ids] = command_turn[env_ids]
    self.command_speed[env_ids] = command_speed[env_ids]
    
    self.start_position[env_ids] = self.blocky.data.body_pos_w.torch[env_ids, self.body_idx, :2]
    self.start_direction[env_ids] = self._local_2_world((1.0, 0.0, 0.0))[env_ids, :2]
    self.reward_velocity[env_ids] = 0
    self.reward_omega[env_ids] = 0
    self.reward_straight[env_ids] = 0
    self.reward_counter[env_ids] = 0
    
  def _get_rewards(self):
    total_reward = (
      self._rew_track_lin()
      + self._rew_track_ang()
      + self._rew_flat_orientation()
      + self._rew_straight()
      # + self._rew_action_rate()
      # + self._rew_dof_acc()
      # + self._rew_ankle_lim()
      + self._rew_joint_pos()
      # + self._rew_height()
      + self._rew_termination() * 2
    ) * self.step_dt
    return total_reward
  
  def _rew_straight(self):
    vector_a = self.start_direction
    vector_b = self.blocky.data.body_pos_w.torch[:, self.body_idx, :2] - self.start_position
    magnitude = vector_b.square().sum(1, True).sqrt()
    vector_b = vector_b / magnitude
    return torch.where(magnitude[:, 0] > 1e-3, (vector_a * vector_b).sum(1).abs(), torch.ones_like(magnitude)[:, 0])
  
  def _rew_termination(self):
    return -self.reset_terminated.float()
  
  def _rew_track_lin(self):
    velocity = self.blocky.data.root_lin_vel_b[:, :2]
    target = self.command_speed
    error = (velocity - target).abs().mean(1) / self.cfg.max_walk_speed
    return -error
  
  def _rew_track_ang(self):
    omega = self.angular_vel[:, 2]
    target = self.command_turn 
    error = (omega - target).abs() / self.cfg.max_turn_speed
    return -error
  
  def _rew_flat_orientation(self):
    return self._local_2_world((0.0, 0.0, 1.0))[:, 2]
  
  def _rew_action_rate(self):
    error = (self.actions - self.last_actions).abs().mean(1)
    return -error
  
  def _rew_dof_acc(self):
    error = (self.joint_vel - self.last_joint_vel).abs().mean(1)
    return -error
  
  def _rew_ankle_lim(self):
    normalized = self._normalize_joint_pos(self.joint_pos)
    error = (normalized.abs() - 0.5).clamp(min=0).mean(1)
    return -error
  
  def _rew_joint_pos(self):
    position = self.joint_pos
    target = self.default_joint_pos
    error = (position - target).abs().mean(1)
    return -error
  
  def _rew_height(self):
    return self.blocky.data.body_pos_w[:, self.body_idx, 2]
    
  def _rew_foot_slip(self):
    pass