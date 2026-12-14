from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
  experiment_name = "blocky"
  num_steps_per_env = 24
  max_iterations = 3000
  save_interval = 500
    
  actor = RslRlMLPModelCfg(
    hidden_dims=[256, 256, 256],
    activation="elu",
    obs_normalization=True,
    distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
      init_std=0.1,
      std_range=(1e-6, 1e2)))
  
  critic = RslRlMLPModelCfg(
    hidden_dims=[256, 256, 256],
    activation="elu",
    obs_normalization=True)
  
  algorithm = RslRlPpoAlgorithmCfg(
    value_loss_coef=1.0,
    use_clipped_value_loss=True,
    clip_param=0.2,
    entropy_coef=0.01,
    num_learning_epochs=5,
    num_mini_batches=4,
    learning_rate=1e-3,
    schedule="adaptive",
    gamma=0.99,
    lam=0.95,
    desired_kl=0.01,
    max_grad_norm=1.0)
