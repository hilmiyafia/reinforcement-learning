import numpy
from stable_baselines3 import TD3, PPO
from stable_baselines3.common.noise import NormalActionNoise
from env import BlockyEnv

env = BlockyEnv()

n_actions = env.action_space.shape[-1]
action_noise = NormalActionNoise(
  mean=numpy.zeros(n_actions),
  sigma=0.5 * numpy.ones(n_actions))

model = PPO(
  "MlpPolicy",
  env,
  verbose=1)

# model = TD3(
#   "MlpPolicy",
#   env,
#   learning_rate=1e-3,
#   buffer_size=100000,
#   learning_starts=1000,
#   batch_size=256,
#   tau=0.005,
#   gamma=0.99,
#   train_freq=(1, "step"),
#   gradient_steps=1,
#   action_noise=action_noise,
#   verbose=1)

model.learn(total_timesteps=100000)
model.save("my_rl_agent")
