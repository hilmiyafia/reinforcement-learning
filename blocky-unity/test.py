from env import BlockyEnv

env = BlockyEnv()
obs, info = env.reset()

while True:
  action = env.action_space.sample()
  obs, reward, terminated, truncated, info = env.step(action)
  if terminated > 0.5 or truncated > 0.5:
    obs, info = env.reset()
