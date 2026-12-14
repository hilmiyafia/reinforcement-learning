import gymnasium as gym

gym.register(
  id="Blocky-Direct-v0",
  entry_point="tasks.env:BlockyEnv",
  kwargs={
    "env_cfg_entry_point": "tasks.env:BlockyEnvCfg"})
