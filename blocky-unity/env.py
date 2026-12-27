import numpy
import requests
import gymnasium as gym

class BlockyEnv(gym.Env):
    
  def __init__(self):
    super().__init__()
    self.action_space = gym.spaces.Box(0.0, 1.0, (6,))
    self.observation_space = gym.spaces.Box(-1.0, 1.0, (24,))
    self.session = requests.Session()
  
  def call(self, name, data=None):
    data = "" if data is None else ",".join([str(x) for x in data])
    response = self.session.get(
      "http://localhost:8080",
      params={"data": f"{name}={data}"})
    result = response.text
    if result != "":
      return numpy.array([float(x) for x in result.split(",")])
    return None
    
  def reset(self, seed=None, options=None):
    super().reset(seed=seed)
    self.call("Reset")
    observation = self.call("Observation")
    info = {}
    return observation, info
  
  def step(self, action):
    self.call("Step", action)
    reward = self.call("Reward")[0]
    terminated = self.call("Terminated")[0]
    truncated = self.call("Truncated")[0]
    observation = self.call("Observation")
    info = {}
    return observation, reward, terminated, truncated, info
    
if __name__ == "__main__":
  response = requests.get(
    "http://localhost:8080",
    params={"data": f"Greet=Jason"})
  print(response.text)
