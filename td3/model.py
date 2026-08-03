import torch

def create_block(c_in, c_out):
    return [
        torch.nn.Linear(c_in, c_out),
        torch.nn.LayerNorm(c_out),
        torch.nn.SiLU()]

class Critic(torch.nn.Module):

    def __init__(self, state_count, action_count):
        super().__init__()
        self.q1 = torch.nn.Sequential(
            *create_block(state_count + action_count, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            torch.nn.Linear(256, 1))
        self.q2 = torch.nn.Sequential(
            *create_block(state_count + action_count, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            torch.nn.Linear(256, 1))
       
    def forward(self, state, action):
        buffer = torch.cat((state, action), 1)
        return self.q1(buffer), self.q2(buffer)

class Actor(torch.nn.Module):

    def __init__(self, state_count, action_count, action_scale):
        super().__init__()
        self.layers = torch.nn.Sequential(
            *create_block(state_count, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            *create_block(256, 256),
            torch.nn.Linear(256, action_count),
            torch.nn.Tanh())
        self.action_scale = torch.nn.Buffer(torch.as_tensor(action_scale))

    def forward(self, state):
        return self.layers(state) * self.action_scale
