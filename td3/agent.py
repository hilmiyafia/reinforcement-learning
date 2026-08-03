import torch
from .model import Critic, Actor

class Agent:

    def __init__(
            self, 
            state_count, 
            action_count, 
            action_scale,  
            memory,
            epsilon=0.3,
            batch_size=32, 
            discount=0.99, 
            critic_update_interval=100, 
            actor_train_interval=3):
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.critic = Critic(state_count, action_count).to(self.device)
        self.critic_target = Critic(state_count, action_count).to(self.device)
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.critic_optimizer = torch.optim.AdamW(self.critic.parameters(), 3e-4)

        self.actor = Actor(state_count, action_count, action_scale).to(self.device)
        self.actor_optimizer = torch.optim.AdamW(self.actor.parameters(), 3e-4)
        self.action_scale = action_scale

        self.memory = memory
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.discount = discount
        self.critic_update_interval = critic_update_interval
        self.actor_train_interval = actor_train_interval
        self.step = 0

    def act(self, state, evaluate):
        with torch.no_grad():
            state = torch.FloatTensor(state).to(self.device)[None]
            self.actor.eval()
            action = self.actor.forward(state)
            self.actor.train()
            if evaluate == False:
                action = self.add_noise(action)
        return action[0].cpu().numpy()

    def add_noise(self, action):
        noise = torch.randn_like(action) * self.action_scale * self.epsilon
        return torch.clamp(action + noise, -self.action_scale, self.action_scale)
 
    def learn(self):
        states, actions, rewards, next_states, dones = self.memory.sample(self.device, self.batch_size)
        rewards = rewards[..., None]
        dones = dones[..., None]

        with torch.no_grad():
            next_actions = self.add_noise(self.actor.forward(next_states))
            next_q = torch.min(*self.critic_target(next_states, next_actions))
            target_q = rewards + (1 - dones) * self.discount * next_q
        current_q1, current_q2 = self.critic(states, actions)
        critic_loss = (current_q1 - target_q).square().mean() + (current_q2 - target_q).square().mean()
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        self.step += 1

        if self.step % self.actor_train_interval == 0:
            new_action = self.actor.forward(states)
            actor_loss = -torch.min(*self.critic(states, new_action)).mean()
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

        if self.step % self.critic_update_interval == 0:
            with torch.no_grad():
                self.critic_target.load_state_dict(self.critic.state_dict())

    def save(self, path):
        data = {
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "actor": self.actor.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "action_scale": self.action_scale,
            "epsilon": self.epsilon,
            "batch_size": self.batch_size,
            "discount": self.discount,
            "critic_update_interval": self.critic_update_interval,
            "actor_train_interval": self.actor_train_interval,
            "step": self.step}
        torch.save(data, path)
    
    def load(self, path):
        data = torch.load(path)
        self.critic.load_state_dict(data["critic"])
        self.critic_target.load_state_dict(data["critic_target"])
        self.critic_optimizer.load_state_dict(data["critic_optimizer"])
        self.actor.load_state_dict(data["actor"])
        self.actor_optimizer.load_state_dict(data["actor_optimizer"])
        self.action_scale = data["action_scale"]
        self.epsilon = data["epsilon"]
        self.batch_size = data["batch_size"]
        self.discount = data["discount"]
        self.critic_update_interval = data["critic_update_interval"]
        self.actor_train_interval = data["actor_train_interval"]
        self.step = data["step"]
