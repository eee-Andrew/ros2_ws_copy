# sddpg_agent.py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections import deque


def weights_init_(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight)
        nn.init.constant_(m.bias, 0)


class Actor(nn.Module):
    def __init__(self, su_dim=3, so_dim=12, sg_dim=4, action_dim=3):
        super(Actor, self).__init__()
        
        # Subnetwork 1: Obstacle perception (s_o)
        self.obs_branch = nn.Sequential(
            nn.Linear(so_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )
        
        # Subnetwork 2: Goal guidance (s_g)
        self.goal_branch = nn.Sequential(
            nn.Linear(sg_dim, 32), nn.ReLU(),
            nn.Linear(32, 16), nn.ReLU()
        )
        
        # Global network: Merge all (16+16+su_dim -> 64 -> action)
        self.global_net = nn.Sequential(
            nn.Linear(16 + 16 + su_dim, 64), nn.ReLU(),
            nn.Linear(64, action_dim), nn.Tanh()
        )
        self.apply(weights_init_)

    def forward(self, su, so, sg):
        ao = self.obs_branch(so)
        ag = self.goal_branch(sg)
        x = torch.cat([ao, ag, su], dim=-1)
        return self.global_net(x)


class Critic(nn.Module):
    def __init__(self, su_dim=3, so_dim=12, sg_dim=4, action_dim=3):
        super(Critic, self).__init__()
        input_dim = su_dim + so_dim + sg_dim + action_dim
        self.q_net = nn.Sequential(
            nn.Linear(input_dim, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1))
        self.apply(weights_init_)

    def forward(self, su, so, sg, action):
        x = torch.cat([su, so, sg, action], dim=-1)
        return self.q_net(x)


class ReplayBuffer:
    def __init__(self, max_size=100000):
        self.buffer = deque(maxlen=max_size)

    def push(self, data):
        self.buffer.append(data)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (np.array(state), np.array(action), np.array(reward),
                np.array(next_state), np.array(done))

    def __len__(self):
        return len(self.buffer)


class OUNoise:
    def __init__(self, size, mu=0, theta=0.15, sigma=0.2):
        self.size = size
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.reset()

    def reset(self):
        self.state = np.ones(self.size) * self.mu

    def sample(self):
        dx = self.theta * (self.mu - self.state) + self.sigma * np.random.randn(self.size)
        self.state += dx
        return self.state


class SDDPG:
    def __init__(self, state_dim, action_dim, device):
        self.device = device
        
        # Paper's dimensions: s_o=12, s_g=4, s_u=3
        so_dim, sg_dim, su_dim = 12, 4, 3
        
        # Actor and Critic networks
        self.actor = Actor(su_dim, so_dim, sg_dim, action_dim).to(device)
        self.actor_target = Actor(su_dim, so_dim, sg_dim, action_dim).to(device)
        self.critic = Critic(su_dim, so_dim, sg_dim, action_dim).to(device)
        self.critic_target = Critic(su_dim, so_dim, sg_dim, action_dim).to(device)

        # Initialize target networks
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=1e-4)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=1e-3)

        # Replay buffer and noise
        self.replay_buffer = ReplayBuffer(max_size=100000)
        self.noise = OUNoise(action_dim)
        
        # Hyperparameters
        self.gamma = 0.99
        #self.tau = 0.001
        self.tau = 0.01
        # Exploration settings (decay applied per episode in the train loop)
        self.epsilon = 0.7
        self.epsilon_decay = 0.98  # multiplicative decay per episode
        self.epsilon_min = 0.1
        
        # Normalization scales
        self.lidar_scale = 5.0   # MAX_DISTANCE from environment
        self.pos_scale = 50.0    # For normalizing positions/distances

    def select_action(self, state, explore=True):
        state = torch.FloatTensor(state).to(self.device)
        
        # Split according to paper: [s_o(12), s_u(3), s_g(4)]
        so = state[:12].unsqueeze(0)      # LiDAR (obstacle)
        su = state[12:15].unsqueeze(0)    # Internal state (velocity, heading, omega)
        sg = state[15:19].unsqueeze(0)    # Goal state (4 values)
        
        # Normalize LiDAR
        so = torch.clamp(so, 0.0, 4.5)
        so = (so + torch.rand_like(so) * 0.01) / self.lidar_scale
        
        # Don't normalize su - it contains velocity and angles that are already reasonable
        # Normalize goal distances/angles
        sg = sg / self.pos_scale
        
        action = self.actor(su, so, sg).cpu().data.numpy().flatten()
        if explore:
            action += self.epsilon * self.noise.sample()
        return np.clip(action, -1.0, 1.0)

    def update(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return

        s, a, r, s_, d = self.replay_buffer.sample(batch_size)
        s = torch.FloatTensor(s).to(self.device)
        a = torch.FloatTensor(a).to(self.device)
        r = torch.FloatTensor(r).unsqueeze(1).to(self.device)
        s_ = torch.FloatTensor(s_).to(self.device)
        d = torch.FloatTensor(1 - d).unsqueeze(1).to(self.device)

        # State splitting for batch processing: [s_o(12), s_u(3), s_g(4)]
        so, su, sg = s[:, :12], s[:, 12:15], s[:, 15:19]
        so_, su_, sg_ = s_[:, :12], s_[:, 12:15], s_[:, 15:19]

        # Normalize inputs (same as select_action)
        so = torch.clamp(so, 0.0, 4.5)
        so = (so + torch.rand_like(so) * 0.01) / self.lidar_scale
        sg = sg / self.pos_scale

        so_ = torch.clamp(so_, 0.0, 4.5)
        so_ = (so_ + torch.rand_like(so_) * 0.01) / self.lidar_scale
        sg_ = sg_ / self.pos_scale

        # Critic update
        with torch.no_grad():
            a_ = self.actor_target(su_, so_, sg_)
            q_target = self.critic_target(su_, so_, sg_, a_)
            y = r + d * self.gamma * q_target

        q = self.critic(su, so, sg, a)
        critic_loss = F.smooth_l1_loss(q, y)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor update
        a_pred = self.actor(su, so, sg)
        actor_loss = -self.critic(su, so, sg, a_pred).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Soft update target networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        # No epsilon decay here; applied per episode in training loop
