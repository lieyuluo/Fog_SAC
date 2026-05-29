# Fog_SAC/algorithms/ddpg_contrast.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os


# --- 1. OU Noise ---
class OUNoise:
    """Ornstein-Uhlenbeck过程：用于连续动作空间的探索噪声"""

    def __init__(self, action_dimension, scale=0.1, mu=0, theta=0.15, sigma=0.4):
        self.action_dimension = action_dimension
        self.scale = scale
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(self.action_dimension) * self.mu
        self.reset()

    def reset(self):
        self.state = np.ones(self.action_dimension) * self.mu

    def noise(self):
        x = self.state
        dx = self.theta * (self.mu - x) + self.sigma * np.random.randn(len(x))
        self.state = x + dx
        return self.state * self.scale


# --- 2. 经验回放缓冲区 ---
class DDPGReplayBuffer:
    def __init__(self, obs_shape, act_shape, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def store(self, state, action, reward, next_state, done):
        if isinstance(state, np.ndarray) and state.ndim > 1:
            for i in range(len(state)):
                self._push(state[i], action[i], reward[i], next_state[i], done[i])
        else:
            self._push(state, action, reward, next_state, done)

    def _push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = int((self.position + 1) % self.capacity)

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)


# --- 3. 神经网络 ---
class DDPGActor(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_size):
        super(DDPGActor, self).__init__()
        self.linear1 = nn.Linear(num_inputs, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.mean_linear = nn.Linear(hidden_size, num_actions)

        self.apply(self._weights_init)

    def _weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, state):
        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        x = torch.tanh(self.mean_linear(x))
        action = (x + 1.0) / 2.0  # 将输出映射到[0,1]范围
        return action


class DDPGCritic(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_size):
        super(DDPGCritic, self).__init__()
        self.linear1 = nn.Linear(num_inputs + num_actions, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, 1)

        self.apply(self._weights_init)

    def _weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = self.linear3(x)
        return x


# --- 4. DDPG策略 ---
class DDPGContrastPolicy:
    def __init__(self, obs_dim, act_dim, config):
        self.config = config
        self.device = config.device
        self.hidden_size = getattr(config, "hidden_size", 256)
        self.act_dim = act_dim
        self.noise_scale = 0.3
        self.noise_decay = 0.9999
        self.min_noise = 0.01
        # 初始化网络
        self.actor = DDPGActor(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.actor_target = DDPGActor(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.critic = DDPGCritic(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.critic_target = DDPGCritic(obs_dim, act_dim, self.hidden_size).to(self.device)

        # 复制参数到目标网络
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.policy_net = self.actor

        # 初始化经验回放缓冲区
        buffer_size = getattr(config, "buffer_size", int(1e6))
        self.replay_buffer = DDPGReplayBuffer(obs_dim, act_dim, capacity=buffer_size)

        # 优化器
        lr = getattr(config, "lr", 3e-4)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 算法参数
        self.gamma = getattr(config, "gamma", 0.99)
        self.tau = getattr(config, "tau", 0.005)

        # 探索噪声
        self.noise = OUNoise(act_dim, scale=0.5)

    def get_action(self, obs, deterministic=False):
        state = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]

        if not deterministic:
            noise = self.noise.noise()
            action = np.clip(action + noise, 0.0, 1.0)
        if self.noise.scale > self.min_noise:
            self.noise.scale *= self.noise_decay
        return action

    def reset_noise(self):
        self.noise.reset()

    def update(self, batch_size=256):
        if len(self.replay_buffer) < batch_size:
            return {}

        # 从缓冲区采样
        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)

        # 转换为张量
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device).view(-1, 1)
        done = torch.FloatTensor(np.float32(done)).to(self.device).view(-1, 1)

        # --- 更新Critic ---
        with torch.no_grad():
            next_action = self.actor_target(next_state)
            target_q = self.critic_target(next_state, next_action)
            target_value = reward + (1 - done) * self.gamma * target_q

        current_q = self.critic(state, action)
        critic_loss = F.mse_loss(current_q, target_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # --- 更新Actor ---
        for p in self.critic.parameters():
            p.requires_grad = False

        actor_loss = -self.critic(state, self.actor(state)).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
        self.actor_optimizer.step()

        for p in self.critic.parameters():
            p.requires_grad = True

        # --- 软更新目标网络 ---
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item(),
            "average_q": current_q.mean().item()
        }

    def save(self, path):
        base_path = os.path.splitext(path)[0]
        torch.save(self.actor.state_dict(), base_path + "_actor.pt")
        torch.save(self.critic.state_dict(), base_path + "_critic.pt")

        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_opt': self.actor_optimizer.state_dict(),
            'critic_opt': self.critic_optimizer.state_dict()
        }, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_opt'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_opt'])