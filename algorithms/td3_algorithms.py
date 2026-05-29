# Fog_SAC/algorithms/td3_contrast.py
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
import random
import os
from algorithms.ddpg_algorithms import DDPGActor, DDPGReplayBuffer, OUNoise  # 复用DDPG的基础组件


# 双Critic网络（TD3核心）
class TD3Critic(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_size):
        super(TD3Critic, self).__init__()
        # Critic 1
        self.linear1 = nn.Linear(num_inputs + num_actions, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, 1)
        # Critic 2
        self.linear4 = nn.Linear(num_inputs + num_actions, hidden_size)
        self.linear5 = nn.Linear(hidden_size, hidden_size)
        self.linear6 = nn.Linear(hidden_size, 1)

        self.apply(self._weights_init)

    def _weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        # Critic 1输出
        q1 = F.relu(self.linear1(x))
        q1 = F.relu(self.linear2(q1))
        q1 = self.linear3(q1)
        # Critic 2输出
        q2 = F.relu(self.linear4(x))
        q2 = F.relu(self.linear5(q2))
        q2 = self.linear6(q2)
        return q1, q2

    def q1_forward(self, state, action):
        # 仅用于Actor更新（用第一个Critic）
        x = torch.cat([state, action], 1)
        q1 = F.relu(self.linear1(x))
        q1 = F.relu(self.linear2(q1))
        q1 = self.linear3(q1)
        return q1


# TD3策略（接口与DDPG完全一致）
class TD3ContrastPolicy:
    def __init__(self, obs_dim, act_dim, config):
        self.config = config
        self.device = config.device
        self.hidden_size = getattr(config, "hidden_size", 256)
        self.act_dim = act_dim

        # 复用DDPG的Actor
        self.actor = DDPGActor(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.actor_target = DDPGActor(obs_dim, act_dim, self.hidden_size).to(self.device)
        # TD3双Critic
        self.critic = TD3Critic(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.critic_target = TD3Critic(obs_dim, act_dim, self.hidden_size).to(self.device)

        # 复制参数到目标网络
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.policy_net = self.actor

        # 复用DDPG的经验回放
        buffer_size = getattr(config, "buffer_size", int(1e6))
        self.replay_buffer = DDPGReplayBuffer(obs_dim, act_dim, capacity=buffer_size)

        # 优化器
        lr = getattr(config, "lr", 3e-4)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # TD3核心参数（兼容原有配置）
        self.gamma = getattr(config, "gamma", 0.99)
        self.tau = getattr(config, "tau", 0.005)
        self.policy_delay = getattr(config, "policy_delay", 2)  # Actor延迟更新步数
        self.noise_clip = getattr(config, "noise_clip", 0.5)  # 目标动作噪声裁剪
        self.policy_noise = getattr(config, "policy_noise", 0.2)  # 目标动作噪声
        self.update_cnt = 0  # 计数控制Actor更新

        # 探索噪声（复用DDPG的OU噪声）
        self.noise = OUNoise(act_dim, scale=0.1)

    def get_action(self, obs, deterministic=False):
        # 与DDPG接口完全一致
        state = torch.FloatTensor(obs).to(self.device).unsqueeze(0)
        with torch.no_grad():
            action = self.actor(state).cpu().numpy()[0]
        if not deterministic:
            noise = self.noise.noise()
            action = np.clip(action + noise, 0.0, 1.0)
        return action

    def reset_noise(self):
        self.noise.reset()

    def update(self, batch_size=256):
        if len(self.replay_buffer) < batch_size:
            return {}
        self.update_cnt += 1

        # 采样数据（与DDPG一致）
        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)
        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device).view(-1, 1)
        done = torch.FloatTensor(np.float32(done)).to(self.device).view(-1, 1)

        # --- 1. 更新Critic（与DDPG的核心区别）---
        with torch.no_grad():
            # 目标动作添加噪声（TD3优化1）
            noise = (torch.randn_like(action) * self.policy_noise).clamp(-self.noise_clip, self.noise_clip)
            next_action = (self.actor_target(next_state) + noise).clamp(0.0, 1.0)
            # 双Critic取最小值（TD3优化2）
            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.min(target_q1, target_q2)
            target_value = reward + (1 - done) * self.gamma * target_q

        # 双Critic损失
        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_value) + F.mse_loss(current_q2, target_value)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=1.0)
        self.critic_optimizer.step()

        # --- 2. 延迟更新Actor（TD3优化3）---
        actor_loss = None
        if self.update_cnt % self.policy_delay == 0:
            for p in self.critic.parameters():
                p.requires_grad = False

            actor_loss = -self.critic.q1_forward(state, self.actor(state)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=1.0)
            self.actor_optimizer.step()

            # 软更新目标网络
            for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
            for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
                target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

            for p in self.critic.parameters():
                p.requires_grad = True

        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item() if actor_loss is not None else 0.0,
            "average_q": (current_q1 + current_q2).mean().item() / 2.0
        }

    # 复用DDPG的save/load方法（接口一致）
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