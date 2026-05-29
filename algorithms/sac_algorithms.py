import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from requests.packages import target
from torch.distributions import Normal
import numpy as np
import random
import os


# --- 1. Replay Buffer (保持之前修复后的版本) ---
class SACReplayBuffer:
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


# --- 2. Networks (保持不变) ---
class SoftQNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_size):
        super(SoftQNetwork, self).__init__()
        self.linear1 = nn.Linear(num_inputs + num_actions, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.linear4 = nn.Linear(hidden_size, 1)

    def forward(self, state, action):
        x = torch.cat([state, action], 1)
        x = F.relu(self.linear1(x))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = self.linear4(x)
        return x


class PolicyNetwork(nn.Module):
    def __init__(self, num_inputs, num_actions, hidden_size, log_std_min=-20, log_std_max=1):
        super(PolicyNetwork, self).__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

        self.linear1 = nn.Linear(num_inputs, hidden_size)
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        self.linear3 = nn.Linear(hidden_size, hidden_size)
        self.linear4 = nn.Linear(hidden_size, hidden_size)

        self.mean_linear = nn.Linear(hidden_size, num_actions)
        self.log_std_linear = nn.Linear(hidden_size, num_actions)
        self.apply(self._weights_init)

    def _weights_init(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
            torch.nn.init.constant_(m.bias, 0.0)

        if m == self.mean_linear:
            torch.nn.init.uniform_(m.weight, -1e-3, 1e-3)
            torch.nn.init.constant_(m.bias, 0.0)

    def forward(self, state):
        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        x = F.relu(self.linear3(x))
        x = F.relu(self.linear4(x))

        mean = self.mean_linear(x)
        log_std = self.log_std_linear(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def evaluate(self, state, epsilon=1e-6):
        mean, log_std = self.forward(state)
        std = log_std.exp()
        normal = Normal(0, 1)
        z = normal.sample(mean.shape).to(state.device)
        raw_action = mean + std * z
        action = torch.tanh(raw_action)
        action = (action + 1.0) / 2.0
        log_prob = Normal(mean, std).log_prob(raw_action).sum(dim=1, keepdim=True)
        return action, log_prob

    def get_action(self, state, deterministic):
        state = torch.FloatTensor(state).unsqueeze(0).to(self.linear1.weight.device)
        mean, log_std = self.forward(state)
        if deterministic:
            action = torch.tanh(mean)
        else:
            std = log_std.exp()
            normal = Normal(0, 1)
            z = normal.sample(mean.shape).to(state.device)
            action = torch.tanh(mean + std * z)
        action = (action + 1.0) / 2.0
        return action.detach().cpu().numpy()[0]


# --- 3. SACPolicy ---
class SACPolicy:
    def __init__(self, obs_dim, act_dim, config):
        self.config = config
        self.device = config.device
        self.hidden_size = getattr(config, "hidden_size", 256)

        self.replay_buffer = SACReplayBuffer(obs_dim, act_dim, capacity=getattr(config, "buffer_size", int(1e6)))

        self.soft_q_net1 = SoftQNetwork(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.soft_q_net2 = SoftQNetwork(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.target_soft_q_net1 = SoftQNetwork(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.target_soft_q_net2 = SoftQNetwork(obs_dim, act_dim, self.hidden_size).to(self.device)
        self.policy_net = PolicyNetwork(obs_dim, act_dim, self.hidden_size).to(self.device)
        target_alpha=getattr(config, "initial_alpha", 0.2)
        self.log_alpha = torch.tensor([np.log(target_alpha)], dtype=torch.float32, requires_grad=True, device=self.device)

        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(param.data)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(param.data)

        self.soft_q_criterion = nn.MSELoss()

        lr = getattr(config, "lr", 3e-4)
        alpha_lr = getattr(config,"--alpha_lr",3e-4)
        self.soft_q_optimizer1 = optim.Adam(self.soft_q_net1.parameters(), lr=lr)
        self.soft_q_optimizer2 = optim.Adam(self.soft_q_net2.parameters(), lr=lr)
        self.policy_optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)

        self.target_entropy = -0.5 * act_dim
        self.gamma = getattr(config, "gamma", 0.99)
        self.alpha = target_alpha
        self.soft_tau = getattr(config, "tau", 1e-2)

    def get_action(self, obs, deterministic=False):
        obs_t = torch.FloatTensor(obs).to(self.device)
        with torch.no_grad():
            mean, log_std = self.policy_net.forward(obs_t)
            if deterministic:
                action = torch.tanh(mean)
            else:
                std = log_std.exp()
                normal = Normal(0, 1)
                z = normal.sample(mean.shape).to(self.device)
                action = torch.tanh(mean + std * z)
            action = (action + 1.0) / 2.0
        return action.cpu().numpy()

    def update(self, batch_size=1024):
        if len(self.replay_buffer) < batch_size:
            return {}

        state, action, reward, next_state, done = self.replay_buffer.sample(batch_size)

        state = torch.FloatTensor(state).to(self.device)
        next_state = torch.FloatTensor(next_state).to(self.device)
        action = torch.FloatTensor(action).to(self.device)
        reward = torch.FloatTensor(reward).to(self.device)
        done = torch.FloatTensor(np.float32(done)).to(self.device)

        if reward.dim() == 1: reward = reward.unsqueeze(1)
        if done.dim() == 1: done = done.unsqueeze(1)

        # 1. Alpha Loss
        new_action, log_prob = self.policy_net.evaluate(state)
        with torch.no_grad():
            current_mean, current_log_std = self.policy_net.forward(state)
            current_std = current_log_std.exp()
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        with torch.no_grad():
            self.log_alpha.clamp_(min=np.log(0.002))
        self.alpha = self.log_alpha.exp()

        # 2. Critic Loss
        with torch.no_grad():
            new_next_action, next_log_prob = self.policy_net.evaluate(next_state)
            target_q_min = torch.min(
                self.target_soft_q_net1(next_state, new_next_action),
                self.target_soft_q_net2(next_state, new_next_action)
            ) - self.alpha * next_log_prob
            target_q_value = reward + (1 - done) * self.gamma * target_q_min

        predicted_q_value1 = self.soft_q_net1(state, action)
        predicted_q_value2 = self.soft_q_net2(state, action)
        q_value_loss1 = self.soft_q_criterion(predicted_q_value1, target_q_value)
        q_value_loss2 = self.soft_q_criterion(predicted_q_value2, target_q_value)

        self.soft_q_optimizer1.zero_grad()
        q_value_loss1.backward()
        torch.nn.utils.clip_grad_norm_(self.soft_q_net1.parameters(), max_norm=5.0)
        self.soft_q_optimizer1.step()
        self.soft_q_optimizer2.zero_grad()
        q_value_loss2.backward()
        torch.nn.utils.clip_grad_norm_(self.soft_q_net2.parameters(), max_norm=5.0)
        self.soft_q_optimizer2.step()

        # 3. Actor Loss
        predicted_new_q_value = torch.min(
            self.soft_q_net1(state, new_action),
            self.soft_q_net2(state, new_action)
        )
        policy_loss = (self.alpha * log_prob - predicted_new_q_value).mean()

        self.policy_optimizer.zero_grad()
        policy_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=5.0)
        self.policy_optimizer.step()

        # 4. Soft Update
        for target_param, param in zip(self.target_soft_q_net1.parameters(), self.soft_q_net1.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.soft_tau) + param.data * self.soft_tau)
        for target_param, param in zip(self.target_soft_q_net2.parameters(), self.soft_q_net2.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - self.soft_tau) + param.data * self.soft_tau)

        return {
            "actor_loss": policy_loss.item(),
            "critic_loss": q_value_loss1.item(),  # Q1 loss
            "alpha": self.alpha.item(),
            "alpha_loss": alpha_loss.item(),
            "average_q": predicted_q_value1.mean().item(),
            "log_prob": log_prob.mean().item(),
            "policy_mean": current_mean.mean().item(),
            "policy_std": current_std.mean().item()
        }

    def save(self, path):

        base_path = os.path.splitext(path)[0]  # 去掉 .pt

        torch.save(self.policy_net.state_dict(), base_path + "_actor.pt")
        torch.save(self.soft_q_net1.state_dict(), base_path + "_critic.pt")

        torch.save({
            'policy': self.policy_net.state_dict(),
            'q1': self.soft_q_net1.state_dict(),
            'q2': self.soft_q_net2.state_dict(),
            'alpha': self.log_alpha,
            'policy_opt': self.policy_optimizer.state_dict(),
            'q1_opt': self.soft_q_optimizer1.state_dict()
        }, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self.policy_net.load_state_dict(checkpoint['policy'])
        self.soft_q_net1.load_state_dict(checkpoint['q1'])
        self.soft_q_net2.load_state_dict(checkpoint['q2'])
        self.log_alpha = checkpoint['alpha']