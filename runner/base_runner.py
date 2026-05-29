import time
import os
import numpy as np
import torch
from tensorboardX import SummaryWriter




def _t2n(x):
    if isinstance(x, np.ndarray):
        return x
    elif isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    else:
        return x


class Runner:
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config.get("eval_envs", None)
        self.device = config.get("device", torch.device("cpu"))
        self.run_dir = config.get("run_dir", None)
        self.num_agents = config["num_agents"]

        # Parameters
        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.hidden_size = self.all_args.hidden_size

        # Interval
        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval

        # Dir
        self.model_dir = self.all_args.model_dir
        if self.run_dir is not None:
            self.log_dir = str(self.run_dir / "logs")
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)
            self.writer = SummaryWriter(self.log_dir)
            self.save_dir = str(self.run_dir / "models")
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)
        else:
            self.writer = None
            self.save_dir = getattr(self.all_args, "save_dir", "./models")
            if not os.path.exists(self.save_dir):
                os.makedirs(self.save_dir)

        # Policy Sharing
        self.share_policy = self.all_args.share_policy

        # Observation Space Setup
        if isinstance(self.envs.observation_space, list):
            self.observation_space = self.envs.observation_space
        else:
            self.observation_space = [self.envs.observation_space] * self.num_agents

        # Action Space Setup
        if isinstance(self.envs.action_space, list):
            self.action_space = self.envs.action_space
        else:
            self.action_space = [self.envs.action_space] * self.num_agents

        # Initialize Policies
        self.policies = []
        for agent_id in range(self.num_agents):
            if self.share_policy and agent_id > 0:
                self.policies.append(self.policies[0])
                continue

            obs_space = self.observation_space[agent_id]
            act_space = self.action_space[agent_id]

            # Obs Dim
            if hasattr(obs_space, 'shape'):
                obs_dim = obs_space.shape[0]
            else:
                obs_dim = obs_space.n

            # Action Dim (Adapt for Box/Continuous)
            if hasattr(act_space, 'shape'):
                # Continuous Action Space (NBO)
                act_dim = act_space.shape[0]
            elif hasattr(act_space, 'n'):
                # Discrete Action Space
                act_dim = act_space.n
            else:
                act_dim = 1

            # Create SAC Policy
            # all_args needs to carry: hidden_size, lr, gamma, tau, alpha params
            self.all_args.device = self.device
            if self.all_args.algorithm_name == "DDPG":
                from algorithms.ddpg_algorithms import DDPGContrastPolicy as DDPGPolicy
                policy = DDPGPolicy(obs_dim, act_dim, self.all_args)
            elif self.all_args.algorithm_name == "PPO":
                from algorithms.ppo_algorithms import PPOContrastPolicy as PPOPolicy
                policy = PPOPolicy(obs_dim,act_dim,self.all_args)
            elif self.all_args.algorithm_name == "TD3":
                from algorithms.td3_algorithms import TD3ContrastPolicy as TD3Policy
                policy = TD3Policy(obs_dim,act_dim,self.all_args)
            else:
                from algorithms.sac_algorithms import SACPolicy
                policy = SACPolicy(obs_dim, act_dim, self.all_args)

            self.policies.append(policy)

        # Restore model if needed
        if self.model_dir is not None:
            self.restore()

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    def train(self):
        raise NotImplementedError

    def log_train(self, train_infos, total_num_steps):
        for agent_id in range(self.num_agents):
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                if self.writer is not None:
                    self.writer.add_scalar(agent_k, v, total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        for k, v in env_infos.items():
            if self.writer is not None:
                self.writer.add_scalar(k, v, total_num_steps)

    def save(self):
        for agent_id in range(self.num_agents):
            if self.share_policy and agent_id > 0:
                continue
            policy_actor = self.policies[agent_id]
            # Save policy to path
            p_save_path = os.path.join(self.save_dir, f"agent{agent_id}_model.pt")
            policy_actor.save(p_save_path)

    def restore(self):
        for agent_id in range(self.num_agents):
            if self.share_policy and agent_id > 0:
                continue
            p_load_path = os.path.join(self.model_dir, f"agent{agent_id}_model.pt")
            if os.path.exists(p_load_path):
                self.policies[agent_id].load(p_load_path)
                print(f"Agent {agent_id} model restored from {p_load_path}")