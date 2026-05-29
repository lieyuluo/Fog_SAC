import gym
from gym import spaces
import numpy as np
from envs.UCCF import UCCF_MultiMatching
from envs.all_sac import all_sac

class ContinuousActionEnv(object):
    """
    连续动作空间环境封装 (适配 SAC + NBO)
    """

    def __init__(self):
        # 实例化物理环境
        self.env = UCCF_MultiMatching()

        self.num_agent = self.env.n_agents
        self.signal_obs_dim = self.env.obs_dim
        self.signal_action_dim = self.env.action_dim  # NBO维度: 1(Local) + Z(CPUs) + 1(Power)

        # 定义空间列表
        self.action_space = []
        self.observation_space = []
        self.share_observation_space = []

        share_obs_dim = 0

        for agent_idx in range(self.num_agent):
            # [关键] 定义连续动作空间 [0, 1]
            # SAC 算法会输出这个范围内的连续值
            self.action_space.append(
                spaces.Box(
                    low=0.0,
                    high=1.0,
                    shape=(self.signal_action_dim,),
                    dtype=np.float32
                )
            )

            # 定义观测空间 (局部观测)
            self.observation_space.append(
                spaces.Box(
                    low=-np.inf,
                    high=+np.inf,
                    shape=(self.signal_obs_dim,),
                    dtype=np.float32
                )
            )
            share_obs_dim += self.signal_obs_dim

        # 定义共享观测空间 (用于 Centralized Critic)
        # 简单将所有智能体的局部观测拼起来作为全局状态
        self.share_observation_space = [
            spaces.Box(
                low=-np.inf,
                high=+np.inf,
                shape=(share_obs_dim,),
                dtype=np.float32
            )
            for _ in range(self.num_agent)
        ]

    def step(self, actions):
        """
        输入: actions (n_agents, action_dim) 连续值
        输出: obs, rewards, dones, infos (均为 numpy array)
        """
        results = self.env.step(actions)
        obs, rews, dones, infos = results

        # 将列表转换为 numpy 数组，形状为 (n_agents, dim)
        return np.stack(obs), np.stack(rews), np.stack(dones), infos

    def reset(self):
        obs = self.env.reset()
        return np.stack(obs)

    def close(self):
        pass

    def render(self, mode="rgb_array"):
        pass

    def seed(self, seed):
        self.env.global_seed = seed