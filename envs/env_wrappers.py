"""
多环境并行包装器
适配多智能体环境 (Multi-Agent Envs)
"""
import numpy as np


class DummyVecEnv():
    def __init__(self, env_fns):
        """
        env_fns: 一个包含函数的列表，每个函数调用后返回一个环境实例 (ContinuousActionEnv)
        """
        self.envs = [fn() for fn in env_fns]  # 创建多个环境实例
        env = self.envs[0]

        self.num_envs = len(env_fns)
        self.observation_space = env.observation_space
        self.share_observation_space = env.share_observation_space
        self.action_space = env.action_space
        self.actions = None

    def step(self, actions):
        """
        同步执行 Step
        actions: (n_threads, n_agents, action_dim)
        """
        self.step_async(actions)
        return self.step_wait()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        # 遍历所有并行环境，分别执行 step
        # zip(self.actions, self.envs) 将动作切片分配给对应的环境
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]

        # 解包结果
        # obs shape: (n_threads, n_agents, obs_dim)
        obs, rews, dones, infos = map(np.array, zip(*results))

        # 处理 done 状态，如果 done 则自动 reset (Gym 标准行为)
        for (i, done) in enumerate(dones):
            # done 可能是 bool (单智能体) 或 array (多智能体)
            if 'bool' in done.__class__.__name__:
                if done:
                    obs[i] = self.envs[i].reset()
            else:
                if np.all(done):
                    obs[i] = self.envs[i].reset()

        self.actions = None
        return obs, rews, dones, infos

    def reset(self):
        # 重置所有环境
        # 返回 shape: (n_threads, n_agents, obs_dim)
        obs = [env.reset() for env in self.envs]
        return np.array(obs)

    def close(self):
        for env in self.envs:
            env.close()

    def render(self, mode="human"):
        if mode == "rgb_array":
            return np.array([env.render(mode=mode) for env in self.envs])
        elif mode == "human":
            for env in self.envs:
                env.render(mode=mode)
        else:
            raise NotImplementedError