import time
import numpy as np
import torch
from runner.base_runner import Runner


class EnvRunner(Runner):
    def __init__(self, config):
        super(EnvRunner, self).__init__(config)
        self.warmup_steps = getattr(self.all_args, "start_steps", 1000)
        self.batch_size = getattr(self.all_args, "batch_size", 256)
        self.update_every = getattr(self.all_args, "update_every", 1)

    def run(self):
        self.warmup()
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads
        total_num_steps = 0

        # --- [1] 初始化日志 Buffer ---
        train_infos_buffer = []
        env_infos_buffer = {
            "rewards": [],
            "energy": [],  # 总能耗
            "delay": [],  # 总时延
            "tx_power": [],  # 发射功率
            "local_ratio": [],  # 本地计算比例
            "avg_rate_mbps": [],  # 平均传输速率
            "conn_uav_cnt": [],  # 平均连接 UAV 数量
            "conn_fog_cnt": []  # 平均连接 Fog 数量
        }

        for episode in range(episodes):
            episode_rewards = []

            for step in range(self.episode_length):
                # 1. Collect Actions
                is_warmup = total_num_steps < self.warmup_steps
                values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step, is_warmup)

                # 2. Step Env
                obs, rewards, dones, infos = self.envs.step(actions)

                # 存储数据到 Replay Buffer
                data = (self.obs, actions, rewards, obs, dones, infos)
                self.insert(data)

                # 3. Train
                if not is_warmup and (total_num_steps % self.update_every == 0):
                    train_infos = self.train()
                    if train_infos:
                        train_infos_buffer.append(train_infos[0])

                total_num_steps += self.n_rollout_threads
                self.obs = obs
                episode_rewards.append(rewards)

                # --- [2] 提取并记录详细 Info (使用递归搜索) ---
                self.process_env_infos(infos, env_infos_buffer)

            # --- Episode Finished ---
            env_infos_buffer["rewards"].append(np.mean(episode_rewards))

            # Log to TensorBoard
            if episode % self.log_interval == 0 and episode > 0:
                end = time.time()
                print(f"Ep {episode}/{episodes}, Steps {total_num_steps}, FPS {int(total_num_steps / (end - start))}")

                self.log_tensorboard(train_infos_buffer, env_infos_buffer, total_num_steps)

                # 清空 Buffer (保留 Keys)
                train_infos_buffer = []
                env_infos_buffer = {k: [] for k in env_infos_buffer}

            # Save Model
            if episode % self.save_interval == 0:
                self.save()

            # Evaluate
            if self.use_eval and episode % self.eval_interval == 0 and episode != 0:
                self.eval(total_num_steps)

    def process_env_infos(self, infos, buffer):
        """
        解析新环境返回的丰富 Info 结构。
        改为递归搜索模式，无视包装器造成的嵌套结构差异。
        """
        # 临时累加器
        metrics = {k: [] for k in buffer.keys() if k != "rewards"}

        # 启动递归搜索
        self._recursive_extract(infos, metrics)

        # 将本 Step 所有 Agent 的平均值存入 Buffer
        for k, v in metrics.items():
            if len(v) > 0:
                buffer[k].append(np.mean(v))

    def _recursive_extract(self, data, metrics):
        """
        递归遍历任意嵌套结构 (List/Tuple/Dict)，寻找包含 'E_total' 等关键词的字典。
        """
        if isinstance(data, dict):
            # 1. 检查当前字典是否包含我们需要的数据
            if "E_total" in data:
                metrics["energy"].append(data["E_total"])
            if "T_total" in data:
                metrics["delay"].append(data["T_total"])
            if "Tx_Power_Total" in data:
                metrics["tx_power"].append(data["Tx_Power_Total"])
            if "Local_Ratio" in data:
                metrics["local_ratio"].append(data["Local_Ratio"])

            # 2. 提取 Connections 信息
            if "Connections" in data:
                conns = data["Connections"]
                if isinstance(conns, list):
                    uav_c, fog_c = 0, 0
                    for c in conns:
                        if not isinstance(c, dict): continue
                        if c.get("Type") == "UAV": uav_c += 1
                        if c.get("Type") == "Fog": fog_c += 1

                    metrics["conn_uav_cnt"].append(uav_c)
                    metrics["conn_fog_cnt"].append(fog_c)

            # 3. 关键：继续递归遍历字典的值 (防止 info 被包在 {'n': [data]} 这种结构里)
            for v in data.values():
                if isinstance(v, (dict, list, tuple, np.ndarray)):
                    self._recursive_extract(v, metrics)

        elif isinstance(data, (list, tuple, np.ndarray)):
            # 如果是列表/元组，遍历每个元素继续找
            for item in data:
                self._recursive_extract(item, metrics)

    def log_tensorboard(self, train_infos, env_infos, step):
        """将 Buffer 中的数据写入 TensorBoard"""
        if self.writer is None: return

        # 1. 记录环境指标
        for k, v in env_infos.items():
            if len(v) > 0:
                self.writer.add_scalar(f"env/{k}", np.mean(v), step)
            else:
                # 如果某个指标一直为空，说明提取失败
                pass

        # 2. 记录算法指标
        if len(train_infos) > 0:
            keys = train_infos[0].keys()
            for k in keys:
                val = np.mean([d[k] for d in train_infos])
                self.writer.add_scalar(f"train/{k}", val, step)

        # 打印关键摘要到控制台
        avg_rew = np.mean(env_infos["rewards"]) if len(env_infos["rewards"]) > 0 else 0.0

        # 安全获取平均值
        avg_delay = np.mean(env_infos["delay"]) if len(env_infos["delay"]) > 0 else 0.0
        avg_energy = np.mean(env_infos["energy"]) if len(env_infos["energy"]) > 0 else 0.0
        avg_power = np.mean(env_infos["tx_power"]) if len(env_infos["tx_power"]) > 0 else 0.0

        print(
            f"  Reward: {avg_rew:.4f} | Delay: {avg_delay:.4f} | Energy: {avg_energy:.4f} | Power:{avg_power:.4f}")

    def warmup(self):
        self.obs = self.envs.reset()

    def collect(self, step, is_warmup=False):
        actions = []
        algo = getattr(self.all_args, "algorithm_name", "SAC")
        for agent_id in range(self.num_agents):
            agent_obs = self.obs[:, agent_id, :]
            # === 基准 1: Random (随机策略) ===
            if algo == "Random":
                act_dim = self.envs.action_space[0].shape[0]
                action = np.random.uniform(0.0, 1.0, (self.n_rollout_threads, act_dim))
            # === 基准 2: Greedy (贪婪策略) ===
            elif algo == "Greedy":
                # 逻辑: 满功率 + 全部卸载给信道最好的 AP
                act_dim = self.envs.action_space[0].shape[0]
                n_links = 3
                batch_action = np.zeros((self.n_rollout_threads, act_dim))
                batch_action[:, -1] = 1.0
                basic_dim = 7
                feat_dim = 3
                for t in range(self.n_rollout_threads):
                    gains = []
                    for k in range(n_links):
                        idx = basic_dim + k * feat_dim
                        gains.append(agent_obs[t, idx])
                    best_link = np.argmax(gains)

                    batch_action[t, 1 + best_link] = 1.0

                action = batch_action
            else:
                self.policies[agent_id].policy_net.eval()
                if is_warmup:
                    act_dim = self.policies[agent_id].policy_net.mean_linear.out_features
                    action = np.random.uniform(0.0, 1.0, (self.n_rollout_threads, act_dim))
                else:
                    action = self.policies[agent_id].get_action(agent_obs, deterministic=False)
            actions.append(action)

        actions = np.stack(actions, axis=1)
        return None, actions, None, None, None

    def insert(self, data):
        obs, actions, rewards, next_obs, dones, infos = data
        for agent_id in range(self.num_agents):
            share_obs = obs[:, agent_id, :]
            share_actions = actions[:, agent_id, :]
            share_rewards = rewards[:, agent_id]
            share_next_obs = next_obs[:, agent_id, :]
            share_dones = dones[:, agent_id]

            if self.share_policy:
                self.policies[0].replay_buffer.store(share_obs, share_actions, share_rewards, share_next_obs,
                                                     share_dones)
            else:
                self.policies[agent_id].replay_buffer.store(share_obs, share_actions, share_rewards, share_next_obs,
                                                            share_dones)

    def train(self):
        train_infos = []
        for agent_id in range(self.num_agents):
            if self.share_policy and agent_id > 0:
                train_infos.append(train_infos[0])
                continue
            info = self.policies[agent_id].update(self.batch_size)
            train_infos.append(info)
        return train_infos

    @torch.no_grad()
    def eval(self, total_num_steps):
        eval_rewards = []
        eval_obs = self.eval_envs.reset()
        eval_episode_len = self.all_args.episode_length

        for _ in range(self.all_args.eval_episodes):
            episode_reward = 0
            for _ in range(eval_episode_len):
                actions = []
                for agent_id in range(self.num_agents):
                    agent_obs = eval_obs[:, agent_id, :]
                    action = self.policies[agent_id].get_action(agent_obs, deterministic=True)
                    actions.append(action)
                actions = np.stack(actions, axis=1)
                next_obs, rewards, dones, infos = self.eval_envs.step(actions)
                episode_reward += np.mean(rewards)
                eval_obs = next_obs
            eval_rewards.append(episode_reward)

        avg_reward = np.mean(eval_rewards)
        print(f"--- Eval at step {total_num_steps}: Avg Reward {avg_reward:.4f} ---")
        if self.writer is not None:
            self.writer.add_scalar("eval/average_episode_rewards", avg_reward, total_num_steps)