import gym
from gym import spaces
import numpy as np
import math

from sympy.core.random import random


class all_sac(object):
    def __init__(self, render: bool = False, seed: int = 37, ablation_mode="default", **kwargs):
        self._render = render
        self.global_seed = seed
        np.random.seed(seed)

        self.ablation_mode = ablation_mode
        """
        default:默认训练
        Local_only：完全本地卸载
        fixed_power：固定卸载功率最大化
        no_matching:随机分配AP
        """

        # --- [1] 系统参数 ---
        self.n_agents = kwargs.get('n_agents', 5)  # 用户数
        self.n_uavs = 6
        self.n_fogs = 6
        self.n_aps = self.n_uavs + self.n_fogs

        # === 关键参数：多连接限制 ===
        self.ap_quota = 3  # 一个 AP 最多能服务多少用户 (AP Capacity)
        self.user_conn_limit = kwargs.get('user_conn_limit',3)  # 一个用户最多能同时连多少 AP (Multi-homing limit)
        self.target_val = kwargs.get('Data Size', 1.0)
        # ===========================

        # --- [物理层参数] ---
        self.map_size = 2000.0
        self.h_uav = 100.0  # UAV 飞行高度
        self.h_user = 1.5  # 用户高度
        self.P_max = kwargs.get('P_max',1.0)  # 最大发射功率 (W)
        self.kappa = 1e-29  # 能耗系数

        # D2D / User-to-Fog Parameters
        self.B_D = 8e5  # Bandwidth of D2D/G2G links (Hz)
        self.g0 = 1e-4  # Channel power gain at reference distance 1m

        # G2A Channel Model Parameters
        self.fc = 2e9  # Carrier frequency (Hz)
        self.c = 3e8  # Speed of light (m/s)
        self.B_G = 1e6  # Bandwidth of G2A links (Hz)
        self.N0_dBm = -174  # Noise power spectral density (dBm/Hz)
        self.N0 = (10 ** ((self.N0_dBm - 30) / 10)) * self.B_G  # Noise power (Watts)
        self.a = 9.61
        self.b = 0.16
        self.eta_los = 1.0  # LoS case
        self.eta_nlos = 20.0  # NLoS case

        self.init_physics()

        # --- [2] 动作空间 (SAC) ---
        # 动作 = [Logits_Local, Logits_AP1, ..., Logits_AP_K, Power]
        # 维度 = 1 (Local) + user_conn_limit (APs) + 1 (Power)
        self.ratio_dim = 1 + self.n_aps
        self.action_dim = self.ratio_dim + 1

        self.action_space = spaces.Tuple(tuple(
            [spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(self.action_dim,),
                        dtype=np.float32)] * self.n_agents
        ))

        # --- [3] 观测空间 ---
        # 基础(7) + 每个连接槽位的AP信息(3 * K)Gain, Cap, Queue
        # 基础状态: [Task_size, Density, f_local, E_total, T_total，T_max,tx_power]
        self.obs_dim = 7 + (3 * self.n_aps)

        self.observation_space = spaces.Tuple(tuple(
            [spaces.Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)] * self.n_agents
        ))
        self.step_num = 0

    def init_physics(self):
        # 初始化位置
        self.locations_users = np.random.uniform(0, self.map_size, (self.n_agents, 2))
        self.locations_uavs = np.zeros((self.n_uavs, 3))
        self.locations_uavs[:, 0:2] = np.random.uniform(0, self.map_size, (self.n_uavs, 2))
        self.locations_uavs[:, 2] = self.h_uav
        self.locations_fogs = np.random.uniform(0, self.map_size, (self.n_fogs, 2))

        # 初始化资源属性
        self.R_user = np.random.uniform(2e9, 4e9, [self.n_agents])  # 本地频率
        min_size, max_size = 8e5, 3e6
        min_dens, max_dens = 300, 1000
        min_time, max_time = 0.5, 1.0
        self.Task_size = np.random.uniform(min_size, max_size, [self.n_agents]) * self.target_val
        self.Task_density = np.random.uniform(min_dens, max_dens, [self.n_agents])
        current_cycles = self.Task_size * self.Task_density
        min_cycles = min_size * min_dens
        max_cycles = max_size * max_dens
        cycle_ratio = (current_cycles - min_cycles) / (max_cycles - min_cycles)
        self.t_max = min_time + cycle_ratio * (max_time - min_time)

        # AP 计算能力
        self.F_uav = np.random.uniform(3e9, 5e9, [self.n_uavs])
        self.F_fog = np.random.uniform(5e9, 7e9, [self.n_fogs])

        # AP 负载
        self.ap_queues = np.zeros(self.n_aps)

    def _get_all_observations(self):
        """
        生成所有 Agent 的观测，包含所有 AP 的 (Gain, Cap, Queue)
        """
        obs_list = []

        # 预计算所有链路的增益，避免重复计算
        # 简单起见，这里直接双重循环，也可以用矩阵优化
        for i in range(self.n_agents):
            user_loc = self.locations_users[i]
            ap_feats = []

            for j in range(self.n_aps):
                # 区分 UAV 和 Fog
                if j < self.n_uavs:
                    ap_loc = self.locations_uavs[j]
                    raw_cap = self.F_uav[j]
                    g = self.calculate_g2a_gain(user_loc, ap_loc)
                else:
                    fog_idx = j - self.n_uavs
                    ap_loc = self.locations_fogs[fog_idx]
                    raw_cap = self.F_fog[fog_idx]
                    g = self.calculate_d2d_gain(user_loc, ap_loc)

                raw_queue = self.ap_queues[j]

                # 归一化特征
                norm_g = self._norm_log_gain(g)
                norm_cap = self._norm_linear(raw_cap, 3e9, 7e9)
                norm_queue = self._norm_linear(raw_queue, 0.0, 2.0)

                ap_feats.extend([norm_g, norm_cap, norm_queue])

            # 基础状态 (保持不变)
            basic_state = [
                self._norm_linear(self.Task_size[i], 8e5, 3e6),
                self._norm_linear(self.Task_density[i], 300, 1000),
                self._norm_linear(self.R_user[i], 2e9, 4e9),
                self._norm_linear(self.t_max[i], 0.5, 1.0),
                0.0,  # 初始 E/T 设为0，step中会更新
                0.0,
                0.0
            ]

            # 拼接: [Basic, AP1_Feat, AP2_Feat, ..., AP_M_Feat]
            obs = np.concatenate([basic_state, ap_feats])
            obs_list.append(obs)

        return obs_list

    def calculate_g2a_gain(self, user_loc, ap_loc):
        """
        计算 G2A 信道增益 g_{k,v}
        """
        # 1. 计算 3D 距离
        # ap_loc 假设包含高度 [x, y, h]
        h = ap_loc[2] if len(ap_loc) > 2 else self.h_uav
        dist_2d = np.sqrt(np.sum((user_loc[:2] - ap_loc[:2]) ** 2))
        d_kv = np.sqrt(dist_2d ** 2 + h ** 2)

        if d_kv == 0:
            theta = 90.0
        else:
            sin_theta = np.clip(h / d_kv, -1.0, 1.0)
            theta = np.degrees(np.arcsin(sin_theta))

        # P_LoS calculation
        p_los = 1.0 / (1.0 + self.a * np.exp(-self.b * (theta - self.a)))
        p_nlos = 1.0 - p_los

        # Path Loss
        # 20log(4pi/c) + 20log(fc) + 20log(d_kv)
        fspl = 20 * np.log10(4 * np.pi * self.fc / self.c) + 20 * np.log10(d_kv)

        pl_los = fspl + self.eta_los
        pl_nlos = fspl + self.eta_nlos

        pl_avg_db = p_los * pl_los + p_nlos * pl_nlos
        g_kv = 10 ** (-pl_avg_db / 10.0)

        return g_kv

    def calculate_g2a_rate(self, user_loc, uav_loc, p_k, interference=0.0):
        """
        计算 G2A 上行链路速率
        """
        g_kv = self.calculate_g2a_gain(user_loc, uav_loc)
        if g_kv == 0.0:
            return 0.0
        signal = p_k * g_kv
        noise_plus_interference = interference + self.N0
        rate = self.B_G * np.log2(1 + signal / noise_plus_interference)
        return rate

    def calculate_d2d_gain(self, user_loc, fog_loc):
        """
        计算 User-to-Fog (D2D模式) 的信道增益
        """
        dist_sq = np.sum((user_loc[:2] - fog_loc[:2]) ** 2)
        dist = np.sqrt(dist_sq)
        dist_sq = max(dist_sq, 1.0)
        g_kk = self.g0 / dist_sq
        return g_kk

    def calculate_d2d_rate(self, user_loc, fog_loc, p_k, interference=0.0):
        """
        计算 User-to-Fog 速率
        """
        g_kk = self.calculate_d2d_gain(user_loc, fog_loc)
        if g_kk == 0.0:
            return 0.0
        signal = p_k * g_kk
        noise_plus_interference = interference + self.N0
        rate = self.B_D * np.log2(1 + signal / noise_plus_interference)
        return rate

    def _norm_linear(self, val, min_v, max_v):
        return np.clip((val - min_v) / (max_v - min_v + 1e-8), 0.0, 1.0)

    def _norm_log_gain(self, g):
        # 假设增益范围 -120dB 到 -40dB (Typical Path Loss)
        if g <= 1e-20: return 0.0
        g_db = 10 * np.log10(g)
        return self._norm_linear(g_db, -120.0, -40.0)

    def step(self, actions):
        self.step_num += 1

        rewards = np.zeros((self.n_agents, 1))
        # 注意：next_obs 的生成应该在所有状态更新后进行
        infos = []

        for i in range(self.n_agents):
            user_loc = self.locations_users[i]
            act = actions[i]

            # --- [解析动作] ---
            # act结构: [Local, AP_0, AP_1, ..., AP_M-1, Power]
            logit_local = act[0]
            logits_aps = act[1: 1 + self.n_aps]  # 针对所有AP的打分
            raw_power = np.clip(act[-1], 0.0, 1.0)

            # --- [核心: Top-K 选择逻辑] ---
            # 找出 logits 最大的 user_conn_limit 个 AP 的索引
            top_k_indices = np.argsort(logits_aps)[-self.user_conn_limit:][::-1]

            # --- [构建 Softmax Mask] ---
            mask = np.full(1 + self.n_aps, -1e9)  # 全部初始化为负无穷

            mask[0] = logit_local  # 本地总是可选
            for ap_idx in top_k_indices:
                mask[1 + ap_idx] = logits_aps[ap_idx]  # 激活选中的 AP

            # Softmax
            exp_logits = np.exp(mask - np.max(mask))
            ratios = exp_logits / np.sum(exp_logits)

            beta_local = ratios[0]
            # 这里 ratios[1:] 对应的是 AP0 ~ AP_M-1 的比例
            beta_all_aps = ratios[1:]

            tx_power_total = raw_power * self.P_max
            sum_beta_off = np.sum(beta_all_aps)  # 用于分配功率

            # --- [物理计算] ---
            total_cycles = self.Task_size[i] * self.Task_density[i]
            delays = []
            energy = 0.0

            # A. 本地计算
            if beta_local > 1e-4:
                t_loc = (beta_local * total_cycles) / self.R_user[i]
                e_loc = self.kappa * (self.R_user[i] ** 2) * (beta_local * total_cycles)
                delays.append(t_loc)
                energy += e_loc

            # B. 卸载计算 (只遍历被选中的 Top-K)
            conn_info_list = []
            for ap_idx in top_k_indices:
                beta_k = beta_all_aps[ap_idx]
                if beta_k < 1e-4: continue

                # 功率分配
                p_k = tx_power_total * (beta_k / (sum_beta_off + 1e-9))

                # 判断类型 & 计算速率
                if ap_idx < self.n_uavs:
                    ap_type = "UAV"
                    ap_loc = self.locations_uavs[ap_idx]
                    f_ap = self.F_uav[ap_idx]
                    rate = self.calculate_g2a_rate(user_loc, ap_loc, p_k)
                else:
                    ap_type = "Fog"
                    fog_idx = ap_idx - self.n_uavs
                    ap_loc = self.locations_fogs[fog_idx]
                    f_ap = self.F_fog[fog_idx]
                    rate = self.calculate_d2d_rate(user_loc, ap_loc, p_k)

                if rate > 1e-5:
                    t_trans = (beta_k * self.Task_size[i]) / rate
                    t_proc = (beta_k * total_cycles) / f_ap
                    t_wait = self.ap_queues[ap_idx]

                    delays.append(t_trans + t_wait + t_proc)
                    energy += p_k * t_trans

                    # 更新负载
                    self.ap_queues[ap_idx] += (t_proc * 0.2)

                    # [修改] 记录详细的连接信息，包括 Rate_Mbps
                    conn_info_list.append({
                        "AP_ID": ap_idx,
                        "Type": ap_type,
                        "Ratio": float(beta_k),
                        "Rate_Mbps": float(rate / 1e6)  # 新增: 转换为 Mbps
                    })
                else:
                    delays.append(2.0)  # 失败惩罚

            # 系统总时延
            T_total = max(delays) if delays else 0.0
            penalty = 0.0
            if T_total >= self.t_max[i]:
                penalty = 2.0 + (T_total - self.t_max[i])
            E_total = energy

            # 奖励函数
            rewards[i] = -(1.0 * T_total + 1.0 * E_total + penalty)

            # [修改] 构建符合 text.py 要求的 Info 字典
            infos.append({
                "User_ID": i,
                "T_total": float(T_total),
                "E_total": float(E_total),
                "Local_Ratio": float(beta_local),
                "Tx_Power_Total": float(tx_power_total),
                "Connections": conn_info_list,
                "Reward": float(rewards[i])
            })

        # --- [生成 Next Obs] (必须在所有 Agent 更新完队列后进行) ---

        # 队列衰减 (模拟时间流逝)
        self.ap_queues = np.maximum(self.ap_queues - 0.08, 0.0)

        next_obs = self._get_all_observations()
        done = [self.step_num >= 100] * self.n_agents

        return next_obs, rewards, done, infos

    def reset(self):
        """
        重置环境，生成初始观测
        """
        self.step_num = 0
        if hasattr(self, 'reward_scaler'):
            self.reward_scaler.reset()
        self.init_physics()

        return self._get_all_observations()