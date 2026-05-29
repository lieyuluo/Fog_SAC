import gym
from gym import spaces
import numpy as np
import math

from sympy.core.random import random



class UCCF_MultiMatching(object):
    def __init__(self, render: bool = False, seed: int = 37, ablation_mode="default",**kwargs):
        self._render = render
        self.global_seed = seed
        np.random.seed(seed)

        self.ablation_mode = ablation_mode
        """
        default:默认训练
        Local_only：完全本地卸载
        fixed_power：固定卸载功率最大化
        no_matching:随机分配AP
        Random: 随机分配卸载比例和功率
        Greedy: 选择预估时延最小的节点(本地或某一个AP)进行100%卸载，使用最大功率
        """

        # --- [1] 系统参数 ---
        self.n_agents = kwargs.get('n_agents', 5)  # 用户数
        self.n_uavs = 6
        self.n_fogs = 6
        self.n_aps = self.n_uavs + self.n_fogs

        # === 关键参数：多连接限制 ===
        self.ap_quota = 3  # 一个 AP 最多能服务多少用户 (AP Capacity)
        self.user_conn_limit = 3  # 一个用户最多能同时连多少 AP (Multi-homing limit)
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
        self.ratio_dim = 1 + self.user_conn_limit
        self.action_dim = self.ratio_dim + 1

        self.action_space = spaces.Tuple(tuple(
            [spaces.Box(low=np.float32(-1.0), high=np.float32(1.0), shape=(self.action_dim,),
                        dtype=np.float32)] * self.n_agents
        ))

        # --- [3] 观测空间 ---
        # 基础(7) + 每个连接槽位的AP信息(3 * K)Gain, Cap, Queue
        # 基础状态: [Task_size, Density, f_local, E_total, T_total，T_max,tx_power]
        self.obs_dim = 7 + (3 * self.user_conn_limit)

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

    # ================= 核心：多对多匹配 (Many-to-Many) =================
    def _run_many_to_many_matching(self):
        """
        允许用户连接多个 AP，允许 AP 服务多个用户。
        返回:
            user_matches: {user_id: [ap_id1, ap_id2, ...]}
            gains_matrix: (N, M) 的信道增益矩阵，供后续计算使用
        """
        # 1. 计算所有潜在速率和增益
        # 注意：这里使用 P_max/K 这里的 K=user_conn_limit 来估算，作为偏好依据
        rates_matrix = np.zeros((self.n_agents, self.n_aps))
        gains_matrix = np.zeros((self.n_agents, self.n_aps))
        user_matches = {i: [] for i in range(self.n_agents)}

        ref_power = self.P_max / self.user_conn_limit

        for i in range(self.n_agents):
            u_loc = self.locations_users[i]
            # UAVs (索引 0 ~ n_uavs-1)
            for j in range(self.n_uavs):
                uav_loc = self.locations_uavs[j]
                # [关键] 调用原版物理公式
                rate = self.calculate_g2a_rate(u_loc, uav_loc, ref_power)
                gain = self.calculate_g2a_gain(u_loc, uav_loc)
                rates_matrix[i, j] = rate
                gains_matrix[i, j] = gain

            # Fogs (索引 n_uavs ~ n_aps-1)
            for k in range(self.n_fogs):
                fog_idx = self.n_uavs + k
                fog_loc = self.locations_fogs[k]
                # [关键] 调用原版物理公式
                rate = self.calculate_d2d_rate(u_loc, fog_loc, ref_power)
                gain = self.calculate_d2d_gain(u_loc, fog_loc)
                rates_matrix[i, fog_idx] = rate
                gains_matrix[i, fog_idx] = gain
        if self.ablation_mode == "no_matching":
            all_ap_indices = np.arange(self.n_aps)
            for i in range(self.n_agents):
                # 随机选择 user_conn_limit 个 AP
                chosen = np.random.choice(all_ap_indices, self.user_conn_limit, replace=False)
                user_matches[i] = chosen.tolist()
            return user_matches, gains_matrix
        # 2. 构建偏好列表
        gu_prefs = []
        w1, w2 = 1.0, 1.0  # GU 偏好权重: 能耗 vs 时延

        for i in range(self.n_agents):
            scores = []
            task_bits = self.Task_size[i]
            task_cycles = task_bits * self.Task_density[i]

            for j in range(self.n_aps):
                rate = rates_matrix[i, j]

                # 若速率过低，视为不可用
                if rate < 1e-6:
                    scores.append(-np.inf)
                    continue

                # --- GU 偏好公式实现 ---
                # Formula: U = w1 * (1 / E_trans) + w2 * (1 / T_comp)

                # 1. 估算传输能耗 E_trans = P_ref * (Data / Rate)
                t_trans_est = task_bits / rate
                e_trans_est = ref_power * t_trans_est

                # 2. 估算计算时延 T_comp = (Cycles / F_ap) + Queue
                if j < self.n_uavs:
                    f_ap = self.F_uav[j]
                else:
                    f_ap = self.F_fog[j - self.n_uavs]

                t_proc_est = task_cycles / f_ap
                t_comp_total = t_proc_est + self.ap_queues[j]  # 加上当前排队

                # 计算总效用 (加 1e-5 防止除以零)
                utility = w1 * (1.0 / (e_trans_est + 1e-5)) + w2 * (1.0 / (t_comp_total + 1e-5))
                scores.append(utility)

            # 从大到小排序
            gu_prefs.append(np.argsort(scores)[::-1])

        ap_prefs = []
        alpha, beta_w, gamma = 1.0, 0.5, 0.1  # AP 偏好权重: 速率 vs 负载 vs 能耗代价

        for j in range(self.n_aps):
            scores = []
            # 确定当前 AP 是否为 UAV 以及其计算能力
            is_uav = (j < self.n_uavs)
            f_ap = self.F_uav[j] if is_uav else self.F_fog[j - self.n_uavs]

            for i in range(self.n_agents):
                # --- AP 偏好公式实现 ---
                # Formula: U = Rate - Load_Penalty - [UAV_Energy_Cost]

                rate = rates_matrix[i, j]

                # 1. 收益: 传输速率 (Mbps 为单位，避免数值差异过大)
                benefit = rate / 1e6

                # 2. 惩罚: 负载 (当前队列长度)
                load_penalty = self.ap_queues[j]

                # 3. 代价: 仅针对 UAV 的能耗惩罚
                energy_cost = 0.0
                if is_uav:
                    task_cycles = self.Task_size[i] * self.Task_density[i]
                    # 计算处理该任务的能耗: kappa * f^2 * cycles
                    energy_cost = self.kappa * (f_ap ** 2) * task_cycles

                # 综合评分
                score = alpha * benefit - beta_w * load_penalty - gamma * energy_cost
                scores.append(score)

            ap_prefs.append(np.argsort(scores)[::-1])
        # 3. 执行多对多匹配逻辑
        user_matches = {i: [] for i in range(self.n_agents)}
        ap_matches = {j: [] for j in range(self.n_aps)}

        user_proposal_idx = {i: 0 for i in range(self.n_agents)}
        active_users = list(range(self.n_agents))

        while active_users:
            u_id = active_users.pop(0)

            # 用户连满了
            if len(user_matches[u_id]) >= self.user_conn_limit:
                continue

            # 试完了所有AP
            if user_proposal_idx[u_id] >= self.n_aps:
                continue

            target_ap = gu_prefs[u_id][user_proposal_idx[u_id]]
            user_proposal_idx[u_id] += 1

            # 已经连过这个AP
            if target_ap in user_matches[u_id]:
                active_users.append(u_id)
                continue

            # AP 决策
            current_users = ap_matches[target_ap]
            current_users.append(u_id)

            # 排序
            pref = list(ap_prefs[target_ap])
            # 如果不在偏好列表里(如g=0)，放最后
            current_users.sort(key=lambda x: pref.index(x) if x in pref else 99999)

            # 截断
            if len(current_users) > self.ap_quota:
                kept = current_users[:self.ap_quota]
                rejected = current_users[self.ap_quota:]

                ap_matches[target_ap] = kept

                for r_u in rejected:
                    if r_u == u_id:
                        # 本次申请失败，回池子找下一个
                        active_users.append(u_id)
                    else:
                        # 之前的用户被踢，从他的列表中移除该AP
                        if target_ap in user_matches[r_u]:
                            user_matches[r_u].remove(target_ap)
                        if r_u not in active_users:
                            active_users.append(r_u)
            else:
                ap_matches[target_ap] = current_users

            # 接受，更新用户状态
            if u_id in ap_matches[target_ap]:
                user_matches[u_id].append(target_ap)
                if len(user_matches[u_id]) < self.user_conn_limit:
                    active_users.append(u_id)

        return user_matches, gains_matrix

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

        # 1. 匹配阶段：确定每个用户连哪几个 AP
        matches, gains_ref = self._run_many_to_many_matching()

        rewards = np.zeros((self.n_agents, 1))
        next_obs = []
        infos = []

        for i in range(self.n_agents):
            user_loc = self.locations_users[i]
            my_aps = matches[i]
            n_matched = len(my_aps)

            total_cycles = self.Task_size[i] * self.Task_density[i]
            # --- [策略 A] Greedy: Top-K 平均分配 ---
            if self.ablation_mode == "Greedy":
                # 1. 收集所有可用节点（本地 + 连接的 AP）的预估时延
                # 格式: (ratio_index, estimated_delay)
                # ratio_index: 0 代表本地, k+1 代表第 k 个 AP 连接
                candidates = []

                # (A) 计算本地时延
                t_local_est = total_cycles / self.R_user[i]
                candidates.append((0, t_local_est))

                # (B) 计算所有 AP 连接的时延
                for k, ap_idx in enumerate(my_aps):
                    # 获取 AP 参数
                    if ap_idx < self.n_uavs:
                        uav_loc = self.locations_uavs[ap_idx]
                        f_ap = self.F_uav[ap_idx]
                        # 贪婪策略假设满功率传输来估算
                        rate_est = self.calculate_g2a_rate(user_loc, uav_loc, self.P_max)
                    else:
                        fog_idx = ap_idx - self.n_uavs
                        fog_loc = self.locations_fogs[fog_idx]
                        f_ap = self.F_fog[fog_idx]
                        rate_est = self.calculate_d2d_rate(user_loc, fog_loc, self.P_max)

                    # 计算时延 (传输 + 排队 + 计算)
                    # 注意：这里计算的是“假设全额任务都发过去”的时延，作为衡量节点能力的指标
                    if rate_est > 1e-6:
                        t_trans = self.Task_size[i] / rate_est
                        t_proc = total_cycles / f_ap
                        t_wait = self.ap_queues[ap_idx]
                        t_offload_total = t_trans + t_proc + t_wait
                        candidates.append((k + 1, t_offload_total))
                    else:
                        # 速率太低不可用，设为无穷大
                        candidates.append((k + 1, 1e9))

                # 2. 排序并选取 Top-K
                # 根据时延从小到大排序
                candidates.sort(key=lambda x: x[1])

                # 确定要分配的节点数量 (不超过 user_conn_limit，也不超过实际可用节点数)
                K = min(len(candidates), self.user_conn_limit)

                # 选取前 K 个最好的节点
                selected_nodes = candidates[:K]

                # 3. 构建动作：平均分配
                ratios = np.zeros(self.ratio_dim)
                if K > 0:
                    avg_ratio = 1.0 / K
                    for node in selected_nodes:
                        idx = node[0]
                        ratios[idx] = avg_ratio

                raw_power = 1.0  # 贪婪策略使用满功率

                beta_local = ratios[0]
                beta_offloads = ratios[1:]

            # --- [策略 B] Random: 随机分配 ---
            elif self.ablation_mode == "Random":
                # 为本地 + n_matched 个链路生成随机数
                # 比如匹配了2个，就生成3个随机数(本地, AP1, AP2)，归一化
                valid_count = 1 + n_matched
                rand_vals = np.random.rand(valid_count)
                rand_vals = rand_vals / np.sum(rand_vals)

                ratios = np.zeros(self.ratio_dim)
                ratios[0] = rand_vals[0]  # 本地
                for k in range(n_matched):
                    ratios[k + 1] = rand_vals[k + 1]

                raw_power = np.random.rand()  # 功率也随机

                beta_local = ratios[0]
                beta_offloads = ratios[1:]

            # --- [策略 C] Local Only ---
            elif self.ablation_mode == "Local_only":
                beta_local = 1.0
                beta_offloads = np.zeros(self.user_conn_limit)
                raw_power = 0.0  # 不传输

            # --- [策略 D] Default (RL Action) ---
            else:
                act = actions[i]
                raw_logits = act[:self.ratio_dim]

                if self.ablation_mode == "fixed_power":
                    raw_power = 1.0
                else:
                    raw_power = np.clip(act[-1], 0.0, 1.0)

                # Masking & Softmax
                mask = np.full(self.ratio_dim, -1e9)
                mask[0] = raw_logits[0]  # Local 总是可用
                for k in range(n_matched):
                    mask[k + 1] = raw_logits[k + 1]

                exp_logits = np.exp(mask - np.max(mask))
                ratios = exp_logits / np.sum(exp_logits)

                beta_local = ratios[0]
                beta_offloads = ratios[1:]
#==================================================================================
            tx_power_total = raw_power * self.P_max
            sum_beta_off = np.sum(beta_offloads)
            # --- 时延计算 (并行) ---
            delays = []
            energy = 0.0
            Task_bit = self.Task_size[i]

            # A. 本地处理
            if beta_local > 1e-4:
                t_loc = (beta_local * total_cycles) / self.R_user[i]
                e_loc = self.kappa * (self.R_user[i] ** 2) * (beta_local * total_cycles)
                delays.append(t_loc)
                energy += e_loc

            # B. 卸载链路
            for k, ap_idx in enumerate(my_aps):
                beta_k = beta_offloads[k]
                if beta_k > 1e-4:
                    # 功率分配 (按比例)
                    p_k = tx_power_total * (beta_k / (sum_beta_off + 1e-9))

                    # 区分 UAV 和 Fog 调用不同公式
                    if ap_idx < self.n_uavs:
                        # Is UAV
                        uav_loc = self.locations_uavs[ap_idx]
                        f_ap = self.F_uav[ap_idx]
                        rate = self.calculate_g2a_rate(user_loc, uav_loc, p_k)
                    else:
                        # Is Fog
                        fog_idx = ap_idx - self.n_uavs
                        fog_loc = self.locations_fogs[fog_idx]
                        f_ap = self.F_fog[fog_idx]
                        rate = self.calculate_d2d_rate(user_loc, fog_loc, p_k)

                    if rate > 1e-5:
                        t_trans = (beta_k * Task_bit) / rate
                        t_proc = (beta_k * total_cycles) / f_ap
                        t_wait = self.ap_queues[ap_idx]
                        current_delay = t_trans + t_wait + t_proc

                        current_energy = p_k * t_trans
                        energy += current_energy
                        delays.append(current_delay)
                        # 更新负载
                        self.ap_queues[ap_idx] += (t_proc * 0.2)
                    else:
                        delays.append(2.0)  # 惩罚

            # 系统总时延
            T_total = max(delays) if delays else 0.0
            penalty = 0.0
            if T_total >= self.t_max[i]:
                penalty = 2.0 + (T_total - self.t_max[i])
                print("time out")
            E_total = energy

            # 奖励函数
            rewards[i] = -(1.0 * T_total + 1.0 * E_total)

            # --- 观测状态构建---
            ap_feats = []
            conn_info_list = []

            for k in range(self.user_conn_limit):
                if k < n_matched:
                    ap_idx = my_aps[k]
                    g = gains_ref[i, ap_idx]

                    # 获取原始计算能力 & 归一化
                    if ap_idx < self.n_uavs:
                        raw_cap = self.F_uav[ap_idx]
                        ap_type = "UAV"
                    else:
                        raw_cap = self.F_fog[ap_idx - self.n_uavs]
                        ap_type = "Fog"
                    raw_queue = self.ap_queues[ap_idx]

                    norm_g = self._norm_log_gain(g)
                    norm_cap = self._norm_linear(raw_cap, 3e9, 7e9)  # 覆盖 UAV/Fog 范围
                    norm_queue = self._norm_linear(raw_queue, 0.0, 2.0)

                    ap_feats.extend([norm_g, norm_cap, norm_queue])

                    # --- Info 收集逻辑 ---
                    # 重新计算该链路的参数以供记录
                    beta_k = beta_offloads[k]
                    p_k = tx_power_total * (beta_k / (sum_beta_off + 1e-9)) if sum_beta_off > 0 else 0

                    # 仅为了显示用，重新算一下 Rate (不影响 step 逻辑)
                    if p_k > 0:
                        if ap_type == "UAV":
                            disp_rate = self.calculate_g2a_rate(user_loc, self.locations_uavs[ap_idx], p_k)
                        else:
                            disp_rate = self.calculate_d2d_rate(user_loc, self.locations_fogs[ap_idx - self.n_uavs],
                                                                p_k)
                    else:
                        disp_rate = 0.0

                    conn_info_list.append({
                        "AP_ID": ap_idx,
                        "Type": ap_type,
                        "Ratio": round(float(beta_k), 3),
                        "Power": round(float(p_k), 4),
                        "Rate_Mbps": round(float(disp_rate / 1e6), 2)
                    })
                else:
                    ap_feats.extend([0.0, 0.0,0.0])

            # 3. 基础状态 (Min-Max + Tanh)
            norm_basic = [
                self._norm_linear(self.Task_size[i], 8e5, 3e6),
                self._norm_linear(self.Task_density[i], 300, 1000),
                self._norm_linear(self.R_user[i], 2e9, 4e9),
                self._norm_linear(self.t_max[i], 0.5, 1.0),
                np.tanh(E_total),  # 使用 tanh 压缩能耗到 [0, 1) (假设能耗~1J量级)
                np.tanh(T_total),  # 使用 tanh 压缩时延到 [0, 1) (假设时延~1s量级)
                raw_power #归一化功率
            ]

            obs = np.concatenate([norm_basic, ap_feats])
            next_obs.append(obs)

            # --- 构建丰富的 Info ---
            agent_info = {
                "User_ID": i,
                "T_total": round(float(T_total), 4),
                "E_total": round(float(E_total), 4),
                "Local_Ratio": round(float(beta_local), 3),
                "Tx_Power_Total": round(float(tx_power_total), 4),
                "Connections": conn_info_list,
                "Reward": round(float(rewards[i]), 4)
            }
            infos.append(agent_info)

        # 队列自动衰减 (模拟时间流逝)
        self.ap_queues = np.maximum(self.ap_queues - 0.08, 0.0)
        done = [self.step_num >= 100] * self.n_agents

        return next_obs, rewards, done, infos

    def reset(self):
        """
        重置环境，生成初始观测
        """
        self.step_num = 0

        self.init_physics()


        # 初始时先运行一次匹配，以便生成初始 Observation
        # (因为 Observation 里需要包含匹配到的 AP 信息)
        matches, gains_ref = self._run_many_to_many_matching()

        obs_list = []
        for i in range(self.n_agents):
            my_aps = matches[i]
            n_matched = len(my_aps)

            # --- AP 特征构建 ---
            ap_feats = []
            for k in range(self.user_conn_limit):
                if k < n_matched:
                    ap_idx = my_aps[k]
                    g = gains_ref[i, ap_idx]

                    # 获取原始计算能力
                    if ap_idx < self.n_uavs:
                        raw_cap = self.F_uav[ap_idx]
                    else:
                        raw_cap = self.F_fog[ap_idx - self.n_uavs]
                    raw_queue = self.ap_queues[ap_idx]

                    norm_g = self._norm_log_gain(g)
                    norm_cap = self._norm_linear(raw_cap, 3e9, 7e9) #APj计算能力范围
                    norm_queue = self._norm_linear(raw_queue, 0.0, 2.0)

                    ap_feats.extend([norm_g, norm_cap, norm_queue])
                else:
                    ap_feats.extend([0.0, 0.0,0.0])

            # --- [修正 2] 基础状态 (范围与 init_physics 保持严格一致) ---
            basic_state = [
                self._norm_linear(self.Task_size[i], 8e5, 3e6),
                self._norm_linear(self.Task_density[i], 300, 1000),
                self._norm_linear(self.R_user[i], 2e9, 4e9),
                self._norm_linear(self.t_max[i], 0.5, 1.0),
                0.0,
                0.0,
                0.0
            ]
            # 拼接
            obs = np.concatenate([basic_state, ap_feats])
            obs_list.append(obs)

        return obs_list

