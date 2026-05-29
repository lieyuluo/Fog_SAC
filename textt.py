import torch
import numpy as np
import pandas as pd
from envs.UCCF import UCCF_MultiMatching

# ================= [关键修改] 导入 DDPG Actor =================
# 假设你的 DDPG 文件名为 ddpg_algorithms.py，类名为 DDPGActor
try:
    from algorithms.ddpg_algorithms import DDPGActor
except ImportError:
    print("Error: 无法导入 DDPGActor，请检查文件名和类名是否正确。")
    print("确保 ddpg_algorithms.py 在 algorithms 文件夹下。")
    exit()


# ===========================================================

def run_ddpg_test(model_path, num_episodes=5, hidden_size=256):
    # ================= 配置区域 =================
    # 测试变量: 用户数量
    TARGET_VAR_NAME = "n_agents"
    TEST_VALUES = [3, 6, 9, 12]

    # 确保这里的 AP 数量与训练模型时一致！
    # 如果训练时是默认的 6+6=12，这里必须保持一致
    N_UAVS = 6
    N_FOGS = 6
    # ===========================================

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    sweep_results = []

    for val in TEST_VALUES:
        print(f"\n>>> [DDPG Test] Testing {TARGET_VAR_NAME} = {val} ...")

        # 1. 初始化环境
        try:
            env_kwargs = {
                TARGET_VAR_NAME: val,
                'n_uavs': N_UAVS,
                'n_fogs': N_FOGS
            }
            env = UCCF_MultiMatching(render=False, **env_kwargs)
        except Exception as e:
            print(f"环境初始化失败: {e}")
            return

        # 2. 获取维度
        obs_dim = env.observation_space[0].shape[0]
        action_dim = env.action_space[0].shape[0]

        # 3. 实例化 DDPG Actor
        # 注意：DDPGActor 的 init 是 (num_inputs, num_actions, hidden_size)
        actor = DDPGActor(obs_dim, action_dim, hidden_size).to(device)

        # 4. 加载模型权重
        try:
            # 加载整个 checkpoint 字典
            checkpoint = torch.load(model_path, map_location=device)

            # DDPG 的保存逻辑可能是直接保存 state_dict，也可能是保存包含 'actor' 键的字典
            # 根据你的 ddpg_algorithms.py 的 save 方法：
            # torch.save(self.actor.state_dict(), base_path + "_actor.pt") -> 这是一个纯 state_dict
            # torch.save({ 'actor': ... }, path) -> 这是一个字典

            if isinstance(checkpoint, dict) and 'actor' in checkpoint:
                # 如果加载的是 .pt 结尾的完整 checkpoint
                actor.load_state_dict(checkpoint['actor'])
                print("Loaded from checkpoint dict['actor']")
            else:
                # 如果加载的是 _actor.pt 这种纯权重文件
                actor.load_state_dict(checkpoint)
                print("Loaded direct state_dict")

        except Exception as e:
            print(f"模型加载错误: {e}")
            print("请检查 model_path 指向的文件是否正确 (例如应指向 xxx_actor.pt)")
            return

        actor.eval()

        # 5. 初始化统计数据
        current_val_metrics = {
            "reward": [], "delay": [], "energy": [],
            "local_r": [], "uav_r": [], "fog_r": [], "power": [], "rate": []
        }

        # --- Episode 循环 ---
        for episode in range(num_episodes):
            states = env.reset()

            # 累加器 (Sum over steps)
            ep_accum = {
                "reward": np.zeros(env.n_agents),
                "delay": np.zeros(env.n_agents),
                "energy": np.zeros(env.n_agents),
                "local": np.zeros(env.n_agents),
                "uav": np.zeros(env.n_agents),
                "fog": np.zeros(env.n_agents),
                "power": np.zeros(env.n_agents),
                "rate": np.zeros(env.n_agents)
            }

            steps = 0
            while steps < 100:
                actions = []
                for i in range(env.n_agents):
                    # DDPG 前向传播
                    state_tensor = torch.FloatTensor(states[i]).unsqueeze(0).to(device)

                    with torch.no_grad():
                        # DDPG Actor 直接输出动作 (已过 Tanh 或 Sigmoid)
                        # 你的代码里 DDPGActor forward 最后是 (x+1)/2 -> [0,1]
                        action = actor(state_tensor).cpu().numpy().flatten()

                    actions.append(action)

                next_states, rewards, dones, infos = env.step(actions)

                # 数据收集
                for i in range(env.n_agents):
                    info = infos[i]

                    # 解析 Info
                    val_uav_ratio = 0.0
                    val_fog_ratio = 0.0
                    val_rate_sum = 0.0

                    if 'Connections' in info:
                        for conn in info['Connections']:
                            if conn['Type'] == 'UAV':
                                val_uav_ratio += conn['Ratio']
                            elif conn['Type'] == 'Fog':
                                val_fog_ratio += conn['Ratio']
                            if 'Rate_Mbps' in conn: val_rate_sum += conn['Rate_Mbps']

                    ep_accum["reward"][i] += rewards[i]
                    ep_accum["delay"][i] += info['T_total']
                    ep_accum["energy"][i] += info['E_total']
                    ep_accum["local"][i] += info['Local_Ratio']
                    ep_accum["power"][i] += info['Tx_Power_Total']
                    ep_accum["uav"][i] += val_uav_ratio
                    ep_accum["fog"][i] += val_fog_ratio
                    ep_accum["rate"][i] += val_rate_sum

                states = next_states
                steps += 1
                if all(dones): break

            # 计算 Episode 平均值 (Avg per step)
            current_val_metrics["reward"].append(np.mean(ep_accum["reward"]) / steps)
            current_val_metrics["delay"].append(np.mean(ep_accum["delay"]) / steps)
            current_val_metrics["energy"].append(np.mean(ep_accum["energy"]) / steps)
            current_val_metrics["local_r"].append(np.mean(ep_accum["local"]) / steps)
            current_val_metrics["uav_r"].append(np.mean(ep_accum["uav"]) / steps)
            current_val_metrics["fog_r"].append(np.mean(ep_accum["fog"]) / steps)
            current_val_metrics["power"].append(np.mean(ep_accum["power"]) / steps)
            current_val_metrics["rate"].append(np.mean(ep_accum["rate"]) / steps)

            print(f"  > Ep {episode + 1} | Rew: {current_val_metrics['reward'][-1]:.2f} | "
                  f"Del: {current_val_metrics['delay'][-1]:.3f} | Rate: {current_val_metrics['rate'][-1]:.2f}")

        # 汇总该变量值的平均结果
        sweep_results.append({
            "Variable": TARGET_VAR_NAME,
            "Value": val,
            "Avg_Reward": np.mean(current_val_metrics["reward"]),
            #"Avg_Delay": np.mean(current_val_metrics["delay"]),
            #"Avg_Energy": np.mean(current_val_metrics["energy"]),
            "Avg_Local_Ratio": np.mean(current_val_metrics["local_r"]),
            "Avg_UAV_Ratio": np.mean(current_val_metrics["uav_r"]),
            "Avg_Fog_Ratio": np.mean(current_val_metrics["fog_r"]),
            "Avg_Power": np.mean(current_val_metrics["power"]),
            "Avg_Rate": np.mean(current_val_metrics["rate"])
        })

    # 输出最终表格
    df_sweep = pd.DataFrame(sweep_results)
    print("\n" + "=" * 60)
    print("DDPG Benchmark Results")
    print("=" * 60)
    print(df_sweep.to_string(index=False, float_format="%.4f"))
    print("=" * 60)


if __name__ == "__main__":

    model_file = r'D:\Project\Fog_beifen\ddpg\models\agent0_model_actor.pt'

    run_ddpg_test(model_path=model_file, num_episodes=5)