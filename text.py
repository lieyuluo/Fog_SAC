import torch
import numpy as np
import pandas as pd
from envs.UCCF import UCCF_MultiMatching
from algorithms.sac_algorithms import PolicyNetwork
from envs.all_sac import all_sac

def run_parameter_sweep(model_path=r'D:\Project\Fog_beifen\all_sac\models\agent0_model_actor.pt', num_episodes=5, hidden_size=256):
    # ================= 配置区域 =================
    # 1. 你想要测试的变量名称 (必须与环境中的属性名或初始化参数一致)
    TARGET_VAR_NAME = "P_max"

    # 2. 你想要测试的一组值
    TEST_VALUES = [0.6, 0.8, 1.0, 1.2]
    # ===========================================
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sweep_results = []
    for val in TEST_VALUES:
        print(f"\n>>> 正在测试 {TARGET_VAR_NAME} = {val} ...")

        try:
            env_kwargs = {TARGET_VAR_NAME: val}
            #env = UCCF_MultiMatching(render=False, **env_kwargs)
            env = all_sac(render=False, **env_kwargs)

        except Exception as e:
            print(f"环境初始化失败，请检查 UCCF_MultiMatching 是否接受参数 {TARGET_VAR_NAME}。错误: {e}")
            return

        obs_dim = env.observation_space[0].shape[0]
        action_dim = env.action_space[0].shape[0]
        actor = PolicyNetwork(obs_dim, action_dim, hidden_size).to(device)

        try:
            actor.load_state_dict(torch.load(model_path, map_location=device))
        except Exception as e:
            print(f"模型加载错误: {e}")
            return

        actor.eval()

        current_val_metrics = {
            "reward": [], "delay": [], "energy": [],
            "local_r": [], "uav_r": [], "fog_r": [], "power": [],"rate": []
        }

        for episode in range(num_episodes):
            states = env.reset()

            # 初始化累加器
            ep_metric_accum = {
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
                    # 注意：如果 n_agents 变了，states 的长度也会变，这里会自动适配
                    state_tensor = states[i]
                    action = actor.get_action(state_tensor, deterministic=True)
                    actions.append(action)

                next_states, rewards, dones, infos = env.step(actions)

                for i in range(env.n_agents):
                    info = infos[i]

                    # 解析 Ratio
                    val_uav_ratio = 0.0
                    val_fog_ratio = 0.0
                    val_rate_sum = 0.0
                    if 'Connections' in info:
                        for conn in info['Connections']:
                            if conn['Type'] == 'UAV':
                                val_uav_ratio += conn['Ratio']
                            elif conn['Type'] == 'Fog':
                                val_fog_ratio += conn['Ratio']
                                # [新增] 读取 Rate_Mbps
                            if 'Rate_Mbps' in conn:
                                val_rate_sum += conn['Rate_Mbps']

                    # 累加
                    ep_metric_accum["reward"][i] += rewards[i]
                    ep_metric_accum["delay"][i] += info['T_total']
                    ep_metric_accum["energy"][i] += info['E_total']
                    ep_metric_accum["local"][i] += info['Local_Ratio']
                    ep_metric_accum["power"][i] += info['Tx_Power_Total']
                    ep_metric_accum["uav"][i] += val_uav_ratio
                    ep_metric_accum["fog"][i] += val_fog_ratio
                    ep_metric_accum["rate"][i] += val_rate_sum


                states = next_states
                steps += 1
                if all(dones): break

            current_val_metrics["reward"].append(np.mean(ep_metric_accum["reward"] / steps))
            current_val_metrics["delay"].append(np.mean(ep_metric_accum["delay"]) / steps)
            current_val_metrics["energy"].append(np.mean(ep_metric_accum["energy"]) / steps)
            current_val_metrics["local_r"].append(np.mean(ep_metric_accum["local"]) / steps)
            current_val_metrics["uav_r"].append(np.mean(ep_metric_accum["uav"]) / steps)
            current_val_metrics["fog_r"].append(np.mean(ep_metric_accum["fog"]) / steps)
            current_val_metrics["power"].append(np.mean(ep_metric_accum["power"]) / steps)
            current_val_metrics["rate"].append(np.mean( ep_metric_accum["rate"]) /steps)

            print(
                f"  > Ep {episode + 1} | Rew: {current_val_metrics['reward'][-1]:.2f} | Del: {current_val_metrics['delay'][-1]:.3f}")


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
            "Avg_Rate":np.mean(current_val_metrics["rate"])
        })

    df_sweep = pd.DataFrame(sweep_results)

    print("=" * 60)
    print(df_sweep.to_string(index=False, float_format="%.4f"))
    print("=" * 60)

if __name__ == "__main__":
    run_parameter_sweep()