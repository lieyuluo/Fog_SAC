import argparse

def get_config():
    """
    UAV-NBO-SAC 项目专用配置文件
    包含:实验设置、环境参数、SAC算法超参、训练与评估设置
    """
    parser = argparse.ArgumentParser(
        description="UAV-NBO-SAC", formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # =============================================================================================
    # 1. 基础实验设置 (General Experiment Settings)
    # =============================================================================================
    parser.add_argument("--algorithm_name", type=str, default="SAC", help="算法名称")#choices=["SAC", "DDPG", "Random", "Greedy"]
    parser.add_argument("--experiment_name", type=str, default="debug_run", help="实验标识名，用于区分不同实验")
    parser.add_argument("--seed", type=int, default=1, help="随机种子 (numpy/torch)")
    parser.add_argument("--cuda", action="store_true", default=True, help="默认使用GPU训练，若无则自动转CPU")
    parser.add_argument("--cuda_deterministic", action="store_true", default=True, help="确保CUDA计算的可复现性")
    parser.add_argument("--n_training_threads", type=int, default=1, help="PyTorch CPU 运算线程数")
    parser.add_argument("--n_rollout_threads", type=int, default=4, help="并行采样环境数量 (Off-policy通常设为1即可)")
    parser.add_argument("--num_env_steps", type=int, default=300000, help="总训练步数 (Total Environment Steps)")
    parser.add_argument("--user_name", type=str, default="user", help="用户名称 (用于WandB日志)")

    # =============================================================================================
    # 2. 环境与任务参数 (Environment Parameters)
    # =============================================================================================
    parser.add_argument("--env_name", type=str, default="UCCF", help="环境名称")
    parser.add_argument("--num_agents", type=int, default=5, help="number of players")
    parser.add_argument("--use_obs_instead_of_state", action="store_true", default=True, help="是否使用局部观测拼接代替全局状态")
    parser.add_argument("--episode_length", type=int, default=100, help="每个Episode的最大步数")
    
    # =============================================================================================
    # 3. 神经网络参数 (Network Parameters)
    # =============================================================================================
    parser.add_argument("--hidden_size", type=int, default=256, help="Actor和Critic网络的隐藏层维度")
    parser.add_argument("--layer_N", type=int, default=2, help="隐藏层层数")
    parser.add_argument("--share_policy", action="store_true", default=True, help="多智能体是否共享同一套网络参数 (Homogeneous Agents)")
    
    # =============================================================================================
    # 4. SAC 算法核心参数 (SAC Algorithm Specifics)
    # =============================================================================================
    # 学习率
    parser.add_argument("--lr", type=float, default=3e-3, help="Actor和Critic的学习率")
    parser.add_argument("--alpha_lr", type=float, default=3e-4, help="自动熵调节参数 Alpha 的学习率")
    
    # 奖励与更新
    parser.add_argument("--gamma", type=float, default=0.99, help="奖励折扣因子 (Discount Factor)")
    parser.add_argument("--tau", type=float, default=0.005, help="目标网络软更新系数 (Soft Update Coefficient)")
    parser.add_argument("--initial_alpha", type=float, default=0.2, help="初始熵系数 (Temperature Parameter)")
    parser.add_argument("--automatic_entropy_tuning", action="store_true", default=True, help="是否自动调整Alpha")
    
    # 经验回放与批处理
    parser.add_argument("--batch_size", type=int, default=1024, help="训练时的Batch Size")
    parser.add_argument("--buffer_size", type=int, default=1000000, help="经验回放池 (Replay Buffer) 容量")
    parser.add_argument("--start_steps", type=int, default=1000, help="训练前随机探索的步数 (Warmup Steps)")
    parser.add_argument("--update_every", type=int, default=2, help="每隔多少步更新一次网络")

    # =============================================================================================
    # 5. 评估与日志 (Evaluation & Logging)
    # =============================================================================================
    parser.add_argument("--use_eval", action="store_true", default=True, help="是否开启训练中评估")
    parser.add_argument("--eval_interval", type=int, default=200, help="每隔多少Episode进行一次评估")
    parser.add_argument("--eval_episodes", type=int, default=10, help="每次评估运行多少个Episode取平均")
    
    parser.add_argument("--save_interval", type=int, default=5, help="每隔多少Episode保存一次模型")
    parser.add_argument("--log_interval", type=int, default=20, help="每隔多少Episode打印一次日志")
    parser.add_argument("--model_dir", type=str, default=None, help="预训练模型加载路径 (如有)")

    # =============================================================================================
    # 6. 渲染 (Render)
    # =============================================================================================
    parser.add_argument("--use_render", action="store_true", default=False, help="是否渲染环境")
    parser.add_argument("--render_episodes", type=int, default=5, help="渲染多少个Episode")
    parser.add_argument("--save_gifs", action="store_true", default=False, help="是否保存GIF")

    return parser