import argparse
import sys
import os
import torch
import numpy as np
import random
from experiment_runner import ExperimentRunner

# 允许 OpenMP 库重复加载 (解决部分环境下的报错)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main():
    print("[INFO] ==========================================")
    print("[INFO]   RL-Enhanced Network Dismantling System  ")
    print("[INFO]   (Aggressive NCC / Bread & Jackpot Reward)")
    print("[INFO] ==========================================")

    parser = argparse.ArgumentParser(description="Network Dismantling with LLM + RL")

    # 1. 基础参数
    parser.add_argument('--files', nargs='+', type=str, required=True,
                        help="List of paths to graph files (e.g., --files data/g1.txt data/g2.txt)")

    # 2. 实验参数 (覆盖 config.py)
    parser.add_argument('--budget', type=float, default=0.2,
                        help="Removal budget ratio (e.g., 0.2 for 20%)")

    parser.add_argument('--episodes', type=int, default=10,
                        help="Number of training episodes (rounds of experiment)")

    # [新增] 预训练参数
    parser.add_argument('--pretrain', type=int, default=50,
                        help="Number of synthetic pre-training episodes (SBM + BA)")

    # [保留] GRLND Top-K 参数
    parser.add_argument('--top_k', type=int, default=10,
                        help="Number of candidates for RL ranking")

    parser.add_argument('--gpu', type=str, default='0',
                        help="GPU Device ID (if using CUDA)")

    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    # 设置随机种子
    set_seed(args.seed)

    # 设置 GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    try:
        print(f"[INIT] Initializing ExperimentRunner...")
        runner = ExperimentRunner()

        # === 用命令行参数覆盖 Config 配置 ===
        print(f"[CONF] Overriding config:")
        print(f"   - Budget Ratio: {args.budget}")
        print(f"   - Total Episodes: {args.episodes}")
        print(f"   - Pre-train Episodes: {args.pretrain}")
        print(f"   - GRLND Top-K: {args.top_k}")

        runner.config['removal_budget_ratio'] = args.budget
        runner.config['num_experiments'] = args.episodes
        runner.config['top_k'] = args.top_k

        # 确保 RL 训练是开启的
        runner.config['enable_rl_training'] = True

        print(f"\n[MAIN] Starting Multi-Network Pipeline...")
        # 核心修复点：这一行代码已经包揽了“全局预训练”和“循环测试所有网络”的所有工作。
        # 跑完这行就直接结束了，不需要再写其他的执行逻辑！
        runner.run_multi_network_pipeline(file_paths=args.files, pretrain_episodes=args.pretrain)

        print("[INFO] All tasks completed successfully.")

    except AttributeError as e:
        print(f"[ERROR] Attribute Error: {e}")
        print("[HINT] Please check if function names in main.py match experiment_runner.py")
    except Exception as e:
        print(f"[ERROR] Critical failure: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()