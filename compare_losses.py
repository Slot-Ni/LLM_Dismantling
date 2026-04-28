import matplotlib.pyplot as plt
import numpy as np
import os
from config import EXPERIMENT_CONFIG, LLM_CONFIG
from experiment_runner import ExperimentRunner
from utils import load_graph


def run_comparison(graph_file):
    print(f"⚔️ Starting Loss Function Comparison on {graph_file}")

    # 定义要对比的三种方案
    strategies = [
        {'name': 'MSE + Clip', 'type': 'mse'},
        {'name': 'Huber (SmoothL1)', 'type': 'huber'},
        {'name': 'Ranking Loss', 'type': 'ranking'}
    ]

    results = {}

    # 加载图一次，确保所有实验起点一致
    G_orig = load_graph(graph_file)
    if not G_orig: return

    for strat in strategies:
        print(f"\n[INFO] >>> Testing Strategy: {strat['name']} <<<")

        # 1. 动态修改配置
        current_config = EXPERIMENT_CONFIG.copy()
        current_config['num_experiments'] = 2  # 为了速度，每个策略跑2次取平均

        # 修改 RL 配置
        rl_config = LLM_CONFIG['rl_config'].copy()
        rl_config['loss_type'] = strat['type']

        # 注入配置
        runner = ExperimentRunner(config=current_config)
        # 强行覆盖 runner 内部 llm 的配置
        runner.llm.config['rl_config'] = rl_config
        # 重新初始化 scorer 以应用新 Loss
        from llm_interface import RLNodeScorer
        runner.llm.rl_scorer = RLNodeScorer(rl_config)

        # 2. 运行实验
        # 为了对比公平，我们需要拿到每一轮的 LCC 变化曲线
        lcc_curves = []

        # 手动循环 run_single 以便收集数据
        # 这里为了简化，我们复用 runner 的逻辑，但稍微 hack 一下获取数据
        for i in range(current_config['num_experiments']):
            print(f"  Run {i + 1}...")
            # 预处理
            G_proc, _ = runner.preprocessor.preprocess_graph(G_orig)
            res = runner._run_single(G_orig, G_proc, i)

            # 归一化 LCC 曲线 (除以初始节点数)
            norm_lcc = [x / G_orig.number_of_nodes() for x in res['lcc_history']]
            lcc_curves.append(norm_lcc)

        # 3. 计算平均曲线
        # 处理不同长度的列表 (取最小长度截断)
        min_len = min(len(c) for c in lcc_curves)
        avg_curve = np.mean([c[:min_len] for c in lcc_curves], axis=0)

        results[strat['name']] = avg_curve

    # 4. 绘图对比
    plot_results(results, G_orig.number_of_nodes())


def plot_results(results, total_nodes):
    plt.figure(figsize=(10, 6))

    colors = ['blue', 'green', 'red']
    markers = ['o', 's', '^']

    for i, (name, curve) in enumerate(results.items()):
        plt.plot(curve, label=name, color=colors[i], marker=markers[i], markersize=4, alpha=0.8, linewidth=2)

    plt.xlabel('Removal Rounds')
    plt.ylabel('Normalized LCC Size')
    plt.title('Impact of Loss Functions on Network Dismantling')
    plt.legend()
    plt.grid(True, alpha=0.3)

    os.makedirs("results", exist_ok=True)
    save_path = "results/loss_comparison.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"\n[SUCCESS] Comparison plot saved to {save_path}")


if __name__ == "__main__":
    # 请确保 data 目录下有图文件
    graph_path = "data/facebook_adj_matrix.npz"
    run_comparison(graph_path)