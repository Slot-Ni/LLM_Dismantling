import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import torch
import networkx as nx
import networkx.algorithms.community as nx_comm
from experiment_runner import ExperimentRunner
from config import EXPERIMENT_CONFIG

# 允许 OpenMP 库重复加载
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


class AblationRunner(ExperimentRunner):
    def __init__(self, mode='full'):
        """
        mode:
          - 'full':   VLLMD (LLM + RL) - 完整版
          - 'no_llm': Pure RL - 仅使用强化学习，不调用 LLM
          - 'no_rl':  Pure LLM - 仅使用 LLM 视觉决策，没有 RL 提示
        """
        super().__init__()
        self.mode = mode

        # 修改结果保存路径，避免覆盖主实验数据
        self.vis_config['results_dir'] = os.path.join(self.vis_config['results_dir'], 'ablation_study')
        if not os.path.exists(self.vis_config['results_dir']):
            os.makedirs(self.vis_config['results_dir'])

    def configure_ablation(self):
        """根据模式配置系统组件"""
        print(f"\n[ABLATION] Configuring system for mode: {self.mode.upper()}")

        if self.mode == 'no_rl':
            # === 消融 RL ===
            # 强制移除 RL 评分器，LLM 将看不到 "AI RECOMMENDATIONS"
            # 但得益于 llm_interface 的修复，它会看到 "VISUAL CANDIDATES"
            print("[ABLATION] 🔴 Disabling RL Scorer...")
            self.llm.rl_scorer = None

        elif self.mode == 'no_llm':
            # === 消融 LLM ===
            # 替换 rl_enhanced_query 方法，跳过 API 调用，直接返回 RL 的 Top-K
            print("[ABLATION] 🔴 Disabling LLM Interface (Pure RL)...")
            self.llm.rl_enhanced_query = self._pure_rl_query_override

    def _pure_rl_query_override(self, G_orig, G_curr, img_path, labeled_nodes, removed_nodes, budget, community_map):
        """
        [替代方法] 仅使用 RL 进行决策，完全绕过 LLM API 调用。
        用于 'no_llm' 模式。
        """
        print(f"[INFO] Pure RL Strategy (No LLM)... Budget: {budget}")

        # 1. 确保 RL 存在
        if not self.llm.rl_scorer:
            print("[WARN] No RL Scorer found in Pure RL mode. Fallback to Degree Centrality.")
            degrees = dict(G_curr.degree())
            sorted_nodes = sorted(degrees, key=degrees.get, reverse=True)
            return sorted_nodes[:budget], {'overlap_rate': 0.0}

        # 2. 准备 Stats
        max_deg = max([d for n, d in G_curr.degree()], default=1)
        stats = {
            'max_degree': max_deg,
            'initial_degrees': {n: G_orig.degree(n) for n in labeled_nodes},
            'top_k_ratio': 0.5,  # 简化
            'ncc_ratio': 0.1
        }

        # 3. RL 预测
        candidates = list(labeled_nodes)
        if len(candidates) < budget * 2:
            candidates = list(G_curr.nodes())
            if len(candidates) > 500: candidates = list(np.random.choice(candidates, 500, replace=False))

        rl_scores, _ = self.llm.rl_scorer.predict_with_exploration(
            G_curr, candidates, removed_nodes, community_map, stats
        )

        # 4. 选择 Top-Budget
        sorted_nodes = sorted(rl_scores.keys(), key=lambda x: rl_scores[x], reverse=True)
        selected = sorted_nodes[:budget]

        return selected, {'rl_scores': rl_scores, 'prune_requested': False, 'overlap_rate': 1.0}

    def run_single_experiment(self, file_path, episodes=1):
        """运行单次消融实验"""
        self.configure_ablation()

        # 确保加载预训练模型 (仅限有 RL 的模式)
        if self.mode != 'no_rl':
            pretrained_path = os.path.join(self.vis_config['models_dir'], "pretrained_finder_small_graphs.pth")
            if self.llm.rl_scorer and os.path.exists(pretrained_path):
                state_dict = torch.load(pretrained_path, map_location=self.llm.rl_scorer.device)
                self.llm.rl_scorer.q_net.load_state_dict(state_dict)
                self.llm.rl_scorer.target_net.load_state_dict(state_dict)
                self.llm.rl_scorer.epsilon = 0.05  # 测试模式，低探索
                print(f"[INIT] ✅ Loaded pretrained RL model for {self.mode}")

        G_orig = self._load_data(file_path)
        base_name = os.path.basename(file_path)
        network_name = os.path.splitext(base_name)[0]

        all_final_lccs = []
        all_curves = []

        print(f"--- Starting Ablation: {self.mode.upper()} (Episodes: {episodes}) ---")

        for epi in range(episodes):
            print(f">>> {self.mode.upper()} - Episode {epi + 1}/{episodes}")
            lcc_curve, _, _, _ = self._run_single_episode(G_orig, epi, f"{network_name}_{self.mode}")

            final_lcc = lcc_curve[-1] if lcc_curve else 1.0
            all_final_lccs.append(final_lcc)
            all_curves.append(lcc_curve)
            print(f"    Final LCC: {final_lcc:.4f}")

        # 计算平均曲线
        min_len = min(len(c) for c in all_curves)
        avg_curve = np.mean([c[:min_len] for c in all_curves], axis=0)

        return avg_curve, np.mean(all_final_lccs)


def plot_ablation_comparison(results, save_path="ablation_comparison.png"):
    """绘制对比图"""
    plt.figure(figsize=(10, 6))

    colors = {
        'full': '#d62728',  # Red
        'no_llm': '#1f77b4',  # Blue
        'no_rl': '#2ca02c'  # Green
    }
    labels = {
        'full': 'VLLMD (Full: LLM + RL)',
        'no_llm': 'Ablation: No LLM (Pure RL)',
        'no_rl': 'Ablation: No RL (Pure LLM)'
    }

    for mode, (curve, final_score) in results.items():
        x = np.arange(len(curve))
        plt.plot(x, curve, label=f"{labels[mode]} (Final: {final_score:.3f})",
                 color=colors.get(mode, 'black'), linewidth=2.5 if mode == 'full' else 1.5)

    plt.title("Ablation Study: Contribution of Components", fontsize=14, weight='bold')
    plt.xlabel("Removal Steps", fontsize=12)
    plt.ylabel("Normalized LCC Size", fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=11)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n[VIS] 📊 Ablation plot saved to: {save_path}")


def main():
    # 数据集路径
    FILE_PATH = 'data/euroroad_adj_matrix.txt'
    EPISODES = 3  # 每个模式跑3轮，取平均值

    results = {}

    # 1. 运行 No LLM (Pure RL)
    runner_no_llm = AblationRunner(mode='no_llm')
    avg_curve_no_llm, final_no_llm = runner_no_llm.run_single_experiment(FILE_PATH, EPISODES)
    results['no_llm'] = (avg_curve_no_llm, final_no_llm)

    # 2. 运行 No RL (Pure LLM)
    runner_no_rl = AblationRunner(mode='no_rl')
    avg_curve_no_rl, final_no_rl = runner_no_rl.run_single_experiment(FILE_PATH, EPISODES)
    results['no_rl'] = (avg_curve_no_rl, final_no_rl)

    # 3. 运行 Full (VLLMD)
    runner_full = AblationRunner(mode='full')
    avg_curve_full, final_full = runner_full.run_single_experiment(FILE_PATH, EPISODES)
    results['full'] = (avg_curve_full, final_full)

    # 4. 绘图
    plot_ablation_comparison(results, "results/ablation_study/ablation_comparison.png")


if __name__ == "__main__":
    main()
