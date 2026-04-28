import networkx as nx
import math
import matplotlib.pyplot as plt
import json
import os
import numpy as np
from tqdm import tqdm  # pip install tqdm


# ==========================================
# 1. 经典启发式算法集合 (保持不变)
# ==========================================
class HeuristicBaselines:
    """
    经典网络拆解算法集合: CI, CoreHD, HDA
    """

    @staticmethod
    def strategy_hda(G_orig, num_remove=None):
        """High Degree Adaptive (HDA)"""
        G = G_orig.copy()
        removed = []
        target = num_remove if num_remove else G.number_of_nodes()
        initial_N = G.number_of_nodes()

        lcc_history = [len(max(nx.connected_components(G), key=len))]

        # 进度条
        with tqdm(total=target, desc="Running HDA", unit="node") as pbar:
            while len(removed) < target and G.number_of_nodes() > 0:
                node = max(G.nodes(), key=lambda n: G.degree(n))
                G.remove_node(node)
                removed.append(node)

                if G.number_of_nodes() > 0:
                    lcc = len(max(nx.connected_components(G), key=len))
                else:
                    lcc = 0
                lcc_history.append(lcc)

                pbar.update(1)
                pbar.set_postfix({"LCC Ratio": f"{lcc / initial_N:.2f}"})

                if lcc < 0.01 * initial_N: break

        return removed, lcc_history

    @staticmethod
    def strategy_corehd(G_orig, num_remove=None):
        """CoreHD (2018)"""
        G = G_orig.copy()
        removed = []
        target = num_remove if num_remove else G.number_of_nodes()
        initial_N = G.number_of_nodes()

        lcc_history = [len(max(nx.connected_components(G), key=len))]

        with tqdm(total=target, desc="Running CoreHD", unit="node") as pbar:
            while len(removed) < target and G.number_of_nodes() > 0:
                try:
                    core_subgraph = nx.k_core(G, k=2)
                except:
                    core_subgraph = G

                search_space = G if core_subgraph.number_of_nodes() == 0 else core_subgraph
                node = max(search_space.nodes(), key=lambda n: search_space.degree(n))

                G.remove_node(node)
                removed.append(node)

                if G.number_of_nodes() > 0:
                    lcc = len(max(nx.connected_components(G), key=len))
                else:
                    lcc = 0
                lcc_history.append(lcc)

                pbar.update(1)
                pbar.set_postfix({"LCC Ratio": f"{lcc / initial_N:.2f}"})

                if lcc < 0.01 * initial_N: break

        return removed, lcc_history

    @staticmethod
    def strategy_ci(G_orig, num_remove=None, L=2):
        """Collective Influence (CI, Nature 2015)"""
        G = G_orig.copy()
        removed = []
        target = num_remove if num_remove else G.number_of_nodes()
        initial_N = G.number_of_nodes()

        lcc_history = [len(max(nx.connected_components(G), key=len))]

        with tqdm(total=target, desc=f"Running CI(L={L})", unit="node") as pbar:
            while len(removed) < target and G.number_of_nodes() > 0:
                best_node = None
                max_ci = -1

                candidates = [n for n in G.nodes() if G.degree(n) > 1]
                if not candidates: candidates = list(G.nodes())

                # CI Calculation
                for node in candidates:
                    deg_i = G.degree(node)
                    frontier = {node}
                    visited = {node}
                    for _ in range(L):
                        next_frontier = set()
                        for u in frontier:
                            for v in G.neighbors(u):
                                if v not in visited:
                                    visited.add(v)
                                    next_frontier.add(v)
                        frontier = next_frontier
                        if not frontier: break

                    sum_deg_j = sum((G.degree(j) - 1) for j in frontier)
                    ci_score = (deg_i - 1) * sum_deg_j

                    if ci_score > max_ci:
                        max_ci = ci_score
                        best_node = node

                if best_node is None:
                    best_node = max(G.nodes(), key=lambda n: G.degree(n))

                G.remove_node(best_node)
                removed.append(best_node)

                if G.number_of_nodes() > 0:
                    lcc = len(max(nx.connected_components(G), key=len))
                else:
                    lcc = 0
                lcc_history.append(lcc)

                pbar.update(1)
                pbar.set_postfix({"LCC Ratio": f"{lcc / initial_N:.2f}"})

                if lcc < 0.01 * initial_N: break

        return removed, lcc_history


# ==========================================
# 2. 评估与可视化主程序
# ==========================================
def run_benchmark():
    # 1. 准备数据
    print("\n--- [1] Loading Data ---")
    try:
        data = np.load('data/facebook_adj_matrix.npz')
        adj = data['adj_matrix']
        G_target = nx.from_numpy_array(adj)
        print(f"Loaded Real Graph: {G_target.number_of_nodes()} nodes, {G_target.number_of_edges()} edges.")
    except Exception as e:
        print(f"Load failed ({e}), using synthetic Barabasi-Albert graph (N=500).")
        G_target = nx.barabasi_albert_graph(500, 4)

    N = G_target.number_of_nodes()

    # 2. 运行所有算法
    print("\n--- [2] Running Heuristics ---")
    results = {}

    # HDA
    rem_hda, lcc_hda = HeuristicBaselines.strategy_hda(G_target)
    results['HDA'] = {
        'normalized_lcc': [x / N for x in lcc_hda],
        'fraction_removed': [i / N for i in range(len(lcc_hda))]
    }

    # CoreHD
    rem_core, lcc_core = HeuristicBaselines.strategy_corehd(G_target)
    results['CoreHD'] = {
        'normalized_lcc': [x / N for x in lcc_core],
        'fraction_removed': [i / N for i in range(len(lcc_core))]
    }

    # CI (L=2)
    rem_ci, lcc_ci = HeuristicBaselines.strategy_ci(G_target, L=2)
    results['CI_L2'] = {
        'normalized_lcc': [x / N for x in lcc_ci],
        'fraction_removed': [i / N for i in range(len(lcc_ci))]
    }

    # 3. 保存结果
    print("\n--- [3] Saving Results ---")
    save_dir = "results"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    json_path = os.path.join(save_dir, "heuristics_benchmark_results.json")
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Data saved to: {json_path}")

    # 4. 可视化对比 (只看前 10%)
    print("\n--- [4] Plotting (Top 10%) ---")
    plt.figure(figsize=(10, 6))

    styles = {
        'HDA': {'color': 'gray', 'ls': ':', 'lw': 2},
        'CoreHD': {'color': 'orange', 'ls': '-', 'lw': 2},
        'CI_L2': {'color': 'green', 'ls': '--', 'lw': 2}
    }

    for name, data in results.items():
        s = styles.get(name, {})
        plt.plot(data['fraction_removed'], data['normalized_lcc'], label=name, **s)

    plt.xlabel("Fraction of Nodes Removed (移除比例)")
    plt.ylabel("Normalized LCC Size (LCC 占比)")
    plt.title(f"Network Dismantling Benchmark (Top 10% Focus, N={N})")

    plt.grid(True, alpha=0.3, linestyle='--', which='both')
    plt.legend()

    # === 关键修改 ===
    plt.xlim(0, 0.1)  # 只显示 X 轴 0 到 0.1 (即前 10%)
    plt.ylim(0, 1.05)  # 固定 Y 轴
    # ================

    img_path = os.path.join(save_dir, "heuristics_benchmark_curve_top10.png")
    plt.savefig(img_path, dpi=300)
    print(f"Plot saved to: {img_path}")
    plt.show()


if __name__ == "__main__":
    run_benchmark()