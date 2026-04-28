import matplotlib
matplotlib.use('Agg')

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import openai
import base64
import re
import random
import os
import time
from scipy.sparse import load_npz
import networkx.algorithms.community as nx_comm
import pydot
from volcenginesdkarkruntime import Ark
import seaborn as sns
import dashscope
from dashscope import MultiModalConversation
from tqdm import  tqdm


QWEN_API_KEY = os.getenv("DASHSCOPE_API_KEY", "")
dashscope.api_key = QWEN_API_KEY
if not os.path.exists("graph_images_nd"):
    os.makedirs("graph_images_nd")


class LCCCalculator:
    def __init__(self, G_original):
        self.G_original = G_original
        self.lcc_cache = {}  # 缓存LCC计算结果
        self.component_cache = {}  # 缓存连通分量信息
        self.total_nodes = G_original.number_of_nodes()

        print(f"🚀 LCC计算器初始化完成，原始网络节点数: {self.total_nodes}")

    def get_lcc_size(self, removed_nodes):
        """获取移除指定节点后的最大连通分量大小，使用缓存优化"""
        if not removed_nodes:
            return self.total_nodes

        # 使用frozenset作为缓存key，因为顺序无关
        cache_key = frozenset(str(node) for node in removed_nodes)

        if cache_key in self.lcc_cache:
            return self.lcc_cache[cache_key]

        # 计算LCC
        try:
            G_copy = self.G_original.copy()
            nodes_to_remove = [str(node) for node in removed_nodes if str(node) in G_copy]
            G_copy.remove_nodes_from(nodes_to_remove)

            if G_copy.number_of_nodes() == 0:
                result = 0
            else:
                components = list(nx.connected_components(G_copy))
                if components:
                    result = max(len(c) for c in components)
                else:
                    result = 0
        except Exception as e:
            print(f"⚠️ LCC计算出错: {e}")
            result = self.total_nodes

        # 缓存结果
        self.lcc_cache[cache_key] = result
        return result

    def get_cache_stats(self):
        """获取缓存统计信息"""
        return {
            'cache_size': len(self.lcc_cache),
            'total_calculations': len(self.lcc_cache)
        }


# 🔥 新增：按拆解效果选择节点的函数
def select_nodes_by_dismantling_effect(G_original, G_current, mllm_candidates, current_removed, lcc_calculator,
                                       budget=None):
    """
    根据拆解效果选择最优节点

    Args:
        G_original: 原始图
        G_current: 当前图状态
        mllm_candidates: 大模型推荐的候选节点
        current_removed: 当前已移除的节点
        lcc_calculator: LCC计算器
        budget: 最多选择的节点数量

    Returns:
        按拆解效果排序的节点列表
    """
    candidate_effects = []

    print(f"📊 评估 {len(mllm_candidates)} 个候选节点的拆解效果...")

    for i, candidate in enumerate(mllm_candidates):
        if str(candidate) not in G_current:
            continue

        # 计算移除该节点后的LCC大小
        temp_removed = current_removed + [str(candidate)]
        lcc_after_removal = lcc_calculator.get_lcc_size(temp_removed)
        candidate_effects.append((candidate, lcc_after_removal))

        if (i + 1) % 10 == 0:  # 每10个节点打印一次进度
            print(f"   已评估 {i + 1}/{len(mllm_candidates)} 个候选节点")

    if not candidate_effects:
        print("⚠️ 没有有效的候选节点")
        return []

    # 按拆解效果排序（LCC越小越好）
    candidate_effects.sort(key=lambda x: x[1])

    print(f"🎯 拆解效果排序完成:")
    for i, (candidate, lcc) in enumerate(candidate_effects[:5]):  # 只打印前5个
        print(f"   #{i + 1}: 节点 {candidate} -> LCC: {lcc}")

    # 应用预算限制
    if budget:
        candidate_effects = candidate_effects[:budget]

    return [candidate for candidate, _ in candidate_effects]


# 🔥 优化的局部搜索函数
def iterative_local_search_nd(G_original, G_current, candidate_node, current_removed_nodes, lcc_calculator,
                                        max_neighbors=5):
    """优化的局部搜索，使用缓存的LCC计算"""
    best_node_to_remove = candidate_node
    current_lcc = lcc_calculator.get_lcc_size(current_removed_nodes + [str(candidate_node)])
    min_lcc = current_lcc

    if str(candidate_node) not in G_current:
        return best_node_to_remove

    # 检查邻居节点
    neighbors_to_check = list(G_current.neighbors(str(candidate_node)))
    random.shuffle(neighbors_to_check)

    for neighbor in neighbors_to_check[:max_neighbors]:
        if neighbor in [str(n) for n in current_removed_nodes]:
            continue

        neighbor_lcc = lcc_calculator.get_lcc_size(current_removed_nodes + [str(neighbor)])
        if neighbor_lcc < min_lcc:
            min_lcc = neighbor_lcc
            best_node_to_remove = neighbor

    if best_node_to_remove != candidate_node:
        print(f"🔄 局部搜索优化: {candidate_node} -> {best_node_to_remove} (LCC: {current_lcc} -> {min_lcc})")

    return best_node_to_remove

def load_npz_to_graph(file_path):
    try:
        sparse_matrix = load_npz(file_path)
        adj_matrix_dense = sparse_matrix.toarray()
        G = nx.from_numpy_array(adj_matrix_dense)
        return G
    except FileNotFoundError:
        return None
    except Exception as e:
        return None


def remove_all_fringe_nodes(G):
    G_temp = G.copy()
    fringe_node_set = set()
    iteration = 0
    while G_temp.number_of_nodes() > 0:
        iteration += 1
        degrees = dict(G_temp.degree())
        if not degrees: break
        min_degree = min(degrees.values())
        min_degree_nodes = {node for node, degree in degrees.items() if degree == min_degree}
        fringe_node_set.update(min_degree_nodes)
        neighbors_of_min_degree_nodes = set()
        for node in min_degree_nodes:
            neighbors_of_min_degree_nodes.update(set(G_temp.neighbors(node)))
        nodes_to_remove_this_iter = min_degree_nodes.union(neighbors_of_min_degree_nodes)
        G_temp.remove_nodes_from(nodes_to_remove_this_iter)
    G_core = G.copy()
    G_core.remove_nodes_from(fringe_node_set)
    G_core.remove_nodes_from(list(nx.isolates(G_core)))
    return G_core


def merge_communities(G, communities_list, target_num):
    if len(communities_list) <= target_num:
        return communities_list
    node_to_comm_id = {node: i for i, comm in enumerate(communities_list) for node in comm}
    while len(communities_list) > target_num:
        smallest_comm_idx = min(range(len(communities_list)), key=lambda i: len(communities_list[i]))
        smallest_comm_nodes = communities_list[smallest_comm_idx]
        neighbor_counts = {}
        for u in smallest_comm_nodes:
            for v in G.neighbors(u):
                if node_to_comm_id.get(v) != smallest_comm_idx:
                    neighbor_comm_id = node_to_comm_id[v]
                    neighbor_counts[neighbor_comm_id] = neighbor_counts.get(neighbor_comm_id, 0) + 1
        if not neighbor_counts:
            temp_indices = list(range(len(communities_list)))
            temp_indices.remove(smallest_comm_idx)
            if not temp_indices: break
            closest_comm_idx = max(temp_indices, key=lambda i: len(communities_list[i]))
        else:
            closest_comm_idx = max(neighbor_counts, key=neighbor_counts.get)
        communities_list[closest_comm_idx].extend(smallest_comm_nodes)
        del communities_list[smallest_comm_idx]
        node_to_comm_id = {node: i for i, comm in enumerate(communities_list) for node in comm}
    return communities_list


def get_dismantling_phase(G_current, G_original):
    """判断当前网络拆解阶段"""
    if G_current.number_of_nodes() == 0:
        return "late"

    components = list(nx.connected_components(G_current))
    largest_component_ratio = len(max(components, key=len)) / G_original.number_of_nodes()
    num_components = len(components)

    if largest_component_ratio > 0.6 and num_components <= 3:
        return "early"  # 整体拆解阶段
    elif largest_component_ratio > 0.3 or num_components <= 8:
        return "middle"  # 过渡阶段
    else:
        return "late"  # 社区内爆破阶段








def calculate_dynamic_node_scores(G, communities, phase="early"):
    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
    scores = {}

    # 阶段权重配置
    weights = {
        "early": {"external": 0.9, "internal": 0.1, "clustering": 0.0},
        "middle": {"external": 0.8, "internal": 0.2, "clustering": 0.1},
        "late": {"external": 0.7, "internal": 0.3, "clustering": 0.2}
    }
    w = weights[phase]

    for node in G.nodes():
        node_comm_id = node_to_comm_id.get(node)
        if node_comm_id is None:
            scores[node] = 0
            continue

        # 计算各类度数
        external_deg = sum(1 for n in G.neighbors(node)
                           if node_to_comm_id.get(n) != node_comm_id)
        internal_deg = G.degree(node) - external_deg

        # 计算聚类系数
        try:
            clustering_coeff = nx.clustering(G, node)
        except:
            clustering_coeff = 0

        # 动态加权评分
        scores[node] = (w["external"] * external_deg +
                        w["internal"] * internal_deg +
                        w["clustering"] * clustering_coeff * 10)  # 聚类系数放大

    return scores


def calculate_signature_similarity(sig1, sig2):
    """计算结构签名相似度"""
    similarity = 0

    # 度数相似性
    degree_sim = 1 - abs(sig1['degree'] - sig2['degree']) / max(sig1['degree'], sig2['degree'], 1)
    similarity += 0.3 * degree_sim

    # 聚类系数相似性
    clustering_sim = 1 - abs(sig1['clustering'] - sig2['clustering'])
    similarity += 0.2 * clustering_sim

    # k-core相似性
    kcore_sim = 1 - abs(sig1['k_core'] - sig2['k_core']) / max(sig1['k_core'], sig2['k_core'], 1)
    similarity += 0.2 * kcore_sim

    # 邻居度数分布相似性
    deg1, deg2 = sig1['neighbor_degrees'], sig2['neighbor_degrees']
    if deg1 and deg2:
        min_len = min(len(deg1), len(deg2))
        deg_diff = sum(abs(deg1[i] - deg2[i]) for i in range(min_len)) / max(sum(deg1), sum(deg2), 1)
        neighbor_sim = 1 - deg_diff
    else:
        neighbor_sim = 1 if not deg1 and not deg2 else 0
    similarity += 0.3 * neighbor_sim

    return similarity






def calculate_bridge_support_scores(G, communities, alpha=1.5, gamma=0.5):
    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
    bridge_nodes = {node for node in G.nodes() if
                    any(node_to_comm_id.get(neighbor) != node_to_comm_id.get(node) for neighbor in G.neighbors(node))}
    scores_raw = {}
    for node in G.nodes():
        node_comm_id = node_to_comm_id.get(node)
        if node_comm_id is None:
            scores_raw[node] = {'ext': 0, 'intra': 0, 'bridge_support': 0}
            continue
        ext_deg = sum(1 for n in G.neighbors(node) if node_to_comm_id.get(n) != node_comm_id)
        intra_deg = G.degree(node) - ext_deg
        bridge_support_deg = sum(1 for n in G.neighbors(node) if n in bridge_nodes)
        scores_raw[node] = {'ext': ext_deg, 'intra': intra_deg, 'bridge_support': bridge_support_deg}
    def normalize_scores(scores_dict, key):
        values = [d[key] for d in scores_dict.values()]
        min_val, max_val = min(values), max(values)
        range_val = max_val - min_val if max_val > min_val else 1
        return {node: (d[key] - min_val) / range_val for node, d in scores_dict.items()}
    norm_ext = normalize_scores(scores_raw, 'ext')
    norm_intra = normalize_scores(scores_raw, 'intra')
    norm_bridge_support = normalize_scores(scores_raw, 'bridge_support')
    final_scores = {
        node: norm_ext[node] + alpha * norm_bridge_support[node] + gamma * norm_intra[node]
        for node in G.nodes()
    }
    return final_scores




def calculate_normalized_hybrid_scores(G, communities, beta=0.85):
    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
    intra_degrees = {}
    external_degrees = {}
    for node in G.nodes():
        node_comm_id = node_to_comm_id.get(node)
        if node_comm_id is None:
            intra_degrees[node] = 0
            external_degrees[node] = 0
            continue
        intra_degree_count = 0
        external_degree_count = 0
        for neighbor in G.neighbors(node):
            if node_to_comm_id.get(neighbor) == node_comm_id:
                intra_degree_count += 1
            else:
                external_degree_count += 1
        intra_degrees[node] = intra_degree_count
        external_degrees[node] = external_degree_count
    min_intra = min(intra_degrees.values())
    max_intra = max(intra_degrees.values())
    min_ext = min(external_degrees.values())
    max_ext = max(external_degrees.values())
    norm_intra_degrees = {}
    norm_external_degrees = {}
    range_intra = max_intra - min_intra if max_intra > min_intra else 1
    range_ext = max_ext - min_ext if max_ext > min_ext else 1
    for node in G.nodes():
        norm_intra_degrees[node] = (intra_degrees[node] - min_intra) / range_intra
        norm_external_degrees[node] = (external_degrees[node] - min_ext) / range_ext
    hybrid_scores = {}
    for node in G.nodes():
        hybrid_scores[node] = (beta * norm_external_degrees[node] +
                               (1 - beta) * norm_intra_degrees[node])
    return hybrid_scores


def run_multiple_experiments():
    """运行多次实验并分析鲁棒性"""
    NUM_EXPERIMENTS = 20
    GRAPH_NAME = 'facebook'
    REMOVAL_BUDGET_RATIO = 0.1

    # 存储所有实验结果
    all_lcc_curves = []
    all_final_scores = []  # 每次实验的最终LCC大小
    all_dismantling_sequences = []

    print(f"🚀 开始进行 {NUM_EXPERIMENTS} 次重复实验...")

    # 加载原始网络（只加载一次）
    G_original = nx.read_adjlist("data/facebook_adj_matrix.npz")
    total_nodes_to_remove = int(G_original.number_of_nodes() * REMOVAL_BUDGET_RATIO)

    for experiment_id in range(NUM_EXPERIMENTS):
        print(f"\n{'=' * 60}")
        print(f"🔬 开始第 {experiment_id + 1}/{NUM_EXPERIMENTS} 次实验")
        print(f"{'=' * 60}")

        # 🔥 运行单次实验
        try:
            dismantling_sequence, lcc_curve = single_experiment_run(
                G_original, experiment_id, GRAPH_NAME, REMOVAL_BUDGET_RATIO
            )

            if dismantling_sequence and lcc_curve:
                all_dismantling_sequences.append(dismantling_sequence)
                all_lcc_curves.append(lcc_curve)
                final_lcc = lcc_curve[-1]  # 最终LCC大小
                all_final_scores.append(final_lcc)

                print(f"✅ 第 {experiment_id + 1} 次实验完成，最终LCC: {final_lcc}")
            else:
                print(f"❌ 第 {experiment_id + 1} 次实验失败")

        except Exception as e:
            print(f"💥 第 {experiment_id + 1} 次实验出错: {e}")
            continue

    # 🔥 分析结果和鲁棒性
    if all_final_scores:
        analyze_robustness(
            all_lcc_curves, all_final_scores, all_dismantling_sequences,
            G_original, GRAPH_NAME, total_nodes_to_remove
        )
    else:
        print("❌ 没有成功的实验结果")


def single_experiment_run(G_original, experiment_id, graph_name, removal_budget_ratio):
    """单次实验运行"""
    OUTPUT_DIR = f"graph_images_dynamic_nd_exp{experiment_id}"
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    MAX_ITERATION_ROUNDS = 20
    PRUNING_INTERVAL = 3
    FUSION_RATIO = 0.5
    ENABLE_FUSION = True

    # 🔥 为每次实验设置不同的随机种子
    random.seed(42 + experiment_id)
    np.random.seed(42 + experiment_id)

    num_v = G_original.number_of_nodes()
    total_nodes_to_remove = int(num_v * removal_budget_ratio)

    # Step 1: 节点融合
    fusion_mapping = {}
    if ENABLE_FUSION and G_original.number_of_nodes() > 10:
        G_current, fusion_mapping = apply_node_fusion_to_workflow(G_original, FUSION_RATIO)
    else:
        G_current = G_original.copy()

    dismantling_sequence_mllm = []
    iteration_count = 0
    lcc_effects_history = []

    # 迭代拆解过程
    while len(dismantling_sequence_mllm) < total_nodes_to_remove:
        iteration_count += 1
        if iteration_count > MAX_ITERATION_ROUNDS or G_current.number_of_nodes() == 0:
            break

        # 定期重新融合
        if iteration_count > 1 and (iteration_count - 1) % PRUNING_INTERVAL == 0:
            if ENABLE_FUSION and G_current.number_of_nodes() > 10:
                G_current, new_fusion = apply_node_fusion_to_workflow(G_current, FUSION_RATIO * 0.8)
                fusion_mapping.update(new_fusion)

        remaining_budget = total_nodes_to_remove - len(dismantling_sequence_mllm)

        # Step 3: 可视化
        phase = get_dismantling_phase(G_current, G_original)
        image_path = os.path.join(OUTPUT_DIR, f"{graph_name}_iter{iteration_count}.png")
        image_path, labeled_eigenvector_scores = visualize_graph_final(
            G_current, image_path, phase,
            title=f"Exp{experiment_id + 1} Iter{iteration_count}: {phase.capitalize()}"
        )

        # Step 4: 大模型识别重要节点
        prompt = get_nd_prompt_adaptive(labeled_eigenvector_scores, remaining_budget, num_v)
        mllm_candidates = query_mllm_single_view(image_path, prompt)

        # 验证候选节点有效性
        valid_candidates = [str(c) for c in mllm_candidates if str(c) in G_current]

        if not valid_candidates:
            continue

        # Step 5: 动态预算分配和拆解
        per_round_budget = dynamic_budget_allocation(
            remaining_budget, lcc_effects_history, iteration_count, MAX_ITERATION_ROUNDS
        )

        nodes_to_select_this_round = min(per_round_budget, len(valid_candidates))
        nodes_to_select_this_round = min(nodes_to_select_this_round, remaining_budget)

        # 记录本轮开始时的LCC
        round_start_lcc = calculate_lcc_size(G_original, dismantling_sequence_mllm)
        # 执行拆解
        selected_count = 0
        for candidate in valid_candidates:
            if selected_count >= nodes_to_select_this_round:
                break
            if len(dismantling_sequence_mllm) >= total_nodes_to_remove:
                break
            if str(candidate) not in G_current:
                continue

            lcc_cal = LCCCalculator(G_original)
            best_node_to_remove = str(
                iterative_local_search_nd(G_original, G_current, candidate, dismantling_sequence_mllm, lcc_cal))
            dismantling_sequence_mllm.append(best_node_to_remove)

            if best_node_to_remove in G_current:
                G_current.remove_node(best_node_to_remove)

            selected_count += 1

        # 记录本轮效果
        round_end_lcc = calculate_lcc_size(G_original, dismantling_sequence_mllm)
        round_effect = round_start_lcc - round_end_lcc
        print(f"本轮拆解的效果LCC：{round_effect}")
        lcc_effects_history.append(round_effect)

    # 计算LCC曲线
    # 计算所有基线算法的LCC曲线

    final_sequence = dismantling_sequence_mllm[:total_nodes_to_remove]
    hba_sequence = np.load('sequences_facebook_2_hba.npy')
    hca_sequence = np.load('sequences_facebook_2_hca.npy')
    hindex_sequence =  np.load('sequences_facebook_2_hindex.npy')
    pagerank_sequence = np.load('sequences_facebook_2_pagerank.npy')
    hda_sequence =     np.load('sequences_facebook_2_hda.npy')
    # hba_sequence=benchmark_hba(G_original,total_nodes_to_remove)
    # hda_sequence=benchmark_hda(G_original,total_nodes_to_remove)
    # hca_sequence=benchmark_closeness(G_original,total_nodes_to_remove)
    # hindex_sequence=benchmark_h_index(G_original,total_nodes_to_remove)
    # pagerank_sequence=benchmark_pagerank(G_original,total_nodes_to_remove)
    removal_steps = range(total_nodes_to_remove + 1)

    # 计算LCC曲线
    lcc_curve = [calculate_lcc_size(G_original, final_sequence[:i]) for i in removal_steps]
    # lcc_hba_curve = [calculate_lcc_size(G_original, hba_sequence[:i]) for i in removal_steps]
    lcc_hca_curve = [calculate_lcc_size(G_original, hca_sequence[:i]) for i in removal_steps]
    lcc_hindex_curve = [calculate_lcc_size(G_original, hindex_sequence[:i]) for i in removal_steps]
    lcc_pagerank_curve = [calculate_lcc_size(G_original, pagerank_sequence[:i]) for i in removal_steps]
    lcc_hda_curve = [calculate_lcc_size(G_original, hda_sequence[:i]) for i in removal_steps]

    # # 保存序列数据
    np.save(f'sequences_{graph_name}_{experiment_id + 1}_mllm_ec.npy', final_sequence)
    # np.save(f'sequences_{graph_name}_{experiment_id + 1}_hba.npy', hba_sequence)
    # np.save(f'sequences_{graph_name}_{experiment_id + 1}_hda.npy', hda_sequence)
    # np.save(f'sequences_{graph_name}_{experiment_id + 1}_hca.npy', hca_sequence)
    # np.save(f'sequences_{graph_name}_{experiment_id + 1}_hindex.npy', hindex_sequence)
    # np.save(f'sequences_{graph_name}_{experiment_id + 1}_pagerank.npy', pagerank_sequence)

    print(f"🎨 生成期刊标准的LCC拆解对比图...")

    # 设置期刊标准的绘图参数
    plt.rcParams.update({
        'font.size': 12,
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'axes.titlesize': 14,
        'axes.labelsize': 13,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 10,
        'axes.linewidth': 1.2,
        'grid.alpha': 0.3
    })

    # 计算removal ratios
    removal_ratios = [i / G_original.number_of_nodes() for i in removal_steps]

    # 创建图形
    fig, ax = plt.subplots(figsize=(12, 8))

    # 定义期刊标准的配色方案和样式
    methods_config = {
        'MLLM-EC Enhanced': {
            'data': lcc_curve,
            'color': '#d62728', 'marker': 'o', 'linestyle': '-',
            'linewidth': 3, 'markersize': 6, 'alpha': 0.9
        },
        # 'Betweenness (HBA)': {
        #     'data': lcc_hba_curve,
        #     'color': '#2ca02c', 'marker': 's', 'linestyle': '-',
        #     'linewidth': 2, 'markersize': 5, 'alpha': 0.8
        # },
        'Closeness (HCA)': {
            'data': lcc_hca_curve,
            'color': '#ff7f0e', 'marker': '^', 'linestyle': '-',
            'linewidth': 2, 'markersize': 5, 'alpha': 0.8
        },
        'H-index': {
            'data': lcc_hindex_curve,
            'color': '#9467bd', 'marker': 'v', 'linestyle': '-',
            'linewidth': 2, 'markersize': 5, 'alpha': 0.8
        },
        'PageRank': {
            'data': lcc_pagerank_curve,
            'color': '#8c564b', 'marker': 'D', 'linestyle': '-',
            'linewidth': 2, 'markersize': 4, 'alpha': 0.8
        },
        'Degree (HDA)': {
            'data': lcc_hda_curve,
            'color': '#1f77b4', 'marker': 'x', 'linestyle': '--',
            'linewidth': 2, 'markersize': 6, 'alpha': 0.8
        }
    }

    # 绘制每个方法的曲线
    for method_name, config in methods_config.items():
        ax.plot(removal_ratios, config['data'],
                color=config['color'], marker=config['marker'], linestyle=config['linestyle'],
                linewidth=config['linewidth'], markersize=config['markersize'],
                alpha=config['alpha'], label=method_name,
                markevery=max(1, len(removal_ratios) // 20))  # 减少标记点密度

    # 设置图表属性
    ax.set_title(
        f'Network Dismantling Performance Comparison\n{graph_name.capitalize()} Network (Experiment {experiment_id + 1})',
        fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Fraction of Removed Nodes', fontsize=13, fontweight='bold')
    ax.set_ylabel('Largest Connected Component Size', fontsize=13, fontweight='bold')

    # 优化网格
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.8)
    ax.set_axisbelow(True)

    # 设置坐标轴范围和刻度
    ax.set_xlim(0, 0.1)
    ax.set_ylim(bottom=0)
    ax.tick_params(direction='out', length=4, width=1)

    # 优化图例位置和样式
    legend = ax.legend(loc='upper right', frameon=True, fancybox=True,
                       shadow=True, ncol=1, fontsize=10)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_edgecolor('black')
    legend.get_frame().set_linewidth(1)

    # 计算和显示性能指标
    final_scores = {name: config['data'][-1] for name, config in methods_config.items()}
    best_baseline = min([score for name, score in final_scores.items() if name != 'MLLM-EC Enhanced'])
    mllm_score = final_scores['MLLM-EC Enhanced']
    improvement = (best_baseline - mllm_score) / best_baseline * 100 if best_baseline > 0 else 0

    # 添加性能标注框
    textstr = f'Final LCC Sizes:\n'
    for name, score in sorted(final_scores.items(), key=lambda x: x[1]):
        textstr += f'{name}: {score}\n'
    textstr += f'\nBest Improvement: {improvement:.1f}%'

    # 放置文本框
    props = dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8, edgecolor='navy')
    ax.text(0.02, 0.98, textstr, transform=ax.transAxes, fontsize=9,
            verticalalignment='top', bbox=props)

    # 美化坐标轴
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(1.2)
    ax.spines['bottom'].set_linewidth(1.2)

    # 调整布局
    plt.tight_layout()

    # 保存高质量图片
    plot_filename = f'journal_standard_dismantling_comparison_{graph_name}_exp{experiment_id + 1}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

    # 同时保存PDF版本（期刊常用）
    pdf_filename = f'journal_standard_dismantling_comparison_{graph_name}_exp{experiment_id + 1}.pdf'
    plt.savefig(pdf_filename, bbox_inches='tight', facecolor='white', edgecolor='none')

    plt.show()
    plt.close()

    # 重置matplotlib参数
    plt.rcParams.update(plt.rcParamsDefault)

    print(f"💾 期刊标准图表已保存:")
    print(f"   PNG: {plot_filename}")
    print(f"   PDF: {pdf_filename}")

    print(f"💾 单次实验LCC曲线图已保存: {plot_filename}")

    return final_sequence, lcc_curve


def analyze_robustness(all_lcc_curves, all_final_scores, all_dismantling_sequences,
                       G_original, graph_name, total_nodes_to_remove):
    """分析鲁棒性并保存最好结果"""
    print(f"\n{'=' * 60}")
    print(f"📊 鲁棒性分析结果")
    print(f"{'=' * 60}")

    # 🔥 找到最好的实验结果
    best_experiment_idx = np.argmin(all_final_scores)
    best_final_lcc = all_final_scores[best_experiment_idx]
    best_lcc_curve = all_lcc_curves[best_experiment_idx]
    best_dismantling_sequence = all_dismantling_sequences[best_experiment_idx]

    print(f"🏆 最好结果: 实验 {best_experiment_idx + 1}")
    print(f"   最终LCC: {best_final_lcc}")
    print(f"   拆解序列: {best_dismantling_sequence[:10]}...")  # 只显示前10个

    # 🔥 计算统计指标
    final_lcc_stats = {
        'mean': np.mean(all_final_scores),
        'std': np.std(all_final_scores),
        'min': np.min(all_final_scores),
        'max': np.max(all_final_scores),
        'median': np.median(all_final_scores),
        'cv': np.std(all_final_scores) / np.mean(all_final_scores)  # 变异系数
    }

    print(f"\n📈 最终LCC统计指标 ({len(all_final_scores)} 次实验):")
    print(f"   平均值: {final_lcc_stats['mean']:.2f}")
    print(f"   标准差: {final_lcc_stats['std']:.2f}")
    print(f"   最小值: {final_lcc_stats['min']}")
    print(f"   最大值: {final_lcc_stats['max']}")
    print(f"   中位数: {final_lcc_stats['median']:.2f}")
    print(f"   变异系数: {final_lcc_stats['cv']:.3f}")

    # 🔥 计算每个移除步骤的统计指标
    removal_steps = range(total_nodes_to_remove + 1)
    mean_curve = np.mean(all_lcc_curves, axis=0)
    std_curve = np.std(all_lcc_curves, axis=0)
    min_curve = np.min(all_lcc_curves, axis=0)
    max_curve = np.max(all_lcc_curves, axis=0)

    # 🔥 与基线算法比较
    hda_sequence = benchmark_hda(G_original, total_nodes_to_remove)
    lcc_hda_curve = [calculate_lcc_size(G_original, hda_sequence[:i]) for i in removal_steps]

    # 🔥 绘制鲁棒性分析图
    plot_robustness_analysis(
        removal_steps, mean_curve, std_curve, min_curve, max_curve,
        best_lcc_curve, lcc_hda_curve, graph_name, len(all_final_scores)
    )

    # 🔥 保存详细结果
    save_experiment_results(
        all_lcc_curves, all_final_scores, all_dismantling_sequences,
        final_lcc_stats, graph_name, best_experiment_idx
    )

    return final_lcc_stats, best_experiment_idx


def plot_robustness_analysis(removal_steps, mean_curve, std_curve, min_curve, max_curve,
                             best_curve, hda_curve, graph_name, num_experiments):
    """绘制鲁棒性分析图"""
    removal_ratios = np.array(removal_steps) / len(removal_steps)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # 🔥 左图：平均曲线 + 置信区间
    ax1.fill_between(removal_ratios, mean_curve - std_curve, mean_curve + std_curve,
                     alpha=0.3, color='blue', label=f'±1σ 置信区间')
    ax1.fill_between(removal_ratios, min_curve, max_curve,
                     alpha=0.2, color='lightblue', label='最小-最大范围')
    ax1.plot(removal_ratios, mean_curve, 'b-', linewidth=2, label=f'MLLM平均 (n={num_experiments})')
    ax1.plot(removal_ratios, best_curve, 'r-', linewidth=2, label='MLLM最优')
    ax1.plot(removal_ratios, hda_curve, 'k--', linewidth=2, label='HDA基线')

    ax1.set_title('网络拆解鲁棒性分析', fontsize=14)
    ax1.set_xlabel('移除节点比例', fontsize=12)
    ax1.set_ylabel('最大连通分量大小 (LCC)', fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 🔥 右图：最终LCC分布直方图
    final_lcc_values = [curve[-1] for curve in [mean_curve]]  # 这里需要修正
    ax2.hist([curve[-1] for curve in [best_curve] + [hda_curve]],
             bins=20, alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean([curve[-1] for curve in [best_curve]]),
                color='red', linestyle='--', label=f'MLLM平均')
    ax2.axvline(hda_curve[-1], color='black', linestyle='--', label='HDA')

    ax2.set_title('最终LCC分布', fontsize=14)
    ax2.set_xlabel('最终LCC大小', fontsize=12)
    ax2.set_ylabel('频次', fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'robustness_analysis_{graph_name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"💾 鲁棒性分析图已保存: robustness_analysis_{graph_name}.png")


def save_experiment_results(all_lcc_curves, all_final_scores, all_dismantling_sequences,
                            final_lcc_stats, graph_name, best_experiment_idx):
    """保存实验结果到文件"""

    # 🔥 保存最好结果的拆解序列
    best_sequence = all_dismantling_sequences[best_experiment_idx]
    np.save(f'best_dismantling_sequence_{graph_name}.npy', best_sequence)

    # 🔥 保存所有LCC曲线
    all_curves_array = np.array(all_lcc_curves)
    np.save(f'all_lcc_curves_{graph_name}.npy', all_curves_array)

    # 🔥 保存统计结果到CSV
    results_summary = {
        'experiment_id': list(range(len(all_final_scores))),
        'final_lcc': all_final_scores,
        'is_best': [i == best_experiment_idx for i in range(len(all_final_scores))]
    }

    df_results = pd.DataFrame(results_summary)
    df_results.to_csv(f'experiment_results_{graph_name}.csv', index=False)

    # 🔥 保存统计指标
    with open(f'robustness_stats_{graph_name}.txt', 'w') as f:
        f.write(f"网络拆解鲁棒性分析报告 - {graph_name.upper()}\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"实验次数: {len(all_final_scores)}\n")
        f.write(f"最好实验: #{best_experiment_idx + 1}\n\n")
        f.write("最终LCC统计指标:\n")
        f.write(f"  平均值: {final_lcc_stats['mean']:.2f}\n")
        f.write(f"  标准差: {final_lcc_stats['std']:.2f}\n")
        f.write(f"  最小值: {final_lcc_stats['min']}\n")
        f.write(f"  最大值: {final_lcc_stats['max']}\n")
        f.write(f"  中位数: {final_lcc_stats['median']:.2f}\n")
        f.write(f"  变异系数: {final_lcc_stats['cv']:.3f}\n")

        # 计算相对于HDA的改进
        if len(all_final_scores) > 0:
            # 这里需要HDA的结果进行比较
            f.write(f"\n鲁棒性评估:\n")
            f.write(f"  变异系数 < 0.1: {'优秀' if final_lcc_stats['cv'] < 0.1 else '一般'}\n")
            f.write(
                f"  标准差 < 平均值*0.1: {'稳定' if final_lcc_stats['std'] < final_lcc_stats['mean'] * 0.1 else '不稳定'}\n")

    print(f"💾 实验结果已保存:")
    print(f"   - 最优拆解序列: best_dismantling_sequence_{graph_name}.npy")
    print(f"   - 所有LCC曲线: all_lcc_curves_{graph_name}.npy")
    print(f"   - 实验结果汇总: experiment_results_{graph_name}.csv")
    print(f"   - 鲁棒性统计: robustness_stats_{graph_name}.txt")


def create_best_result_visualization(G_original, best_dismantling_sequence, graph_name):
    """创建最好结果的详细可视化"""
    print(f"🎨 创建最优结果可视化...")

    # 创建最优结果目录
    best_viz_dir = f"best_result_viz_{graph_name}"
    if not os.path.exists(best_viz_dir):
        os.makedirs(best_viz_dir)

    G_current = G_original.copy()
    removal_steps = [0, 0.25, 0.5, 0.75, 1.0]  # 显示不同移除比例的状态

    for i, ratio in enumerate(removal_steps):
        nodes_to_remove_count = int(len(best_dismantling_sequence) * ratio)
        nodes_to_remove = best_dismantling_sequence[:nodes_to_remove_count]

        # 创建当前状态的图
        G_viz = G_original.copy()
        G_viz.remove_nodes_from([str(node) for node in nodes_to_remove if str(node) in G_viz])

        if G_viz.number_of_nodes() > 0:
            phase = get_dismantling_phase(G_viz, G_original)
            viz_path = os.path.join(best_viz_dir, f"best_result_step{i + 1}_ratio{ratio:.0%}.png")

            # 使用更大的图形尺寸展示最优结果
            plt.figure(figsize=(20, 20))
            visualize_graph_final(G_viz, viz_path, phase,
                                  title=f"最优结果 - 移除{ratio:.0%}节点 (LCC: {calculate_lcc_size(G_original, nodes_to_remove)})")
            plt.close()

    print(f"💾 最优结果可视化已保存到目录: {best_viz_dir}")


def enhanced_robustness_plot(all_lcc_curves, graph_name, num_experiments):
    """增强的鲁棒性可视化"""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    removal_steps = range(len(all_lcc_curves[0]))
    removal_ratios = np.array(removal_steps) / len(removal_steps)

    # 转换为numpy数组便于计算
    curves_array = np.array(all_lcc_curves)
    mean_curve = np.mean(curves_array, axis=0)
    std_curve = np.std(curves_array, axis=0)
    min_curve = np.min(curves_array, axis=0)
    max_curve = np.max(curves_array, axis=0)

    # 子图1: 所有实验曲线
    for i, curve in enumerate(all_lcc_curves):
        axes[0, 0].plot(removal_ratios, curve, alpha=0.3, color='blue', linewidth=1)
    axes[0, 0].plot(removal_ratios, mean_curve, 'red', linewidth=3, label='平均曲线')
    axes[0, 0].set_title(f'所有{num_experiments}次实验曲线')
    axes[0, 0].set_xlabel('移除节点比例')
    axes[0, 0].set_ylabel('LCC大小')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # 子图2: 置信区间
    axes[0, 1].fill_between(removal_ratios, mean_curve - std_curve, mean_curve + std_curve,
                            alpha=0.3, color='blue', label='±1σ')
    axes[0, 1].fill_between(removal_ratios, mean_curve - 2 * std_curve, mean_curve + 2 * std_curve,
                            alpha=0.2, color='lightblue', label='±2σ')
    axes[0, 1].plot(removal_ratios, mean_curve, 'red', linewidth=2, label='平均值')
    axes[0, 1].set_title('置信区间分析')
    axes[0, 1].set_xlabel('移除节点比例')
    axes[0, 1].set_ylabel('LCC大小')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 子图3: 最终LCC分布
    final_lcc_values = [curve[-1] for curve in all_lcc_curves]
    axes[1, 0].hist(final_lcc_values, bins=15, alpha=0.7, edgecolor='black', color='skyblue')
    axes[1, 0].axvline(np.mean(final_lcc_values), color='red', linestyle='--',
                       label=f'平均: {np.mean(final_lcc_values):.1f}')
    axes[1, 0].axvline(np.min(final_lcc_values), color='green', linestyle='--',
                       label=f'最优: {np.min(final_lcc_values)}')
    axes[1, 0].set_title('最终LCC分布')
    axes[1, 0].set_xlabel('最终LCC大小')
    axes[1, 0].set_ylabel('频次')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # 子图4: 变异系数随移除比例变化
    cv_curve = std_curve / mean_curve
    cv_curve = np.nan_to_num(cv_curve)  # 处理除零情况
    axes[1, 1].plot(removal_ratios, cv_curve, 'purple', linewidth=2)
    axes[1, 1].set_title('变异系数随移除比例变化')
    axes[1, 1].set_xlabel('移除节点比例')
    axes[1, 1].set_ylabel('变异系数 (CV)')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'enhanced_robustness_analysis_{graph_name}.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"💾 增强鲁棒性分析图已保存: enhanced_robustness_analysis_{graph_name}.png")


def visualize_graph_final(G, file_path, phase, top_n_ratio_label=0.1, target_communities=20, title="", beta=0.85):
    num_nodes = G.number_of_nodes()
    if num_nodes == 0:
        return None, {}

    try:
        pos = nx.nx_agraph.graphviz_layout(G, prog='sfdp')
    except Exception as e:
        pos = nx.spring_layout(G, seed=42, iterations=50)

    try:
        raw_communities = list(nx_comm.louvain_communities(G, seed=42))
    except AttributeError:
        raw_communities = list(nx_comm.greedy_modularity_communities(G))

    communities = merge_communities(G, [list(c) for c in raw_communities], target_communities)

    # 🔥 计算特征向量中心性
    try:
        eigenvector_centrality = nx.eigenvector_centrality(G, max_iter=1000, tol=1e-06)
    except:
        # 如果计算失败，使用度中心性作为近似
        degree_centrality = nx.degree_centrality(G)
        eigenvector_centrality = degree_centrality

    node_scores = calculate_dynamic_node_scores(G, communities, phase)
    total_labels_to_show = int(num_nodes * top_n_ratio_label)
    labels_to_show = {}
    labeled_nodes = []  # 🔥 记录被标注的节点

    if num_nodes > 0:
        selected_nodes = []
        min_distance = 0.04

        for comm in communities:
            comm_size = len(comm)
            quota = max(1, int(total_labels_to_show * (comm_size / num_nodes)))
            comm_scores = {node: score for node, score in node_scores.items() if node in comm}
            comm_candidates = sorted(comm_scores, key=comm_scores.get, reverse=True)

            comm_selected = 0
            for node in comm_candidates:
                if comm_selected >= quota:
                    break
                too_close = False
                for selected in selected_nodes:
                    if node in pos and selected in pos:
                        dist = np.sqrt((pos[node][0] - pos[selected][0]) ** 2 +
                                       (pos[node][1] - pos[selected][1]) ** 2)
                        if dist < min_distance:
                            too_close = True
                            break
                if not too_close:
                    selected_nodes.append(node)
                    labels_to_show[node] = str(node)
                    labeled_nodes.append(node)  # 🔥 记录标注节点
                    comm_selected += 1

    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
    node_colors = [node_to_comm_id.get(node, -1) for node in G.nodes()]

    label_pos = {}
    offset_distance = 0.001
    for node in labels_to_show:
        if node in pos:
            x, y = pos[node]
            label_pos[node] = (x + offset_distance, y + offset_distance)

    nx.draw_networkx_edges(G, pos, edge_color='#808080', width=0.3, alpha=0.6)
    cmap = plt.get_cmap('tab20', len(communities))
    nx.draw_networkx_nodes(G, pos, node_color=node_colors, cmap=cmap, node_size=50,
                           edgecolors='lightgray', linewidths=0.3)
    nx.draw_networkx_labels(G, label_pos, labels=labels_to_show,
                            font_size=12, font_color='black', font_weight='bold')

    plt.title(title, fontsize=20)
    plt.xticks([])
    plt.yticks([])
    plt.savefig(file_path, dpi=300, bbox_inches='tight')
    plt.close()

    # 🔥 返回标注节点的特征向量中心性
    labeled_eigenvector_scores = {
        node: eigenvector_centrality.get(node, 0)
        for node in labeled_nodes
    }

    return file_path, labeled_eigenvector_scores

def node_fusion_importance_hierarchy(G, communities, importance_threshold=0.3, core_ratio=0.4):
    """
    方案2+3组合：基于重要性阈值+核心外围层次的节点融合

    Args:
        G: 网络图
        communities: 社区列表
        importance_threshold: 重要性阈值，低于此值的节点考虑融合
        core_ratio: 每个社区中作为核心节点的比例

    Returns:
        融合后的图，节点映射字典
    """
    print(f"🔄 开始执行重要性+层次节点融合...")

    G_fused = G.copy()
    fusion_mapping = {}  # 记录融合关系：{原节点: 融合到的目标节点}

    # 计算全局重要性分数（使用现有的bridge_support_scores）
    node_scores = calculate_bridge_support_scores(G, communities)

    for comm_idx, community in enumerate(communities):
        if len(community) <= 2:  # 跳过太小的社区
            continue

        print(f"📊 处理社区 {comm_idx}, 节点数: {len(community)}")

        # Step 1: 识别核心节点（基于度数和重要性分数）
        comm_subgraph = G.subgraph(community)
        comm_degrees = dict(comm_subgraph.degree())
        comm_scores = {node: node_scores[node] for node in community}

        # 综合评分：度数 + 重要性分数
        combined_scores = {
            node: 0.6 * (comm_degrees[node] / max(comm_degrees.values())) +
                  0.4 * comm_scores[node]
            for node in community
        }

        # 选择核心节点
        core_count = max(1, int(len(community) * core_ratio))
        core_nodes = sorted(combined_scores.keys(), key=combined_scores.get, reverse=True)[:core_count]
        peripheral_nodes = [n for n in community if n not in core_nodes]

        print(f"   核心节点: {len(core_nodes)}, 外围节点: {len(peripheral_nodes)}")

        # Step 2: 基于重要性阈值筛选需要融合的节点
        nodes_to_fuse = [
            node for node in peripheral_nodes
            if combined_scores[node] < importance_threshold
        ]

        if not nodes_to_fuse:
            continue
        print(f"   需要融合的节点: {len(nodes_to_fuse)}")
        # Step 3: 将低重要性外围节点融合到最近的核心节点
        for node_to_fuse in nodes_to_fuse:
            if node_to_fuse not in G_fused:
                continue

            # 找到最近的核心节点（基于最短路径距离）
            best_core = None
            min_distance = float('inf')

            for core_node in core_nodes:
                if core_node not in G_fused:
                    continue
                try:
                    distance = nx.shortest_path_length(G_fused, node_to_fuse, core_node)
                    if distance < min_distance:
                        min_distance = distance
                        best_core = core_node
                except nx.NetworkXNoPath:
                    continue

            # 如果找不到路径，选择度数最高的核心节点
            if best_core is None:
                available_cores = [c for c in core_nodes if c in G_fused]
                if available_cores:
                    best_core = max(available_cores, key=lambda n: G_fused.degree(n))

            if best_core is None:
                continue

            # 执行融合：将node_to_fuse的所有边转移到best_core
            neighbors_to_connect = list(G_fused.neighbors(node_to_fuse))

            for neighbor in neighbors_to_connect:
                if neighbor != best_core and not G_fused.has_edge(best_core, neighbor):
                    G_fused.add_edge(best_core, neighbor)

            # 移除被融合的节点
            G_fused.remove_node(node_to_fuse)
            fusion_mapping[node_to_fuse] = best_core
    print(f"✅ 融合完成！融合了 {len(fusion_mapping)} 个节点")
    print(f"📈 网络规模：{G.number_of_nodes()} -> {G_fused.number_of_nodes()}")

    return G_fused, fusion_mapping


def apply_node_fusion_to_workflow(G_original, fusion_ratio=0.2):
    """
    将节点融合集成到主工作流程中

    Args:
        G_original: 原始图
        fusion_ratio: 融合比例（控制融合程度）

    Returns:
        融合后的图
    """
    G_core = G_original.copy()

    # 移除孤立节点（可选的轻微清理）
    isolated_nodes = list(nx.isolates(G_core))
    if isolated_nodes:
        G_core.remove_nodes_from(isolated_nodes)
        print(f"   移除 {len(isolated_nodes)} 个孤立节点")

    # 社区检测
    try:
        raw_communities = list(nx_comm.louvain_communities(G_core, seed=42))
    except AttributeError:
        raw_communities = list(nx_comm.greedy_modularity_communities(G_core))

    communities = merge_communities(G_core, [list(c) for c in raw_communities], 10)

    # 节点融合
    importance_threshold = 0.5 - fusion_ratio
    core_ratio = 0.3 + fusion_ratio * 0.3

    G_fused, fusion_mapping = node_fusion_importance_hierarchy(
        G_core, communities, importance_threshold, core_ratio
    )

    return G_fused, fusion_mapping

def visualize_adjacency_matrix(G, file_path, node_order):
    adj_matrix = nx.to_numpy_array(G, nodelist=node_order)
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis('off')
    ax.imshow(adj_matrix, cmap='gray_r', interpolation='nearest')
    plt.savefig(file_path, dpi=300, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def get_nd_prompt_adaptive(labeled_eigenvector_scores, num_seeds, num_v):
    node_range_hint = f"Note: Valid node IDs in this graph typically range from 0 to {num_v - 1}"

    base_prompt = (
        "You are an expert in network science specializing in network robustness and dismantling. "
        "You will analyze BOTH the network visualization AND eigenvector centrality scores. "
        f"{node_range_hint}"
    )

    network_structure_prompt = (
        "NETWORK STRUCTURE EXPLANATION:\n"
        "• Different colors represent different communities/clusters in the network\n"
        "• Nodes with the same color belong to the same community\n"
        "• White labels show the most important node IDs in each community\n"
        "• Edges (lines) connect nodes within and between communities"
    )

    # 🔥 格式化特征向量中心性信息
    eigenvector_info = format_eigenvector_centrality_info(labeled_eigenvector_scores)

    task_prompt = (
        f"Your task is to identify the MOST EFFECTIVE nodes to remove that will fragment the network. "
        f"I need UP TO {num_seeds} nodes, but QUALITY is more important than QUANTITY.\n\n"
        "DUAL-MODE ANALYSIS STRATEGY:\n"
        "1. VISUAL ANALYSIS: Examine the network image to identify bridge and hub nodes\n"
        "2. QUANTITATIVE ANALYSIS: Use the eigenvector centrality scores provided above\n\n"
        "SELECTION PRIORITIES:\n"
        "• Priority 1: Nodes with BOTH high eigenvector centrality (>0.05) AND visual bridge positions\n"
        "• Priority 2: Nodes with critical eigenvector centrality (>0.1) regardless of position\n"
        "• Priority 3: Visual community bridges with moderate centrality (>0.01)\n\n"
        "CRITICAL RULE: ONLY select node IDs that are clearly labeled and visible in the image."
    )

    output_directive = (
        f"OUTPUT FORMAT: Your answer must be a Python list containing ONLY the node IDs you can see labeled in the image. "
        f"Example: [123, 456] (maximum {num_seeds} nodes)"
    )

    return f"{base_prompt}\n\n{network_structure_prompt}\n\n{eigenvector_info}\n\n{task_prompt}\n\n{output_directive}"


def format_eigenvector_centrality_info(labeled_eigenvector_scores):
    """格式化特征向量中心性信息"""
    if not labeled_eigenvector_scores:
        return "📊 EIGENVECTOR CENTRALITY: No labeled nodes available for analysis."

    # 按特征向量中心性排序
    sorted_nodes = sorted(labeled_eigenvector_scores.items(), key=lambda x: x[1], reverse=True)

    info_text = "📊 EIGENVECTOR CENTRALITY SCORES FOR LABELED NODES:\n"
    info_text += "=" * 50 + "\n"
    info_text += f"{'Node ID':<10} {'EC Score':<12} {'Importance':<12}\n"
    info_text += "-" * 50 + "\n"

    for rank, (node, score) in enumerate(sorted_nodes, 1):
        if score > 0.1:
            importance = "🔴 CRITICAL"
        elif score > 0.05:
            importance = "🟡 HIGH"
        elif score > 0.01:
            importance = "🟢 MEDIUM"
        else:
            importance = "⚪ LOW"

        info_text += f"{str(node):<10} {score:<12.6f} {importance:<12}\n"

    # 添加统计摘要
    scores = list(labeled_eigenvector_scores.values())
    info_text += f"\n📈 SUMMARY: Range [{min(scores):.6f}, {max(scores):.6f}], Average {np.mean(scores):.6f}\n"

    # 识别高优先级节点
    high_priority = [node for node, score in labeled_eigenvector_scores.items() if score > 0.05]
    if high_priority:
        info_text += f"🎯 HIGH-PRIORITY NODES (EC > 0.05): {high_priority}\n"

    info_text += "\n💡 EIGENVECTOR CENTRALITY GUIDE:\n"
    info_text += "• Measures node influence based on the quality of connections\n"
    info_text += "• High scores indicate nodes connected to other important nodes\n"
    info_text += "• Removing high-EC nodes causes cascading effects on network cohesion\n"

    return info_text


def identify_bridge_nodes(G, communities):
    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}
    bridge_nodes = set()
    for node in G.nodes():
        node_comm_id = node_to_comm_id.get(node)
        if node_comm_id is None: continue
        for neighbor in G.neighbors(node):
            if node_to_comm_id.get(neighbor) != node_comm_id:
                bridge_nodes.add(node)
                break
    return list(bridge_nodes)

def get_macro_dismantling_prompt(num_nodes_to_select):
    return (
        f"You are a network dismantling expert. This is the GLOBAL view of a network. Your current task is to SEPARATE the colored communities by removing the most critical 'bridge' nodes. "
        f"From the labeled nodes, which are identified as connecting different communities, select the {num_nodes_to_select} most important ones to remove to sever inter-community connections. "
        f"Provide only the node IDs in a list, like [node_id_1, ...]."
    )

def get_micro_dismantling_prompt(num_nodes_to_select):
    return (
        f"You are a network dismantling expert. This is a LOCAL view of a single isolated community. Your current task is to COLLAPSE this community from within by removing its most important 'hub' nodes. "
        f"From the labeled nodes, select the {num_nodes_to_select} most central ones to remove to fragment this specific community. "
        f"Provide only the node IDs in a list, like [node_id_1, ...]."
    )


def calculate_lcc_size(G, removed_nodes):
    removed_list = list(removed_nodes) if removed_nodes is not None else []
    if len(removed_list) == 0:
        return G.number_of_nodes()

    G_copy = G.copy()
    nodes_to_remove = [str(node) for node in removed_list if str(node) in G_copy]
    G_copy.remove_nodes_from(nodes_to_remove)

    if G_copy.number_of_nodes() == 0:
        return 0

    component_sizes = [len(c) for c in nx.connected_components(G_copy)]
    return max(component_sizes) if component_sizes else 0




def query_mllm_single_view(image_path, prompt_text, retries=3, delay=5):
    print(f"\n🔄 调用千问API中...")
    print(f"📸 输入图片: {image_path}")
    print(f"💭 提示词: {prompt_text[:100]}...")

    for attempt in range(retries):
        try:
            print(f"⏱️ 第 {attempt + 1} 次尝试...")

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"text": prompt_text},
                        {"image": f"file://{os.path.abspath(image_path)}"}
                    ]
                }
            ]

            response = MultiModalConversation.call(
                model='qwen-vl-max',
                messages=messages
            )

            content = response.output.choices[0].message.content[0]['text']
            print(f"✅ API调用成功!")
            print(f"🤖 大模型回复: {content}")

            node_ids = [int(nid) for nid in re.findall(r'\d+', content)]
            print(f"🔍 提取的节点ID: {node_ids}")

            return node_ids

        except Exception as e:
            print(f"❌ 第 {attempt + 1} 次调用失败: {str(e)}")
            if attempt < retries - 1:
                print(f"⏳ {delay}秒后重试...")
                time.sleep(delay)
            else:
                print("💥 所有重试均失败，返回空列表")
                return []


# 🔄 修改文本调用函数
def query_llm_from_text(text_content, prompt_text, retries=3, delay=5):
    from dashscope import Generation

    full_prompt = text_content + "\n\n" + prompt_text
    print(f"\n🔄 调用千问API中...")
    print(f"📝 输入文本长度: {len(text_content)} 字符")
    print(f"💭 提示词: {prompt_text[:100]}...")

    for attempt in range(retries):
        try:
            print(f"⏱️ 第 {attempt + 1} 次尝试...")

            response = Generation.call(
                model='qwen-plus',
                prompt=full_prompt,
                max_tokens=400
            )

            content = response.output.text
            print(f"✅ API调用成功!")
            print(f"🤖 大模型回复: {content}")

            node_ids = [int(nid) for nid in re.findall(r'\d+', content)]
            print(f"🔍 提取的节点ID: {node_ids}")

            return node_ids

        except Exception as e:
            print(f"❌ 第 {attempt + 1} 次调用失败: {str(e)}")
            if attempt < retries - 1:
                print(f"⏳ {delay}秒后重试...")
                time.sleep(delay)
            else:
                print("💥 所有重试均失败，返回空列表")
                return []

# def query_mllm_multi_view(graph_viz_path, adj_matrix_path, prompt_text, retries=3, delay=5):
#     base64_graph_viz = encode_image_to_base64(graph_viz_path)
#     base64_adj_matrix = encode_image_to_base64(adj_matrix_path)
#     for attempt in range(retries):
#         try:
#             client = Ark(api_key=ARK_API_KEY)
#             response = client.chat.completions.create(
#                 model="doubao-seed-1-6-thinking-250715",
#                 messages=[{"role": "user", "content": [
#                     {"type": "text", "text": prompt_text},
#                     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_graph_viz}"}},
#                     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64_adj_matrix}"}}
#                 ]}],
#                 max_tokens=400
#             )
#             content = response.choices[0].message.content
#         except Exception as e:
#             return [int(nid) for nid in re.findall(r'\d+', content)]
#             if attempt < retries - 1: time.sleep(delay)
#             else: return []


def get_nd_prompt_multi_view(num_seeds, num_nodes, node_order_description):
    return (
        f"You are an expert in network science. You will be provided with TWO images of the same network.\n\n"
        f"The FIRST image is a spatial visualization with colored communities. Use this for a high-level, intuitive understanding of the structure.\n\n"
        f"The SECOND image is the {num_nodes}x{num_nodes} adjacency matrix. A BLACK pixel at (row i, col j) means an edge EXISTS. The node order is: {node_order_description}. Use this matrix to verify precise connections.\n\n"
        f"Your task: Identify a set of {num_seeds} nodes to remove to best fragment the network. Strategy: 1. Identify candidates from the FIRST image. 2. Verify their 'bridge' or 'hub' role using the SECOND matrix. 3. Make your final selection.\n\n"
        f"Provide only the node IDs in a list format, like [node_id_1, ...]."
    )

def get_nd_prompt_text_view(num_seeds):
    return (
        f"You are an expert in network science. The preceding text is an edge list of a network, where each line 'u v' represents an edge between node u and node v. "
        f"Based *only* on this textual information, your task is to identify a set of {num_seeds} nodes that, when removed, would most effectively fragment the network. "
        f"You should infer the network's structure, identify critical bridge or hub nodes, and make your selection. "
        f"Please provide only the IDs of the nodes you select. Your answer should be a list like [node_id_1, ...]."
    )


def query_llm_from_text(text_content, prompt_text, retries=3, delay=5):
    full_prompt = text_content + "\n\n" + prompt_text
    print(f"\n🔄 调用大模型API中...")
    print(f"📝 输入文本长度: {len(text_content)} 字符")
    print(f"💭 提示词: {prompt_text[:100]}...")

    for attempt in range(retries):
        try:
            print(f"⏱️ 第 {attempt + 1} 次尝试...")

            client = Ark(api_key=QWEN_API_KEY)
            response = client.chat.completions.create(
                model="doubao-seed-1-6-thinking-250715",
                messages=[{
                    "role": "user",
                    "content": full_prompt
                }],
                max_tokens=400
            )

            content = response.choices[0].message.content
            print(f"✅ API调用成功!")
            print(f"🤖 大模型回复: {content}")

            node_ids = [int(nid) for nid in re.findall(r'\d+', content)]
            print(f"🔍 提取的节点ID: {node_ids}")

            return node_ids

        except Exception as e:
            print(f"❌ 第 {attempt + 1} 次调用失败: {str(e)}")
            if attempt < retries - 1:
                print(f"⏳ {delay}秒后重试...")
                time.sleep(delay)
            else:
                print("💥 所有重试均失败，返回空列表")
                return []

#HDA_baseline
def benchmark_hda(G, k):
    G_copy = G.copy()
    seeds = []
    for _ in tqdm(range(k), desc="HDA攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break
        degrees = dict(G_copy.degree())
        if not degrees:
            break
        node_to_remove = max(degrees, key=degrees.get)
        seeds.append(node_to_remove)
        G_copy.remove_node(node_to_remove)
    return seeds


def benchmark_hba(G, k):
    G_copy = G.copy()
    seeds = []
    for i in tqdm(range(k), desc="HBA攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break
        betweenness = nx.betweenness_centrality(G_copy)
        if not betweenness:
            break
        node_to_remove = max(betweenness, key=betweenness.get)
        seeds.append(node_to_remove)
        G_copy.remove_node(node_to_remove)
    return seeds


def benchmark_pagerank(G, k, alpha=0.85, max_iter=100, tol=1e-06):
    G_copy = G.copy()
    seeds = []

    for i in tqdm(range(k), desc="PageRank攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break
        try:
            pagerank_scores = nx.pagerank(G_copy, alpha=alpha, max_iter=max_iter, tol=tol)
            if not pagerank_scores:
                break
            node_to_remove = max(pagerank_scores, key=pagerank_scores.get)
            seeds.append(node_to_remove)
            G_copy.remove_node(node_to_remove)
        except Exception as e:
            break
    return seeds


def calculate_h_index(G, node):
    if node not in G:
        return 0
    neighbors = list(G.neighbors(node))
    if not neighbors:
        return 0
    neighbor_degrees = sorted([G.degree(neighbor) for neighbor in neighbors], reverse=True)
    h_index = 0
    for i, degree in enumerate(neighbor_degrees):
        h_candidate = i + 1
        if degree >= h_candidate:
            h_index = h_candidate
        else:
            break
    return h_index


def benchmark_h_index(G, k):
    G_copy = G.copy()
    seeds = []

    for i in tqdm(range(k), desc="H-index攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break
        try:
            h_index_scores = {}
            for node in G_copy.nodes():
                h_index_scores[node] = calculate_h_index(G_copy, node)
            if not h_index_scores:
                break
            max_h_index = max(h_index_scores.values())
            if max_h_index == 0:
                degrees = dict(G_copy.degree())
                node_to_remove = max(degrees, key=degrees.get)
            else:
                max_h_nodes = [node for node, h_idx in h_index_scores.items() if h_idx == max_h_index]
                if len(max_h_nodes) == 1:
                    node_to_remove = max_h_nodes[0]
                else:
                    degrees = {node: G_copy.degree(node) for node in max_h_nodes}
                    node_to_remove = max(degrees, key=degrees.get)
            seeds.append(node_to_remove)
            G_copy.remove_node(node_to_remove)
        except Exception as e:
            break
    return seeds


def benchmark_closeness(G, k, distance=None, wf_improved=True):
    G_copy = G.copy()
    seeds = []

    for i in tqdm(range(k), desc="Closeness攻击进度"):
        if G_copy.number_of_nodes() == 0:
            break
        if not nx.is_connected(G_copy):
            largest_cc = max(nx.connected_components(G_copy), key=len)
            G_temp = G_copy.subgraph(largest_cc).copy()
        else:
            G_temp = G_copy
        if G_temp.number_of_nodes() == 0:
            break
        try:
            closeness_scores = nx.closeness_centrality(G_temp, distance=distance, wf_improved=wf_improved)
            if not closeness_scores:
                break
            node_to_remove = max(closeness_scores, key=closeness_scores.get)
            seeds.append(node_to_remove)
            G_copy.remove_node(node_to_remove)
        except Exception as e:
            break
    return seeds


def calculate_adaptive_node_scores(G, communities, phase="early"):
    """阶段适应的节点重要性评分"""
    node_to_comm_id = {node: i for i, comm in enumerate(communities) for node in comm}

    # 🔥 阶段权重配置
    stage_weights = {
        "early": {"external": 0.9, "internal": 0.1, "clustering": 0.0},
        "middle": {"external": 0.8, "internal": 0.2, "clustering": 0.0},
        "late": {"external": 0.7, "internal": 0.3, "clustering": 0.0}
    }
    w = stage_weights[phase]

    scores = {}
    for node in G.nodes():
        node_comm_id = node_to_comm_id.get(node)
        if node_comm_id is None:
            scores[node] = 0
            continue

        # 计算各维度指标
        external_deg = sum(1 for n in G.neighbors(node)
                           if node_to_comm_id.get(n) != node_comm_id)
        internal_deg = G.degree(node) - external_deg
        clustering_coeff = nx.clustering(G, node)

        # 🔥 阶段适应加权
        scores[node] = (w["external"] * external_deg +
                        w["internal"] * internal_deg +
                        w["clustering"] * clustering_coeff * 20)

    return scores

#网络可视化部分
def dynamic_budget_allocation(remaining_budget, recent_lcc_effects, iteration_count, max_iterations):
    """基于拆解效果的动态预算分配"""
    base_budget = max(1, remaining_budget // (max_iterations - iteration_count + 1))

    if len(recent_lcc_effects) >= 2:
        # 计算最近2轮的平均LCC下降效果
        avg_effect = sum(recent_lcc_effects[-2:]) / len(recent_lcc_effects[-2:])

        if avg_effect > 100:  # 效果很好，增加预算
            multiplier = 1.8
        elif avg_effect > 30:  # 效果一般，保持预算
            multiplier = 1.0
        elif avg_effect > 5:  # 效果较差，适度减少
            multiplier = 0.7
        else:  # 效果很差，大幅减少
            multiplier = 0.4
    else:
        multiplier = 1.0

    adjusted_budget = max(1, int(base_budget * multiplier))
    return min(adjusted_budget, remaining_budget)

def main_dynamic_workflow():
    GRAPH_NAME = 'facebook'
    REMOVAL_BUDGET_RATIO = 0.1
    OUTPUT_DIR = "graph_images_dynamic_nd"
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    MAX_ITERATION_ROUNDS = 20
    PRUNING_INTERVAL = 4
    BETA_INITIAL = 0.9
    BETA_FINAL = 0.25

    # 🔥 节点融合参数
    FUSION_RATIO = 0.25
    ENABLE_FUSION = True

    G_original = nx.read_adjlist("data/cora_adj_matrix.npz")
    num_v = len(list(G_original.nodes()))

    if G_original:
        all_nodes = list(G_original.nodes())
        print(f"🔍 总节点数: {num_v}")
    else:
        print("无网络")
        return

    # 🔥 Step 1: 直接进行节点融合（去掉边缘剪枝）
    fusion_mapping = {}
    if ENABLE_FUSION and G_original.number_of_nodes() > 10:
        print("🔗 Step 1: 融合不重要节点...")
        G_current, fusion_mapping = apply_node_fusion_to_workflow(G_original, FUSION_RATIO)
        print(f"   融合后节点数: {G_current.number_of_nodes()}")
    else:
        G_current = G_original.copy()
        print("📂 Step 1: 跳过节点融合，直接使用原始网络")

    total_nodes_to_remove = int(G_original.number_of_nodes() * REMOVAL_BUDGET_RATIO)
    dismantling_sequence_mllm = []
    iteration_count = 0
    collected_seeds_from_mllm = 0

    # 🔥 新增：效果跟踪变量
    lcc_effects_history = []  # 记录每轮LCC下降效果
    previous_lcc = G_original.number_of_nodes()  # 初始LCC大小

    # Step 2-4: 迭代拆解过程
    while len(dismantling_sequence_mllm) < total_nodes_to_remove:
        iteration_count += 1
        if iteration_count > MAX_ITERATION_ROUNDS:
            break
        if G_current.number_of_nodes() == 0:
            break

        # 🔥 定期重新融合（替代原来的剪枝+融合）
        if iteration_count > 1 and (iteration_count - 1) % PRUNING_INTERVAL == 0:
            nodes_before_fusion = G_current.number_of_nodes()

            if ENABLE_FUSION and G_current.number_of_nodes() > 10:
                print(f"🔄 第{iteration_count}轮：定期重新融合...")
                G_current, new_fusion = apply_node_fusion_to_workflow(G_current, FUSION_RATIO * 0.8)
                fusion_mapping.update(new_fusion)
                print(f"   重新融合: {nodes_before_fusion} -> {G_current.number_of_nodes()} 节点")

        progress = len(dismantling_sequence_mllm) / total_nodes_to_remove
        current_beta = BETA_INITIAL - (BETA_INITIAL - BETA_FINAL) * progress
        remaining_budget = total_nodes_to_remove - len(dismantling_sequence_mllm)

        # Step 3: 可视化
        print(f"📊 Step 3: 可视化网络 (迭代 {iteration_count})...")
        phase = get_dismantling_phase(G_current, G_original)
        print(f"当前处于{phase}阶段")
        image_path = os.path.join(OUTPUT_DIR, f"{GRAPH_NAME}_iter{iteration_count}.png")
        visualize_graph_final(G_current, image_path, phase, title=f"Iter {iteration_count}: {phase.capitalize()} Phase", beta=current_beta)

        # Step 4: 大模型识别重要节点
        print("🤖 Step 4: 大模型识别重要节点...")
        prompt = get_nd_prompt_adaptive(remaining_budget, num_v)
        mllm_candidates = query_mllm_single_view(image_path, prompt)

        print(f"大模型返回候选：{mllm_candidates}")
        print(f"目前节点数量：{len(list(G_current.nodes()))}")

        # 验证候选节点有效性
        valid_candidates = []
        invalid_candidates = []
        for node_id in mllm_candidates:
            if str(node_id) in G_current:
                valid_candidates.append(str(node_id))
            else:
                invalid_candidates.append(str(node_id))

        print(f"有效候选节点：{valid_candidates}")
        print(f"无效候选节点：{invalid_candidates}")
        collected_seeds_from_mllm += len(valid_candidates)
        print(f"目前收集到的节点数量：{collected_seeds_from_mllm}")
        mllm_candidates = [s for s in mllm_candidates if str(s) in G_current]
        if not mllm_candidates:
            print("not mllm_candidates")
            continue
        else:
            print("continue")

        mllm_candidates.sort(key=lambda n: G_current.degree(str(n)) if str(n) in G_current else -1, reverse=True)

        # Step 5: 执行拆解任务
        print("⚡ Step 5: 执行拆解任务...")

        # 🔥 动态预算分配（替代原来的递减预算）
        per_round_budget = dynamic_budget_allocation(
            remaining_budget, lcc_effects_history, iteration_count, MAX_ITERATION_ROUNDS
        )

        # 限制本轮选择数量
        nodes_to_select_this_round = min(per_round_budget, len(valid_candidates))
        nodes_to_select_this_round = min(nodes_to_select_this_round,
                                         total_nodes_to_remove - len(dismantling_sequence_mllm))

        print(f"📊 第{iteration_count}轮[{phase}阶段]: 动态预算{per_round_budget}, 实际选择{nodes_to_select_this_round}")

        # 🔥 记录本轮开始时的LCC
        round_start_lcc = calculate_lcc_size(G_original, dismantling_sequence_mllm)

        # 🔥 只处理预算范围内的候选节点
        selected_count = 0
        for candidate in valid_candidates:
            if selected_count >= nodes_to_select_this_round:  # 🔥 预算限制
                break
            if len(dismantling_sequence_mllm) >= total_nodes_to_remove:
                break
            if str(candidate) not in G_current:
                continue

            lcc_cal = LCCCalculator(G_original)
            best_node_to_remove = str(
                iterative_local_search_nd(G_original, G_current, candidate, dismantling_sequence_mllm, lcc_cal))
            dismantling_sequence_mllm.append(best_node_to_remove)

            if best_node_to_remove in G_current:
                G_current.remove_node(best_node_to_remove)

            selected_count += 1  # 🔥 计数器

        # 🔥 记录本轮效果
        round_end_lcc = calculate_lcc_size(G_original, dismantling_sequence_mllm)
        round_effect = round_start_lcc - round_end_lcc
        lcc_effects_history.append(round_effect)
        print(f"✅ 本轮实际移除: {selected_count} 个节点，LCC下降: {round_effect}")

    # 基线算法比较
    hda_sequence = benchmark_hda(G_original, total_nodes_to_remove)

    print("dismantling_sequence_mllm:", dismantling_sequence_mllm)
    final_mllm_sequence = dismantling_sequence_mllm[:total_nodes_to_remove]
    print("最终mllm移除的节点：", final_mllm_sequence)
    print("******************************************************************")
    print("最终hda移除的节点：", hda_sequence)
    print("******************************************************************")

    # LCC曲线计算和绘制
    removal_steps = range(total_nodes_to_remove + 1)
    lcc_mllm_curve = [calculate_lcc_size(G_original, final_mllm_sequence[:i]) for i in removal_steps]
    print("lcc_mllm_curve:", lcc_mllm_curve)
    lcc_hda_curve = [calculate_lcc_size(G_original, hda_sequence[:i]) for i in removal_steps]

    # 绘制对比图
    removal_ratios = [i / G_original.number_of_nodes() for i in removal_steps]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(removal_ratios, lcc_mllm_curve, marker='o', markersize=4, linestyle='-', label='MLLM Dynamic Strategy')
    ax.plot(removal_ratios, lcc_hda_curve, marker='x', markersize=4, linestyle='--', label='HDA')

    ax.set_title(f'Dynamic Network Dismantling on {GRAPH_NAME.capitalize()}', fontsize=16)
    ax.set_xlabel('Fraction of Removed Nodes', fontsize=12)
    ax.set_ylabel('Size of Largest Connected Component (LCC)', fontsize=12)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    plot_filename = f'dismantling_LCC_decay_curve_{GRAPH_NAME}_dynamic.png'
    plt.savefig(plot_filename, dpi=300)

    print(f"🎯 融合节点总数: {len(fusion_mapping)}")
    print(f"📈 效果历史: {lcc_effects_history}")
    print("✅ 动态拆解流程完成!")


if __name__ == "__main__":
    GRAPH_NAME = 'facebook'
    REMOVAL_BUDGET_RATIO = 0.1
    G_original = nx.read_adjlist("data/facebook_adj_matrix.npz")

    single_experiment_run(G_original,1,GRAPH_NAME,REMOVAL_BUDGET_RATIO)
