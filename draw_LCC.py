import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import load_npz
from tqdm import  tqdm

import networkx as nx
import numpy as np
from typing import List, Set, Dict, Any


def calculate_auc(G: nx.Graph, removed_nodes: List[str]) -> float:
    """
    计算拆解过程中最大连通分量(LCC)的AUC值

    参数：
        G: 原始网络图
        removed_nodes: 按顺序移除的节点列表

    返回：
        auc: 曲线下面积，范围在0~1之间（值越小表示拆解效果越好）
    """
    # 1. 计算原始网络的LCC大小
    initial_lcc = len(max(nx.connected_components(G), key=len))

    # 2. 初始化记录点
    num_steps = len(removed_nodes)
    lcc_ratios = np.zeros(num_steps + 1)  # 包括初始状态
    lcc_ratios[0] = 1.0  # 初始状态为1.0（100%）

    # 3. 逐步移除节点并记录LCC比例
    G_temp = G.copy()
    current_removed = []

    for i, node in enumerate(removed_nodes, start=1):
        # 确保要移除的节点存在于图中
        if node not in G_temp:
            # print(f"⚠️ 节点 {node} 不在图中，跳过移除")
            lcc_ratios[i] = lcc_ratios[i - 1]  # 保持上一步状态
            continue

        # 移除节点并更新图
        G_temp.remove_node(node)
        current_removed.append(node)

        # 计算当前LCC大小比例
        if G_temp.number_of_nodes() == 0:
            current_lcc = 0
        else:
            current_lcc = len(max(nx.connected_components(G_temp), key=len))

        lcc_ratios[i] = current_lcc / initial_lcc

    # 4. 计算AUC（使用梯形法则）
    auc = 0.0
    n = len(lcc_ratios) - 1  # 间隔数量

    for i in range(n):
        # 计算每个梯形的面积
        height = (lcc_ratios[i] + lcc_ratios[i + 1]) / 2.0
        width = 1.0 / n  # 每个间隔的宽度
        auc += height * width

    return auc


# 使用示例



def calculate_normalized_lcc_size(G, removed_nodes):
    """计算归一化的LCC大小"""
    removed_list = list(removed_nodes) if removed_nodes is not None else []
    original_size = G.number_of_nodes()  # 原始网络大小

    if len(removed_list) == 0:
        return 1.0  # 归一化后的初始值为1

    G_copy = G.copy()
    nodes_to_remove = [str(node) for node in removed_list if str(node) in G_copy]
    G_copy.remove_nodes_from(nodes_to_remove)

    if G_copy.number_of_nodes() == 0:
        return 0.0

    component_sizes = [len(c) for c in nx.connected_components(G_copy)]
    max_component_size = max(component_sizes) if component_sizes else 0

    # 🔥 归一化：相对于原始网络大小
    return max_component_size / original_size


def calculate_lcc_size(G,removed_nodes):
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


def draw_LCC(G_original, REMOVAL_BUDGET_RATIO, graph_name, experiment_id):
    total_nodes_to_remove = int(G_original.number_of_nodes() * REMOVAL_BUDGET_RATIO)
    original_size = G_original.number_of_nodes()

    # 按0.01比例间隔生成计算点
    step_ratio = 0.005
    step_size = max(1, int(original_size * step_ratio))

    # 🔥 修复：更安全的removal_steps生成
    removal_steps = []
    current_step = 0

    while current_step <= total_nodes_to_remove:
        removal_steps.append(current_step)
        if current_step == total_nodes_to_remove:  # 避免重复添加最后一个点
            break
        current_step = min(current_step + step_size, total_nodes_to_remove)

    # 🔥 去重保险措施
    removal_steps = sorted(list(set(removal_steps)))

    print(f"🔢 计算点数量: {len(removal_steps)} (间隔: {step_size}个节点)")
    print(f"📊 计算点: {removal_steps}")

    # 验证没有重复的removal_ratios
    removal_ratios = [i / original_size for i in removal_steps]
    print(f"📊 移除比例: {[f'{r:.3f}' for r in removal_ratios]}")
    final_sequence=["1000", "764", "1487", "1540", "1560", "504", "1494", "958", "977", "1183", "774", "368", "1193", "831", "366", "1060", "1206", "794", "793", "46", "98", "5", "22", "154", "571", "477", "383", "989", "106", "32", "456", "401", "295", "182", "962", "673", "397", "514", "415", "966", "428", "885", "508", "1073", "557", "439", "554", "329", "99", "1507", "249", "251", "488", "740", "293", "336", "427", "715", "315", "1167", "530", "433", "1079", "536", "390", "37", "31", "886", "674", "386", "1081", "62", "981", "566", "486", "997", "564", "1251", "1401", "288", "455", "1043", "534", "1259", "700", "21", "118", "75", "940", "361", "655", "713", "899", "1017", "1182", "1143", "544", "1420", "500", "1488", "1475", "1539", "1425", "1566", "1565", "747", "1247", "1103", "952", "1535", "976", "777", "778", "955", "2", "290", "526", "404", "535", "27", "14", "505", "449", "33", "1004", "434", "327", "17", "23", "426", "1417", "116", "304", "43", "123", "3", "521", "385", "1423", "934", "1574", "1537", "1087", "88", "74", "10", "418", "341", "961", "216", "460", "223", "656", "357", "652", "321", "864"]
    # 加载序列数据
    # hba_sequence = np.load('sequences_facebook_2_hba.npy')
    hca_sequence = np.load('lcc_curve_usair_2_hda.npy')
    hindex_sequence = np.load('lcc_curve_usair_2_hindex.npy')
    pagerank_sequence = np.load('lcc_curve_usair_2_pagerank.npy')
    hda_sequence = np.load('lcc_curve_usair_2_hda.npy')

    # 🔥 按间隔计算LCC曲线
    lcc_curve = [calculate_normalized_lcc_size(G_original, final_sequence[:i]) for i in removal_steps]
    # lcc_hba_curve = [calculate_normalized_lcc_size(G_original, hba_sequence[:i]) for i in removal_steps]
    lcc_hca_curve = [calculate_normalized_lcc_size(G_original, hca_sequence[:i]) for i in removal_steps]
    lcc_hindex_curve = [calculate_normalized_lcc_size(G_original, hindex_sequence[:i]) for i in removal_steps]
    lcc_pagerank_curve = [calculate_normalized_lcc_size(G_original, pagerank_sequence[:i]) for i in removal_steps]
    lcc_hda_curve = [calculate_normalized_lcc_size(G_original, hda_sequence[:i]) for i in removal_steps]
    # lcc_hda_curve=(np.load('lcc_hda_curve_facebook.npy')/G_original.number_of_nodes())
    # print(lcc_hda_curve)
    # lcc_hca_curve=(np.load('lcc_hca_curve_facebook.npy')/G_original.number_of_nodes())
    # lcc_hindex_curve=(np.load('lcc_hindex_curve_facebook.npy')/G_original.number_of_nodes())
    # lcc_pagerank_curve=(np.load('lcc_pagerank_curve_facebook.npy')/G_original.number_of_nodes())
    print(f"MLLM_AUC:{calculate_auc(G_original,final_sequence)}")
    print(f"HCA_AUC:{calculate_auc(G_original,hca_sequence)}")
    print(f"Hindex_AUC:{calculate_auc(G_original,hindex_sequence)}")
    print(f"pagerank_AUC:{calculate_auc(G_original,pagerank_sequence)}")
    print(f"HDA_AUC:{calculate_auc(G_original,hda_sequence)}")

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

    # 🔥 计算x轴为移除节点的比例
    removal_ratios = [i / original_size for i in removal_steps]

    fig, ax = plt.subplots(figsize=(12, 8))

    # 定义配色方案
    methods_config = {
        'MLLM': {
            'data': lcc_curve,
            'color': '#0a416e', 'marker': 'o', 'linestyle': '-',
            'linewidth': 3, 'markersize': 6, 'alpha':0.8,
            'markerfacecolor': 'white',      # 🔥 中间白色
            'markeredgecolor': '#0a416e',    # 🔥 边框红色
            'markeredgewidth': 1.5       # 🔥 边框宽度
        },
            # ,
        # 'BA': {
        #     'data': lcc_hba_curve,
        #     'color': '#2ca02c', 'marker': 's', 'linestyle': '--',
        #     'linewidth': 3, 'markersize': 7, 'alpha': 0.8,
        #     'markerfacecolor': 'white',      # 🔥 中间白色
        #     'markeredgecolor': '#2ca02c',    # 🔥 边框绿色
        #     'markeredgewidth': 1.5
        # },
        'CA': {
            'data': lcc_hca_curve,
            'color': '#ff7f0e', 'marker': '^', 'linestyle': '-',
            'linewidth': 3, 'markersize': 6, 'alpha': 1,
            'markerfacecolor': 'white',      # 🔥 中间白色
            'markeredgecolor':'#ff7f0e',    # 🔥 边框橙色
            'markeredgewidth': 1.5
        },
        'H-index': {
            'data': lcc_hindex_curve,
            'color': '#fecd3e', 'marker': 'v', 'linestyle': '-',
            'linewidth': 3 ,'markersize': 6, 'alpha': 1,
            'markerfacecolor': 'white',      # 🔥 中间白色
            'markeredgecolor': '#fecd3e',    # 🔥 边框蓝色
            'markeredgewidth': 1.5
        },
        'PageRank': {
            'data': lcc_pagerank_curve,
            'color': '#3d8cc7', 'marker': 'D', 'linestyle': '-',
            'linewidth': 3, 'markersize': 6, 'alpha': 1,
            'markerfacecolor': 'white',      # 🔥 中间白色
            'markeredgecolor': '#3d8cc7',    # 🔥 边框紫色
            'markeredgewidth': 1.5
        },
        'DA': {
            'data': lcc_hda_curve,
            'color': '#f07b81', 'marker': 'p', 'linestyle': '-',
            'linewidth': 3, 'markersize': 6, 'alpha':1,
            'markerfacecolor': 'white',      # 🔥 中间白色 (x标记无填充，但设置了也无害)
            'markeredgecolor': '#f07b81',    # 🔥 边框棕色
            'markeredgewidth': 1.5            # 🔥 x标记用稍粗的线
        }
    }

    # 🎨 设置图片风格的绘图参数
    plt.rcParams.update({
        'font.size': 10,  # 减小字体
        'font.family': 'sans-serif',
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'axes.linewidth': 4,
        'grid.alpha': 0.3
    })

    # 🎨 计算x轴为移除节点的比例
    removal_ratios = [i / original_size for i in removal_steps]

    fig, ax = plt.subplots(figsize=(8, 6))  # 调整图片尺寸

    # 绘制曲线
    for method_name, config in methods_config.items():
        ax.plot(removal_ratios, config['data'],
                color=config['color'],
                marker=config['marker'],
                linestyle=config['linestyle'],
                linewidth=config['linewidth'],
                markersize=config['markersize'],
                alpha=config['alpha'],
                label=method_name,
                markerfacecolor=config['markerfacecolor'],    # 🔥 填充色
                markeredgecolor=config['markeredgecolor'],    # 🔥 边框色
                markeredgewidth=config['markeredgewidth'],    # 🔥 边框宽度
                markevery=max(1, len(removal_ratios) // 15))

    # 🎨 模仿原图的标题风格 - 简洁
    ax.set_title(f'{graph_name.capitalize()}', fontsize=12, fontweight='bold')

    # 🎨 坐标轴标签
    ax.set_xlabel('Fraction of Removed Nodes', fontsize=12)
    ax.set_ylabel('Normalized Size of LCC', fontsize=12)  # 使用简洁的S表示LCC size

    # 🎨 网格设置 - 更细致
    ax.grid(True, alpha=0.2, linestyle='-', linewidth=0.5)
    ax.set_axisbelow(True)

    # 🎨 坐标轴范围
    max_removal_ratio = max(removal_ratios)
    ax.set_xlim(0, max_removal_ratio)
    ax.set_ylim(0, 1)  # 🔥 y轴从0.1开始而不是0
    # 🎨 设置更密集的刻度
    ax.set_xticks(np.arange(0, max_removal_ratio + 0.02, 0.02))
    ax.set_yticks(np.arange(0, 1.1, 0.2))

    # 🎨 刻度样式
    ax.tick_params(direction='in', length=3, width=0.8)

    # 🎨 图例位置和样式 - 模仿原图的紧凑样式
    legend = ax.legend(loc='upper right', frameon=True, fancybox=False,
                       shadow=False, ncol=1, fontsize=8,
                       handlelength=1.5, handletextpad=0.3, columnspacing=0.5)
    legend.get_frame().set_facecolor('white')
    legend.get_frame().set_alpha(0.9)
    legend.get_frame().set_edgecolor('gray')
    legend.get_frame().set_linewidth(0.5)

    # 🎨 坐标轴样式 - 保持所有边框
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1)
        spine.set_color('black')

    plt.tight_layout()

    # 保存文件
    plot_filename = f'style_matched_dismantling_{graph_name}_exp{experiment_id + 1}.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')

    pdf_filename = f'style_matched_dismantling_{graph_name}_exp{experiment_id + 1}.pdf'
    plt.savefig(pdf_filename, bbox_inches='tight', facecolor='white', edgecolor='none')

    plt.show()
    plt.close()
    plt.rcParams.update(plt.rcParamsDefault)

    print(f"风格匹配图表已保存:")
    print(f"   PNG: {plot_filename}")
    print(f"   PDF: {pdf_filename}")



if __name__ == '__main__':
    GRAPH_NAME = 'usair'
    REMOVAL_BUDGET_RATIO = 0.1
    G_original = nx.read_adjlist("data/usair_adj_matrix.npz")
    draw_LCC(G_original,REMOVAL_BUDGET_RATIO,GRAPH_NAME,1)