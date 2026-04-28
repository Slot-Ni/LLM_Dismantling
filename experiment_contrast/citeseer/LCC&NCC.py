import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

# ================= 配置区域 =================
# 您的图文件
GRAPH_FILE = "citeseer_adj_matrix.npz"
BUDGET_RATIO = 0.2  # 移除前 20%

# 您的序列文件映射
FILES_MAP = {
    "HDA": "HDA_removed_seq.txt",
    "CoreHD": "CoreHD_removed_seq.txt",
    "CI": "CI_removed_seq.txt",
    "FINDER": "citeseer_adj_matrix_finder_sequence.txt",
    "GND": "citeseer_adj_matrix_removed_nodes.txt",
    "MultiDismantler": "multidismantler_removed_nodes.txt",
    "VLLMD (Ours)": "citeseer_adj_matrix_best_removed_nodes.txt"
}

# 🎨 配色方案
STYLES = {
    "HDA": {"color": "#7f7f7f", "ls": ":", "lw": 2, "alpha": 0.7},
    "CoreHD": {"color": "#9467bd", "ls": "--", "lw": 2, "alpha": 0.8},
    "CI": {"color": "#2ca02c", "ls": "--", "lw": 2, "alpha": 0.8},
    "FINDER": {"color": "#ff7f0e", "ls": "-.", "lw": 2, "alpha": 0.8},
    "GND": {"color": "#17becf", "ls": "-.", "lw": 2, "alpha": 0.8},
    "MultiDismantler": {"color": "#4682b4", "ls": "-", "lw": 2.5, "alpha": 0.9},
    "VLLMD (Ours)": {"color": "#ef5350", "ls": "-", "lw": 3.5, "alpha": 1.0, "zorder": 10}
}


def load_graph_exact():
    print(f"🔍 [Init] 正在加载图: {GRAPH_FILE}")
    try:
        G = nx.read_adjlist(GRAPH_FILE, comments='#', nodetype=int)
    except:
        print("⚠️ read_adjlist 失败，尝试 read_edgelist...")
        G = nx.read_edgelist(GRAPH_FILE, comments='#', nodetype=int)

    G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))
    print(f"✅ 图加载完毕: N={G.number_of_nodes()}, E={G.number_of_edges()}")
    return G


def load_seq(fname):
    if not os.path.exists(fname):
        alternatives = [
            fname,
            "facbook_adj_matrix_gnd_moved_nodes.txt",
            os.path.basename(fname)
        ]
        found = False
        for alt in alternatives:
            if os.path.exists(alt):
                fname = alt
                found = True
                break
        if not found:
            return []

    with open(fname, 'r') as f:
        content = f.read().strip()
    content = content.replace('[', '').replace(']', '').replace('"', '')
    parts = content.split(',') if ',' in content else content.split()
    return [int(x) for x in parts if x.strip().isdigit()]


def main():
    G_orig = load_graph_exact()
    N = G_orig.number_of_nodes()
    limit = int(N * BUDGET_RATIO)

    data_store = {}

    print(f"🚀 开始计算 AUC 与 NCC (移除前 {int(BUDGET_RATIO * 100)}%)...")

    # 1. 计算过程
    for method, fname in FILES_MAP.items():
        seq = load_seq(fname)
        if not seq: continue
        seq = seq[:limit]

        G = G_orig.copy()
        lcc_list = [len(max(nx.connected_components(G), key=len)) / N]
        ncc_list = [nx.number_connected_components(G)]

        for node in tqdm(seq, desc=method, leave=False):
            if node in G:
                G.remove_node(node)

            if G.number_of_nodes() > 0:
                comps = list(nx.connected_components(G))
                lcc = len(max(comps, key=len)) / N
                ncc = len(comps)
            else:
                lcc = 0
                ncc = 0

            lcc_list.append(lcc)
            ncc_list.append(ncc)

        # 计算 AUC (依然计算，用于控制台输出，但不画在图上)
        x_axis = np.linspace(0, BUDGET_RATIO, len(lcc_list))
        auc_score = np.trapz(lcc_list, x_axis)

        data_store[method] = {
            'lcc': lcc_list,
            'ncc': ncc_list,
            'auc': auc_score
        }
        print(f"   -> {method:<15} Final LCC: {lcc_list[-1]:.4f} | AUC: {auc_score:.4f}")

    # 2. 绘图过程
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))  # 高度稍微增加一点，留给下方图例

    # 🔥🔥🔥 字体大小控制中心 🔥🔥🔥
    LABEL_SIZE = 22  # 横纵坐标标题
    TICK_SIZE = 18  # 刻度数字
    LEGEND_SIZE = 16  # 图例字体 (稍微调大一点，因为只有一行)

    # --- 左图：LCC (Robustness) ---
    for method, data in data_store.items():
        style = STYLES.get(method, {}).copy()
        if not style: style = {"label": method}

        # 🚩 修改点：图例标签不再包含 AUC
        label = method

        x_axis = np.linspace(0, BUDGET_RATIO, len(data['lcc']))
        ax1.plot(x_axis, data['lcc'], label=label, **style)

    ax1.set_xlabel("$f$", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Normalized LCC Size", fontsize=LABEL_SIZE)
    ax1.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(0, BUDGET_RATIO)
    ax1.set_ylim(0, 1.05)

    # --- 右图：NCC (Fragmentation) ---
    for method, data in data_store.items():
        style = STYLES.get(method, {}).copy()
        # 这里 label 设为 None，因为我们只取左图的图例就够了，避免重复逻辑
        x_axis = np.linspace(0, BUDGET_RATIO, len(data['ncc']))
        ax2.plot(x_axis, data['ncc'], **style)

    ax2.set_xlabel("$f$", fontsize=LABEL_SIZE)
    ax2.set_ylabel("NCC", fontsize=LABEL_SIZE)
    ax2.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_xlim(0, BUDGET_RATIO)

    # 🚩 修改点：统一放置图例在正下方
    # 获取左图的图例句柄和标签
    lines, labels = ax1.get_legend_handles_labels()

    # fig.legend 将图例放置在 Figure 级别，而不是 Axis 级别
    # ncol=7 表示一行放7个（您可以根据方法数量调整，或者设为4分两行）
    fig.legend(lines, labels,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.02),  # (水平居中, 垂直位置)
               ncol=7,
               fontsize=LEGEND_SIZE,
               frameon=False)  # 去掉图例边框，看起来更干净

    # 调整布局，为下方图例留出空间 (rect=[左, 下, 右, 上])
    # 底部留出 12% 的空间给图例
    plt.tight_layout(rect=[0, 0.12, 1, 1])

    # 保存为 PDF
    save_name = "Final_Metrics_Plot_Unified_Legend.pdf"
    plt.savefig(save_name, format='pdf', dpi=300, bbox_inches='tight')
    print(f"\n✅ 绘图完成！统一图例版已保存为: {save_name}")


if __name__ == "__main__":
    main()