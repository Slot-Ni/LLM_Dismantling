import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from tqdm import tqdm

# ================= 配置区域 =================
# 您的图文件
GRAPH_FILE = "euroroad_adj_matrix.txt"
BUDGET_RATIO = 0.2  # 移除前 20%

# 您的序列文件映射
FILES_MAP = {
    "HDA": "HDA_removed_seq.txt",
    "CoreHD": "CoreHD_removed_seq.txt",
    "CI": "CI_removed_seq.txt",
    "FINDER": "euroroad_adj_matrix_finder_sequence.txt",
    "GND": "euroroad_adj_matrix_gnd_removed_nodes.txt",
    "MultiDismantler": "multidismantler_removed_nodes.txt",
    "VLLMD (Ours)": "euroroad_adj_matrix_best_removed_nodes.txt"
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

# --- 🚩 路径处理：将文件夹设在脚本所在目录的上一级 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
RESULT_BASE_DIR = os.path.join(PARENT_DIR, "Curve_Result")


# ================= 核心读取函数（严格保留您的原始逻辑） =================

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


# ================= 🚩 数据持久化逻辑 =================

def save_data_logic(network_name, data_store):
    """将计算结果分类保存到上一级目录的 Curve_Result/{network_name} 下"""
    net_dir = os.path.join(RESULT_BASE_DIR, network_name)
    os.makedirs(net_dir, exist_ok=True)

    # 1. 保存汇总指标（包含 AUC）
    summary = []
    for method, data in data_store.items():
        summary.append({
            "Method": method,
            "AUC": data['auc'],
            "Final_LCC": data['lcc'][-1]
        })
    pd.DataFrame(summary).to_csv(os.path.join(net_dir, "summary_metrics.csv"), index=False)

    # 2. 保存详细曲线数据（f, LCC, NCC）
    for method, data in data_store.items():
        curve_df = pd.DataFrame({
            'f': np.linspace(0, BUDGET_RATIO, len(data['lcc'])),
            'LCC': data['lcc'],
            'NCC': data['ncc']
        })
        # 转换方法名中的特殊字符以便作为文件名
        safe_name = method.replace(" ", "_").replace("(", "").replace(")", "")
        curve_df.to_csv(os.path.join(net_dir, f"curve_{safe_name}.csv"), index=False)
    return net_dir


# ================= 主程序 =================

def main():
    # 确保根目录存在
    if not os.path.exists(RESULT_BASE_DIR):
        os.makedirs(RESULT_BASE_DIR)

    # 1. 使用您原本的加载逻辑
    G_orig = load_graph_exact()
    N = G_orig.number_of_nodes()
    limit = int(N * BUDGET_RATIO)
    network_name = os.path.splitext(os.path.basename(GRAPH_FILE))[0]

    data_store = {}

    print(f"🚀 开始计算 AUC 与 NCC (移除前 {int(BUDGET_RATIO * 100)}%)...")

    # 2. 计算过程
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
                lcc, ncc = 0, 0

            lcc_list.append(lcc)
            ncc_list.append(ncc)

        # 计算 AUC
        x_axis = np.linspace(0, BUDGET_RATIO, len(lcc_list))
        auc_score = np.trapz(lcc_list, x_axis)

        data_store[method] = {
            'lcc': lcc_list,
            'ncc': ncc_list,
            'auc': auc_score
        }
        print(f"   -> {method:<15} Final LCC: {lcc_list[-1]:.4f} | AUC: {auc_score:.4f}")

    # 3. 🚩 保存数据到上一级目录
    target_dir = save_data_logic(network_name, data_store)

    # 4. 绘图过程
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    LABEL_SIZE = 22
    TICK_SIZE = 18
    LEGEND_SIZE = 16

    # --- 左图：LCC (Robustness) ---
    for method, data in data_store.items():
        style = STYLES.get(method, {}).copy()
        x_axis = np.linspace(0, BUDGET_RATIO, len(data['lcc']))
        ax1.plot(x_axis, data['lcc'], label=method, **style)

    ax1.set_xlabel("$f$", fontsize=LABEL_SIZE)
    ax1.set_ylabel("Normalized LCC Size", fontsize=LABEL_SIZE)
    ax1.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax1.grid(True, alpha=0.3, linestyle='--')
    ax1.set_xlim(0, BUDGET_RATIO)
    ax1.set_ylim(0, 1.05)

    # --- 右图：NCC (Fragmentation) ---
    for method, data in data_store.items():
        style = STYLES.get(method, {}).copy()
        x_axis = np.linspace(0, BUDGET_RATIO, len(data['ncc']))
        ax2.plot(x_axis, data['ncc'], **style)

    ax2.set_xlabel("$f$", fontsize=LABEL_SIZE)
    ax2.set_ylabel("NCC", fontsize=LABEL_SIZE)
    ax2.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
    ax2.grid(True, alpha=0.3, linestyle='--')
    ax2.set_xlim(0, BUDGET_RATIO)

    # 统一底端图例
    lines, labels = ax1.get_legend_handles_labels()
    fig.legend(lines, labels,
               loc='lower center',
               bbox_to_anchor=(0.5, 0.02),
               ncol=7,
               fontsize=LEGEND_SIZE,
               frameon=False)

    plt.tight_layout(rect=[0, 0.12, 1, 1])

    # 🚩 保存 PDF 到对应的结果文件夹中
    save_name = os.path.join(target_dir, f"{network_name}_Comparison_Plot.pdf")
    plt.savefig(save_name, format='pdf', dpi=300, bbox_inches='tight')
    print(f"\n✅ 处理完成！结果文件和图片已存至: {target_dir}")


if __name__ == "__main__":
    main()