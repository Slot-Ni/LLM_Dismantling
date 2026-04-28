import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import os
import pandas as pd
from tqdm import tqdm

# ================= 配置区域 =================
GRAPH_FILES = ["ia-crime-moreno_adjlist.txt"]
BUDGET_RATIO = 0.2

# 严格按照你提供的固定文件名进行映射
FILES_MAP = {
    "HDA": "HDA_removed_seq.txt",
    "CoreHD": "CoreHD_removed_seq.txt",
    "CI": "CI_removed_seq.txt",
    "FINDER": "ia-crime-moreno_adjlist_finder_sequence.txt",
    "GND": "ia-crime-moreno_adjlist_gnd_removed_nodes.txt",
    "MultiDismantler": "multidismantler_removed_nodes.txt",
    "VLLMD (Ours)": "ia-crime-moreno_adjlist_best_removed_nodes.txt"
}

# 🎨 配色方案
STYLES = {
    "HDA": {"color": "#7f7f7f", "ls": ":", "lw": 2},
    "CoreHD": {"color": "#9467bd", "ls": "--", "lw": 2},
    "CI": {"color": "#2ca02c", "ls": "--", "lw": 2},
    "FINDER": {"color": "#ff7f0e", "ls": "-.", "lw": 2},
    "GND": {"color": "#17becf", "ls": "-.", "lw": 2},
    "MultiDismantler": {"color": "#4682b4", "ls": "-", "lw": 2.5},
    "VLLMD (Ours)": {"color": "#ef5350", "ls": "-", "lw": 3.5, "zorder": 10}
}

# --- 路径处理：将文件夹设在脚本所在目录的上一级 ---
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
RESULT_BASE_DIR = os.path.join(PARENT_DIR, "Curve_Result")


# ================= 功能函数 =================

def load_graph(file_path):
    print(f"🔍 加载图文件: {file_path}")
    try:
        G = nx.read_adjlist(file_path, comments='#', nodetype=int)
    except:
        G = nx.read_edgelist(file_path, comments='#', nodetype=int)
    G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))
    return G


def load_seq(fname):
    if not os.path.exists(fname):
        return []
    with open(fname, 'r') as f:
        content = f.read().strip()
    content = content.replace('[', '').replace(']', '').replace('"', '')
    parts = content.split(',') if ',' in content else content.split()
    return [int(x) for x in parts if x.strip().isdigit()]


def save_to_parent_dir(network_name, data_store):
    """保存数据到上一级目录的 Curve_Result/{network_name} 下"""
    net_dir = os.path.join(RESULT_BASE_DIR, network_name)
    os.makedirs(net_dir, exist_ok=True)

    # 保存 AUC 汇总
    auc_records = []
    for method, data in data_store.items():
        auc_records.append({
            "Method": method,
            "AUC": data['auc'],
            "Final_LCC": data['lcc'][-1]
        })
    pd.DataFrame(auc_records).to_csv(os.path.join(net_dir, "summary_metrics.csv"), index=False)

    # 保存具体曲线
    for method, data in data_store.items():
        curve_df = pd.DataFrame({
            'f': np.linspace(0, BUDGET_RATIO, len(data['lcc'])),
            'LCC': data['lcc'],
            'NCC': data['ncc']
        })
        safe_name = method.replace(" ", "_").replace("(", "").replace(")", "")
        curve_df.to_csv(os.path.join(net_dir, f"curve_{safe_name}.csv"), index=False)

    return net_dir


# ================= 主程序 =================

def main():
    if not os.path.exists(RESULT_BASE_DIR):
        os.makedirs(RESULT_BASE_DIR)
        print(f"📁 创建根结果目录: {RESULT_BASE_DIR}")

    for g_file in GRAPH_FILES:
        if not os.path.exists(g_file):
            print(f"❌ 找不到图文件: {g_file}")
            continue

        network_name = os.path.splitext(os.path.basename(g_file))[0]
        G_orig = load_graph(g_file)
        N = G_orig.number_of_nodes()
        limit = int(N * BUDGET_RATIO)

        data_store = {}
        print(f"\n🚀 处理网络: {network_name} (N={N})")

        for method, fname in FILES_MAP.items():
            seq = load_seq(fname)
            if not seq:
                print(f"   [跳过] {method}: 未找到文件 {fname}")
                continue

            seq = seq[:limit]
            G = G_orig.copy()

            lcc_list = [len(max(nx.connected_components(G), key=len)) / N]
            ncc_list = [nx.number_connected_components(G)]

            for node in tqdm(seq, desc=f"   计算 {method}", leave=False):
                if node in G: G.remove_node(node)
                if G.number_of_nodes() > 0:
                    comps = list(nx.connected_components(G))
                    lcc_list.append(len(max(comps, key=len)) / N)
                    ncc_list.append(len(comps))
                else:
                    lcc_list.append(0);
                    ncc_list.append(0)

            x_axis = np.linspace(0, BUDGET_RATIO, len(lcc_list))
            auc_score = np.trapz(lcc_list, x_axis)
            data_store[method] = {'lcc': lcc_list, 'ncc': ncc_list, 'auc': auc_score}
            print(f"   -> {method:<15} AUC: {auc_score:.4f}")

        # 保存结果并获取路径
        target_dir = save_to_parent_dir(network_name, data_store)

        # 绘图逻辑
        plt.rcParams['pdf.fonttype'] = 42
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
        L_SIZE, T_SIZE, LEG_SIZE = 22, 18, 16

        for method, data in data_store.items():
            style = STYLES.get(method, {"lw": 2})
            x_axis = np.linspace(0, BUDGET_RATIO, len(data['lcc']))
            ax1.plot(x_axis, data['lcc'], label=method, **style)
            ax2.plot(x_axis, data['ncc'], **style)

        ax1.set_xlabel("$f$", fontsize=L_SIZE);
        ax1.set_ylabel("LCC Size", fontsize=L_SIZE)
        ax1.tick_params(labelsize=T_SIZE);
        ax1.grid(alpha=0.3, ls='--')
        ax2.set_xlabel("$f$", fontsize=L_SIZE);
        ax2.set_ylabel("NCC", fontsize=L_SIZE)
        ax2.tick_params(labelsize=T_SIZE);
        ax2.grid(alpha=0.3, ls='--')

        lines, labels = ax1.get_legend_handles_labels()
        fig.legend(lines, labels, loc='lower center', bbox_to_anchor=(0.5, 0.02),
                   ncol=7, fontsize=LEG_SIZE, frameon=False)

        plt.tight_layout(rect=[0, 0.12, 1, 1])
        save_path = os.path.join(target_dir, f"{network_name}_plot.pdf")
        plt.savefig(save_path, bbox_inches='tight')
        plt.close()
        print(f"✅ 处理完成，数据与图表已存至: {target_dir}")


if __name__ == "__main__":
    main()