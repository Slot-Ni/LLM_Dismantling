import os
import math
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= 配置区域 =================
# 结果文件夹的相对或绝对路径
RESULT_BASE_DIR = "Curve_Result"

# 严格定义需要绘制的方法列表（决定了图例的顺序）
METHODS = [
    "HDA", "CoreHD", "CI", "FINDER", "GND", "MultiDismantler", "VLLMD (Ours)"
]

# 🎨 配色与线条方案（与之前保持完全一致）
STYLES = {
    "HDA": {"color": "#7f7f7f", "ls": ":", "lw": 2.0, "alpha": 0.8},
    "CoreHD": {"color": "#9467bd", "ls": "--", "lw": 2.0, "alpha": 0.8},
    "CI": {"color": "#2ca02c", "ls": "--", "lw": 2.0, "alpha": 0.8},
    "FINDER": {"color": "#ff7f0e", "ls": "-.", "lw": 2.0, "alpha": 0.8},
    "GND": {"color": "#17becf", "ls": "-.", "lw": 2.0, "alpha": 0.8},
    "MultiDismantler": {"color": "#4682b4", "ls": "-", "lw": 2.5, "alpha": 0.9},
    "VLLMD (Ours)": {"color": "#ef5350", "ls": "-", "lw": 3.5, "alpha": 1.0, "zorder": 10}
}

# 字体与排版设置
LABEL_SIZE = 18
TICK_SIZE = 14
TITLE_SIZE = 20
LEGEND_SIZE = 18


def get_safe_name(method_name):
    """还原在保存CSV时清理过的文件名"""
    return method_name.replace(" ", "_").replace("(", "").replace(")", "")


def draw_global_figure(metric, datasets, ylabel):
    """
    绘制全局汇总大图
    :param metric: 'LCC' 或 'NCC'
    :param datasets: 网络文件夹名称列表
    :param ylabel: 纵坐标标签
    """
    num_datasets = len(datasets)
    if num_datasets == 0:
        print(f"⚠️ 在 {RESULT_BASE_DIR} 中没有找到任何数据集文件夹！")
        return

    # 动态计算子图网格 (例如 5 个网络 -> 2行3列)
    cols = 3
    rows = math.ceil(num_datasets / cols)

    # 设置画布大小 (每个子图约宽6，高5)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5))

    # 如果只有1行，axes可能是一维数组；统一转为一维方便遍历
    if rows == 1: axes = np.array([axes])
    axes = axes.flatten()

    print(f"\n🎨 正在绘制全局 {metric} 曲线图...")

    # 遍历所有数据集
    for idx, ds_name in enumerate(datasets):
        ax = axes[idx]
        ds_dir = os.path.join(RESULT_BASE_DIR, ds_name)

        # 美化标题（去掉 _adj_matrix 等后缀，让图表看起来更学术）
        clean_title = ds_name.replace("_adj_matrix", "").replace("_adjlist", "").replace("ia-", "").capitalize()

        # 遍历所有方法画线
        for method in METHODS:
            safe_name = get_safe_name(method)
            csv_path = os.path.join(ds_dir, f"curve_{safe_name}.csv")

            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                style = STYLES.get(method, {}).copy()
                ax.plot(df['f'], df[metric], label=method, **style)

        # 子图修饰
        ax.set_title(clean_title, fontsize=TITLE_SIZE, fontweight='bold', pad=10)
        ax.set_xlabel("$f$", fontsize=LABEL_SIZE)
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE)
        ax.tick_params(axis='both', which='major', labelsize=TICK_SIZE)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xlim(0, df['f'].max() if 'df' in locals() else 0.2)

        if metric == 'LCC':
            ax.set_ylim(0, 1.05)

    # 隐藏多余的空白子图
    for i in range(num_datasets, len(axes)):
        fig.delaxes(axes[i])

    # 统一提取图例 (从第一个有图例的子图获取)
    handles, labels = axes[0].get_legend_handles_labels()

    # 在整个 Figure 的底部中心放置统一图例
    fig.legend(handles, labels,
               loc='lower center',
               bbox_to_anchor=(0.5, -0.05 + (0.05 if rows > 1 else 0)),  # 根据行数微调高度
               ncol=len(METHODS) if len(METHODS) <= 7 else int(math.ceil(len(METHODS) / 2)),
               fontsize=LEGEND_SIZE,
               frameon=False)

    # 紧凑布局，为底部的图例留出空间
    plt.tight_layout(rect=[0, 0.05, 1, 1])

    # 保存文件
    save_path = f"Global_Comparison_{metric}.pdf"
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 成功保存: {save_path}")


def main():
    plt.rcParams['pdf.fonttype'] = 42
    plt.rcParams['ps.fonttype'] = 42

    if not os.path.exists(RESULT_BASE_DIR):
        print(f"❌ 找不到结果目录: {RESULT_BASE_DIR}，请检查路径。")
        return

    # 获取所有子文件夹作为数据集列表
    datasets = [d for d in os.listdir(RESULT_BASE_DIR)
                if os.path.isdir(os.path.join(RESULT_BASE_DIR, d))]

    # 按照字母顺序排序，确保每次画出来的图顺序一致
    datasets.sort()

    # 分别生成 LCC 和 NCC 的大图
    draw_global_figure(metric='LCC', datasets=datasets, ylabel='Normalized LCC Size')
    draw_global_figure(metric='NCC', datasets=datasets, ylabel='NCC')


if __name__ == "__main__":
    main()