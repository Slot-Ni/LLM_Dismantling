import os
import networkx as nx


def load_graph(file_path):
    """根据文件后缀自动选择读取方式"""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.gml':
        print(f"正在读取 GML 文件: {file_path}")
        try:
            return nx.read_gml(file_path)
        except nx.NetworkXError:
            print("标准 GML 读取失败，尝试强制使用 ID 读取...")
            return nx.read_gml(file_path, label='id')

    elif ext in ['.txt', '.edges', '.edgelist']:
        print(f"正在读取 EdgeList 文件: {file_path}")
        # Newman 的 txt 格式通常是边表
        return nx.read_edgelist(file_path, nodetype=int)

    else:
        raise ValueError(f"不支持的文件格式: {ext}")


def convert_to_adjlist_format(input_file, output_file):
    # 1. 智能加载原始数据
    G = load_graph(input_file)
    print(f"初始网络: {G.number_of_nodes()} 个节点, {G.number_of_edges()} 条边")

    # 2. 移除可能存在的自环（Self-loops）
    self_loops = list(nx.selfloop_edges(G))
    if self_loops:
        print(f"检测到并移除 {len(self_loops)} 个自环。")
        G.remove_edges_from(self_loops)

    # 3. 核心修复：将字符串节点（球队名）转换为连续整数 (0 到 N-1)
    # 这一步极其重要，否则主程序的 nodetype=int 会报错！
    if not all(isinstance(n, int) for n in G.nodes()):
        print("检测到非整数节点标签，正在映射为连续整数 (0 到 N-1)...")
        # 如果你想保存映射关系以备后用，可以在这里存个字典，但跑算法通常不需要
        G = nx.convert_node_labels_to_integers(G)

    # 4. 直接保存为 NetworkX 原生的 adjlist 格式
    os.makedirs(os.path.dirname(output_file), exist_ok=True)  # 确保输出文件夹存在
    nx.write_adjlist(G, output_file)
    print(f"✅ 转换完成！已保存为纯文本邻接表格式: {output_file}")


if __name__ == '__main__':
    # 请确保路径和你的实际文件位置一致
    INPUT_FILE = r"data\email-Eu-core.txt"
    OUTPUT_FILE = r"data\email-Eu-core_adjlist.txt"

    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到输入文件: {INPUT_FILE}，请检查路径。")
    else:
        convert_to_adjlist_format(INPUT_FILE, OUTPUT_FILE)

