import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, DataLoader
import networkx as nx
import numpy as np
import itertools
import random
from tqdm import tqdm

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


class GDM_Model(nn.Module):
    def __init__(self, input_dim=4, gat_layers=2, gat_output_channels=[30, 20],
                 num_attention_heads=5, mlp_neurons=[50, 1], dropout=0.3):
        super(GDM_Model, self).__init__()

        self.gat_convs = nn.ModuleList()
        self.gat_convs.append(GATConv(input_dim, gat_output_channels[0], heads=num_attention_heads, dropout=dropout))

        for i in range(1, gat_layers):
            self.gat_convs.append(
                GATConv(gat_output_channels[i - 1] * num_attention_heads,
                        gat_output_channels[i], heads=num_attention_heads, dropout=dropout)
            )

        self.mlp_layers = nn.ModuleList()
        mlp_input_dim = gat_output_channels[-1] * num_attention_heads

        for i, neurons in enumerate(mlp_neurons):
            if i == 0:
                self.mlp_layers.append(nn.Linear(mlp_input_dim, neurons))
            else:
                self.mlp_layers.append(nn.Linear(mlp_neurons[i - 1], neurons))

        self.dropout = nn.Dropout(dropout)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        for i, conv in enumerate(self.gat_convs):
            x = conv(x, edge_index)
            if i < len(self.gat_convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)

        for i, layer in enumerate(self.mlp_layers):
            x = layer(x)
            if i < len(self.mlp_layers) - 1:
                x = F.relu(x)
                x = self.dropout(x)

        return torch.sigmoid(x).squeeze()


def get_LCC_size(G):
    """获取最大连通分量大小"""
    if G.number_of_nodes() == 0:
        return 0
    components = list(nx.connected_components(G))
    return max(len(c) for c in components) if components else 0


def compute_node_features(G):
    """计算节点特征"""
    node_features = {}
    k_core = nx.core_number(G)

    for node in G.nodes():
        degree = G.degree(node)
        neighbors = list(G.neighbors(node))
        degree_x2 = sum(G.degree(neigh) ** 2 for neigh in neighbors)
        clustering = nx.clustering(G, node)
        k_core_val = k_core[node]

        # 简单归一化
        features = [degree, degree_x2, clustering, k_core_val]
        if np.std(features) > 0:
            features = (np.array(features) - np.mean(features)) / np.std(features)
        node_features[node] = features.tolist()

    return node_features


def brute_force_find_optimal_dismantling(G, target_LCC_ratio, max_k=6):
    """暴力搜索最小拆解集合"""
    target_LCC_size = int(len(G.nodes()) * target_LCC_ratio)
    optimal_sets = []

    for k in range(1, min(max_k + 1, len(G.nodes()))):
        combinations = list(itertools.combinations(G.nodes(), k))
        if len(combinations) > 5000:  # 限制搜索空间
            combinations = random.sample(combinations, 5000)

        for node_set in combinations:
            G_temp = G.copy()
            G_temp.remove_nodes_from(node_set)
            if get_LCC_size(G_temp) <= target_LCC_size:
                optimal_sets.append(set(node_set))
                break

        if optimal_sets:
            break

    return optimal_sets


def nx_to_pyg_data(G, node_features, node_labels):
    """转换为PyTorch Geometric格式"""
    node_mapping = {node: i for i, node in enumerate(G.nodes())}

    edge_list = []
    for edge in G.edges():
        edge_list.append([node_mapping[edge[0]], node_mapping[edge[1]]])
        edge_list.append([node_mapping[edge[1]], node_mapping[edge[0]]])

    if not edge_list:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    x = torch.tensor([node_features[node] for node in G.nodes()], dtype=torch.float)
    y = torch.tensor([node_labels[node] for node in G.nodes()], dtype=torch.float)

    return Data(x=x, edge_index=edge_index, y=y)


def train_gdm_model(model_save_path="gdm_model.pth"):
    """训练GDM模型"""
    print("训练GDM模型...")

    # 生成训练网络
    train_networks = []
    for _ in tqdm(range(200), desc="生成训练网络"):
        if len(train_networks) < 70:
            G = nx.barabasi_albert_graph(1000, 2)
        elif len(train_networks) < 140:
            G = nx.erdos_renyi_graph(1000, 0.15)
        else:
            # 简化的幂律网络
            degrees = [min(int(np.random.power(0.4) * 8) + 2, 24) for _ in range(25)]
            if sum(degrees) % 2 != 0:
                degrees[0] += 1
            try:
                G = nx.configuration_model(degrees)
                G = nx.Graph(G)
                G.remove_edges_from(nx.selfloop_edges(G))
            except:
                G = nx.barabasi_albert_graph(1000, 2)

        if nx.is_connected(G) and G.number_of_nodes() >= 15:
            train_networks.append(G)

    # 生成标签数据
    labeled_data = []
    target_LCC_ratio = 0.20

    for G in tqdm(train_networks[:100], desc="计算标签"):  # 限制数量以加速
        try:
            optimal_sets = brute_force_find_optimal_dismantling(G, target_LCC_ratio, max_k=5)
            if not optimal_sets:
                continue

            M = len(optimal_sets)
            node_labels = {}
            for node in G.nodes():
                count = sum(1 for s in optimal_sets if node in s)
                node_labels[node] = count / M if M > 0 else 0.0

            node_features = compute_node_features(G)
            data = nx_to_pyg_data(G, node_features, node_labels)
            labeled_data.append(data)
        except:
            continue

    if len(labeled_data) < 10:
        print("训练数据不足")
        return None

    # 训练模型
    model = GDM_Model()
    train_loader = DataLoader(labeled_data, batch_size=16, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    for epoch in range(30):
        model.train()
        epoch_loss = 0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(batch)
            loss = criterion(out, batch.y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}, Loss: {epoch_loss / len(train_loader):.6f}")

    torch.save(model.state_dict(), model_save_path)
    print(f"模型已保存到 {model_save_path}")
    return model


def gdm_dismantling(adj_matrix, dismantle_ratio, model_path="gdm_model.pth"):
    """
    GDM网络拆解主函数

    Args:
        adj_matrix: 网络的邻接矩阵 (numpy array)
        dismantle_ratio: 拆解比例 (float, 0-1)
        model_path: 训练好的模型路径

    Returns:
        list: 拆解节点序列
    """
    # 从邻接矩阵创建NetworkX图
    G = nx.from_numpy_array(adj_matrix)

    # 检查模型是否存在，不存在则训练
    import os
    if not os.path.exists(model_path):
        print("模型文件不存在，开始训练...")
        model = train_gdm_model(model_path)
        if model is None:
            return []
    else:
        model = GDM_Model()
        model.load_state_dict(torch.load(model_path))

    # 计算节点特征
    node_features = compute_node_features(G)
    dummy_labels = {node: 0.0 for node in G.nodes()}

    # 预测节点概率
    model.eval()
    with torch.no_grad():
        data = nx_to_pyg_data(G, node_features, dummy_labels)
        predictions = model(data).cpu().numpy()

    node_probs = {node: float(predictions[i]) for i, node in enumerate(G.nodes())}

    # 执行拆解
    dismantle_count = int(len(G.nodes()) * dismantle_ratio)
    removed_nodes = []
    current_G = G.copy()

    for _ in range(dismantle_count):
        if current_G.number_of_nodes() == 0:
            break

        # 找到当前LCC
        components = list(nx.connected_components(current_G))
        if not components:
            break

        lcc_nodes = max(components, key=len)

        # 在LCC中选择概率最高的节点
        best_node = max(lcc_nodes, key=lambda x: node_probs.get(x, 0))
        removed_nodes.append(best_node)
        current_G.remove_node(best_node)

    return removed_nodes

if __name__ == "__main__":

    GRAPH_NAME = 'citeseer'
    REMOVAL_BUDGET_RATIO = 0.1
    G_original = nx.read_adjlist("data/citeseer_adj_matrix.npz")
    adj_matrix=nx.adjacency_matrix(G_original)
    # 执行拆解
    dismantling_sequence = gdm_dismantling(adj_matrix, dismantle_ratio=0.1)
    np.save(f'sequence_{GRAPH_NAME}_GDM',dismantling_sequence)
    print(f"拆解序列: {dismantling_sequence}")
    print(f"拆解节点数: {len(dismantling_sequence)}")