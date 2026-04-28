import networkx as nx
import numpy as np
def load_graph_from_file(file_path):
    G = nx.Graph()  # 创建无向图
    with open(file_path, 'r') as f:
        for line in f:
            node1, node2 = map(int, line.strip().split('	'))  # 解析数据
            G.add_edge(node1, node2)  # 添加边
    return G

def remove_self_loops_from_networkx(G):

   """从NetworkX图中移除所有自环"""

   self_loops = list(nx.selfloop_edges(G))

   if self_loops:

       print(f"移除 {len(self_loops)} 个自环")

       G.remove_edges_from(self_loops)

   return G
if __name__ == '__main__':
    face_book=load_graph_from_file("out.maayan-vidal")
    G = remove_self_loops_from_networkx(face_book)
    print(np.array(nx.adjacency_matrix(face_book).todense()))
    nx.write_adjlist(face_book,"vidal_adj_matrix.npz")




