import networkx as nx
import networkx.algorithms.community as nx_comm


G=nx.read_adjlist("data/citeseer_adj_matrix.npz")

communities = list(nx_comm.louvain_communities(G, seed=42))
optimal_k = len(communities)
print(f"Louvain算法确定的社团数: {optimal_k}")