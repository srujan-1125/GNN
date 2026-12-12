"""
common/models.py
Backbone GNN Architectures for Imbalance Benchmark.
Standard 2-layer, 128-hidden budget across all architectures.
Supported: GCN, GAT, GraphSAGE, GIN, APPNP, GCNII, plus an MLP reference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, GINConv, APPNP, GCN2Conv


class GCN(nn.Module):
    """Standard 2-layer Graph Convolutional Network."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.conv1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.conv2(h, edge_index)

    def get_embeddings(self, x, edge_index):
        return F.relu(self.conv1(x, edge_index))


class GAT(nn.Module):
    """2-layer Graph Attention Network (4 heads)."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5, heads: int = 4):
        super().__init__()
        head_dim = hidden_dim // heads
        self.gat1 = GATConv(in_dim, head_dim, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_dim, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.elu(self.gat1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.gat2(h, edge_index)

    def get_embeddings(self, x, edge_index):
        return F.elu(self.gat1(x, edge_index))


class GraphSAGE(nn.Module):
    """2-layer GraphSAGE with mean aggregation."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5):
        super().__init__()
        self.sage1 = SAGEConv(in_dim, hidden_dim, aggr="mean")
        self.sage2 = SAGEConv(hidden_dim, out_dim, aggr="mean")
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.sage1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.sage2(h, edge_index)

    def get_embeddings(self, x, edge_index):
        return F.relu(self.sage1(x, edge_index))


class GIN(nn.Module):
    """2-layer Graph Isomorphism Network with MLP aggregator."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5):
        super().__init__()
        mlp1 = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.gin1 = GINConv(mlp1, train_eps=True)
        mlp2 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
        self.gin2 = GINConv(mlp2, train_eps=True)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.gin1(x, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.gin2(h, edge_index)

    def get_embeddings(self, x, edge_index):
        return F.relu(self.gin1(x, edge_index))


class APPNPNet(nn.Module):
    """
    Predict-then-Propagate GNN with Personalized PageRank (Gasteiger et al., ICLR 2019).
    Dropout is applied to the MLP features. PyG's APPNP(dropout=p) additionally drops edges at
    EVERY one of the K propagation steps; with p=0.5 and K=10 this prevented training entirely on
    our k-NN graphs (train loss stuck at ~1.57 on APTOS), so edge dropout defaults to 0.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5, K: int = 10,
                 alpha: float = 0.1, edge_dropout: float = 0.0):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.prop = APPNP(K=K, alpha=alpha, dropout=edge_dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.lin2(h)
        return self.prop(h, edge_index)

    def get_embeddings(self, x, edge_index):
        return F.relu(self.lin1(x))


class GCNIINet(nn.Module):
    """Deep GCN with initial residual and identity mapping."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5, alpha: float = 0.1, theta: float = 0.5):
        super().__init__()
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.conv1 = GCN2Conv(hidden_dim, alpha=alpha, theta=theta, layer=1)
        self.conv2 = GCN2Conv(hidden_dim, alpha=alpha, theta=theta, layer=2)
        self.lin_out = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        h0 = F.relu(self.lin_in(x))
        h = F.dropout(h0, p=self.dropout, training=self.training)
        h = F.relu(self.conv1(h, h0, edge_index))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.conv2(h, h0, edge_index))
        return self.lin_out(h)

    def get_embeddings(self, x, edge_index):
        h0 = F.relu(self.lin_in(x))
        return F.relu(self.conv1(h0, h0, edge_index))



class MLP(nn.Module):
    """2-layer MLP reference model (ignores the graph). Same hidden size/dropout budget as the GNNs."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, out_dim: int = 6, dropout: float = 0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index=None):
        h = F.relu(self.lin1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin2(h)

    def get_embeddings(self, x, edge_index=None):
        return F.relu(self.lin1(x))
