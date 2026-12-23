"""Directed DUNE node encoder for edge-level prediction.

Uses the same DirectedUnitaryGCNConvLayer as DUNE/model.py's
DirectedUnitaryGCN, exposing node embeddings instead of node-classification
logits. Each complex layer emits concatenated real and imaginary channels.
"""

import torch
from torch import nn
from torch_geometric.utils import softmax

from .directed_layers import DirectedUnitaryGCNConvLayer


class EdgeGCNLayer(nn.Module):
    """Lightweight edge-aware directed message passing used as an optional DUNE extension."""

    def __init__(self, channels: int, edge_attr_dim: int):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_attr_dim, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
        )
        self.node_mlp = nn.Linear(channels, channels)
        self.att_src = nn.Linear(channels, 1, bias=False)
        self.att_dst = nn.Linear(channels, 1, bias=False)
        self.att_edge = nn.Linear(channels, 1, bias=False)
        self.residual = nn.Linear(channels, channels)
        self.edge_mlp_rev = nn.Sequential(
            nn.Linear(edge_attr_dim, channels),
            nn.ReLU(),
            nn.Linear(channels, channels),
        )
        self.node_mlp_rev = nn.Linear(channels, channels)
        self.att_src_rev = nn.Linear(channels, 1, bias=False)
        self.att_dst_rev = nn.Linear(channels, 1, bias=False)
        self.att_edge_rev = nn.Linear(channels, 1, bias=False)
        self.residual_rev = nn.Linear(channels, channels)

    def forward(self, h, edge_index, edge_attr):
        if edge_index.numel() == 0:
            return h
        src, dst = edge_index[0], edge_index[1]
        edge_h = self.edge_mlp(edge_attr)
        logits = self.att_src(h[src]) + self.att_dst(h[dst]) + self.att_edge(edge_h)
        alpha = softmax(logits.squeeze(-1), dst, num_nodes=h.size(0)).to(h.dtype)
        messages = (alpha[:, None] * (self.node_mlp(h[src]) + edge_h))
        out_in = torch.zeros_like(h)
        out_in.index_add_(0, dst, messages.to(h.dtype))

        edge_h_rev = self.edge_mlp_rev(edge_attr)
        logits_rev = (
            self.att_src_rev(h[dst]) + self.att_dst_rev(h[src])
            + self.att_edge_rev(edge_h_rev)
        )
        alpha_rev = softmax(logits_rev.squeeze(-1), src, num_nodes=h.size(0)).to(h.dtype)
        messages_rev = alpha_rev[:, None] * (self.node_mlp_rev(h[dst]) + edge_h_rev)
        out_out = torch.zeros_like(h)
        out_out.index_add_(0, src, messages_rev.to(h.dtype))
        return h + self.residual(out_in) + self.residual_rev(out_out)


class DUNENodeEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int = 2,
                 dropout: float = 0.0, taylor_terms: int = 8, jumping_knowledge: bool = False,
                 edge_gcn: bool = False, edge_attr_dim: int = 2):
        super().__init__()
        self.jumping_knowledge = bool(jumping_knowledge)
        self.edge_gcn_enabled = bool(edge_gcn)
        self.edge_attr_dim = int(edge_attr_dim)
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if hidden_channels % 2 != 0:
            raise ValueError("hidden_channels must be even to preserve complex DUNE phases")
        half = hidden_channels // 2
        self.input_projection = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.convs = nn.ModuleList([
            DirectedUnitaryGCNConvLayer(
                hidden_channels, half, dropout=dropout,
                residual=(layer > 0), T=taylor_terms,
            )
            for layer in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden_channels) for _ in range(num_layers)
        ])
        # With jumping knowledge the projection sees the input state and every DUNE layer output.
        out_in = hidden_channels * (num_layers + 1) if self.jumping_knowledge else hidden_channels
        self.output_projection = nn.Linear(out_in, hidden_channels)
        self.edge_gcn = EdgeGCNLayer(hidden_channels, edge_attr_dim) if edge_gcn else None
        self.dropout = float(dropout)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
        edge_attr: torch.Tensor = None,
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"x must be [num_nodes, num_features], got {tuple(x.shape)}")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, num_edges]")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= x.size(0)):
            raise ValueError("edge_index contains node IDs outside x")
        h = self.input_norm(self.input_projection(x))
        states = [h]
        for conv, norm in zip(self.convs, self.norms):
            h = norm(conv(h, edge_index, edge_weight=edge_weight))
            states.append(h)
        if self.jumping_knowledge:
            h = torch.cat(states, dim=-1)
        h = self.output_projection(h)
        if self.edge_gcn_enabled:
            if edge_attr is None or edge_attr.dim() != 2 or edge_attr.size(0) != edge_index.size(1):
                raise ValueError("edge_attr must match edge_index for Edge-GCN")
            if edge_attr.size(1) != self.edge_attr_dim:
                raise ValueError("edge_attr has the wrong feature dimension for Edge-GCN")
            h = self.edge_gcn(h, edge_index, edge_attr)
        return torch.nn.functional.dropout(h, p=self.dropout, training=self.training)