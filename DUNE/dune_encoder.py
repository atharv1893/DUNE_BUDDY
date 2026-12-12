"""Directed DUNE node encoder for edge-level prediction.

Uses the same DirectedUnitaryGCNConvLayer as DUNE/model.py's
DirectedUnitaryGCN, exposing node embeddings instead of node-classification
logits. Each complex layer emits concatenated real and imaginary channels.
"""

import torch
from torch import nn

from .directed_layers import DirectedUnitaryGCNConvLayer


class DUNENodeEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int = 2,
                 dropout: float = 0.0, taylor_terms: int = 8, jumping_knowledge: bool = False):
        super().__init__()
        self.jumping_knowledge = bool(jumping_knowledge)
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")
        if hidden_channels % 2 != 0:
            raise ValueError("hidden_channels must be even to preserve complex DUNE phases")
        half = hidden_channels // 2
        self.input_projection = nn.Linear(in_channels, hidden_channels)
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
        self.dropout = float(dropout)

    def forward(
        self, x: torch.Tensor, edge_index: torch.Tensor,
        edge_weight: torch.Tensor = None,
    ) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"x must be [num_nodes, num_features], got {tuple(x.shape)}")
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            raise ValueError("edge_index must have shape [2, num_edges]")
        if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= x.size(0)):
            raise ValueError("edge_index contains node IDs outside x")
        h = self.input_projection(x)
        states = [h]
        for conv, norm in zip(self.convs, self.norms):
            h = norm(conv(h, edge_index, edge_weight=edge_weight))
            states.append(h)
        if self.jumping_knowledge:
            h = torch.cat(states, dim=-1)
        h = self.output_projection(h)
        return torch.nn.functional.dropout(h, p=self.dropout, training=self.training)
