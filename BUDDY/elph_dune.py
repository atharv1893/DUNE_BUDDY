"""Integrated DUNE + BUDDY link-prediction model (signed-aware, multi-head)."""

import torch
from torch import nn

from .buddy import BUDDY
from DUNE.dune_encoder import DUNENodeEncoder


class DUNEBUDDY(nn.Module):
    """
    DUNE node encoder(s) -> BUDDY edge model.

    dune_signed:
        'none'        one DUNE encoder on the whole context graph (original behaviour)
        'pos_neg'     separate encoders on the positive-rating and negative-rating context graphs
        'all_pos_neg' three encoders (all, positive, negative); outputs are fused linearly
    Optional regularised node-ID embedding branch (args.id_embedding_dim > 0).
    forward() returns {"binary": [B]}; optionally includes
    "node_embeddings": [N, hidden] when expose_node_embeddings is True.
    """

    def __init__(
        self,
        args,
        num_node_features: int,
        num_dune_layers: int = 2,
        dune_dropout: float = 0.0,
        taylor_terms: int = 8,
        buddy_num_features: int = None,
        node_embedding=None,
        dune_signed: str = "none",
        dune_jk: bool = False,
        num_nodes: int = None,
    ):
        super().__init__()

        if not bool(getattr(args, 'use_dune_embedding', False)):
            raise ValueError(
                'Set args.use_dune_embedding=True before constructing DUNEBUDDY'
            )
        if dune_signed not in ("none", "pos_neg", "all_pos_neg"):
            raise ValueError("dune_signed must be none, pos_neg or all_pos_neg")
        self.dune_signed = dune_signed
        hidden = args.hidden_channels
        self.expose_node_embeddings = bool(
            getattr(args, 'use_clar', False) or getattr(args, 'expose_node_embeddings', False)
        )

        def make_encoder():
            return DUNENodeEncoder(
                in_channels=num_node_features,
                hidden_channels=hidden,
                num_layers=num_dune_layers,
                dropout=dune_dropout,
                taylor_terms=taylor_terms,
                jumping_knowledge=dune_jk,
                edge_gcn=bool(getattr(args, 'edge_gcn', False)),
                edge_attr_dim=2,
            )

        names = {"none": ["all"], "pos_neg": ["pos", "neg"],
                 "all_pos_neg": ["all", "pos", "neg"]}[dune_signed]
        self.channel_names = names
        self.dune_encoders = nn.ModuleDict({n: make_encoder() for n in names})
        self.signed_channel_gating = (
            dune_signed == "pos_neg"
            and bool(getattr(args, "signed_channel_gating", False))
        )
        if self.signed_channel_gating:
            self.pos_proj = nn.Linear(hidden, hidden)
            self.neg_proj = nn.Linear(hidden, hidden)
            self.channel_gate_net = nn.Sequential(
                nn.Linear(hidden * 2, hidden // 2),
                nn.GELU(),
                nn.Linear(hidden // 2, 2),
            )
        elif len(names) > 1:
            self.channel_fuse = nn.Linear(hidden * len(names), hidden)
            self.channel_norms = nn.ModuleList([
                nn.LayerNorm(hidden) for _ in names
            ])

        self.artificial_nodes = bool(getattr(args, 'artificial_nodes', False))
        if self.artificial_nodes:
            self.artificial_encoder = DUNENodeEncoder(
                in_channels=num_node_features,
                hidden_channels=hidden,
                num_layers=num_dune_layers,
                dropout=dune_dropout,
                taylor_terms=taylor_terms,
                jumping_knowledge=dune_jk,
                edge_gcn=bool(getattr(args, 'edge_gcn', False)),
                edge_attr_dim=2,
            )
            self.artificial_fuse = nn.Linear(hidden * 2, hidden)

        self.id_embedding_dim = int(getattr(args, 'id_embedding_dim', 0))
        if self.id_embedding_dim > 0:
            if num_nodes is None:
                raise ValueError("num_nodes is required for the node-ID embedding")
            self.id_embedding = nn.Embedding(num_nodes, self.id_embedding_dim)
            nn.init.normal_(self.id_embedding.weight, std=0.1)
            self.id_emb_dropout = float(getattr(args, 'id_emb_dropout', 0.3))

        if buddy_num_features is None:
            buddy_num_features = num_node_features

        self.buddy = BUDDY(
            args,
            num_features=buddy_num_features,
            node_embedding=node_embedding
        )

    def encode_nodes(
        self, x, edge_index, pos_edge_index=None, neg_edge_index=None,
        all_edge_weight=None, pos_edge_weight=None, neg_edge_weight=None,
        all_edge_attr=None, pos_edge_attr=None, neg_edge_attr=None,
    ):
        graphs = {
            "all": (edge_index, all_edge_weight, all_edge_attr),
            "pos": (pos_edge_index, pos_edge_weight, pos_edge_attr),
            "neg": (neg_edge_index, neg_edge_weight, neg_edge_attr),
        }
        outs = []
        for name in self.channel_names:
            g, edge_weight, edge_attr = graphs[name]
            if g is None:
                raise ValueError(f"'{name}' edge index is required for dune_signed={self.dune_signed}")
            outs.append(self.dune_encoders[name](x, g, edge_weight=edge_weight, edge_attr=edge_attr))
        if len(outs) == 1:
            node_embeddings = outs[0]
        elif self.signed_channel_gating:
            h_pos = self.pos_proj(outs[0])
            h_neg = self.neg_proj(outs[1])
            gates = torch.softmax(
                self.channel_gate_net(torch.cat([h_pos, h_neg], dim=-1)), dim=-1
            )
            node_embeddings = gates[:, 0:1] * h_pos + gates[:, 1:2] * h_neg
        else:
            normalized = [
                norm(out) for norm, out in zip(self.channel_norms, outs)
            ]
            node_embeddings = self.channel_fuse(torch.cat(normalized, dim=-1))

        if self.artificial_nodes:
            num_nodes = x.size(0)
            if all_edge_attr is None:
                raise ValueError("all_edge_attr is required for artificial nodes")
            edge_attr = all_edge_attr
            if all_edge_weight is None:
                all_edge_weight = torch.ones(
                    edge_index.size(1), dtype=x.dtype, device=x.device
                )
            artificial = torch.zeros((edge_index.size(1), x.size(1)), dtype=x.dtype, device=x.device)
            feature_count = min(2, x.size(1), edge_attr.size(1))
            if feature_count:
                artificial[:, :feature_count] = edge_attr[:, :feature_count]
            expanded_x = torch.cat([x, artificial], dim=0)
            artificial_ids = torch.arange(num_nodes, num_nodes + edge_index.size(1), device=x.device)
            expanded_edge_index = torch.cat([
                torch.stack([edge_index[0], artificial_ids]),
                torch.stack([artificial_ids, edge_index[1]]),
            ], dim=1)
            expanded_edge_weight = torch.cat([all_edge_weight, all_edge_weight], dim=0)
            expanded_edge_attr = torch.cat([all_edge_attr, all_edge_attr], dim=0)
            artificial_embeddings = self.artificial_encoder(
                expanded_x,
                expanded_edge_index,
                edge_weight=expanded_edge_weight,
                edge_attr=expanded_edge_attr if self.artificial_encoder.edge_gcn_enabled else None,
            )
            node_embeddings = self.artificial_fuse(torch.cat([
                node_embeddings, artificial_embeddings[:num_nodes]
            ], dim=-1))
        return node_embeddings

    def forward(
        self, x, edge_index, edge_label_index, sf,
        node_features=None, src_degree=None, dst_degree=None,
        RA=None, emb=None, pos_edge_index=None, neg_edge_index=None,
        all_edge_weight=None, pos_edge_weight=None, neg_edge_weight=None,
        all_edge_attr=None, pos_edge_attr=None, neg_edge_attr=None,
    ):
        if edge_label_index.dim() != 2 or edge_label_index.size(0) != 2:
            raise ValueError(
                'edge_label_index must have shape [2, num_candidate_links]'
            )
        if edge_label_index.numel() and (
            edge_label_index.min() < 0 or edge_label_index.max() >= x.size(0)
        ):
            raise ValueError("edge_label_index contains node IDs outside x")

        node_embeddings = self.encode_nodes(
            x, edge_index, pos_edge_index, neg_edge_index,
            all_edge_weight, pos_edge_weight, neg_edge_weight,
            all_edge_attr, pos_edge_attr, neg_edge_attr,
        )
        pair_embeddings = node_embeddings[edge_label_index.t()]

        if node_features is None and self.buddy.use_feature:
            node_features = x[edge_label_index.t()]

        id_emb = None
        if self.id_embedding_dim > 0:
            id_emb = self.id_embedding(edge_label_index.t())            # [B, 2, d]
            id_emb = nn.functional.dropout(id_emb, p=self.id_emb_dropout, training=self.training)

        out = self.buddy(
            sf=sf,
            node_features=node_features,
            src_degree=src_degree,
            dst_degree=dst_degree,
            RA=RA,
            emb=emb,
            dune_emb=pair_embeddings,
            id_emb=id_emb,
        )
        if self.expose_node_embeddings:
            out["node_embeddings"] = node_embeddings
        return out


# Backward-compatible alias for existing scripts; the architecture is DUNE + BUDDY.
ELPHDUNE = DUNEBUDDY