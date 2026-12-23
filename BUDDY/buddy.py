"""
The ELPH model
"""

from time import time
import logging

import torch
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv.gcn_conv import gcn_norm
from torch_geometric.utils import add_self_loops

from .gnn import SIGN, SIGNEmbedding
from .hashing import ElphHashes

logger = logging.getLogger(__name__)
logger.setLevel(logging.WARN)


class ModalityGatedFusion(torch.nn.Module):
    def __init__(self, mod_dims, hidden_dim, dropout=0.2):
        super().__init__()
        self.projs = torch.nn.ModuleList([
            torch.nn.Sequential(
                Linear(dim, hidden_dim),
                torch.nn.LayerNorm(hidden_dim),
                torch.nn.GELU(),
            )
            for dim in mod_dims
        ])
        self.gate = Linear(hidden_dim * len(mod_dims), len(mod_dims))
        self.out = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            Linear(hidden_dim, hidden_dim // 2),
            torch.nn.GELU(),
        )

    def forward(self, modalities):
        projected = [proj(modality) for proj, modality in zip(self.projs, modalities)]
        concat = torch.cat(projected, dim=-1)
        weights = torch.softmax(self.gate(concat), dim=-1)
        fused = sum(
            weights[:, i:i + 1] * projected[i]
            for i in range(len(projected))
        )
        return self.out(fused)


class LinkPredictor(torch.nn.Module):
    def __init__(self, args, use_embedding=False):
        super(LinkPredictor, self).__init__()
        self.use_embedding = use_embedding
        self.use_feature = args.use_feature
        self.feature_dropout = args.feature_dropout
        self.label_dropout = args.label_dropout
        self.dim = args.max_hash_hops * (args.max_hash_hops + 2)
        self.label_lin_layer = Linear(self.dim, self.dim)
        if args.use_feature:
            self.bn_feats = torch.nn.BatchNorm1d(args.hidden_channels)
        if self.use_embedding:
            self.bn_embs = torch.nn.BatchNorm1d(args.hidden_channels)
        self.bn_labels = torch.nn.BatchNorm1d(self.dim)
        if args.use_feature:
            self.lin_feat = Linear(args.hidden_channels,
                                   args.hidden_channels)
            self.lin_out = Linear(args.hidden_channels, args.hidden_channels)
        out_channels = self.dim + args.hidden_channels if self.use_feature else self.dim
        if self.use_embedding:
            self.lin_emb = Linear(args.hidden_channels,
                                  args.hidden_channels)
            self.lin_emb_out = Linear(args.hidden_channels, args.hidden_channels)
            out_channels += args.hidden_channels
        self.lin = Linear(out_channels, 1)

    def feature_forward(self, x):
        """
        small neural network applied edgewise to hadamard product of node features
        @param x: node features torch tensor [batch_size, 2, hidden_dim]
        @return: torch tensor [batch_size, hidden_dim]
        """
        x = x[:, 0, :] * x[:, 1, :]
        # mlp at the end
        x = self.lin_out(x)
        x = self.bn_feats(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)
        return x

    def embedding_forward(self, x):
        x = self.lin_emb(x)
        x = x[:, 0, :] * x[:, 1, :]
        # mlp at the end
        x = self.lin_emb_out(x)
        x = self.bn_embs(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)

        return x

    def forward(self, sf, node_features, emb=None):
        sf = self.label_lin_layer(sf)
        sf = self.bn_labels(sf)
        sf = F.relu(sf)
        x = F.dropout(sf, p=self.label_dropout, training=self.training)
        # process node features
        if self.use_feature:
            node_features = self.feature_forward(node_features)
            x = torch.cat([x, node_features.to(torch.float)], 1)
        if emb is not None:
            node_embedding = self.embedding_forward(emb)
            x = torch.cat([x, node_embedding.to(torch.float)], 1)
        x = self.lin(x)
        return x

    def print_params(self):
        print(f'model bias: {self.lin.bias.item():.3f}')
        print('model weights')
        for idx, elem in enumerate(self.lin.weight.squeeze()):
            if idx < self.dim:
                print(f'{self.idx_to_dst[idx % self.emb_dim]}: {elem.item():.3f}')
            else:
                print(f'feature {idx - self.dim}: {elem.item():.3f}')


class ELPH(torch.nn.Module):
    """
    propagating hashes, features and degrees with message passing
    """

    def __init__(self, args, num_features, node_embedding=None):
        super(ELPH, self).__init__()
        # hashing things
        self.elph_hashes = ElphHashes(args)
        self.init_hashes = None
        self.init_hll = None
        self.num_perm = args.minhash_num_perm
        self.hll_size = 1 << args.hll_p
        # gnn things
        self.use_feature = args.use_feature
        self.feature_prop = args.feature_prop  # None, residual, cat
        self.node_embedding = node_embedding
        self.propagate_embeddings = args.propagate_embeddings
        self.sign_k = args.sign_k
        self.label_dropout = args.label_dropout
        self.feature_dropout = args.feature_dropout
        self.num_layers = args.max_hash_hops
        self.dim = args.max_hash_hops * (args.max_hash_hops + 2)
        # construct the nodewise NN components
        self._convolution_builder(num_features, args.hidden_channels,
                                  args)  # build the convolutions for features and embs
        # construct the edgewise NN components
        self.predictor = LinkPredictor(args, node_embedding is not None)
        if self.sign_k != 0 and self.propagate_embeddings:
            # only used for the ddi where nodes have no features and transductive node embeddings are needed
            self.sign_embedding = SIGNEmbedding(args.hidden_channels, args.hidden_channels, args.hidden_channels,
                                                args.sign_k, args.sign_dropout)

    def _convolution_builder(self, num_features, hidden_channels, args):
        self.convs = torch.nn.ModuleList()
        if args.feature_prop in {'residual', 'cat'}:  # use a linear encoder
            self.feature_encoder = Linear(num_features, hidden_channels)
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels))
        else:
            self.convs.append(
                GCNConv(num_features, hidden_channels))
        for _ in range(self.num_layers - 1):
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels))
        if self.node_embedding is not None:
            self.emb_convs = torch.nn.ModuleList()
            for _ in range(self.num_layers):  # assuming the embedding has hidden_channels dims
                self.emb_convs.append(GCNConv(hidden_channels, hidden_channels))

    def propagate_embeddings_func(self, edge_index):
        num_nodes = self.node_embedding.num_embeddings
        gcn_edge_index, _ = gcn_norm(edge_index, num_nodes=num_nodes)
        return self.sign_embedding(self.node_embedding.weight, gcn_edge_index, num_nodes)

    def feature_conv(self, x, edge_index, k):
        if not self.use_feature:
            return None
        out = self.convs[k - 1](x, edge_index)
        out = F.dropout(out, p=self.feature_dropout, training=self.training)
        if self.feature_prop == 'residual':
            out = x + out
        return out

    def embedding_conv(self, x, edge_index, k):
        if x is None:
            return x
        out = self.emb_convs[k - 1](x, edge_index)
        out = F.dropout(out, p=self.feature_dropout, training=self.training)
        if self.feature_prop == 'residual':
            out = x + out
        return out

    def _encode_features(self, x):
        if self.use_feature:
            x = self.feature_encoder(x)
            x = F.dropout(x, p=self.feature_dropout, training=self.training)
        else:
            x = None

        return x

    def forward(self, x, edge_index):
        """
        @param x: raw node features tensor [n_nodes, n_features]
        @param adj_t: edge index tensor [2, num_links]
        @return:
        """
        hash_edge_index, _ = add_self_loops(edge_index, num_nodes=x.size(0))  # unnormalised, but with self-loops
        # if this is the first call then initialise the minhashes and hlls - these need to be the same for every model call
        num_nodes, num_features = x.shape
        if self.init_hashes is None:
            self.init_hashes = self.elph_hashes.initialise_minhash(num_nodes).to(x.device)
        if self.init_hll is None:
            self.init_hll = self.elph_hashes.initialise_hll(num_nodes).to(x.device)
        # initialise data tensors for storing k-hop hashes
        cards = torch.zeros((num_nodes, self.num_layers), device=edge_index.device)
        node_hashings_table = {}
        for k in range(self.num_layers + 1):
            logger.info(f"Calculating hop {k} hashes")
            node_hashings_table[k] = {
                'hll': torch.zeros((num_nodes, self.hll_size), dtype=torch.int8, device=edge_index.device),
                'minhash': torch.zeros((num_nodes, self.num_perm), dtype=torch.int64, device=edge_index.device)}
            start = time()
            if k == 0:
                node_hashings_table[k]['minhash'] = self.init_hashes
                node_hashings_table[k]['hll'] = self.init_hll
                if self.feature_prop in {'residual', 'cat'}:  # need to get features to the hidden dim
                    x = self._encode_features(x)

            else:
                node_hashings_table[k]['hll'] = self.elph_hashes.hll_prop(node_hashings_table[k - 1]['hll'],
                                                                          hash_edge_index)
                node_hashings_table[k]['minhash'] = self.elph_hashes.minhash_prop(node_hashings_table[k - 1]['minhash'],
                                                                                  hash_edge_index)
                cards[:, k - 1] = self.elph_hashes.hll_count(node_hashings_table[k]['hll'])
                x = self.feature_conv(x, edge_index, k)

            logger.info(f'{k} hop hash generation ran in {time() - start} s')

        return x, node_hashings_table, cards


class BUDDY(torch.nn.Module):
    """
    Scalable version of ElPH that uses precomputation of subgraph features and SIGN style propagation
    of node features
    """

    def __init__(self, args, num_features=None, node_embedding=None):
        super(BUDDY, self).__init__()

        self.use_feature = args.use_feature
        self.label_dropout = args.label_dropout
        self.feature_dropout = args.feature_dropout
        self.node_embedding = node_embedding
        self.propagate_embeddings = args.propagate_embeddings
        # Optional DUNE node-embedding branch. Kept opt-in to preserve vanilla BUDDY.
        self.use_dune_embedding = bool(getattr(args, 'use_dune_embedding', False))
        # using both unormalised and degree normalised counts as features, hence * 2
        self.append_normalised = args.add_normed_features
        ra_counter = 1 if args.use_RA else 0
        # One block of hops*(hops+2) sketch features per structural set (directional / signed).
        self.num_structural_sets = int(getattr(args, 'num_structural_sets', 1))
        num_labelling_features = (
            args.max_hash_hops * (args.max_hash_hops + 2) * self.num_structural_sets
        )
        self.directional_raw = bool(getattr(args, 'directional_raw_features', False))
        self.num_classes = int(getattr(args, 'num_classes', 0))
        self.cls_head_type = getattr(args, 'cls_head', 'softmax')  # 'softmax' | 'ordinal'
        self.id_embedding_dim = int(getattr(args, 'id_embedding_dim', 0))
        self.dim = num_labelling_features * 2 if self.append_normalised else num_labelling_features
        self.use_RA = args.use_RA
        self.sign_k = args.sign_k
        if self.sign_k != 0:
            if self.propagate_embeddings:
                # this is only used for the ddi dataset where nodes have no features and transductive node embeddings are needed
                self.sign_embedding = SIGNEmbedding(args.hidden_channels, args.hidden_channels, args.hidden_channels,
                                                    args.sign_k, args.sign_dropout)
            else:
                self.sign = SIGN(num_features, args.hidden_channels, args.hidden_channels, args.sign_k,
                                 args.sign_dropout)
        self.label_lin_layer = Linear(self.dim, self.dim)
        if args.use_feature:
            self.bn_feats = torch.nn.BatchNorm1d(args.hidden_channels)
        if self.node_embedding is not None:
            self.bn_embs = torch.nn.BatchNorm1d(args.hidden_channels)
        if self.use_dune_embedding:
            self.bn_dune = torch.nn.BatchNorm1d(args.hidden_channels)
            # Ordered source/destination representation plus interaction. Unlike a
            # Hadamard product alone, this preserves edge direction.
            self.lin_dune = Linear(4 * args.hidden_channels, args.hidden_channels)
            self.lin_dune_out = Linear(args.hidden_channels, args.hidden_channels)
        self.bn_labels = torch.nn.BatchNorm1d(self.dim)
        self.bn_RA = torch.nn.BatchNorm1d(1)

        if args.use_feature:
            self.lin_feat = Linear(num_features,
                                   args.hidden_channels)
            # Directional raw features [x_s, x_t, x_s - x_t, x_s * x_t] keep source/destination
            # roles; the plain Hadamard product is symmetric under swapping them.
            raw_mult = 4 if self.directional_raw else 1
            self.lin_out = Linear(raw_mult * args.hidden_channels, args.hidden_channels)
        hidden_channels = self.dim + args.hidden_channels if self.use_feature else self.dim
        if self.node_embedding is not None:
            self.lin_emb = Linear(self.node_embedding.embedding_dim,
                                  args.hidden_channels)
            self.lin_emb_out = Linear(args.hidden_channels, args.hidden_channels)
            hidden_channels += args.hidden_channels
        if self.use_dune_embedding:
            hidden_channels += args.hidden_channels
        if self.id_embedding_dim > 0:
            # Regularised transductive node-ID branch (helps nodes with no context edges).
            self.lin_id = Linear(3 * self.id_embedding_dim, args.hidden_channels)
            self.bn_id = torch.nn.BatchNorm1d(args.hidden_channels)
            hidden_channels += args.hidden_channels

        fused_in = hidden_channels + ra_counter
        self.modality_gated_fusion = bool(getattr(args, "modality_gated_fusion", False))
        if self.modality_gated_fusion:
            mod_dims = [self.dim]
            if args.use_feature:
                mod_dims.append(args.hidden_channels)
            if self.node_embedding is not None:
                mod_dims.append(args.hidden_channels)
            if self.use_dune_embedding:
                mod_dims.append(args.hidden_channels)
            if self.id_embedding_dim > 0:
                mod_dims.append(args.hidden_channels)
            if self.use_RA:
                mod_dims.append(1)
            h = args.hidden_channels
            self.modality_fusion = ModalityGatedFusion(
                mod_dims, h, float(getattr(args, "fusion_dropout", 0.2))
            )
            head_in = h // 2
        elif getattr(args, 'fusion', 'linear') == 'mlp':
            # Nonlinear fusion so sketches, node features and DUNE pair embeddings can interact.
            h = args.hidden_channels
            self.fusion = torch.nn.Sequential(
                Linear(fused_in, h),
                torch.nn.LayerNorm(h),
                torch.nn.GELU(),
                torch.nn.Dropout(float(getattr(args, 'fusion_dropout', 0.2))),
                Linear(h, h // 2),
                torch.nn.GELU(),
            )
            head_in = h // 2
        else:
            self.fusion = None
            head_in = fused_in

        self.binary_lin = Linear(head_in, 1)

    def propagate_embeddings_func(self, edge_index):
        num_nodes = self.node_embedding.num_embeddings
        gcn_edge_index, _ = gcn_norm(edge_index, num_nodes=num_nodes)
        return self.sign_embedding(self.node_embedding.weight, gcn_edge_index, num_nodes)

    def _append_degree_normalised(self, x, src_degree, dst_degree):
        """
        Create a set of features that have the spirit of a cosine similarity x.y / ||x||.||y||. Some nodes (particularly negative samples)
        have zero degree
        because part of the graph is held back as train / val supervision edges and so divide by zero needs to be handled.
        Note that we always divide by the src and dst node's degrees for every node in ¬the subgraph
        @param x: unormalised features - equivalent to x.y
        @param src_degree: equivalent to sum_i x_i^2 as x_i in (0,1)
        @param dst_degree: equivalent to sum_i y_i^2 as y_i in (0,1)
        @return:
        """
        # this doesn't quite work with edge weights as instead of degree, the sum_i w_i^2 is needed,
        # but it probably doesn't matter
        normaliser = torch.sqrt(src_degree * dst_degree)
        normed_x = torch.divide(x, normaliser.unsqueeze(dim=1))
        normed_x = torch.nan_to_num(normed_x, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.cat([x, normed_x], dim=1)

    def feature_forward(self, x):
        """
        small neural network applied edgewise to hadamard product of node features
        @param x: node features torch tensor [batch_size, 2, hidden_dim]
        @return: torch tensor [batch_size, hidden_dim]
        """
        if self.sign_k != 0:
            x = self.sign(x)
        else:
            x = self.lin_feat(x)
        s, t = x[:, 0, :], x[:, 1, :]
        if self.directional_raw:
            x = torch.cat([s, t, s - t, s * t], dim=-1)
        else:
            x = s * t
        # mlp at the end
        x = self.lin_out(x)
        x = self.bn_feats(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)
        return x

    def id_forward(self, id_emb):
        """id_emb: [batch, 2, id_dim] -> ordered-pair representation [batch, hidden]."""
        s, t = id_emb[:, 0, :], id_emb[:, 1, :]
        x = self.lin_id(torch.cat([s, t, s * t], dim=-1))
        x = self.bn_id(x)
        x = F.relu(x)
        return F.dropout(x, p=self.feature_dropout, training=self.training)

    def embedding_forward(self, x):
        x = self.lin_emb(x)
        x = x[:, 0, :] * x[:, 1, :]
        # mlp at the end
        x = self.lin_emb_out(x)
        x = self.bn_embs(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.feature_dropout, training=self.training)

        return x

    def forward(self, sf, node_features=None, src_degree=None, dst_degree=None, RA=None, emb=None, dune_emb=None,
                id_emb=None):
        """
        forward pass for one batch of edges
        @param sf: subgraph features [batch_size, num_hops*(num_hops+2)]
        @param node_features: raw node features [batch_size, 2, num_features]
        @param src_degree: degree of source nodes in batch
        @param dst_degree:
        @param RA:
        @param emb:
        @return:
        """
        if self.append_normalised:
            sf = self._append_degree_normalised(sf, src_degree, dst_degree)
        x = self.label_lin_layer(sf)
        x = self.bn_labels(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.label_dropout, training=self.training)
        modalities = [x]
        if self.use_feature:
            if node_features is None:
                raise ValueError('node_features is required when args.use_feature=True')
            node_features = self.feature_forward(node_features)
            if self.modality_gated_fusion:
                modalities.append(node_features.to(torch.float))
            else:
                x = torch.cat([x, node_features.to(torch.float)], 1)
        if self.node_embedding is not None:
            node_embedding = self.embedding_forward(emb)
            if self.modality_gated_fusion:
                modalities.append(node_embedding.to(torch.float))
            else:
                x = torch.cat([x, node_embedding.to(torch.float)], 1)
        if self.use_dune_embedding:
            if dune_emb is None:
                raise ValueError('dune_emb is required when args.use_dune_embedding=True')
            if dune_emb.dim() != 3 or dune_emb.size(1) != 2:
                raise ValueError('dune_emb must have shape [batch_size, 2, hidden_channels]')
            src_dune = dune_emb[:, 0, :]
            dst_dune = dune_emb[:, 1, :]
            ordered_pair = torch.cat(
                [src_dune, dst_dune, src_dune - dst_dune, src_dune * dst_dune],
                dim=-1,
            )
            dune_features = self.lin_dune(ordered_pair)
            dune_features = self.lin_dune_out(dune_features)
            dune_features = self.bn_dune(dune_features)
            dune_features = F.relu(dune_features)
            dune_features = F.dropout(dune_features, p=self.feature_dropout, training=self.training)
            if self.modality_gated_fusion:
                modalities.append(dune_features.to(torch.float))
            else:
                x = torch.cat([x, dune_features.to(torch.float)], dim=1)
        if self.id_embedding_dim > 0:
            if id_emb is None:
                raise ValueError('id_emb is required when args.id_embedding_dim > 0')
            id_features = self.id_forward(id_emb).to(torch.float)
            if self.modality_gated_fusion:
                modalities.append(id_features)
            else:
                x = torch.cat([x, id_features], dim=1)
        if self.use_RA:
            RA = RA.unsqueeze(-1)
            RA = self.bn_RA(RA)
            if self.modality_gated_fusion:
                modalities.append(RA)
            else:
                x = torch.cat([x, RA], 1)
        h = self.modality_fusion(modalities) if self.modality_gated_fusion \
            else (self.fusion(x) if self.fusion is not None else x)
        return {"binary": self.binary_lin(h).view(-1)}

    def print_params(self):
        print(f'model bias: {self.binary_lin.bias.item():.3f}')
        print('model weights')
        for idx, elem in enumerate(self.binary_lin.weight.squeeze()):
            print(f'feature {idx}: {elem.item():.3f}')