"""Leakage-aware Bitcoin Alpha edge split and BUDDY sketch preparation.

The graph used for message passing and hash/sketch construction contains ONLY
training edges. Validation and test targets are never inserted into that graph.
Bitcoin Alpha has no supplied node attributes in the standard edge-list CSV, so
this module derives five degree-based node features from training edges only.
"""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import pandas as pd
import numpy as np
import torch


@dataclass
class BitcoinAlphaSplit:
    x: torch.Tensor
    train_edge_index: torch.Tensor
    train_edge_label_index: torch.Tensor
    train_y: torch.Tensor
    val_edge_label_index: torch.Tensor
    val_y: torch.Tensor
    test_edge_label_index: torch.Tensor
    test_y: torch.Tensor
    node_to_id: dict
    id_to_node: list
    num_nodes: int
    num_edges: int


def _find_column(columns, candidates, kind):
    lower_to_original = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    raise ValueError(
        f"Could not identify the {kind} column. Available columns: {list(columns)}. "
        f"Expected one of: {candidates}"
    )


def _degree_features(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    src, dst = edge_index
    out_degree = torch.bincount(src, minlength=num_nodes).float()
    in_degree = torch.bincount(dst, minlength=num_nodes).float()
    # All features are computed from the training graph only.
    return torch.stack(
        [in_degree, out_degree, in_degree + out_degree,
         torch.log1p(in_degree), torch.log1p(out_degree)], dim=1
    )


def load_bitcoin_alpha_csv(
    csv_path,
    seed: int = 1,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    source_column: Optional[str] = None,
    target_column: Optional[str] = None,
    rating_column: Optional[str] = None,
) -> BitcoinAlphaSplit:
    """Load and randomly split directed signed edges.

    The source/target orientation is preserved. Split ratios must sum to 1.
    The returned train_edge_index is the ONLY graph passed to DUNE or hashing.
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1")
    if min(train_ratio, val_ratio, test_ratio) < 0 or train_ratio <= 0:
        raise ValueError("Ratios must be nonnegative and train_ratio must be positive")

    frame = pd.read_csv(Path(csv_path))
    src_col = source_column or _find_column(
        frame.columns, ["source", "src", "source_node", "node1", "from"], "source"
    )
    dst_col = target_column or _find_column(
        frame.columns, ["target", "dst", "target_node", "node2", "to"], "target"
    )
    rating_col = rating_column or _find_column(
        frame.columns, ["rating", "weight", "sign", "label"], "rating"
    )

    frame = frame[[src_col, dst_col, rating_col]].dropna().copy()
    if frame.empty:
        raise ValueError("Bitcoin Alpha CSV contains no usable edges")
    frame[rating_col] = pd.to_numeric(frame[rating_col], errors="raise")

    nodes = pd.Index(pd.unique(pd.concat([frame[src_col], frame[dst_col]], ignore_index=True)))
    node_to_id = {node: idx for idx, node in enumerate(nodes.tolist())}
    src = frame[src_col].map(node_to_id).to_numpy()
    dst = frame[dst_col].map(node_to_id).to_numpy()
    edge_index_all = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    ratings = torch.tensor(frame[rating_col].to_numpy(), dtype=torch.float32)

    n_edges = edge_index_all.size(1)
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(n_edges, generator=generator)
    n_train = int(n_edges * train_ratio)
    n_val = int(n_edges * val_ratio)
    train_ids = permutation[:n_train]
    val_ids = permutation[n_train:n_train + n_val]
    test_ids = permutation[n_train + n_val:]

    train_edges = edge_index_all[:, train_ids].contiguous()
    val_edges = edge_index_all[:, val_ids].contiguous()
    test_edges = edge_index_all[:, test_ids].contiguous()
    num_nodes = len(nodes)

    # Crucial: node features derive from training edges, not the full graph.
    x = _degree_features(train_edges, num_nodes)

    return BitcoinAlphaSplit(
        x=x,
        train_edge_index=train_edges,
        train_edge_label_index=train_edges.clone(),
        train_y=ratings[train_ids],
        val_edge_label_index=val_edges,
        val_y=ratings[val_ids],
        test_edge_label_index=test_edges,
        test_y=ratings[test_ids],
        node_to_id=node_to_id,
        id_to_node=nodes.tolist(),
        num_nodes=num_nodes,
        num_edges=n_edges,
    )


def build_buddy_structural_features(
    split: BitcoinAlphaSplit,
    max_hash_hops: int = 2,
    minhash_num_perm: int = 128,
    hll_p: int = 8,
    use_zero_one: bool = True,
    floor_sf: bool = True,
    batch_size: int = 100_000,
):
    """Build BUDDY's structural sketches using training graph only.

    Returns a dict with `train`, `val`, and `test` structural feature tensors.
    Requires datasketch and the repository's BUDDY.hashing implementation.
    """
    if max_hash_hops not in (1, 2, 3):
        raise ValueError("max_hash_hops must be 1, 2, or 3")
    from BUDDY.hashing import ElphHashes

    args = SimpleNamespace(
        max_hash_hops=max_hash_hops,
        floor_sf=floor_sf,
        minhash_num_perm=minhash_num_perm,
        hll_p=hll_p,
        use_zero_one=use_zero_one,
    )
    hasher = ElphHashes(args)
    hash_table, cards = hasher.build_hash_tables(
        split.num_nodes, split.train_edge_index
    )

    def features(edge_index):
        links = edge_index.t().contiguous()
        if links.numel() == 0:
            return torch.empty((0, max_hash_hops * (max_hash_hops + 2)))
        return hasher.get_subgraph_features(
            links, hash_table, cards, batch_size=batch_size
        )

    return {
        "train": features(split.train_edge_label_index),
        "val": features(split.val_edge_label_index),
        "test": features(split.test_edge_label_index),
    }
