import torch


def normalize_edge(edge_index, num_nodes):
    """Directed normalize edge weights by separate source-out and destination-in degrees."""
    if edge_index.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=edge_index.device)
    row, col = edge_index
    edge_weight = torch.ones_like(row, dtype=torch.float32)
    deg_out = torch.zeros(num_nodes, dtype=torch.float32, device=row.device)
    deg_in = torch.zeros(num_nodes, dtype=torch.float32, device=row.device)
    deg_out.index_add_(0, row, edge_weight)
    deg_in.index_add_(0, col, edge_weight)
    deg_out_inv_sqrt = deg_out.pow(-0.5)
    deg_in_inv_sqrt = deg_in.pow(-0.5)
    deg_out_inv_sqrt.masked_fill_(~torch.isfinite(deg_out_inv_sqrt), 0)
    deg_in_inv_sqrt.masked_fill_(~torch.isfinite(deg_in_inv_sqrt), 0)
    return deg_out_inv_sqrt[row] * edge_weight * deg_in_inv_sqrt[col]


def sample_complement(edge_index, num_nodes, s=4, seed=None, max_attempts=20):
    """Sparse complement sampling, excluding both directions of observed unordered pairs."""
    if edge_index.size(1) == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
    if num_nodes < 2:
        raise ValueError("CLAR complement sampling requires at least two nodes")
    if s < 1:
        raise ValueError("CLAR S must be >= 1")

    device = edge_index.device
    import numpy as np
    ei = edge_index.t().cpu().numpy()
    lo = np.minimum(ei[:, 0], ei[:, 1]).astype(np.int64)
    hi = np.maximum(ei[:, 0], ei[:, 1]).astype(np.int64)
    obs_keys = np.unique(lo[lo != hi] * np.int64(num_nodes) + hi[lo != hi])
    max_non_edges = num_nodes * (num_nodes - 1) // 2 - obs_keys.size
    target = min(int(s * edge_index.size(1)), int(max_non_edges))
    if target <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)
    rng = np.random.default_rng(seed if seed is not None else 0)
    collected = set()
    for _ in range(max(1, max_attempts)):
        needed = target - len(collected)
        if needed <= 0:
            break
        pairs = rng.integers(0, num_nodes, size=(needed * 4, 2), dtype=np.int64)
        valid = pairs[pairs[:, 0] != pairs[:, 1]]
        for u, v in valid:
            a, b = int(min(u, v)), int(max(u, v))
            key = np.int64(a * num_nodes + b)
            if np.searchsorted(obs_keys, key) < obs_keys.size and obs_keys[np.searchsorted(obs_keys, key)] == key:
                continue
            collected.add((a, b))
            if len(collected) >= target:
                break
    if len(collected) < target:
        raise RuntimeError("Could not sample enough CLAR complement edges")
    complement = torch.tensor(sorted(collected), dtype=torch.long, device=device).t().contiguous()
    # Keep a directed representation and include both directions, like the official
    # forward/reverse complement sampling.
    return torch.cat([complement, complement.flip(0)], dim=1)


def lap_loss(x, indices, values):
    if indices.numel() == 0:
        return x.new_tensor(0.0)
    head_x = x[indices[0]]
    tail_x = x[indices[1]]
    diff_sq = (head_x - tail_x).pow(2).sum(dim=1)
    return (diff_sq * values).sum() / values.sum().clamp_min(1e-8)


def clar_regularization(
    x, edge_index, num_nodes, s=4, pos=0.01, neg=0.01, seed=None,
    pos_edge_index=None,
):
    positive_edges = edge_index if pos_edge_index is None else pos_edge_index
    pos_loss = lap_loss(
        x, positive_edges, normalize_edge(positive_edges, num_nodes)
    )
    complement = sample_complement(edge_index, num_nodes, s=s, seed=seed)
    neg_loss = lap_loss(x, complement, normalize_edge(complement, num_nodes))
    # Keep repository CLAR sign convention: both terms are added.
    return neg * neg_loss + pos * pos_loss, pos_loss, neg_loss
