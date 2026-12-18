import torch


def normalize_edge(edge_index, num_nodes):
    """Symmetric-normalize edge weights by source and destination degree."""
    if edge_index.numel() == 0:
        return torch.empty(0, dtype=torch.float32, device=edge_index.device)
    row, col = edge_index
    edge_weight = torch.ones_like(row, dtype=torch.float32)
    deg = torch.zeros(num_nodes, dtype=torch.float32, device=row.device)
    deg.index_add_(0, row, edge_weight)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt.masked_fill_(deg_inv_sqrt == float("inf"), 0)
    return deg_inv_sqrt[row] * edge_weight * deg_inv_sqrt[col]


def sample_complement(edge_index, num_nodes, s=4, seed=None, max_attempts=20):
    """Sparse complement sampling, excluding both directions of observed unordered pairs."""
    if num_nodes < 2:
        raise ValueError("CLAR complement sampling requires at least two nodes")
    if s < 1:
        raise ValueError("CLAR S must be >= 1")

    device = edge_index.device
    observed = set()
    for u, v in edge_index.t().cpu().tolist():
        u, v = int(u), int(v)
        if u != v:
            observed.add((min(u, v), max(u, v)))

    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed if seed is not None else 0))
    target = s * edge_index.size(1)
    candidates = []
    attempts = 0
    while len(candidates) < target and attempts < target * max_attempts:
        u = int(torch.randint(num_nodes, (1,), generator=generator, device=device).item())
        v = int(torch.randint(num_nodes, (1,), generator=generator, device=device).item())
        attempts += 1
        if u == v or (min(u, v), max(u, v)) in observed:
            continue
        candidates.append((u, v))

    if len(candidates) != target:
        raise RuntimeError("Could not sample enough CLAR complement edges")
    complement = torch.tensor(candidates, dtype=torch.long, device=device).t().contiguous()
    # Keep a directed representation and include both directions, like the official
    # forward/reverse complement sampling.
    return torch.cat([complement, complement.flip(0)], dim=1)


def lap_loss(x, indices, values):
    if indices.numel() == 0:
        return x.new_tensor(0.0)
    head_x = x[indices[0]]
    tail_x = x[indices[1]]
    loss = ((head_x - tail_x).norm(dim=1, p=2) * values).mean()
    return loss * loss * indices.size(1)


def clar_regularization(
    x, edge_index, num_nodes, s=4, pos=0.01, neg=0.01, seed=None,
    pos_edge_index=None,
):
    positive_edges = edge_index if pos_edge_index is None else pos_edge_index
    pos_loss = lap_loss(
        x, positive_edges, normalize_edge(positive_edges, num_nodes)
    ).clamp(0.0, 1.0)
    complement = sample_complement(edge_index, num_nodes, s=s, seed=seed)
    neg_loss = lap_loss(x, complement, normalize_edge(complement, num_nodes)).clamp(0.0, 1.0)
    return neg * neg_loss + pos * pos_loss, pos_loss, neg_loss
