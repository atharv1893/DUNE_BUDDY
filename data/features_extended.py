import hashlib
import json
from pathlib import Path

import numpy as np
import torch


def _binary_csr(src, dst, num_nodes, device):
    import scipy.sparse as sp
    src_np = src.detach().cpu().numpy()
    dst_np = dst.detach().cpu().numpy()
    matrix = sp.coo_matrix(
        (np.ones(len(src_np), dtype=np.float64), (src_np, dst_np)),
        shape=(num_nodes, num_nodes),
    ).tocsr()
    matrix.sum_duplicates()
    matrix.setdiag(0)
    matrix.eliminate_zeros()
    matrix.data[:] = 1.0
    return matrix


def compute_signed_motifs_and_reciprocity(
    context_edges, context_y, query_edges, num_nodes, batch_size=10000
):
    if query_edges.size(1) == 0:
        return torch.empty((0, 14), dtype=torch.float32, device=query_edges.device)
    if context_edges.size(1) == 0:
        return torch.zeros((query_edges.size(1), 14), dtype=torch.float32,
                           device=query_edges.device)
    try:
        import scipy.sparse as sp
    except ImportError as exc:
        raise RuntimeError("scipy is required for signed motif features") from exc

    src, dst = context_edges
    mask = src != dst
    src, dst = src[mask], dst[mask]
    ratings = context_y[mask].float()
    pos_mask = ratings > 0
    P = _binary_csr(src[pos_mask], dst[pos_mask], num_nodes, src.device)
    N = _binary_csr(src[~pos_mask], dst[~pos_mask], num_nodes, src.device)
    P_T, N_T = P.T.tocsr(), N.T.tocsr()

    reciprocity = {}
    src_np, dst_np = src.cpu().numpy(), dst.cpu().numpy()
    ratings_np = ratings.cpu().numpy()
    for u, v, rating in zip(src_np, dst_np, ratings_np):
        reciprocity.setdefault((int(u), int(v)), []).append(float(rating))

    queries = query_edges.t().detach().cpu().numpy()
    out = np.zeros((len(queries), 14), dtype=np.float32)
    for start in range(0, len(queries), batch_size):
        chunk = queries[start:start + batch_size]
        u, v = chunk[:, 0], chunk[:, 1]
        forward_pairs = ((P, P), (P, N), (N, P), (N, N))
        for col, (left, right) in enumerate(forward_pairs):
            counts = []
            for u_i, v_i in chunk:
                counts.append(float(left[u_i].multiply(right[:, v_i].T).sum()))
            out[start:start + len(chunk), col] = counts
        reverse_pairs = ((P, P), (P, N), (N, P), (N, N))
        for col, (left, right) in enumerate(reverse_pairs, start=4):
            counts = []
            for u_i, v_i in chunk:
                counts.append(float(left[v_i].multiply(right[:, u_i].T).sum()))
            out[start:start + len(chunk), col] = counts
        shared = out[start:start + len(chunk), 0:4].sum(axis=1)
        out[start:start + len(chunk), 8] = shared
        out[start:start + len(chunk), 9] = (
            out[start:start + len(chunk), 0] + out[start:start + len(chunk), 3]
        ) / np.maximum(shared, 1.0)
        for i, (u_i, v_i) in enumerate(chunk):
            vals = reciprocity.get((int(v_i), int(u_i)), [])
            if vals:
                has_pos = any(value > 0 for value in vals)
                has_neg = any(value < 0 for value in vals)
                out[start + i, 10:14] = [
                    float(has_pos), float(has_neg), float(has_pos and has_neg),
                    float(sum(vals) / len(vals) / 10.0),
                ]
    return torch.as_tensor(out, dtype=torch.float32, device=query_edges.device)


def compute_signed_ra(
    context_edges, context_y, query_edges, num_nodes, batch_size=10000
):
    if query_edges.size(1) == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=query_edges.device)
    if context_edges.size(1) == 0:
        return torch.zeros((query_edges.size(1), 3), dtype=torch.float32,
                           device=query_edges.device)
    try:
        import scipy.sparse as sp
    except ImportError as exc:
        raise RuntimeError("scipy is required for signed RA features") from exc

    src, dst = context_edges
    mask = src != dst
    src, dst, ratings = src[mask], dst[mask], context_y[mask]
    pos_mask = ratings > 0
    P = _binary_csr(src[pos_mask], dst[pos_mask], num_nodes, src.device)
    N = _binary_csr(src[~pos_mask], dst[~pos_mask], num_nodes, src.device)
    degree = np.asarray(P.sum(axis=1).A1 + N.sum(axis=1).A1 +
                        P.sum(axis=0).A1 + N.sum(axis=0).A1)
    D_inv = sp.diags(1.0 / np.maximum(degree, 1.0), format="csr")
    P_ra = (P @ D_inv).tocsr().astype(np.float64)
    N_ra = (N @ D_inv).tocsr().astype(np.float64)

    queries = query_edges.t().detach().cpu().numpy()
    out = np.zeros((len(queries), 3), dtype=np.float32)
    for start in range(0, len(queries), batch_size):
        chunk = queries[start:start + batch_size]
        ra_pp = np.asarray([P_ra[u].multiply(P[:, v].T).sum() for u, v in chunk])
        ra_pn = np.asarray([P_ra[u].multiply(N[:, v].T).sum() for u, v in chunk])
        ra_np = np.asarray([N_ra[u].multiply(P[:, v].T).sum() for u, v in chunk])
        ra_nn = np.asarray([N_ra[u].multiply(N[:, v].T).sum() for u, v in chunk])
        pos_ra = ra_pp + ra_nn
        neg_ra = ra_pn + ra_np
        out[start:start + len(chunk), :] = np.stack(
            [pos_ra, neg_ra, pos_ra - neg_ra], axis=1
        )
    return torch.as_tensor(out, dtype=torch.float32, device=query_edges.device)


def prepare_contexts_cached(data, cfg, cache_dir="cache/contexts", dataset_tag="bitcoin_alpha",
                            seed=1, hash_batch_size=100000, extras_cfg=None):
    from data.bitcoin_alpha import prepare_contexts
    key_obj = {
        "dataset_tag": dataset_tag, "nodes": data.num_nodes, "edges": data.num_edges,
        "seed": seed, "crossfit": cfg["crossfit_folds"], "eval": cfg["eval_context"],
        "node_features": cfg["node_features"], "sets": tuple(cfg["structural_sets"]),
        "hops": cfg["max_hash_hops"], "perm": cfg["minhash_num_perm"],
        "hll": cfg["hll_p"], "zero": cfg["use_zero_one"], "floor": cfg["floor_sf"],
        "train_e": data.train_edges.size(1), "val_e": data.val_edges.size(1),
        "test_e": data.test_edges.size(1), "extras": extras_cfg,
    }
    key = hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode()).hexdigest()
    path = Path(cache_dir) / f"{key}.pt"
    objects = list(data.folds) + list(data.eval_contexts)
    if path.exists():
        try:
            cache = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            cache = torch.load(path, map_location="cpu")
        if isinstance(cache, list) and len(cache) == len(objects):
            for obj, values in zip(objects, cache):
                for name, value in values.items():
                    setattr(obj, name, value)
            return True
    prepare_contexts(data, cfg, hash_batch_size)
    if extras_cfg:
        include_all = bool(extras_cfg.get("include_all", False))
        if extras_cfg.get("motifs") or extras_cfg.get("ra"):
            for fold in data.folds:
                if extras_cfg.get("motifs"):
                    fold.motifs_target = compute_signed_motifs_and_reciprocity(
                        fold.context_edges, fold.context_y, fold.target_edges, data.num_nodes)
                if extras_cfg.get("ra"):
                    fold.ra_target = compute_signed_ra(
                        fold.context_edges, fold.context_y, fold.target_edges, data.num_nodes)
            for ctx in data.eval_contexts:
                if extras_cfg.get("motifs"):
                    ctx.motifs_val = compute_signed_motifs_and_reciprocity(
                        ctx.context_edges, ctx.context_y, data.val_edges, data.num_nodes)
                    ctx.motifs_test = compute_signed_motifs_and_reciprocity(
                        ctx.context_edges, ctx.context_y, data.test_edges, data.num_nodes)
                    if include_all:
                        ctx.motifs_all = compute_signed_motifs_and_reciprocity(
                            ctx.context_edges, ctx.context_y, data.all_edges, data.num_nodes)
                if extras_cfg.get("ra"):
                    ctx.ra_val = compute_signed_ra(
                        ctx.context_edges, ctx.context_y, data.val_edges, data.num_nodes)
                    ctx.ra_test = compute_signed_ra(
                        ctx.context_edges, ctx.context_y, data.test_edges, data.num_nodes)
                    if include_all:
                        ctx.ra_all = compute_signed_ra(
                            ctx.context_edges, ctx.context_y, data.all_edges, data.num_nodes)
    cache = [{name: getattr(obj, name) for name in vars(obj)
              if torch.is_tensor(getattr(obj, name))} for obj in objects]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(cache, tmp)
    tmp.replace(path)
    return False
