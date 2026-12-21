from pathlib import Path
import hashlib
import json

import numpy as np
import torch


def compute_signed_motifs_and_reciprocity(context_edges, context_y, query_edges, num_nodes):
    src, dst = context_edges
    r = context_y.float()
    pos_sign = r > 0
    result = []
    observed = set((int(u), int(v)) for u, v in context_edges.t().tolist())
    reverse = set((int(v), int(u)) for u, v in context_edges.t().tolist())
    for u, v in query_edges.t().tolist():
        u, v = int(u), int(v)
        mids = set(dst[src == u].tolist()).intersection(set(dst[src == v].tolist()))
        motifs = [0] * 8
        agreement = 0
        shared = 0
        for k in mids:
            uk = r[(src == u) & (dst == k)]
            kv = r[(src == k) & (dst == v)]
            if uk.numel() and kv.numel():
                a, b = uk[0] > 0, kv[0] > 0
                motifs[{(True, True): 0, (True, False): 1, (False, True): 2, (False, False): 3}[a, b]] += 1
                shared += 1
                agreement += int(a == b)
        ku = set(dst[src == u].tolist())
        kv = set(dst[src == v].tolist())
        ratio = agreement / max(shared, 1)
        pair_rev = [(int(v), int(u)) in observed]
        rev_mask = (dst == u) & (src == v)
        rev_r = r[rev_mask]
        has_pos = bool((rev_r > 0).any())
        has_neg = bool((rev_r < 0).any())
        result.append(motifs + [shared, ratio,
                                has_pos, has_neg, has_pos and has_neg,
                                float(rev_r.mean()) / 10 if rev_r.numel() else 0.0])
    return torch.tensor(result, dtype=torch.float32)


def compute_signed_ra(context_edges, context_y, query_edges, num_nodes):
    src, dst = context_edges
    r = context_y.float()
    deg = torch.bincount(torch.cat([src, dst]), minlength=num_nodes).float().clamp_min(1)
    out = []
    for u, v in query_edges.t().tolist():
        u, v = int(u), int(v)
        common = set(dst[src == u].tolist()).intersection(set(dst[src == v].tolist()))
        pos = neg = net = 0.0
        for k in common:
            contribution = 1.0 / deg[k].item()
            uk = r[(src == u) & (dst == k)]
            kv = r[(src == k) & (dst == v)]
            if uk.numel() and kv.numel():
                s = float((uk[0] > 0) == (kv[0] > 0))
                pos += contribution if s else 0
                neg += contribution if not s else 0
                net += contribution * (1 if uk[0] * kv[0] > 0 else -1)
        out.append([pos, neg, net])
    return torch.tensor(out, dtype=torch.float32)


def prepare_contexts_cached(data, cfg, cache_dir="cache/contexts", dataset_tag="bitcoin_alpha",
                            seed=1, hash_batch_size=100000, extras_cfg=None):
    from data.bitcoin_alpha import prepare_contexts
    key_obj = {
        "dataset_tag": dataset_tag, "nodes": data.num_nodes, "edges": data.num_edges, "seed": seed,
        "crossfit": cfg["crossfit_folds"], "eval": cfg["eval_context"],
        "node_features": cfg["node_features"], "sets": tuple(cfg["structural_sets"]),
        "hops": cfg["max_hash_hops"], "perm": cfg["minhash_num_perm"], "hll": cfg["hll_p"],
        "zero": cfg["use_zero_one"], "floor": cfg["floor_sf"], "extras": extras_cfg,
    }
    key = hashlib.sha256(json.dumps(key_obj, sort_keys=True, default=str).encode()).hexdigest()
    path = Path(cache_dir) / f"{key}.pt"
    if path.exists():
        cache = torch.load(path, map_location="cpu", weights_only=False)
        for obj, values in zip(list(data.folds) + list(data.eval_contexts), cache):
            for name, value in values.items():
                setattr(obj, name, value)
        return True
    prepare_contexts(data, cfg, hash_batch_size)
    objects = list(data.folds) + list(data.eval_contexts)
    cache = [{name: getattr(obj, name) for name in vars(obj) if torch.is_tensor(getattr(obj, name))}
             for obj in objects]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)
    return False


