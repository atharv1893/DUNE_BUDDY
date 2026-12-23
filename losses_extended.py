import torch
import torch.nn.functional as F


def binary_focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    logits, targets = logits.reshape(-1), targets.reshape(-1).float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - p_t).clamp_min(1e-7).pow(gamma) * bce
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


def logit_adjusted_bce_with_logits(logits, targets, pos_prior, tau=1.0, reduction="mean"):
    logits = logits.reshape(-1)
    targets = targets.reshape(-1).to(logits.dtype)
    prior = min(max(float(pos_prior), 1e-6), 1 - 1e-6)
    adjusted = logits + tau * logits.new_tensor(prior / (1 - prior)).log()
    return F.binary_cross_entropy_with_logits(adjusted, targets, reduction=reduction)


def fit_temperature_scaler(val_logits, val_y):
    if len(val_logits) == 0:
        return 1.0
    logits = torch.as_tensor(val_logits).float().reshape(-1)
    y = (torch.as_tensor(val_y, dtype=torch.float32).reshape(-1) > 0).float()
    best_t, best_loss = 1.0, float("inf")
    for temperature in torch.linspace(0.05, 5.0, 100):
        loss = F.binary_cross_entropy_with_logits(logits / temperature, y).item()
        if loss < best_loss:
            best_loss, best_t = loss, temperature.item()
    return best_t


def apply_temperature(logits, temperature):
    return logits / max(float(temperature), 1e-6)


def ordinal_bce_loss(ordinal_logits, class_ids, num_classes=20):
    if ordinal_logits.numel() == 0:
        return ordinal_logits.new_tensor(0.0)
    class_ids = class_ids.reshape(-1).long()
    if tuple(ordinal_logits.shape) != (class_ids.numel(), num_classes - 1):
        raise ValueError("ordinal_logits shape does not match class_ids")
    levels = (class_ids[:, None] > torch.arange(num_classes - 1, device=ordinal_logits.device)[None, :]).to(ordinal_logits.dtype)
    return F.binary_cross_entropy_with_logits(ordinal_logits, levels, reduction="mean")


def rating_regression_loss(reg_pred, ratings, rating_scale=10.0):
    reg_pred = reg_pred.reshape(-1)
    ratings = ratings.reshape(-1).to(reg_pred.dtype)
    if reg_pred.numel() == 0:
        return reg_pred.new_tensor(0.0)
    return F.smooth_l1_loss(reg_pred, ratings / rating_scale)


def status_theory_loss(status_scores, edge_index, ratings, margin=0.2):
    if status_scores.numel() == 0 or edge_index.numel() == 0:
        return status_scores.new_tensor(0.0)
    status_scores = status_scores.reshape(-1)
    ratings = ratings.reshape(-1)
    src, dst = edge_index
    r = ratings.float()
    pos = r > 0
    neg = r < 0
    loss = status_scores.new_tensor(0.0)
    if pos.any():
        loss = loss + F.relu(margin - (status_scores[dst[pos]] - status_scores[src[pos]])).pow(2).mean()
    if neg.any():
        loss = loss + F.relu(margin - (status_scores[src[neg]] - status_scores[dst[neg]])).pow(2).mean()
    return loss


def signed_triangle_consistency_loss(node_emb, pos_edge_index, neg_edge_index,
                                     max_triangles=4096, temperature=0.2, seed=0):
    if node_emb is None or node_emb.numel() == 0:
        return node_emb.new_tensor(0.0)
    if pos_edge_index is None:
        pos_edge_index = torch.empty((2, 0), dtype=torch.long, device=node_emb.device)
    if neg_edge_index is None:
        neg_edge_index = torch.empty((2, 0), dtype=torch.long, device=node_emb.device)
    if pos_edge_index.numel() == 0 and neg_edge_index.numel() == 0:
        return node_emb.new_tensor(0.0)
    pos = set()
    neg = set()
    for u, v in pos_edge_index.t().cpu().tolist():
        u, v = int(u), int(v)
        if u != v:
            pos.add((u, v))
    for u, v in neg_edge_index.t().cpu().tolist():
        u, v = int(u), int(v)
        if u != v:
            neg.add((u, v))
    import random
    rng = random.Random(seed)
    triangles = []
    all_edges = pos | neg
    undirected = {}
    for u, v in all_edges:
        sign = 1.0 if (u, v) in pos else -1.0
        undirected.setdefault(u, {})[v] = sign
    nodes = list({n for edge in all_edges for n in edge})
    rng.shuffle(nodes)
    for u in nodes:
        for k in undirected.get(u, {}):
            for v in undirected.get(k, {}):
                if u == v:
                    continue
                s_uk = undirected[u][k]
                s_kv = undirected[k][v]
                s_uv = undirected.get(u, {}).get(v, undirected.get(v, {}).get(u))
                if s_uv is None:
                    continue
                triangles.append((u, k, v, s_uk, s_kv, s_uv))
                if len(triangles) >= max_triangles:
                    break
            if len(triangles) >= max_triangles:
                break
        if len(triangles) >= max_triangles:
            break
    if not triangles:
        return node_emb.new_tensor(0.0)
    u, k, v, s_uk, s_kv, s_uv = zip(*triangles)
    u = torch.tensor(u, dtype=torch.long, device=node_emb.device)
    k = torch.tensor(k, dtype=torch.long, device=node_emb.device)
    v = torch.tensor(v, dtype=torch.long, device=node_emb.device)
    s_uk = torch.tensor(s_uk, dtype=node_emb.dtype, device=node_emb.device)
    s_kv = torch.tensor(s_kv, dtype=node_emb.dtype, device=node_emb.device)
    s_uv = torch.tensor(s_uv, dtype=node_emb.dtype, device=node_emb.device)
    emb = F.normalize(node_emb, dim=-1)
    sim_uk = (emb[u] * emb[k]).sum(-1)
    sim_kv = (emb[k] * emb[v]).sum(-1)
    sim_uv = (emb[u] * emb[v]).sum(-1)
    temp = max(float(temperature), 1e-6)
    alignment = (
        F.softplus(-(s_uk * sim_uk) / temp)
        + F.softplus(-(s_kv * sim_kv) / temp)
        + F.softplus(-(s_uv * sim_uv) / temp)
    ).mean() / 3.0
    bal = s_uk * s_kv * s_uv
    consistency = 0.5 * F.relu(1.0 - bal * (sim_uk * sim_kv * sim_uv)).mean()
    return alignment + consistency


def pretrain_dune_balance_aware(model, contexts, epochs=1, temperature=0.2,
                                lr=0.001, device=None, seed=1729):
    if not isinstance(contexts, (list, tuple)):
        contexts = [contexts]
    contexts = [ctx for ctx in contexts if ctx is not None]
    if not contexts:
        return model
    if device is None:
        device = next(model.parameters()).device
    encoders = getattr(model, "dune_encoders", None)
    channel_names = getattr(model, "channel_names", None)
    if encoders is None or channel_names is None:
        return model
    heads = torch.nn.ModuleList([
        torch.nn.Linear(model.dune_encoders[name].output_projection.out_features,
                        model.dune_encoders[name].output_projection.out_features,
                        bias=False)
        for name in channel_names
    ])
    heads = heads.to(device)
    parameters = list(model.parameters()) + list(heads.parameters())
    optimizer = torch.optim.Adam(parameters, lr=lr)
    for _ in range(epochs):
        for ctx in contexts:
            if not hasattr(ctx, "context_edges") or ctx.context_edges.numel() == 0:
                continue
            edge_index = ctx.context_edges.to(device)
            x = ctx.x.to(device)
            ratings = ctx.context_y.to(device)
            loss = x.new_tensor(0.0)
            for name, head in zip(channel_names, heads):
                graph = edge_index
                if name == "pos":
                    graph = edge_index[:, ratings > 0]
                elif name == "neg":
                    graph = edge_index[:, ratings < 0]
                if graph.numel() == 0:
                    continue
                emb = model.dune_encoders[name](x, graph,
                                                edge_weight=getattr(ctx, "all_weights", None))
                proj = F.normalize(head(emb), dim=-1)
                emb = F.normalize(emb, dim=-1)
                score = (proj[graph[0]] * emb[graph[1]]).sum(-1)
                loss = loss + F.binary_cross_entropy_with_logits(
                    score / max(float(temperature), 1e-6),
                    torch.ones_like(score))
            if loss.requires_grad:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    return model


def total_loss_extended(out, y, ctx=None, cfg=None, bce="bce", pos_prior=None,
                        pairwise_auc_loss=None, status_scores=None):
    cfg = {} if cfg is None else cfg
    import warnings
    if bce == "logit_adj" and pos_prior is None:
        warnings.warn("logit_adj requested without pos_prior; falling back to plain BCE")
        bce = "bce"
    logits = out["binary"].reshape(-1)
    targets = (y.reshape(-1) > 0).to(logits.dtype)
    if bce == "focal":
        loss = binary_focal_loss_with_logits(logits, targets, cfg.get("focal_alpha", 0.25),
                                             cfg.get("focal_gamma", 2.0))
    elif bce == "logit_adj" and pos_prior is not None:
        loss = logit_adjusted_bce_with_logits(logits, targets, pos_prior, cfg.get("logit_adj_tau", 1.0))
    else:
        loss = F.binary_cross_entropy_with_logits(logits, targets)
    if pairwise_auc_loss is not None and cfg.get("lambda_auc", 0) > 0:
        loss = loss + cfg["lambda_auc"] * pairwise_auc_loss(logits[targets == 1], logits[targets == 0])
    class_ids = out.get("class_ids")
    if out.get("ordinal") is not None and class_ids is not None and cfg.get("lambda_ordinal", 0) > 0:
        loss = loss + cfg["lambda_ordinal"] * ordinal_bce_loss(out["ordinal"], class_ids,
                                                                cfg.get("num_classes", 20))
    if out.get("reg") is not None and cfg.get("lambda_reg", 0) > 0:
        loss = loss + cfg["lambda_reg"] * rating_regression_loss(out["reg"], y,
                                                                  cfg.get("rating_scale", 10))
    if status_scores is not None and ctx is not None and cfg.get("lambda_status", 0) > 0:
        loss = loss + cfg["lambda_status"] * status_theory_loss(
            status_scores, ctx.context_edges, ctx.context_y)
    if out.get("node_embeddings") is not None and ctx is not None and cfg.get("lambda_triangle", 0) > 0:
        loss = loss + cfg["lambda_triangle"] * signed_triangle_consistency_loss(
            out["node_embeddings"], getattr(ctx, "pos_edges", None),
            getattr(ctx, "neg_edges", None))
    return loss
