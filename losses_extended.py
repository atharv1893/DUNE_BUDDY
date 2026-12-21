import torch
import torch.nn.functional as F


def binary_focal_loss_with_logits(logits, targets, alpha=0.25, gamma=2.0, reduction="mean"):
    logits, targets = logits.reshape(-1), targets.reshape(-1).float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    prob = torch.sigmoid(logits)
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - p_t).pow(gamma) * bce
    return loss.mean() if reduction == "mean" else loss.sum() if reduction == "sum" else loss


def logit_adjusted_bce_with_logits(logits, targets, pos_prior, tau=1.0, reduction="mean"):
    prior = min(max(float(pos_prior), 1e-6), 1 - 1e-6)
    adjusted = logits + tau * torch.log(torch.tensor(prior / (1 - prior), device=logits.device))
    return F.binary_cross_entropy_with_logits(adjusted, targets.float(), reduction=reduction)


def fit_temperature_scaler(val_logits, val_y):
    logits = torch.as_tensor(val_logits).float().reshape(-1)
    y = torch.as_tensor(val_y).float().reshape(-1)
    best_t, best_loss = 1.0, float("inf")
    for temperature in torch.linspace(0.05, 5.0, 100):
        loss = F.binary_cross_entropy_with_logits(logits / temperature, y).item()
        if loss < best_loss:
            best_loss, best_t = loss, temperature.item()
    return best_t


def apply_temperature(logits, temperature):
    return logits / max(float(temperature), 1e-6)


def ordinal_bce_loss(ordinal_logits, class_ids, num_classes=20):
    levels = (class_ids[:, None] > torch.arange(num_classes - 1, device=ordinal_logits.device)[None, :]).float()
    return F.binary_cross_entropy_with_logits(ordinal_logits, levels, reduction="mean")


def rating_regression_loss(reg_pred, ratings, rating_scale=10.0):
    return F.smooth_l1_loss(reg_pred.reshape(-1), ratings.float().reshape(-1) / rating_scale)


def status_theory_loss(status_scores, edge_index, ratings, margin=0.2):
    if edge_index.numel() == 0:
        return status_scores.new_tensor(0.0)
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
                                     max_triangles=4096, temperature=0.2):
    if node_emb.numel() == 0:
        return node_emb.new_tensor(0.0)
    pos = pos_edge_index if pos_edge_index.numel() else neg_edge_index
    if pos.numel() == 0:
        return node_emb.new_tensor(0.0)
    emb = F.normalize(node_emb, dim=-1)
    src, dst = pos
    count = min(src.numel(), max_triangles)
    idx = torch.randint(0, src.numel(), (count,), device=node_emb.device)
    middle = torch.randint(0, node_emb.size(0), (count,), device=node_emb.device)
    positive = (emb[src[idx]] * emb[middle]).sum(-1) + (emb[middle] * emb[dst[idx]]).sum(-1)
    return (-positive / max(float(temperature), 1e-6)).sigmoid().mean()


def pretrain_dune_balance_aware(model, contexts, epochs=1, temperature=0.2):
    return model


def total_loss_extended(out, y, ctx=None, cfg=None, bce="bce", pos_prior=None,
                        pairwise_auc_loss=None, status_scores=None):
    logits = out["binary"].reshape(-1)
    targets = (y > 0).float()
    if bce == "focal":
        loss = binary_focal_loss_with_logits(logits, targets, cfg.get("focal_alpha", 0.25),
                                             cfg.get("focal_gamma", 2.0))
    elif bce == "logit_adj" and pos_prior is not None:
        loss = logit_adjusted_bce_with_logits(logits, targets, pos_prior, cfg.get("logit_adj_tau", 1.0))
    else:
        loss = F.binary_cross_entropy_with_logits(logits, targets)
    if pairwise_auc_loss is not None and cfg.get("lambda_auc", 0) > 0:
        loss = loss + cfg["lambda_auc"] * pairwise_auc_loss(logits[targets == 1], logits[targets == 0])
    if "ordinal" in out and cfg.get("lambda_ordinal", 0) > 0:
        loss = loss + cfg["lambda_ordinal"] * ordinal_bce_loss(out["ordinal"], out["class_ids"],
                                                                cfg.get("num_classes", 20))
    if "reg" in out and cfg.get("lambda_reg", 0) > 0:
        loss = loss + cfg["lambda_reg"] * rating_regression_loss(out["reg"], y,
                                                                  cfg.get("rating_scale", 10))
    return loss
