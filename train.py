import argparse
import copy
import csv
import io
import json
import logging
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from DUNE.clar import clar_regularization


def to_plain_numpy(value):
    """Convert a NumPy array or tensor (including CUDA tensors) to a plain ndarray."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def save_predictions_npz(path, **arrays):
    """Write an NPZ-compatible ZIP archive without relying on np.savez_compressed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in arrays.items():
            buffer = io.BytesIO()
            np.save(buffer, to_plain_numpy(value), allow_pickle=False)
            archive.writestr(f"{name}.npy", buffer.getvalue())


from BUDDY.elph_dune import DUNEBUDDY
from data.bitcoin_alpha import (
    ALL_STRUCTURAL_SETS,
    LEGACY_STRUCTURAL_SETS,
    RATING_CLASSES,
    
    load_bitcoin_alpha_csv,
    prepare_contexts,
    split_class_support,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DIRECTIONAL_SETS = ["all_ii", "all_oo", "all_io", "all_oi"]
SIGNED_SETS = ["pos_ii", "pos_oo", "neg_ii", "neg_oo"]

BASELINE = {
    # optimisation
    "epochs": 120,
    "learning_rate": 0.0003,
    "weight_decay": 5e-4,
    "lr_scheduler": "cosine",            # "none", "cosine", "plateau"
    # DUNE / BUDDY sizes
    "hidden_channels": 64,
    "dune_layers": 2,
    "taylor_terms": 6,
    "dune_dropout": 0.0,
    "max_hash_hops": 2,
    "minhash_num_perm": 128,
    "hll_p": 8,
    "feature_dropout": 0.3,            # was 0.5
    "label_dropout": 0.3,              # was 0.5
    "use_feature": True,
    "add_normed_features": True,
    "use_zero_one": True,
    "floor_sf": True,
    # data protocol
    "stratified_split": True,          # group-stratified train/val/test + folds
    "crossfit_folds": 5,               # 1 = legacy single 80/20 context/target split
    "eval_context": "full",            # "full" or "fold_ensemble"
    # signed / directional context
    "node_features": "signed",         # "signed" or "legacy"
    "dune_signed": "pos_neg",          # "none", "pos_neg", "all_pos_neg"
    "structural_sets": DIRECTIONAL_SETS + SIGNED_SETS + [
        "pn_io", "np_io", "pn_oi", "np_oi",
    ],
    "dune_jk": True,                   # jumping-knowledge concat inside DUNE encoder
    "id_embedding_dim": 16
    ,             # was 16
    "id_emb_dropout": 0.5,
    # fusion / raw features
    "fusion": "mlp",                   # "mlp" or "linear"
    "fusion_dropout": 0.2,
    "directional_raw_features": True,  # [x_s, x_t, x_s-x_t, x_s*x_t]
    # objective
    "lambda_cls": 1.0,
    "lambda_auc": 0.5,
}

# Reference configuration reproducing the ORIGINAL script's behaviour.
LEGACY_OVERRIDES = {
    "feature_dropout": 0.5, "label_dropout": 0.5,
    "stratified_split": False, "crossfit_folds": 1, "eval_context": "fold_ensemble",
    "node_features": "legacy", "dune_signed": "none",
    "add_normed_features": False,
    "structural_sets": list(LEGACY_STRUCTURAL_SETS),
    "fusion": "linear", "directional_raw_features": False,
    "lambda_cls": 1.0, "lambda_auc": 1.0,
}

# Cumulative experiment ladder (E7 branches into focal / ordinal alternatives from E6).
LADDER = [
    ("E0_legacy", {}, None),
    ("E1_stratified_split", {"stratified_split": True}, "E0_legacy"),
    ("E2_crossfit5", {"crossfit_folds": 5, "eval_context": "full"}, "E1_stratified_split"),
    ("E3_signed_node_features", {"node_features": "signed"}, "E2_crossfit5"),
    ("E4_signed_dune_channels", {"dune_signed": "pos_neg"}, "E3_signed_node_features"),
    ("E5_directional_signed_sketches",
     {"structural_sets": DIRECTIONAL_SETS + SIGNED_SETS}, "E4_signed_dune_channels"),
    ("E6_fusion_mlp", {"fusion": "mlp", "directional_raw_features": True}, "E5_directional_signed_sketches"),
    ("E7_regularisation", {"feature_dropout": 0.3, "label_dropout": 0.3}, "E6_fusion_mlp"),
]

PARAMETER_SWEEP = {
    # # --- fixes from the analysis ---
    # "stratified_split": [False],
    # "crossfit_folds": [1, 3],
    # "eval_context": ["fold_ensemble"],
    # "node_features": ["legacy"],
    # "dune_signed": ["none", "all_pos_neg"],
    # "structural_sets": [list(LEGACY_STRUCTURAL_SETS), DIRECTIONAL_SETS, list(ALL_STRUCTURAL_SETS)],
    # "fusion": ["linear"],
    # "directional_raw_features": [False],
    # "dune_jk": [True],
    # "lambda_cls": [0.5, 2.0],
    # "lr_scheduler": ["cosine", "plateau"],
    # --- original hyper-parameters ---
    "learning_rate": [0.0001, 0.0003, 0.001, 0.002],
    "weight_decay": [0.0, 1e-6, 1e-4, 1e-3],
    "hidden_channels": [16,32,64,128, 256,512],
    "dune_layers": [1,2, 3,4],
    "taylor_terms": [1, 4, 8],
    "dune_dropout": [0.1, 0.2, 0.3,0.4,0.5,0.6],
    "max_hash_hops": [1, 2,3],
    "minhash_num_perm": [64, 256],
    "hll_p": [6, 10, 12],
    "feature_dropout": [0.0, 0.1, 0.2, 0.5],
    "label_dropout": [0.0, 0.1, 0.2,0.3,0.4, 0.5],
    "lambda_auc": [0.5, 1.0, 2.0],
    "use_feature": [False],
    "add_normed_features": [True],
    "id_embedding_dim": [0, 8, 16],
    "use_zero_one": [False],
    "floor_sf": [False],
}

METRIC_NAMES = [
    "AUROC", "Macro_F1", "Micro_F1", "Binary_F1", "Accuracy",
    "Precision", "Recall", "Positive_Precision", "Positive_Recall",
    "Threshold", "Positive_Count", "Negative_Count", "Confusion_Matrix",
    "Neg_Precision", "Neg_Recall", "Neg_F1",
]


def parse_args():
    p = argparse.ArgumentParser(
        description="DUNE+BUDDY cross-fitted training with automatic ablations.")
    p.add_argument("--mode", choices=["all", "baseline", "ladder"], default="all",
                   help="'all': baseline + OAT sweep; 'baseline'; 'ladder': cumulative E0..E9.")
    p.add_argument("--csv-path", default="db/soc-sign-bitcoinalpha.csv")
    p.add_argument("--output-dir", default="experiments")
    p.add_argument("--experiment-name", default="dune_buddy")
    p.add_argument("--epochs", type=int, default=BASELINE["epochs"])
    p.add_argument("--seeds", type=int, nargs="+", default=[1],
                   help="Rare-class F1 is noisy: use >= 5 seeds for conclusions.")
    p.add_argument("--patience", type=int, default=30,
                   help="0 disables early stopping; otherwise validation-metric patience.")
    p.add_argument("--device", default="auto")
    p.add_argument("--hash-batch-size", type=int, default=100000)
    p.add_argument("--train-ratio", type=float, default=0.80)
    p.add_argument("--val-ratio", type=float, default=0.10)
    p.add_argument("--test-ratio", type=float, default=0.10)
    p.add_argument("--train-context-ratio", type=float, default=0.80,
                   help="Only used when crossfit_folds == 1 (legacy split).")
    p.add_argument("--max-runs", type=int, default=0,
                   help="Optional cap for debugging; 0 means no cap.")
    p.add_argument("--artificial-nodes", action="store_true",
                   help="Add an optional edge-to-artificial-node DUNE representation.")
    p.add_argument("--edge-gcn", action="store_true",
                   help="Add an optional edge-aware GNN layer to DUNE encoders.")
    p.add_argument("--pretrain-dune", action="store_true",
                   help="Pretrain DUNE with context-only link prediction before supervised training.")
    p.add_argument("--pretrain-epochs", type=int, default=20)
    p.add_argument("--pretrain-learning-rate", type=float, default=0.001)
    p.add_argument("--use-clar", action="store_true",
                   help="Add sparse complement-Laplacian regularization.")
    p.add_argument("--clar-pos", "--pos", dest="clar_pos", type=float, default=0.01,
                   help="Fixed original-graph CLAR coefficient.")
    p.add_argument("--clar-neg", "--neg", dest="clar_neg", type=float, default=0.01,
                   help="Fixed complement-graph CLAR coefficient.")
    p.add_argument("--clar-s", "--S", dest="clar_s", type=int, default=4,
                   help="CLAR complement sampling multiplier.")
    p.add_argument("--learnable-clar", action="store_true",
                   help="Use optional non-negative trainable CLAR coefficients.")
    p.add_argument("--signed-channel-gating", action="store_true",
                   help="Use node-adaptive gating for positive/negative DUNE channels.")
    p.add_argument("--modality-gated-fusion", action="store_true",
                   help="Fuse active BUDDY modalities with learned gated weights.")
    return p.parse_args()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(requested)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return dev


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)


def safe_name(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)):
        return "+".join(str(v) for v in value)
    return str(value).replace(".", "p").replace("-", "m")


def validate_config(cfg):
    if cfg["epochs"] < 1:
        raise ValueError("epochs must be >= 1")
    if cfg["learning_rate"] <= 0:
        raise ValueError("learning_rate must be > 0")
    if cfg["weight_decay"] < 0:
        raise ValueError("weight_decay must be >= 0")
    if cfg["hidden_channels"] < 2 or cfg["dune_layers"] < 1:
        raise ValueError("hidden_channels must be >= 2 and dune_layers >= 1")
    if cfg["hidden_channels"] % 2 != 0:
        raise ValueError("hidden_channels must be even to preserve complex DUNE phases")
    if cfg["taylor_terms"] < 1:
        raise ValueError("taylor_terms must be >= 1")
    if cfg["max_hash_hops"] not in (1, 2, 3):
        raise ValueError("max_hash_hops must be one of 1, 2, 3")
    if cfg["minhash_num_perm"] < 1:
        raise ValueError("minhash_num_perm must be >= 1")
    if not 4 <= cfg["hll_p"] <= 16:
        raise ValueError("hll_p must be between 4 and 16")
    for key in ("dune_dropout", "feature_dropout", "label_dropout",
                "fusion_dropout", "id_emb_dropout"):
        if not 0 <= cfg[key] < 1:
            raise ValueError(f"{key} must be in [0, 1)")
    if cfg["lr_scheduler"] not in {"none", "cosine", "plateau"}:
        raise ValueError("lr_scheduler must be none, cosine or plateau")
    if cfg["fusion"] not in {"mlp", "linear"}:
        raise ValueError("fusion must be mlp or linear")
    if cfg["lambda_cls"] < 0 or cfg["lambda_auc"] < 0:
        raise ValueError("loss coefficients must be >= 0")
    if cfg["crossfit_folds"] < 1:
        raise ValueError("crossfit_folds must be >= 1")
    if not cfg["structural_sets"]:
        raise ValueError("structural_sets must not be empty")
    if cfg["dune_signed"] not in {"none", "pos_neg", "all_pos_neg"}:
        raise ValueError("dune_signed must be none, pos_neg or all_pos_neg")
    if cfg["clar_s"] < 1:
        raise ValueError("clar_s must be >= 1")
    if cfg["clar_pos"] < 0 or cfg["clar_neg"] < 0:
        raise ValueError("CLAR coefficients must be non-negative")


def model_arguments(cfg):
    from types import SimpleNamespace
    return SimpleNamespace(
        use_feature=cfg["use_feature"],
        label_dropout=cfg["label_dropout"],
        feature_dropout=cfg["feature_dropout"],
        propagate_embeddings=False,
        use_dune_embedding=True,
        add_normed_features=cfg["add_normed_features"],
        use_RA=False,
        sign_k=0,
        sign_dropout=0.0,
        hidden_channels=cfg["hidden_channels"],
        max_hash_hops=cfg["max_hash_hops"],
        num_structural_sets=len(cfg["structural_sets"]),
        directional_raw_features=cfg["directional_raw_features"],
        fusion=cfg["fusion"],
        fusion_dropout=cfg["fusion_dropout"],
        num_classes=0,
        cls_head="softmax",
        id_embedding_dim=cfg["id_embedding_dim"],
        id_emb_dropout=cfg["id_emb_dropout"],
        artificial_nodes=cfg.get("artificial_nodes", False),
        edge_gcn=cfg.get("edge_gcn", False),
        use_clar=cfg.get("use_clar", False),
        signed_channel_gating=cfg.get("signed_channel_gating", False),
        modality_gated_fusion=cfg.get("modality_gated_fusion", False),
    )


# ---------------------------------------------------------------------------
# Classes, weights, losses
# ---------------------------------------------------------------------------

def pairwise_auc_loss(pos_scores, neg_scores, max_pairs=4096):
    if pos_scores.numel() == 0 or neg_scores.numel() == 0:
        return pos_scores.new_tensor(0.0)
    num_pairs = min(max_pairs, pos_scores.numel() * neg_scores.numel())
    pos_idx = torch.randint(0, pos_scores.numel(), (num_pairs,), device=pos_scores.device)
    neg_idx = torch.randint(0, neg_scores.numel(), (num_pairs,), device=neg_scores.device)
    return F.softplus(-(pos_scores[pos_idx] - neg_scores[neg_idx])).mean()


def total_loss(out, y, class_ids=None, class_weights=None, cfg=None, pos_weight=None):
    del class_ids, class_weights
    binary_logits = out["binary"].view(-1)
    binary_labels = (y > 0).to(binary_logits.dtype)
    parts = {
        "bce": F.binary_cross_entropy_with_logits(
            binary_logits, binary_labels, pos_weight=pos_weight
        )
    }
    loss = cfg["lambda_cls"] * parts["bce"]
    if cfg["lambda_auc"] > 0:
        parts["auc_rank"] = pairwise_auc_loss(
            binary_logits[binary_labels == 1],
            binary_logits[binary_labels == 0],
        )
        loss = loss + cfg["lambda_auc"] * parts["auc_rank"]
    return loss, parts


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------

def move_to_device(obj, device):
    """Move every tensor attribute of a data container to ``device``."""
    for name, value in list(vars(obj).items()):
        if isinstance(value, torch.Tensor):
            setattr(obj, name, value.to(device))
    return obj


def context_edge_attributes(edge_index, ratings):
    """Permitted context-only edge features: magnitude and sign."""
    del edge_index
    sign = torch.where(ratings > 0, torch.ones_like(ratings), -torch.ones_like(ratings)).float()
    return torch.stack([ratings.abs().float() / 10.0, sign], dim=1)


def forward_context(model, ctx, query_edges, sf, cfg):
    use_deg = cfg["add_normed_features"]
    all_attr = context_edge_attributes(ctx.context_edges, ctx.context_y)
    pos_attr = all_attr[ctx.context_y > 0] if ctx.context_y is not None else None
    neg_attr = all_attr[ctx.context_y < 0] if ctx.context_y is not None else None
    return model(
        x=ctx.x,
        edge_index=ctx.context_edges,
        edge_label_index=query_edges,
        sf=sf,
        src_degree=ctx.degrees[query_edges[0]] if use_deg else None,
        dst_degree=ctx.degrees[query_edges[1]] if use_deg else None,
        pos_edge_index=ctx.pos_edges,
        neg_edge_index=ctx.neg_edges,
        all_edge_weight=ctx.all_weights,
        pos_edge_weight=ctx.pos_weights,
        neg_edge_weight=ctx.neg_weights,
        all_edge_attr=all_attr,
        pos_edge_attr=pos_attr,
        neg_edge_attr=neg_attr,
    )


def head_outputs(out, cfg):
    del cfg
    logits = out["binary"].view(-1)
    return logits


@torch.no_grad()
def predict(model, contexts, query_edges, sf_list, cfg):
    """Average binary logits over evaluation contexts."""
    model.eval()
    logits = []
    for ctx, sf in zip(contexts, sf_list):
        logits.append(head_outputs(
            forward_context(model, ctx, query_edges, sf, cfg), cfg
        ))
    return torch.stack(logits).mean(0).cpu().numpy()


def pretrain_dune(model, context, cfg, args, device):
    """Link-prediction pretraining on one permitted supervised-context graph."""
    edge_index = context.context_edges.to(device)
    ratings = context.context_y.to(device)
    x = context.x.to(device)
    edge_attr = context_edge_attributes(edge_index, ratings)
    edge_weight = ratings.abs().float().to(device) / 10.0

    graphs = {}
    attrs = {}
    weights = {}
    for name in model.channel_names:
        if name == "all":
            graph, attr, weight = edge_index, edge_attr, edge_weight
        elif name == "pos":
            mask = ratings > 0
            graph, attr, weight = edge_index[:, mask], edge_attr[mask], edge_weight[mask]
        else:
            mask = ratings < 0
            graph, attr, weight = edge_index[:, mask], edge_attr[mask], edge_weight[mask]
        if graph.size(1):
            graphs[name] = graph
            attrs[name] = attr
            weights[name] = weight

    heads = torch.nn.ModuleList([
        torch.nn.Linear(cfg["hidden_channels"], cfg["hidden_channels"], bias=False)
        for _ in graphs
    ]).to(device)
    if not graphs:
        return None
    encoders = [model.dune_encoders[name] for name in graphs]
    parameters = [p for encoder in encoders for p in encoder.parameters()] + list(heads.parameters())
    optimizer = torch.optim.Adam(parameters, lr=args.pretrain_learning_rate)
    rng = np.random.default_rng(1729)
    for _ in range(args.pretrain_epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = x.new_tensor(0.0)
        for name, encoder, head in zip(graphs, encoders, heads):
            graph = graphs[name]
            observed = set((int(u), int(v)) for u, v in graph.t().cpu().numpy())
            negatives = []
            attempts = 0
            while len(negatives) < graph.size(1) and attempts < graph.size(1) * 20:
                u = int(rng.integers(0, x.size(0)))
                v = int(rng.integers(0, x.size(0)))
                attempts += 1
                if u != v and (u, v) not in observed:
                    negatives.append((u, v))
            if len(negatives) != graph.size(1):
                raise RuntimeError("Could not sample enough pretraining negative edges.")
            neg_edge_index = torch.tensor(negatives, dtype=torch.long, device=device).t()
            emb = encoder(x, graph, edge_weight=weights[name], edge_attr=attrs[name])
            proj = head(emb)
            pos_score = (
                F.normalize(proj[graph[0]], dim=-1)
                * F.normalize(emb[graph[1]], dim=-1)
            ).sum(dim=-1)
            neg_score = (
                F.normalize(proj[neg_edge_index[0]], dim=-1)
                * F.normalize(emb[neg_edge_index[1]], dim=-1)
            ).sum(dim=-1)
            temperature = 0.1
            pos_score = pos_score / temperature
            neg_score = neg_score / temperature
            loss = loss + F.binary_cross_entropy_with_logits(
                pos_score, torch.ones_like(pos_score))
            loss = loss + F.binary_cross_entropy_with_logits(
                neg_score, torch.zeros_like(neg_score))
        if torch.is_grad_enabled() and loss.requires_grad:
            loss.backward()
            optimizer.step()
    model.eval()
    return {k: v.detach().cpu().clone() for k, v in model.dune_encoders.state_dict().items()}


def evaluate_binary(y_np, logits_np, threshold=0.5):
    from sklearn.metrics import (
        accuracy_score, confusion_matrix, f1_score, precision_score,
        recall_score, roc_auc_score,
    )
    y = (np.asarray(y_np).reshape(-1) > 0).astype(np.int64)
    logits = np.asarray(logits_np).reshape(-1)
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    pred = (probability >= threshold).astype(np.int64)
    try:
        auroc = float(roc_auc_score(y, probability))
    except ValueError:
        auroc = None
    precision_positive = precision_score(y, pred, pos_label=1, zero_division=0)
    recall_positive = recall_score(y, pred, pos_label=1, zero_division=0)
    return {
        "AUROC": auroc,
        "Macro_F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "Micro_F1": float(f1_score(y, pred, average="micro", zero_division=0)),
        "Binary_F1": float(f1_score(y, pred, average="binary", zero_division=0)),
        "Accuracy": float(accuracy_score(y, pred)),
        "Precision": float(precision_score(y, pred, average="binary", zero_division=0)),
        "Recall": float(recall_score(y, pred, average="binary", zero_division=0)),
        "Positive_Precision": float(precision_positive),
        "Positive_Recall": float(recall_positive),
        "Neg_Precision": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "Neg_Recall": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "Neg_F1": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "Threshold": float(threshold),
        "Confusion_Matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
        "Positive_Count": int((y == 1).sum()),
        "Negative_Count": int((y == 0).sum()),
    }



def degree_bucket_report(y_int, class_preds, reg_np, deg_src, deg_dst):
    """Macro-F1 (over present classes), accuracy and RMSE for degree buckets."""
    from sklearn.metrics import f1_score

    # Normalize all inputs to ordinary, one-dimensional NumPy arrays.
    y_int = np.asarray(to_plain_numpy(y_int), dtype=np.int64).reshape(-1)
    reg_np = np.asarray(to_plain_numpy(reg_np), dtype=np.float64).reshape(-1)
    deg_src = np.asarray(to_plain_numpy(deg_src), dtype=np.int64).reshape(-1)
    deg_dst = np.asarray(to_plain_numpy(deg_dst), dtype=np.int64).reshape(-1)

    # Catch mismatched lengths before NumPy performs implicit broadcasting.
    n = len(y_int)
    if not (len(reg_np) == len(deg_src) == len(deg_dst) == n):
        raise ValueError(
            "degree_bucket_report input length mismatch: "
            f"y={len(y_int)}, reg={len(reg_np)}, "
            f"deg_src={len(deg_src)}, deg_dst={len(deg_dst)}"
        )

    min_deg = np.minimum(deg_src, deg_dst)

    buckets = {
        "min_endpoint_degree_0": min_deg == 0,
        "min_endpoint_degree_1_2": (min_deg >= 1) & (min_deg <= 2),
        "min_endpoint_degree_3_plus": min_deg >= 3,
    }

    report = {}

    for bname, mask in buckets.items():
        mask = np.asarray(mask, dtype=bool).reshape(-1)
        entry = {"n": int(np.count_nonzero(mask))}

        if entry["n"] > 0:
            # Explicitly select one-dimensional numeric arrays.
            bucket_reg = reg_np[mask]
            bucket_y = y_int[mask]

            rmse = np.sqrt(np.mean(np.square(bucket_reg - bucket_y)))
            entry["RMSE"] = float(rmse)

            for meth, pred in class_preds.items():
                pred = np.asarray(
                    to_plain_numpy(pred), dtype=np.int64
                ).reshape(-1)

                if len(pred) != n:
                    raise ValueError(
                        f"Prediction length mismatch for {meth}: "
                        f"expected {n}, got {len(pred)}"
                    )

                bucket_pred = pred[mask]
                present = [
                    int(c) for c in RATING_CLASSES
                    if np.any(bucket_y == c)
                ]

                entry[f"accuracy_{meth}"] = float(
                    np.mean(bucket_pred == bucket_y)
                )

                entry[f"macro_f1_present_{meth}"] = float(
                    f1_score(
                        bucket_y,
                        bucket_pred,
                        labels=present,
                        average="macro",
                        zero_division=0,
                    )
                )

        report[bname] = entry

    return report

def best_sign_threshold(y, score):
    from sklearn.metrics import f1_score

    y = np.asarray(y).reshape(-1)
    score = np.asarray(score).reshape(-1)
    if y.size == 0 or score.size == 0:
        return 0.5
    candidates = np.linspace(0.05, 0.95, 181)
    f1s = [f1_score(y > 0, score >= t, average="macro", zero_division=0)
           for t in candidates]
    return float(candidates[int(np.argmax(f1s))])

# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run_single(args, cfg, seed, run_dir, logger):
    cfg["artificial_nodes"] = bool(args.artificial_nodes)
    cfg["edge_gcn"] = bool(args.edge_gcn)
    cfg["pretrain_dune"] = bool(args.pretrain_dune)
    cfg["pretrain_epochs"] = int(args.pretrain_epochs)
    cfg["pretrain_learning_rate"] = float(args.pretrain_learning_rate)
    cfg["use_clar"] = bool(args.use_clar)
    cfg["clar_pos"] = float(args.clar_pos)
    cfg["clar_neg"] = float(args.clar_neg)
    cfg["clar_s"] = int(args.clar_s)
    cfg["learnable_clar"] = bool(args.learnable_clar)
    cfg["signed_channel_gating"] = bool(args.signed_channel_gating)
    cfg["modality_gated_fusion"] = bool(args.modality_gated_fusion)
    validate_config(cfg)
    seed_everything(seed)
    device = get_device(args.device)
    run_dir.mkdir(parents=True, exist_ok=False)

    selection_key = "AUROC"

    cfg_saved = copy.deepcopy(cfg)
    cfg_saved.update({
        "seed": seed,
        "csv_path": str(Path(args.csv_path).resolve()),
        "train_ratio": args.train_ratio, "val_ratio": args.val_ratio,
        "test_ratio": args.test_ratio, "train_context_ratio": args.train_context_ratio,
        "checkpoint_selection": "max validation AUROC; validation Macro-F1 as tie-breaker",
        "binary_definition": "positive if rating > 0; otherwise negative",
    })
    write_json(run_dir / "config.json", cfg_saved)

    logger.info("RUN START | %s | seed=%d | device=%s", run_dir, seed, device)
    start_all = time.time()

    data = load_bitcoin_alpha_csv(
        csv_path=args.csv_path, seed=seed,
        train_ratio=args.train_ratio, val_ratio=args.val_ratio, test_ratio=args.test_ratio,
        train_context_ratio=args.train_context_ratio,
        crossfit_folds=cfg["crossfit_folds"], stratified_split=cfg["stratified_split"],
        eval_context=cfg["eval_context"],
    )
    support = split_class_support({
        "train_partition": data.train_y, "validation": data.val_y, "test": data.test_y,
        "supervised_targets": data.all_training_labels(),
    })
    absent = {k: [int(r) for r, c in zip(RATING_CLASSES, v) if c == 0] for k, v in support.items()}
    logger.info(
        "Graph: nodes=%d edges=%d | train partition=%d | folds=%d (targets/fold=%s) | val=%d test=%d",
        data.num_nodes, data.num_edges, data.train_edges.size(1), len(data.folds),
        [f.target_edges.size(1) for f in data.folds], data.val_edges.size(1), data.test_edges.size(1))
    logger.info("Supervised training targets: %d of %d training-partition ratings",
                sum(f.target_edges.size(1) for f in data.folds), data.train_edges.size(1))
    logger.info("Classes absent from a split: %s", absent)

    feature_start = time.time()
    prepare_contexts(data, cfg, hash_batch_size=args.hash_batch_size)
    logger.info("Context features + structural sketches: %.2fs", time.time() - feature_start)

    for fold in data.folds:
        move_to_device(fold, device)
    for ctx in data.eval_contexts:
        move_to_device(ctx, device)
    val_edges, test_edges = data.val_edges.to(device), data.test_edges.to(device)
    y_val_np, y_test_np = to_plain_numpy(data.val_y), to_plain_numpy(data.test_y)
    sf_val_list = [c.sf_val for c in data.eval_contexts]
    sf_test_list = [c.sf_test for c in data.eval_contexts]

    train_binary = (to_plain_numpy(data.all_training_labels()) > 0).astype(np.int64)
    positive_count = int((train_binary == 1).sum())
    negative_count = int((train_binary == 0).sum())
    # Positive/negative BCE weighting can shift calibrated logits when an
    # auxiliary pairwise-AUC loss is enabled. Keep BCE unweighted in that case.
    pos_weight = None
    logger.info(
        "Binary training distribution: positive=%d negative=%d pos_weight=%s",
        positive_count, negative_count,
        "none",
    )

    num_features = data.folds[0].x.size(1)
    model = DUNEBUDDY(
        args=model_arguments(cfg),
        num_node_features=num_features,
        num_dune_layers=cfg["dune_layers"],
        dune_dropout=cfg["dune_dropout"],
        taylor_terms=cfg["taylor_terms"],
        buddy_num_features=num_features,
        dune_signed=cfg["dune_signed"],
        dune_jk=cfg["dune_jk"],
        num_nodes=data.num_nodes,
    ).to(device)
    logger.info("Parameters: %d", sum(p.numel() for p in model.parameters()))
    pretrained_fold_states = None
    if cfg["pretrain_dune"]:
        if cfg["eval_context"] == "full":
            pretrain_context = data.eval_contexts[0]
            logger.info("Pretraining once on the full training-partition context.")
        else:
            pretrain_context = data.folds[0]
            logger.info("Pretraining once on fold 0 context; fold ensemble evaluation.")
        pretrained_state = pretrain_dune(model, pretrain_context, cfg, args, device)
        pretrained_fold_states = [pretrained_state]
        if pretrained_state is not None:
            model.dune_encoders.load_state_dict(pretrained_state)
        torch.save({
            "state_dict": pretrained_state,
            "fold_states": [pretrained_state],
            "config": cfg,
        }, run_dir / "dune_pretrained.pt")
        logger.info("DUNE link-prediction pretraining checkpoint: %s", run_dir / "dune_pretrained.pt")

    clar_pos_raw = clar_neg_raw = None
    dune_params = list(model.dune_encoders.parameters())
    if hasattr(model, "artificial_encoder"):
        dune_params += list(model.artificial_encoder.parameters())
    dune_param_ids = {id(parameter) for parameter in dune_params}
    id_params = list(model.id_embedding.parameters()) if hasattr(model, "id_embedding") else []
    id_param_ids = {id(parameter) for parameter in id_params}
    other_params = [parameter for parameter in model.parameters()
                    if id(parameter) not in dune_param_ids and id(parameter) not in id_param_ids]
    optimizer_groups = [
        {"params": dune_params, "lr": cfg["learning_rate"] * 0.5,
         "weight_decay": cfg["weight_decay"]},
        {"params": other_params, "lr": cfg["learning_rate"],
         "weight_decay": cfg["weight_decay"]},
    ]
    if id_params:
        optimizer_groups.append({"params": id_params, "lr": cfg["learning_rate"],
                                 "weight_decay": 1e-2})
    if cfg["use_clar"] and cfg["learnable_clar"]:
        def inverse_softplus(value):
            value = max(float(value), 1e-6)
            return torch.tensor(np.log(np.expm1(value)), dtype=torch.float32, device=device)
        clar_pos_raw = torch.nn.Parameter(inverse_softplus(cfg["clar_pos"]))
        clar_neg_raw = torch.nn.Parameter(inverse_softplus(cfg["clar_neg"]))
        optimizer_groups.append({
            "params": [clar_pos_raw, clar_neg_raw], "weight_decay": 0.0
        })
        optimizer = torch.optim.Adam(optimizer_groups, weight_decay=0.0)
    else:
        optimizer = torch.optim.Adam(optimizer_groups, weight_decay=0.0)
    scheduler = None
    if cfg["lr_scheduler"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])
    elif cfg["lr_scheduler"] == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=20)

    best_val_score, best_val_macro_f1 = -float("inf"), -float("inf")
    best_epoch, best_state, no_improve, history = 0, None, 0, []
    fold_rng = np.random.default_rng(seed)

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        # Cross-fitting: one optimiser step per fold; every training rating is a target
        # once per epoch and is never inside its own context graph.
        for fi in fold_rng.permutation(len(data.folds)):
            fold = data.folds[fi]
            optimizer.zero_grad(set_to_none=True)
            out = forward_context(model, fold, fold.target_edges, fold.sf_target, cfg)
            loss, _ = total_loss(out, fold.target_y, cfg=cfg, pos_weight=pos_weight)
            if cfg["use_clar"]:
                clar_pos = torch.nn.functional.softplus(clar_pos_raw) if clar_pos_raw is not None else cfg["clar_pos"]
                clar_neg = torch.nn.functional.softplus(clar_neg_raw) if clar_neg_raw is not None else cfg["clar_neg"]
                clar_loss, _, _ = clar_regularization(
                    out["node_embeddings"], fold.context_edges, data.num_nodes,
                    s=cfg["clar_s"], pos=clar_pos, neg=clar_neg,
                    seed=1729 + seed * 10007 + epoch * 97 + fi,
                    pos_edge_index=fold.pos_edges,
                )
                loss = loss + clar_loss
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += float(loss.detach().cpu()) / len(data.folds)

        logits_v = predict(model, data.eval_contexts, val_edges, sf_val_list, cfg)
        probability_v = 1.0 / (1.0 + np.exp(-np.clip(logits_v, -50, 50)))
        epoch_threshold = best_sign_threshold(y_val_np, probability_v)
        val_metrics = evaluate_binary(y_val_np, logits_v, epoch_threshold)
        row = {"epoch": epoch, "train_loss": epoch_loss,
               "lr": optimizer.param_groups[0]["lr"],
               **{f"val_{k}": v for k, v in val_metrics.items()
                  if isinstance(v, (int, float)) and v is not None}}
        history.append(row)
        current_score = float("-inf") if val_metrics["AUROC"] is None else val_metrics["AUROC"]
        current_macro_f1 = val_metrics["Macro_F1"]

        improved = (current_score > best_val_score + 1e-12 or
                    (abs(current_score - best_val_score) <= 1e-12
                     and current_macro_f1 > best_val_macro_f1 + 1e-12))
        if improved:
            best_val_score, best_val_macro_f1, best_epoch = current_score, current_macro_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if scheduler is not None:
            scheduler.step(current_score) if cfg["lr_scheduler"] == "plateau" else scheduler.step()

        logger.info(
            "%s | seed=%d | epoch=%d/%d | loss=%.5f | val AUROC=%.4f | val Macro-F1=%.4f | val Binary-F1=%.4f%s",
            run_dir.parent.name, seed, epoch, cfg["epochs"], epoch_loss,
            val_metrics["AUROC"], val_metrics["Macro_F1"], val_metrics["Binary_F1"],
            " *" if improved else "")
        if args.patience > 0 and no_improve >= args.patience:
            logger.info("Early stop: patience reached at epoch %d", epoch)
            break

    if best_state is None:
        raise RuntimeError("No valid validation checkpoint was produced.")
    model.load_state_dict(best_state)
    torch.save({"epoch": best_epoch, "model_state_dict": best_state, "config": cfg_saved},
               run_dir / "best_checkpoint.pt")

    # ---- final predictions with the restored best-validation checkpoint -------------------
    logits_v = predict(model, data.eval_contexts, val_edges, sf_val_list, cfg)
    logits_t = predict(model, data.eval_contexts, test_edges, sf_test_list, cfg)
    probability_v = 1.0 / (1.0 + np.exp(-np.clip(logits_v, -50, 50)))
    probability_t = 1.0 / (1.0 + np.exp(-np.clip(logits_t, -50, 50)))
    threshold = best_sign_threshold(y_val_np, probability_v)
    final_val = evaluate_binary(y_val_np, logits_v, threshold)
    final_test = evaluate_binary(y_test_np, logits_t, threshold)

    from diagnostics_extended import degree_bucket_binary_report
    deg_np = torch.stack([ctx.degrees for ctx in data.eval_contexts]).mean(0).detach().cpu().numpy()
    test_edge_np = data.test_edges.cpu().numpy()
    buckets = {
        "test": degree_bucket_binary_report(
            y_test_np, logits_t, probability_t,
            deg_np[test_edge_np[0]], deg_np[test_edge_np[1]], threshold,
        )
    }

    with (run_dir / "training_history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    arrays = dict(
        validation_y=(y_val_np > 0).astype(np.int64),
        validation_logits=logits_v,
        validation_probability=probability_v,
        test_y=(y_test_np > 0).astype(np.int64),
        test_logits=logits_t,
        test_probability=probability_t,
        selected_threshold=np.asarray([threshold]),
    )
    save_predictions_npz(run_dir / "predictions.npz", **arrays)

    result = {
        "run_name": run_dir.parent.name,
        "parameter": cfg_saved.get("ablation_parameter", "baseline"),
        "parameter_value": cfg_saved.get("ablation_value", "baseline"),
        "seed": seed,
        "best_epoch": best_epoch,
        "selection_metric": selection_key,
        "best_validation_selection_score": best_val_score,
        "validation": final_val,
        "test": final_test,
        "degree_buckets": buckets,
        "num_supervised_targets": int(sum(f.target_edges.size(1) for f in data.folds)),
        "seconds": time.time() - start_all,
    }
    write_json(run_dir / "metrics.json", result)
    logger.info(
        "RUN COMPLETE | %s | best epoch=%d | val AUROC=%.4f | test AUROC=%.4f | threshold=%.4f",
        run_dir.parent.name, best_epoch, final_val["AUROC"], final_test["AUROC"], threshold)
    return result


# ---------------------------------------------------------------------------
# Experiment orchestration
# ---------------------------------------------------------------------------

def make_run_specs(args):
    base = copy.deepcopy(BASELINE)
    base["epochs"] = args.epochs
    missing = [key for key in PARAMETER_SWEEP if key not in base]
    if missing:
        raise KeyError(f"PARAMETER_SWEEP keys missing from BASELINE: {missing}")

    if args.mode == "ladder":
        legacy = copy.deepcopy(base)
        legacy.update(copy.deepcopy(LEGACY_OVERRIDES))
        resolved, specs = {}, []
        for name, overrides, parent in LADDER:
            cfg = copy.deepcopy(legacy if parent is None else resolved[parent])
            cfg.update(copy.deepcopy(overrides))
            resolved[name] = cfg
            specs.append((name, cfg, "ladder", name))
        return specs

    specs = [("baseline", base, "baseline", "baseline")]
    if args.mode == "baseline":
        return specs
    for parameter, candidates in PARAMETER_SWEEP.items():
        baseline_value = base[parameter]
        for candidate in candidates:
            if candidate == baseline_value:
                continue
            cfg = copy.deepcopy(base)
            cfg[parameter] = copy.deepcopy(candidate)
            run_name = f"{parameter}__{safe_name(candidate)}"
            specs.append((run_name, cfg, parameter, candidate))
    return specs


def flatten_result(result):
    row = {
        "run_name": result["run_name"], "parameter": result["parameter"],
        "parameter_value": result["parameter_value"], "seed": result["seed"],
        "best_epoch": result["best_epoch"], "selection_metric": result["selection_metric"],
        "best_validation_selection_score": result["best_validation_selection_score"],
    }
    for split in ("validation", "test"):
        for metric in METRIC_NAMES:
            row[f"{split}_{metric}"] = result[split].get(metric)
    return row


def write_sweep_tables(results, root):
    rows = [flatten_result(r) for r in results]
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (root / "all_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Mean / std over seeds per configuration.
    numeric = [k for k in fields if k.startswith(("validation_", "test_", "best_validation"))]
    groups = {}
    for r in rows:
        groups.setdefault(r["run_name"], []).append(r)
    with (root / "seed_summary.csv").open("w", newline="") as f:
        out_fields = ["run_name", "parameter", "parameter_value", "num_seeds"] + \
            [f"{k}_{s}" for k in numeric for s in ("mean", "std")]
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        for name, grp in groups.items():
            line = {"run_name": name, "parameter": grp[0]["parameter"],
                    "parameter_value": grp[0]["parameter_value"], "num_seeds": len(grp)}
            for k in numeric:
                vals = [g[k] for g in grp if isinstance(g.get(k), (int, float)) and np.isfinite(g[k])]
                line[f"{k}_mean"] = float(np.mean(vals)) if vals else None
                line[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            writer.writerow(line)

    for parameter in PARAMETER_SWEEP:
        subset = [r for r in rows if r["parameter"] in ("baseline", parameter)]
        if len(subset) > 1:
            with (root / f"{parameter}_comparison.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(subset)


def make_plots(results, root):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        logging.getLogger("OAT").warning("Plotting unavailable: %s", exc)
        return

    plot_metrics = ["AUROC", "Accuracy", "Binary_F1", "Micro_F1", "Macro_F1"]
    for parameter in PARAMETER_SWEEP:
        selected = [r for r in results if r["parameter"] in ("baseline", parameter)]
        if len(selected) < 2:
            continue
        base_value = BASELINE[parameter]
        try:
            float(base_value)
        except (TypeError, ValueError):
            continue  # categorical / list parameters: see the comparison CSVs instead
        grouped = {}
        for result in selected:
            xval = base_value if result["parameter"] == "baseline" else result["parameter_value"]
            try:
                float(xval)
            except (TypeError, ValueError):
                continue
            grouped.setdefault(str(xval), {"x": xval, "results": []})["results"].append(result)
        points = sorted(grouped.values(), key=lambda item: float(item["x"]))
        for split in ("validation", "test"):
            for metric in plot_metrics:
                xs, means, stds = [], [], []
                for point in points:
                    values = [r[split].get(metric) for r in point["results"]
                              if r[split].get(metric) is not None and np.isfinite(r[split].get(metric))]
                    if not values:
                        continue
                    xs.append(float(point["x"]))
                    means.append(float(np.mean(values)))
                    stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
                if len(xs) < 2:
                    continue
                fig, ax = plt.subplots(figsize=(7.2, 4.6))
                ax.errorbar(xs, means, yerr=stds, marker="o", capsize=3)
                ax.axvline(float(base_value), linestyle="--", linewidth=1, label="Baseline value")
                ax.set_xlabel(parameter)
                ax.set_ylabel(metric)
                ax.set_title(f"{split.title()} {metric} vs {parameter}")
                ax.grid(True, alpha=0.25)
                ax.legend()
                fig.tight_layout()
                plot_dir = root / "plots" / parameter
                plot_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(plot_dir / f"{split}_{metric}.png", dpi=200)
                plt.close(fig)


def _fmt(value):
    return f"{value:.4f}" if isinstance(value, (int, float)) and np.isfinite(value) else "—"


def write_report(results, root, specs, seeds, mode):
    lines = [
        "| Configuration | Seeds | Val AUROC | Val Macro-F1 | Test AUROC | Test Macro-F1 | Test Binary-F1 | Test Micro-F1 | Test Neg-F1 | Test Neg-Recall |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    groups = {}
    for r in results:
        groups.setdefault(r["run_name"], []).append(r)
    for name, _, _, _ in specs:
        grp = groups.get(name)
        if not grp:
            lines.append(f"| {name} | 0 | — | — | — | — | — | — | — | — |")
            continue

        def mean(path):
            vals = [path(r) for r in grp]
            vals = [v for v in vals if isinstance(v, (int, float)) and np.isfinite(v)]
            return float(np.mean(vals)) if vals else None
        lines.append(
            f"| {name} | {len(grp)} | {_fmt(mean(lambda r: r['best_validation_selection_score']))} | "
            f"{_fmt(mean(lambda r: r['validation'].get('Macro_F1')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('AUROC')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('Macro_F1')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('Binary_F1')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('Micro_F1')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('Neg_F1')))} | "
            f"{_fmt(mean(lambda r: r['test'].get('Neg_Recall')))} |")
    lines += [
        "", "## Per-run diagnostics", "",
    ]
    (root / "EXPERIMENT_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Provide one or more unique seeds.")

    specs = make_run_specs(args)
    if args.max_runs > 0:
        specs = specs[:args.max_runs]
    total_runs = len(specs) * len(args.seeds)

    root = Path(args.output_dir) / f"{args.experiment_name}_{time.strftime('%Y%m%d_%H%M%S')}"
    root.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(root / "master.log", encoding="utf-8"), logging.StreamHandler()],
        force=True,
    )
    logger = logging.getLogger("OAT")
    logging.getLogger("BUDDY.hashing").setLevel(logging.WARNING)  # one INFO line per hop is noise

    write_json(root / "baseline_config.json", BASELINE)
    write_json(root / "sweep_definition.json", {
        "mode": args.mode, "baseline": BASELINE, "legacy_overrides": LEGACY_OVERRIDES,
        "ladder": [(n, o, p) for n, o, p in LADDER],
        "parameter_sweep": PARAMETER_SWEEP, "seeds": args.seeds, "epochs": args.epochs,
        "scheduled_configurations": len(specs), "scheduled_trainings": total_runs,
        "selection": "max validation AUROC; validation Macro-F1 breaks ties",
    })

    logger.info("Study starting | mode=%s | configs=%d | seeds=%s | total trainings=%d",
                args.mode, len(specs), args.seeds, total_runs)
    logger.info("Output: %s", root.resolve())

    results, failures = [], []
    for index, (run_name, cfg, parameter, value) in enumerate(specs, start=1):
        for seed in args.seeds:
            run_dir = root / parameter / run_name / f"seed_{seed}"
            run_dir.parent.mkdir(parents=True, exist_ok=True)
            logger.info("STUDY PROGRESS: configuration %d/%d, seed=%d", index, len(specs), seed)
            try:
                cfg_run = copy.deepcopy(cfg)
                cfg_run["ablation_parameter"] = parameter
                cfg_run["ablation_value"] = value
                result = run_single(args, cfg_run, seed, run_dir, logger)
                result["run_name"] = run_name  # group seeds of one configuration together
                results.append(result)
                write_sweep_tables(results, root)
            except Exception as exc:
                logger.exception("FAILED: %s seed=%d: %s", run_name, seed, exc)
                failures.append({"run_name": run_name, "parameter": parameter,
                                 "value": value, "seed": seed, "error": repr(exc)})
                write_json(root / "failures.json", failures)
                continue

    write_sweep_tables(results, root)
    make_plots(results, root)
    write_report(results, root, specs, args.seeds, args.mode)
    write_json(root / "failures.json", failures)
    logger.info("Study finished: %d successful runs, %d failures.", len(results), len(failures))
    logger.info("Study outputs: %s", root.resolve())
    if failures:
        logger.warning("Inspect failures.json and master.log for failed configurations.")


if __name__ == "__main__":
    main()