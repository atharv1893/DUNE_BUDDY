"""Leakage-aware Bitcoin Alpha data pipeline for DUNE + BUDDY.

What this module does (and what changed versus the first version)
-----------------------------------------------------------------
1. Group-stratified train/val/test split. Reverse edges and duplicate rows of an
   unordered node pair always stay together (no leakage), but whole pair-groups are
   assigned so that every rating class is spread across partitions according to the
   split ratios (rare classes first).
2. Cross-fitted supervision. The training partition is cut into K pair-grouped folds.
   For fold k, the other K-1 folds form the *context graph* and fold k provides the
   supervised targets. Over the K folds every training rating becomes a target once
   (previously only ~20% did). K=1 reproduces the old single 80/20 context/target split.
3. Signed context. Context ratings are kept and used for node features, for separate
   positive / negative graph channels, and for signed + directional BUDDY sketches.
   The rating of a query edge is never used as an input.
4. Direction-aware BUDDY sketches: in/out neighbourhood tables, built separately for
   all / positive / negative context edges.
5. Full-edge inference. Every original CSV row is retained and can be queried against
   the training-partition context, without inserting validation/test ratings.
"""

from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch

# Bitcoin Alpha has 20 non-zero integer rating classes.
RATING_CLASSES = np.asarray(
    [-10, -9, -8, -7, -6, -5, -4, -3, -2, -1,
       1,  2,  3,  4,  5,  6,  7,  8,  9, 10],
    dtype=np.int64,
)
NUM_CLASSES = len(RATING_CLASSES)

RARE_CLASS_MAX_SUPPORT = 1000   # classes at most this large are placed first and alone

ALL_STRUCTURAL_SETS = (
    "all_ii", "all_oo", "all_io", "all_oi",
    "pos_ii", "pos_oo", "neg_ii", "neg_oo",
    "pos_io", "pos_oi", "neg_io", "neg_oi",
    "pn_io", "np_io", "pn_oi", "np_oi",
)
LEGACY_STRUCTURAL_SETS = ("all_ii",)


def rating_to_class_ids(ratings):
    """Map exact Bitcoin Alpha ratings to class ids in RATING_CLASSES."""
    values = np.asarray(ratings).reshape(-1)
    distances = np.abs(values[:, None] - RATING_CLASSES[None, :])
    ids = distances.argmin(axis=1)
    if not np.allclose(values, RATING_CLASSES[ids]):
        bad = np.unique(values[~np.isclose(values, RATING_CLASSES[ids])])
        raise ValueError(f"Unexpected Bitcoin Alpha rating values: {bad[:20]}")
    return ids.astype(np.int64)


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class ContextData:
    """A context graph plus the edges that will be queried against it."""
    context_edges: torch.Tensor            # [2, E_ctx]
    context_y: torch.Tensor                # [E_ctx] context ratings (inputs, signed)
    # Filled by prepare_context():
    x: Optional[torch.Tensor] = None       # [N, F] context-only node features
    degrees: Optional[torch.Tensor] = None  # [N] total context degree
    pos_edges: Optional[torch.Tensor] = None
    neg_edges: Optional[torch.Tensor] = None
    all_weights: Optional[torch.Tensor] = None
    pos_weights: Optional[torch.Tensor] = None
    neg_weights: Optional[torch.Tensor] = None


@dataclass
class FoldData(ContextData):
    target_edges: torch.Tensor = None      # [2, E_tgt]
    target_y: torch.Tensor = None          # [E_tgt]
    sf_target: Optional[torch.Tensor] = None


@dataclass
class EvalContext(ContextData):
    sf_val: Optional[torch.Tensor] = None
    sf_test: Optional[torch.Tensor] = None
    sf_all: Optional[torch.Tensor] = None


@dataclass
class BitcoinAlphaData:
    num_nodes: int
    num_edges: int
    node_to_id: dict
    id_to_node: list
    train_edges: torch.Tensor              # whole training partition
    train_y: torch.Tensor
    val_edges: torch.Tensor
    val_y: torch.Tensor
    test_edges: torch.Tensor
    test_y: torch.Tensor
    all_edges: torch.Tensor
    all_y: torch.Tensor
    source_ids: np.ndarray
    target_ids: np.ndarray
    timestamps: np.ndarray
    edge_splits: np.ndarray
    folds: List[FoldData] = field(default_factory=list)
    eval_contexts: List[EvalContext] = field(default_factory=list)

    def all_training_labels(self):
        """Every training-partition rating (each is a supervised target once)."""
        return torch.cat([f.target_y for f in self.folds])


# ---------------------------------------------------------------------------
# Splitting
# ---------------------------------------------------------------------------

def _find_column(columns, candidates, kind):
    lower_to_original = {str(c).lower(): c for c in columns}
    for candidate in candidates:
        if candidate in lower_to_original:
            return lower_to_original[candidate]
    raise ValueError(
        f"Could not identify {kind} column. Available columns: {list(columns)}"
    )


def _pair_groups(edge_index):
    src = edge_index[0].cpu().numpy()
    dst = edge_index[1].cpu().numpy()
    groups = {}
    for idx, (u, v) in enumerate(zip(src, dst)):
        key = (min(int(u), int(v)), max(int(u), int(v)))
        groups.setdefault(key, []).append(idx)
    return groups


def _grouped_split_indices(edge_index, ratios, seed, class_ids=None):
    """
    Split edges by unordered node pair (u->v, v->u and duplicates stay together).

    If ``class_ids`` is given the split is *group-stratified*: complete pair groups
    are assigned to the partition with the largest relative per-class deficit,
    processing groups that contain the rarest classes first. Classes with at least
    as many records as partitions get at least one record in every partition.
    """
    num_edges = edge_index.size(1)
    n_splits = len(ratios)
    if num_edges == 0:
        return [np.empty(0, dtype=np.int64) for _ in ratios]
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to 1.")

    groups = _pair_groups(edge_index)
    rng = np.random.default_rng(seed)
    keys = list(groups.keys())
    rng.shuffle(keys)
    assigned = [[] for _ in ratios]
    ratios_arr = np.asarray(ratios, dtype=float)

    if class_ids is None:
        targets = ratios_arr * num_edges
        counts = np.zeros(n_splits, dtype=float)
        for key in keys:
            indices = groups[key]
            split_id = int(np.argmax(targets - counts))
            assigned[split_id].extend(indices)
            counts[split_id] += len(indices)
    else:
        class_ids = np.asarray(class_ids)
        num_classes = int(class_ids.max()) + 1
        gvec = np.stack([
            np.bincount(class_ids[groups[k]], minlength=num_classes) for k in keys
        ]).astype(float)                                   # [G, C]
        totals = gvec.sum(axis=0)                          # [C]
        targets = ratios_arr[:, None] * totals[None, :]    # [S, C]
        # Every partition gets >= 1 record of a class when the class is large enough.
        for c in range(num_classes):
            if totals[c] >= n_splits:
                t = np.maximum(targets[:, c], 1.0)
                excess = t.sum() - totals[c]
                if excess > 1e-9:
                    t[int(np.argmax(t))] -= excess
                targets[:, c] = t
        inv_tot = 1.0 / np.maximum(totals, 1.0)
        rarest = np.where(gvec > 0, totals[None, :], np.inf).argmin(axis=1)   # [G]
        rarity = totals[rarest]
        order = np.argsort(rarity, kind="stable")   # stable: ties keep the shuffled order
        counts = np.zeros((n_splits, num_classes), dtype=float)
        edge_counts = np.zeros(n_splits, dtype=float)
        edge_targets = ratios_arr * num_edges
        for g in order:
            deficit = (targets - counts) * inv_tot[None, :]          # relative deficit [S, C]
            if rarity[g] <= RARE_CLASS_MAX_SUPPORT:
                # Phase 1: a rare class decides on its own. Mixed groups must not be
                # dragged to the training side by the abundant classes they also contain.
                score = deficit[:, rarest[g]] * gvec[g, rarest[g]]
            else:
                # Phase 2: abundant classes, balanced jointly by relative deficit.
                score = (deficit * gvec[g][None, :]).sum(axis=1)
            score = score + 1e-9 * (edge_targets - edge_counts)      # tie-break
            split_id = int(np.argmax(score))
            assigned[split_id].extend(groups[keys[g]])
            counts[split_id] += gvec[g]
            edge_counts[split_id] += len(groups[keys[g]])

    return [np.asarray(sorted(ix), dtype=np.int64) for ix in assigned]


def split_class_support(y_by_split: Dict[str, torch.Tensor]):
    """Return {split: [count per RATING_CLASSES entry]} for reporting."""
    out = {}
    for name, y in y_by_split.items():
        ids = rating_to_class_ids(y.cpu().numpy())
        out[name] = np.bincount(ids, minlength=NUM_CLASSES).astype(int).tolist()
    return out


# ---------------------------------------------------------------------------
# Context-only node features
# ---------------------------------------------------------------------------

def _degree_features(edge_index, num_nodes):
    """Legacy unsigned degree features (kept for the E0 reference run)."""
    if edge_index.numel() == 0:
        in_degree = torch.zeros(num_nodes, dtype=torch.float32, device=edge_index.device)
        out_degree = torch.zeros(num_nodes, dtype=torch.float32, device=edge_index.device)
    else:
        src, dst = edge_index
        out_degree = torch.bincount(src, minlength=num_nodes).float()
        in_degree = torch.bincount(dst, minlength=num_nodes).float()
    return torch.stack(
        [in_degree, out_degree, in_degree + out_degree,
         torch.log1p(in_degree), torch.log1p(out_degree)], dim=1)


def signed_node_features(edge_index, ratings, num_nodes):
    """
    Signed, direction-aware, log-scaled node features from CONTEXT edges only.

    Per direction (in / out):
      log1p(#positive), log1p(#negative), mean rating / 10, mean |rating| / 10,
      positive fraction, log1p(#strong positive (>=5)), log1p(#strong negative (<=-5))
    plus log1p(total degree), an 'isolated in context' flag, and four signed
    PageRank features -> 20 features.
    No raw degrees enter the network, so no normalisation statistics are needed.
    """
    r = ratings.float()
    src, dst = edge_index

    def aggregate(idx):
        def count(mask):
            return torch.bincount(idx, weights=mask.float(), minlength=num_nodes)
        n_all = count(torch.ones_like(r, dtype=torch.bool))
        n_pos, n_neg = count(r > 0), count(r < 0)
        n_sp, n_sn = count(r >= 5), count(r <= -5)
        sum_r = torch.bincount(idx, weights=r, minlength=num_nodes)
        sum_abs = torch.bincount(idx, weights=r.abs(), minlength=num_nodes)
        denom = n_all.clamp_min(1.0)
        feats = torch.stack([
            torch.log1p(n_pos), torch.log1p(n_neg),
            sum_r / denom / 10.0, sum_abs / denom / 10.0,
            n_pos / denom, torch.log1p(n_sp), torch.log1p(n_sn),
        ], dim=1)
        return feats, n_all

    if edge_index.numel() == 0:
        return torch.zeros(num_nodes, 20, dtype=torch.float32, device=edge_index.device)
    f_in, n_in = aggregate(dst)    # ratings received
    f_out, n_out = aggregate(src)  # ratings given
    total = n_in + n_out
    pr_feats = _signed_pagerank(edge_index, ratings, num_nodes)
    return torch.cat([
        f_in, f_out, torch.log1p(total).unsqueeze(1),
        (total == 0).float().unsqueeze(1), pr_feats,
    ], dim=1)


def _signed_pagerank(edge_index, ratings, num_nodes, iters=15, alpha=0.85):
    if edge_index.numel() == 0:
        return torch.zeros(num_nodes, 4, dtype=ratings.dtype, device=ratings.device)

    def pr(edges, weights):
        if edges.numel() == 0:
            return torch.zeros(num_nodes, dtype=weights.dtype, device=weights.device)
        src, dst = edges
        out_w = torch.bincount(src, weights=weights, minlength=num_nodes)
        dangling = out_w == 0
        norm_w = weights / out_w.clamp_min(1e-8)[src]
        rank = torch.full((num_nodes,), 1.0 / max(num_nodes, 1), device=weights.device)
        for _ in range(iters):
            next_rank = torch.zeros_like(rank)
            next_rank.index_add_(0, dst, rank[src] * norm_w)
            dangling_mass = rank[dangling].sum()
            n = max(num_nodes, 1)
            rank = alpha * (next_rank + dangling_mass / n) + (1.0 - alpha) / n
        return torch.log1p(rank * num_nodes)

    pos_mask = ratings > 0
    neg_mask = ratings < 0
    pos_edges = edge_index[:, pos_mask]
    neg_edges = edge_index[:, neg_mask]
    pos_weights = ratings[pos_mask].float() / 10.0
    neg_weights = ratings[neg_mask].abs().float() / 10.0

    return torch.stack([
        pr(pos_edges, pos_weights),
        pr(pos_edges.flip(0), pos_weights),
        pr(neg_edges, neg_weights),
        pr(neg_edges.flip(0), neg_weights),
    ], dim=1)


# ---------------------------------------------------------------------------
# BUDDY structural features (directional and signed)
# ---------------------------------------------------------------------------

def parse_structural_set(name):
    """Parse a structural set into the source and destination polarity/direction."""
    pol, dirs = name.split("_")
    if len(dirs) != 2 or any(d not in "io" for d in dirs):
        raise ValueError(f"Bad structural set name: {name}")
    polarity_map = {
        "all": ("all", "all"),
        "pos": ("pos", "pos"),
        "neg": ("neg", "neg"),
        "pn": ("pos", "neg"),
        "np": ("neg", "pos"),
    }
    if pol not in polarity_map:
        raise ValueError(f"Bad structural set name: {name}")
    source_pol, dest_pol = polarity_map[pol]
    return (source_pol, dirs[0]), (dest_pol, dirs[1])


def build_structural_features(
    context_edges, context_y, num_nodes, queries: Dict[str, torch.Tensor],
    structural_sets=LEGACY_STRUCTURAL_SETS, max_hash_hops=2, minhash_num_perm=128,
    hll_p=8, use_zero_one=True, floor_sf=True, batch_size=100_000,
):
    """
    BUDDY query features from CONTEXT-ONLY hash tables. For each name in
    ``structural_sets`` (e.g. 'neg_io') the source's sketch comes from the
    in ('i') / out ('o') neighbourhood and the destination's likewise, using
    all / positive / negative context edges.
    Returns {query_name: [num_queries, len(structural_sets) * hops*(hops+2)]}.
    """
    if max_hash_hops not in (1, 2, 3):
        raise ValueError("max_hash_hops must be 1, 2, or 3.")
    from BUDDY.hashing import ElphHashes

    args = SimpleNamespace(
        max_hash_hops=max_hash_hops, floor_sf=floor_sf,
        minhash_num_perm=minhash_num_perm, hll_p=hll_p, use_zero_one=use_zero_one,
    )
    hasher = ElphHashes(args)
    parsed = [parse_structural_set(n) for n in structural_sets]
    needed = {pair for parsed_pair in parsed for pair in parsed_pair}

    masks = {"all": torch.ones_like(context_y, dtype=torch.bool),
             "pos": context_y > 0, "neg": context_y < 0}
    tables = {}
    for pol, d in needed:
        e = context_edges[:, masks[pol]]
        if d == "o":
            e = e.flip(0)   # source_to_target flow then aggregates out-neighbours
        tables[(pol, d)] = hasher.build_hash_tables(num_nodes, e)

    dim = max_hash_hops * (max_hash_hops + 2)
    out = {}
    for qname, q in queries.items():
        links = q.t().contiguous()
        if links.numel() == 0:
            out[qname] = torch.empty((0, len(parsed) * dim), dtype=torch.float32)
            continue
        feats = []
        for (source_pol, source_dir), (dest_pol, dest_dir) in parsed:
            ht_s, c_s = tables[(source_pol, source_dir)]
            ht_d, c_d = tables[(dest_pol, dest_dir)]
            feats.append(hasher.get_subgraph_features(
                links, ht_s, c_s, batch_size=batch_size,
                dst_hash_table=ht_d, dst_cards=c_d, show_progress=False,
            ).float())
        out[qname] = torch.cat(feats, dim=1)
    return out


# ---------------------------------------------------------------------------
# Loading and preparation
# ---------------------------------------------------------------------------

def load_bitcoin_alpha_csv(
    csv_path,
    seed: int = 1,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    train_context_ratio: float = 0.80,
    crossfit_folds: int = 5,
    stratified_split: bool = True,
    eval_context: str = "full",
    source_column: Optional[str] = None,
    target_column: Optional[str] = None,
    rating_column: Optional[str] = None,
) -> BitcoinAlphaData:
    """
    Parameters
    ----------
    crossfit_folds : K >= 2 -> K-fold cross-fitting (all training ratings become targets once);
                     K == 1 -> legacy single split (``train_context_ratio`` context / rest targets).
    stratified_split : group-stratified train/val/test and fold assignment.
    eval_context : 'full'          -> validation/test queries use the whole training partition
                                      as context (one context);
                   'fold_ensemble' -> use each fold's context (matches training density);
                                      predictions are averaged by the trainer.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Dataset split ratios must sum to 1.")
    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Invalid dataset split ratios.")
    if crossfit_folds < 1:
        raise ValueError("crossfit_folds must be >= 1")
    if crossfit_folds == 1 and not 0.0 < train_context_ratio < 1.0:
        raise ValueError("train_context_ratio must be between 0 and 1.")
    if eval_context not in ("full", "fold_ensemble"):
        raise ValueError("eval_context must be 'full' or 'fold_ensemble'")

    frame = pd.read_csv(Path(csv_path), header=None,
                        names=["source", "target", "rating", "timestamp"])
    src_col = source_column or _find_column(
        frame.columns, ["source", "src", "source_node", "node1", "from"], "source")
    dst_col = target_column or _find_column(
        frame.columns, ["target", "dst", "target_node", "node2", "to"], "target")
    rating_col = rating_column or _find_column(
        frame.columns, ["rating", "weight", "sign", "label"], "rating")

    frame = frame[[src_col, dst_col, rating_col, "timestamp"]].dropna().copy()
    if frame.empty:
        raise ValueError("CSV contains no usable edges.")
    frame[rating_col] = pd.to_numeric(frame[rating_col], errors="raise")

    nodes = pd.Index(pd.unique(pd.concat(
        [frame[src_col], frame[dst_col]], ignore_index=True)))
    node_to_id = {node: idx for idx, node in enumerate(nodes.tolist())}
    src = frame[src_col].map(node_to_id).to_numpy()
    dst = frame[dst_col].map(node_to_id).to_numpy()

    edge_index_all = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    ratings = torch.tensor(frame[rating_col].to_numpy(), dtype=torch.float32)
    source_ids = frame[src_col].to_numpy(copy=True)
    target_ids = frame[dst_col].to_numpy(copy=True)
    timestamps = frame["timestamp"].to_numpy(copy=True)
    class_ids_all = rating_to_class_ids(ratings.numpy())
    num_nodes, num_edges = len(nodes), edge_index_all.size(1)

    # Stage 1: pair-aware (and class-stratified) train / val / test split.
    train_ids, val_ids, test_ids = _grouped_split_indices(
        edge_index_all, [train_ratio, val_ratio, test_ratio], seed,
        class_ids=class_ids_all if stratified_split else None)
    train_ids, val_ids, test_ids = (
        torch.as_tensor(a, dtype=torch.long) for a in (train_ids, val_ids, test_ids))

    train_edges = edge_index_all[:, train_ids]
    train_y = ratings[train_ids]
    train_cls = class_ids_all[train_ids.numpy()]

    # Stage 2: cross-fitted context / target folds inside the training partition.
    if crossfit_folds == 1:
        ratios = [train_context_ratio, 1.0 - train_context_ratio]
        parts = _grouped_split_indices(
            train_edges, ratios, seed + 1,
            class_ids=train_cls if stratified_split else None)
        fold_target_ids = [parts[1]]
    else:
        parts = _grouped_split_indices(
            train_edges, [1.0 / crossfit_folds] * crossfit_folds, seed + 1,
            class_ids=train_cls if stratified_split else None)
        fold_target_ids = parts

    folds = []
    for tgt_local in fold_target_ids:
        tgt_local = torch.as_tensor(tgt_local, dtype=torch.long)
        keep = torch.ones(train_edges.size(1), dtype=torch.bool)
        keep[tgt_local] = False
        folds.append(FoldData(
            context_edges=train_edges[:, keep].contiguous(),
            context_y=train_y[keep].contiguous(),
            target_edges=train_edges[:, tgt_local].contiguous(),
            target_y=train_y[tgt_local].contiguous(),
        ))

    if eval_context == "full":
        eval_contexts = [EvalContext(context_edges=train_edges.contiguous(),
                                     context_y=train_y.contiguous())]
    else:
        eval_contexts = [EvalContext(context_edges=f.context_edges,
                                     context_y=f.context_y) for f in folds]

    edge_splits = np.full(num_edges, "test", dtype="<U10")
    edge_splits[train_ids.numpy()] = "train"
    edge_splits[val_ids.numpy()] = "validation"

    return BitcoinAlphaData(
        num_nodes=num_nodes, num_edges=num_edges,
        node_to_id=node_to_id, id_to_node=nodes.tolist(),
        train_edges=train_edges.contiguous(), train_y=train_y.contiguous(),
        val_edges=edge_index_all[:, val_ids].contiguous(), val_y=ratings[val_ids].contiguous(),
        test_edges=edge_index_all[:, test_ids].contiguous(), test_y=ratings[test_ids].contiguous(),
        all_edges=edge_index_all.contiguous(), all_y=ratings.contiguous(),
        source_ids=source_ids, target_ids=target_ids, timestamps=timestamps,
        edge_splits=edge_splits,
        folds=folds, eval_contexts=eval_contexts,
    )


def prepare_contexts(data: BitcoinAlphaData, cfg, hash_batch_size=100_000):
    """Compute context-only features for training, evaluation and all-edge queries."""
    n = data.num_nodes
    sets = tuple(cfg["structural_sets"])
    sparams = dict(
        structural_sets=sets, max_hash_hops=cfg["max_hash_hops"],
        minhash_num_perm=cfg["minhash_num_perm"], hll_p=cfg["hll_p"],
        use_zero_one=cfg["use_zero_one"], floor_sf=cfg["floor_sf"],
        batch_size=hash_batch_size,
    )

    def common(ctx: ContextData):
        if cfg["node_features"] == "signed":
            ctx.x = signed_node_features(ctx.context_edges, ctx.context_y, n)
        elif cfg["node_features"] == "legacy":
            ctx.x = _degree_features(ctx.context_edges, n)
        else:
            raise ValueError("node_features must be 'signed' or 'legacy'")
        deg = torch.bincount(ctx.context_edges.flatten(), minlength=n).float()
        ctx.degrees = deg
        ctx.pos_edges = ctx.context_edges[:, ctx.context_y > 0].contiguous()
        ctx.neg_edges = ctx.context_edges[:, ctx.context_y < 0].contiguous()
        ctx.all_weights = (ctx.context_y.abs().float() / 10.0).contiguous()
        ctx.pos_weights = (ctx.context_y[ctx.context_y > 0].float() / 10.0).contiguous()
        ctx.neg_weights = (ctx.context_y[ctx.context_y < 0].abs().float() / 10.0).contiguous()

    for fold in data.folds:
        common(fold)
        fold.sf_target = build_structural_features(
            fold.context_edges, fold.context_y, n,
            {"t": fold.target_edges}, **sparams)["t"]
    for ctx in data.eval_contexts:
        common(ctx)
        sf = build_structural_features(
            ctx.context_edges, ctx.context_y, n,
            {"val": data.val_edges, "test": data.test_edges, "all": data.all_edges},
            **sparams)
        ctx.sf_val, ctx.sf_test, ctx.sf_all = sf["val"], sf["test"], sf["all"]
    return data