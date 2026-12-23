from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data.bitcoin_alpha import (
    BitcoinAlphaData, FoldData, EvalContext,
    RATING_CLASSES, _grouped_split_indices,
)


def _make_signed_data(frame, seed, train_ratio, val_ratio, test_ratio,
                      crossfit_folds, stratified_split, eval_context,
                      rating_scale, is_weighted, timestamp_col="timestamp",
                      train_context_ratio=0.80):
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.")
    if train_ratio <= 0 or val_ratio < 0 or test_ratio < 0:
        raise ValueError("Invalid split ratios.")
    if crossfit_folds < 1:
        raise ValueError("crossfit_folds must be >= 1")
    if eval_context not in ("full", "fold_ensemble"):
        raise ValueError("Invalid eval_context")
    if crossfit_folds == 1 and not 0.0 < train_context_ratio < 1.0:
        raise ValueError("train_context_ratio must be between 0 and 1")
    frame = frame.dropna(subset=["source", "target", "rating"]).copy()
    frame["rating"] = pd.to_numeric(frame["rating"], errors="raise")
    frame = frame[frame["rating"] != 0].copy()
    if frame.empty:
        raise ValueError("Signed dataset contains no usable edges")
    nodes = pd.Index(pd.unique(pd.concat([frame["source"], frame["target"]], ignore_index=True)))
    mapping = {node: i for i, node in enumerate(nodes)}
    src = frame["source"].map(mapping).to_numpy()
    dst = frame["target"].map(mapping).to_numpy()
    ratings = torch.tensor(frame["rating"].to_numpy(dtype=float), dtype=torch.float32)
    edges = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    num_nodes, num_edges = len(nodes), edges.size(1)
    _, class_ids_all = np.unique(ratings.numpy(), return_inverse=True)
    split_class_ids = class_ids_all if stratified_split else None
    train_ids, val_ids, test_ids = _grouped_split_indices(
        edges, [train_ratio, val_ratio, test_ratio], seed, class_ids=split_class_ids)
    train_edges = edges[:, train_ids]
    train_y = ratings[train_ids]
    train_cls = class_ids_all[train_ids.numpy()] if stratified_split else None
    if crossfit_folds == 1:
        train_parts = _grouped_split_indices(
            train_edges, [train_context_ratio, 1.0 - train_context_ratio],
            seed + 1, class_ids=train_cls)
        fold_target_ids = [train_parts[1]]
    else:
        train_parts = _grouped_split_indices(
            train_edges, [1.0 / crossfit_folds] * crossfit_folds,
            seed + 1, class_ids=train_cls)
        fold_target_ids = train_parts
    folds = []
    for target in fold_target_ids:
        keep = torch.ones(train_edges.size(1), dtype=torch.bool)
        keep[target] = False
        folds.append(FoldData(
            context_edges=train_edges[:, keep].contiguous(), context_y=train_y[keep].contiguous(),
            target_edges=train_edges[:, torch.as_tensor(target, dtype=torch.long)].contiguous(),
            target_y=train_y[torch.as_tensor(target, dtype=torch.long)].contiguous()))
    eval_contexts = ([EvalContext(context_edges=train_edges, context_y=train_y)]
                     if eval_context == "full" else
                     [EvalContext(context_edges=f.context_edges, context_y=f.context_y) for f in folds])
    timestamps = frame[timestamp_col].to_numpy(copy=True)
    data = BitcoinAlphaData(
        num_nodes=num_nodes, num_edges=num_edges, node_to_id=mapping,
        id_to_node=nodes.tolist(), train_edges=train_edges, train_y=train_y,
        val_edges=edges[:, val_ids], val_y=ratings[val_ids],
        test_edges=edges[:, test_ids], test_y=ratings[test_ids],
        all_edges=edges, all_y=ratings,
        source_ids=frame["source"].to_numpy(copy=True),
        target_ids=frame["target"].to_numpy(copy=True),
        timestamps=timestamps, edge_splits=np.full(num_edges, "test", dtype="<U10"),
        folds=folds, eval_contexts=eval_contexts)
    data.edge_splits[train_ids] = "train"
    data.edge_splits[val_ids] = "validation"
    data.rating_scale = rating_scale
    data.is_weighted = is_weighted
    return data


def load_bitcoin_otc_csv(csv_path, seed=1, train_ratio=0.80, val_ratio=0.10,
                         test_ratio=0.10, crossfit_folds=5,
                         stratified_split=True, eval_context="full",
                         train_context_ratio=0.80, **kwargs):
    frame = pd.read_csv(csv_path, header=None, names=["source", "target", "rating", "timestamp"])
    return _make_signed_data(frame, seed, train_ratio, val_ratio, test_ratio,
                             crossfit_folds, stratified_split, eval_context, 10.0, True,
                             train_context_ratio=train_context_ratio)


def _load_snap_signed(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.replace(",", "\t").split()
            if len(parts) < 3:
                continue
            rows.append((parts[0], parts[1], float(parts[2]), 0))
    return pd.DataFrame(rows, columns=["source", "target", "rating", "timestamp"])


def load_slashdot_txt(txt_path, seed=1, train_ratio=0.80, val_ratio=0.10,
                      test_ratio=0.10, crossfit_folds=5,
                      stratified_split=True, eval_context="full",
                      train_context_ratio=0.80, **kwargs):
    frame = _load_snap_signed(txt_path)
    return _make_signed_data(frame, seed, train_ratio, val_ratio, test_ratio,
                             crossfit_folds, stratified_split, eval_context, 1.0, False,
                             train_context_ratio=train_context_ratio)


def load_epinions_txt(txt_path, seed=1, train_ratio=0.80, val_ratio=0.10,
                      test_ratio=0.10, crossfit_folds=5,
                      stratified_split=True, eval_context="full",
                      train_context_ratio=0.80, **kwargs):
    frame = _load_snap_signed(txt_path)
    return _make_signed_data(frame, seed, train_ratio, val_ratio, test_ratio,
                             crossfit_folds, stratified_split, eval_context, 1.0, False,
                             train_context_ratio=train_context_ratio)


def load_signed_dataset(dataset_name, path, split_mode="pair_stratified", **kwargs):
    if split_mode != "pair_stratified":
        raise ValueError(split_mode)
    loaders = {
        "bitcoin_alpha": None,
        "bitcoin_otc": load_bitcoin_otc_csv,
        "slashdot": load_slashdot_txt,
        "epinions": load_epinions_txt,
    }
    if dataset_name == "bitcoin_alpha":
        from data.bitcoin_alpha import load_bitcoin_alpha_csv
        return load_bitcoin_alpha_csv(path, **kwargs)
    if dataset_name not in loaders:
        raise ValueError(dataset_name)
    return loaders[dataset_name](path, **kwargs)
