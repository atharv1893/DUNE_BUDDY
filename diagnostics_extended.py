import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def evaluate_binary_full(y_np, logits_np, threshold=0.5):
    import train
    y = (np.asarray(y_np).reshape(-1) > 0).astype(int)
    logits = np.asarray(logits_np).reshape(-1)
    if y.size == 0:
        return {"AUROC": None, "PR_AUC": None, "Neg_PR_AUC": None,
                "Balanced_Accuracy": None, "Brier_Score": None, "ECE": 0.0,
                "Reliability": []}
    base = train.evaluate_binary(y_np, logits_np, threshold)
    prob = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    pr_auc = average_precision_score(y, prob) if len(np.unique(y)) > 1 else None
    neg_pr_auc = average_precision_score(1-y, 1-prob) if len(np.unique(y)) > 1 else None
    pred = prob >= threshold
    bins = np.linspace(0, 1, 16)
    ids = np.digitize(prob, bins) - 1
    ids = np.clip(ids, 0, 14)
    reliability, counts = [], []
    ece = 0.0
    for i in range(15):
        mask = ids == i
        counts.append(int(mask.sum()))
        if mask.any():
            accuracy = float(y[mask].mean())
            confidence = float(prob[mask].mean())
            reliability.append({"bin": i, "accuracy": accuracy, "confidence": confidence,
                                "count": int(mask.sum())})
            ece += mask.mean() * abs(accuracy - confidence)
        else:
            reliability.append({"bin": i, "accuracy": None, "confidence": None, "count": 0})
    base.update({
        "PR_AUC": pr_auc, "Neg_PR_AUC": neg_pr_auc,
        "Balanced_Accuracy": float(balanced_accuracy_score(y, pred)),
        "Neg_Precision": float(precision_score(y, pred, pos_label=0, zero_division=0)),
        "Neg_Recall": float(recall_score(y, pred, pos_label=0, zero_division=0)),
        "Neg_F1": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "Brier_Score": float(brier_score_loss(y, prob)),
        "ECE": float(ece), "Reliability": reliability,
    })
    return base


def degree_bucket_binary_report(y_int, logits_np, prob_np, deg_src, deg_dst, threshold):
    y = (np.asarray(y_int).reshape(-1) > 0).astype(int)
    if prob_np is None:
        logits = np.asarray(logits_np).reshape(-1)
        prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    else:
        prob = np.asarray(prob_np).reshape(-1)
    deg_src = np.asarray(deg_src).reshape(-1)
    deg_dst = np.asarray(deg_dst).reshape(-1)
    if not (y.size == prob.size == deg_src.size == deg_dst.size):
        raise ValueError("degree bucket inputs must have equal lengths")
    deg = np.minimum(deg_src, deg_dst)
    buckets = {"0": deg == 0, "1-2": (deg >= 1) & (deg <= 2), "3+": deg >= 3}
    out = {}
    for name, mask in buckets.items():
        if not mask.any():
            continue
        pred = prob[mask] >= threshold
        yy = y[mask]
        out[name] = {
            "n": int(mask.sum()),
            "AUROC": roc_auc_score(yy, prob[mask]) if len(np.unique(yy)) > 1 else None,
            "Neg_PR_AUC": average_precision_score(1-yy, 1-prob[mask]) if len(np.unique(yy)) > 1 else None,
            "Macro_F1": float(f1_score(yy, pred, average="macro", zero_division=0)),
            "Binary_F1": float(f1_score(yy, pred, average="binary", zero_division=0)),
            "Micro_F1": float(f1_score(yy, pred, average="micro", zero_division=0)),
            "Neg_F1": float(f1_score(yy, pred, pos_label=0, average="binary", zero_division=0)),
            "Neg_Recall": float(recall_score(yy, pred, pos_label=0, zero_division=0)),
            "Brier": float(brier_score_loss(yy, prob[mask])),
        }
    return out


def rating_magnitude_slice_report(y_int, prob_np, threshold):
    y = np.asarray(y_int).reshape(-1)
    prob = np.asarray(prob_np).reshape(-1)
    if y.size != prob.size:
        raise ValueError("y and prob lengths must match")
    mag = np.abs(y)
    out = {}
    for name, mask in (("weak", (mag >= 1) & (mag <= 2)),
                       ("medium", (mag >= 3) & (mag <= 5)),
                       ("strong", (mag >= 6) & (mag <= 10))):
        if mask.any():
            pred = prob[mask] >= threshold
            yy = (y[mask] > 0).astype(int)
            out[name] = {"n": int(mask.sum()),
                         "Macro_F1": float(f1_score(yy, pred, average="macro", zero_division=0)),
                         "AUROC": roc_auc_score(yy, prob[mask]) if len(np.unique(yy)) > 1 else None}
    return out


def reciprocity_slice_report(y_int, prob_np, has_rev_flag, threshold):
    y = (np.asarray(y_int).reshape(-1) > 0).astype(int)
    prob = np.asarray(prob_np).reshape(-1)
    flag = np.asarray(has_rev_flag).reshape(-1).astype(bool)
    if not (y.size == prob.size == flag.size):
        raise ValueError("y, prob, and has_rev_flag lengths must match")
    out = {}
    for name, mask in (("reverse", flag), ("no_reverse", ~flag)):
        if not mask.any():
            continue
        pred = prob[mask] >= threshold
        out[name] = {"n": int(mask.sum()),
                     "Macro_F1": float(f1_score(y[mask], pred, average="macro", zero_division=0)),
                     "AUROC": roc_auc_score(y[mask], prob[mask]) if len(np.unique(y[mask])) > 1 else None}
    return out


def perturb_context_graph(context_edges, context_y, flip_rate=0.0, drop_rate=0.0, seed=0):
    import torch
    if not 0 <= flip_rate <= 1 or not 0 <= drop_rate <= 1:
        raise ValueError("flip_rate and drop_rate must be in [0, 1]")
    rng = np.random.default_rng(seed)
    keep = torch.as_tensor(rng.random(context_edges.size(1)) >= drop_rate,
                            dtype=torch.bool, device=context_edges.device)
    edges = context_edges[:, keep]
    y = context_y[keep].clone()
    flip = torch.as_tensor(rng.random(y.numel()) < flip_rate,
                           dtype=torch.bool, device=context_y.device)
    y[flip] = -y[flip]
    return edges, y


def paired_significance_report(results_a, results_b, metric="AUROC"):
    import warnings
    vals_a = np.asarray([r[metric] for r in results_a], dtype=float)
    vals_b = np.asarray([r[metric] for r in results_b], dtype=float)
    if vals_a.size != vals_b.size:
        raise ValueError("result lists must have equal lengths")
    finite = np.isfinite(vals_a) & np.isfinite(vals_b)
    vals_a, vals_b = vals_a[finite], vals_b[finite]
    delta = vals_a - vals_b
    out = {"mean_delta": float(delta.mean()), "std_delta": float(delta.std()),
           "count": int(delta.size)}
    if delta.size < 2:
        return {**out, "paired_t_p": None, "wilcoxon_p": None}
    if np.allclose(delta, 0.0):
        return {**out, "paired_t_p": 1.0, "wilcoxon_p": 1.0}
    try:
        from scipy import stats
        out["paired_t_p"] = float(stats.ttest_rel(vals_a, vals_b).pvalue)
        out["wilcoxon_p"] = float(stats.wilcoxon(vals_a, vals_b).pvalue)
    except Exception as exc:
        warnings.warn(f"paired significance unavailable: {exc}")
    return out


def summarize_gate_weights(gate_dict, y_true, output_csv):
    import pandas as pd
    from pathlib import Path
    y = (np.asarray(y_true).reshape(-1) > 0).astype(int)
    rows = []
    for name, gates in gate_dict.items():
        gates = np.asarray(gates)
        if gates.shape[0] != y.size:
            raise ValueError("gates.shape[0] must equal y.size")
        if gates.ndim == 2:
            for j in range(gates.shape[1]):
                for cls in (0, 1):
                    values = gates[y == cls, j]
                    rows.append({"gate": f"{name}[{j}]", "class": cls,
                                 "mean": float(values.mean()) if values.size else None,
                                 "std": float(values.std()) if values.size else None})
            continue
        for cls in (0, 1):
            mask = y == cls
            values = gates[mask]
            rows.append({"gate": name, "class": cls,
                         "mean": float(values.mean()) if values.size else None,
                         "std": float(values.std()) if values.size else None})
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def train_gbdt_ensemble(oof_logits, oof_tab_features, oof_y,
                        val_logits, val_tab_features, val_y,
                        test_logits, test_tab_features, test_y):
    import warnings
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except Exception as exc:
        raise RuntimeError("sklearn GBDT fallback unavailable") from exc
    model = HistGradientBoostingClassifier(max_depth=6, min_samples_leaf=20,
                                           l2_regularization=1.0, random_state=0)
    model.fit(np.asarray(oof_tab_features), (np.asarray(oof_y).reshape(-1) > 0).astype(int))
    val_prob = model.predict_proba(np.asarray(val_tab_features))[:, 1]
    test_prob = model.predict_proba(np.asarray(test_tab_features))[:, 1]
    nn_val = 1 / (1 + np.exp(-np.clip(np.asarray(val_logits), -50, 50)))
    nn_test = 1 / (1 + np.exp(-np.clip(np.asarray(test_logits), -50, 50)))
    best_w, best_score = 0.5, -1
    yy = (np.asarray(val_y).reshape(-1) > 0).astype(int)
    if np.unique(yy).size < 2:
        best_w = 1.0
        best_score = None
    else:
        neg_pr_auc = average_precision_score(1-yy, 1-nn_val)
        for w in np.linspace(0, 1, 21):
            prob = w * nn_val + (1-w) * val_prob
            try:
                auc = roc_auc_score(yy, prob)
                pr = average_precision_score(yy, prob)
            except ValueError:
                continue
            neg_pr = average_precision_score(1-yy, 1-prob)
            score = (auc, neg_pr)
            if auc > best_score:
                best_w, best_score = w, auc
        neg_pr_auc = average_precision_score(1-yy, 1-(best_w*nn_val+(1-best_w)*val_prob))
    blended = best_w * nn_test + (1-best_w) * test_prob
    validation_auroc = roc_auc_score(yy, best_w*nn_val+(1-best_w)*val_prob) if np.unique(yy).size > 1 else None
    validation_pr_auc = average_precision_score(yy, best_w*nn_val+(1-best_w)*val_prob) if np.unique(yy).size > 1 else None
    return {
        "weight_nn": best_w, "validation_auroc": validation_auroc,
        "validation_pr_auc": validation_pr_auc, "val_prob": best_w*nn_val+(1-best_w)*val_prob,
        "test_prob": blended, "gbdt_val_prob": val_prob, "gbdt_test_prob": test_prob,
    }
