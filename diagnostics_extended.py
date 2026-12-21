import numpy as np
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)


def evaluate_binary_full(y_np, logits_np, threshold=0.5):
    import train
    base = train.evaluate_binary(y_np, logits_np, threshold)
    y = (np.asarray(y_np).reshape(-1) > 0).astype(int)
    logits = np.asarray(logits_np).reshape(-1)
    prob = 1 / (1 + np.exp(-np.clip(logits, -50, 50)))
    try:
        pr_auc = average_precision_score(y, prob)
    except ValueError:
        pr_auc = None
    try:
        neg_pr_auc = average_precision_score(1 - y, 1 - prob)
    except ValueError:
        neg_pr_auc = None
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


def degree_bucket_binary_report(y_int, logits_np, prob_np, deg_src, deg_deg, threshold):
    y = np.asarray(y_int).reshape(-1)
    prob = np.asarray(prob_np).reshape(-1)
    deg = np.minimum(np.asarray(deg_src).reshape(-1), np.asarray(deg_deg).reshape(-1))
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
            "Neg_F1": float(f1_score(yy, pred, pos_label=0, average="binary", zero_division=0)),
            "Brier": float(brier_score_loss(yy, prob[mask])),
        }
    return out


def rating_magnitude_slice_report(y_int, prob_np, threshold):
    y = np.asarray(y_int).reshape(-1)
    prob = np.asarray(prob_np).reshape(-1)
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
    rng = np.random.default_rng(seed)
    keep = rng.random(context_edges.size(1)) >= drop_rate
    edges = context_edges[:, torch.as_tensor(keep)]
    y = context_y[torch.as_tensor(keep)].clone()
    flip = torch.as_tensor(rng.random(y.numel()) < flip_rate)
    y[flip] = -y[flip]
    return edges, y


def paired_significance_report(results_a, results_b, metric="AUROC"):
    import warnings
    vals_a = [r[metric] for r in results_a]
    vals_b = [r[metric] for r in results_b]
    delta = np.asarray(vals_a) - np.asarray(vals_b)
    out = {"mean_delta": float(delta.mean()), "std_delta": float(delta.std()),
           "count": int(delta.size)}
    try:
        from scipy import stats
        out["paired_t_p"] = float(stats.ttest_rel(vals_a, vals_b).pvalue)
        out["wilcoxon_p"] = float(stats.wilcoxon(vals_a, vals_b).pvalue)
    except Exception as exc:
        warnings.warn(f"paired significance unavailable: {exc}")
    return out


def summarize_gate_weights(gate_dict, y_true, output_csv):
    import pandas as pd
    y = np.asarray(y_true).reshape(-1)
    rows = []
    for name, gates in gate_dict.items():
        gates = np.asarray(gates)
        for cls in (0, 1):
            mask = y == cls
            values = gates[mask]
            rows.append({"gate": name, "class": cls,
                         "mean": float(values.mean()) if values.size else None,
                         "std": float(values.std()) if values.size else None})
    pd.DataFrame(rows).to_csv(output_csv, index=False)


def train_gbdt_ensemble(oof_logits, oof_tab_features, oof_y,
                        val_logits, val_tab_features, val_y,
                        test_logits, test_tab_features, test_y):
    import warnings
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except Exception as exc:
        raise RuntimeError("sklearn GBDT fallback unavailable") from exc
    model = HistGradientBoostingClassifier()
    model.fit(np.asarray(oof_tab_features), np.asarray(oof_y).reshape(-1))
    val_prob = model.predict_proba(np.asarray(val_tab_features))[:, 1]
    test_prob = model.predict_proba(np.asarray(test_tab_features))[:, 1]
    nn_val = 1 / (1 + np.exp(-np.clip(np.asarray(val_logits), -50, 50)))
    nn_test = 1 / (1 + np.exp(-np.clip(np.asarray(test_logits), -50, 50)))
    best_w, best_score = 0.5, -1
    yy = np.asarray(val_y).reshape(-1)
    for w in np.linspace(0, 1, 21):
        prob = w * nn_val + (1-w) * val_prob
        try:
            score = average_precision_score(yy, prob)
        except ValueError:
            continue
        if score > best_score:
            best_w, best_score = w, score
    blended = best_w * nn_test + (1-best_w) * test_prob
    return {"weight_nn": best_w, "validation_pr_auc": best_score,
            "test_prob": blended, "gbdt_test_prob": test_prob}
