import matplotlib

matplotlib.use("Agg")  # pas de fenêtre graphique (indispensable en CI)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def _errors(y_true, preds) -> tuple[int, int, int]:
    """Vrais positifs, faux positifs (fausses alertes), faux négatifs (fraudes manquées)."""
    y_true, preds = np.asarray(y_true) == 1, np.asarray(preds) == 1
    return int((y_true & preds).sum()), int((~y_true & preds).sum()), int((y_true & ~preds).sum())


def business_cost(y_true, preds, cost_fn: float, cost_fp: float) -> float:
    """Coût des erreurs : chaque fraude manquée coûte `cost_fn`, chaque fausse alerte `cost_fp`."""
    _, fp, fn = _errors(y_true, preds)
    return float(fn * cost_fn + fp * cost_fp)


def business_threshold(y_true, probs, cost_fn: float, cost_fp: float) -> float:
    """Seuil qui minimise le coût métier. À calculer sur la validation, jamais sur le test."""
    thresholds = np.linspace(0.001, 0.99, 990)
    costs = [business_cost(y_true, probs >= t, cost_fn, cost_fp) for t in thresholds]
    return float(thresholds[np.argmin(costs)])


def compute_metrics(y_true, probs, threshold: float, cost_fn: float, cost_fp: float) -> dict:
    preds = probs >= threshold
    tp, fp, fn = _errors(y_true, preds)
    return {
        "roc_auc": roc_auc_score(y_true, probs),
        "average_precision": average_precision_score(y_true, probs),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "false_positives": fp,
        "false_negatives": fn,
        "business_cost": business_cost(y_true, preds, cost_fn, cost_fp),
    }


def plot_pr_curve(y_true, probs, threshold: float) -> Figure:
    precision, recall, thresholds = precision_recall_curve(y_true, probs)
    idx = min(np.searchsorted(thresholds, threshold), len(thresholds) - 1)

    fig, ax = plt.subplots()
    ax.plot(recall, precision)
    ax.scatter(recall[idx], precision[idx], color="red", zorder=3, label=f"seuil = {threshold:.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test)")
    ax.legend()
    return fig
