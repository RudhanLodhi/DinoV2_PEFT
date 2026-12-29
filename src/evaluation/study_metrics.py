"""Validation and final-cohort metrics for the study."""
import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, precision_recall_fscore_support,
                             roc_auc_score)
import torch

from src import config as cfg
from src.utils.profiling import clock


def metrics(y, prob, labels, cx):
    if not np.isfinite(prob).all():
        raise ValueError("Non-finite predictions")
    target = y if cx else np.eye(len(labels))[y]
    pred = prob >= cfg.CHEXPERT_THRESHOLD if cx else np.eye(len(labels))[prob.argmax(1)]
    result = {}
    for k, label in enumerate(labels):
        truth = target[:, k]
        if len(np.unique(truth)) != 2:
            raise ValueError(f"Cannot compute AUROC for {label}: class missing")
        precision, recall, f1, _ = precision_recall_fscore_support(
            truth, pred[:, k], average="binary", zero_division=0)
        result[label] = dict(positives=int(truth.sum()),
                             auroc=float(roc_auc_score(truth, prob[:, k])),
                             average_precision=float(average_precision_score(truth, prob[:, k])),
                             precision=float(precision), recall=float(recall), f1=float(f1),
                             brier=float(np.mean((truth - prob[:, k]) ** 2)))
    result = {k: {metric: v[metric] for metric in ("positives", *cfg.METRICS)}
              for k, v in result.items()}
    summary = {"macro_" + key: float(np.mean([r[key] for r in result.values()]))
               for key in result[labels[0]] if key != "positives"}
    if not cx:
        summary["accuracy"] = float(accuracy_score(y, prob.argmax(1)))
    return dict(summary, n=len(y), per_class=result)


@torch.no_grad()
def evaluate(model, loader, device, info):
    model.eval()
    cx = info["dataset"] == "chexpert"
    ys, scores = [], []
    start = clock(device)
    for batch in loader:
        logits = model(batch["pixel_values"].to(device))
        scores.append(logits.float().cpu())
        ys.append(batch["labels"].cpu())
    elapsed = clock(device) - start
    logits = torch.cat(scores)
    y = torch.cat(ys).numpy()
    prob = (logits.sigmoid() if cx else logits.softmax(1)).numpy()
    groups = np.array(loader.dataset.groups)
    result = metrics(y, prob, info["labels"], cx)
    result.update(inference_seconds=elapsed, images_per_second=len(y) / elapsed)
    if not cx:
        patients = np.unique(groups)
        by_patient = [y[groups == k] for k in patients]
        if any(len(np.unique(t)) != 1 for t in by_patient):
            raise ValueError("Conflicting patient labels")
        result["patient"] = metrics(np.array([t[0] for t in by_patient]),
                                    np.stack([prob[groups == k].mean(0) for k in patients]),
                                    info["labels"], False)
    return result, dict(labels=y, logits=logits.numpy(), probabilities=prob,
                        sample=loader.dataset.keys, group=groups)
