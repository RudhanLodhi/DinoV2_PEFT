"""Named paper figures, generated exclusively from measured outputs."""
import json

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from src import config as cfg


def prefix(record):
    return (f"{record['data']['dataset']}_{record['model_key']}_{record['scaling']}"
            f"_{record['method']}_seed_{record['seed']}")


def save(fig, folder, name):
    for ext in cfg.PLOT_FORMATS:
        fig.savefig(folder / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_run(folder, record, stage="validation"):
    data = record["data"]
    title = f"{data['dataset']}  /  {record['method']}  /  seed {record['seed']}"
    name = prefix(record)
    labels = data["labels"]
    if stage == "validation":
        history = record["history"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
        for ax, field, label in zip(axes, ("loss", "macro_auroc", "macro_f1"),
                                   ("Training loss", "Validation AUROC", "Validation macro F1")):
            values = [row.get(field, row["validation"].get(field)) for row in history]
            ax.plot([e["epoch"] for e in history], values, "o-", color="#126c79")
            ax.axvline(record["best_epoch"], color="#ac4823", ls=":")
            ax.set(xlabel="Epoch", ylabel=label)
        fig.suptitle(title)
        save(fig, folder, name + "_training")

    with np.load(folder / f"{stage}.npz", allow_pickle=False) as arr:
        prob, y = arr["probabilities"], arr["labels"]
    cx = data["dataset"] == "chexpert"
    truth = y if cx else np.eye(len(labels))[y]
    cohort = record.get("evaluation_cohort", stage) if stage == "evaluation" else stage
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, label in enumerate(labels):
        x, z, _ = roc_curve(truth[:, i], prob[:, i])
        axes[0].plot(x, z, label=label)
        precision, recall, _ = precision_recall_curve(truth[:, i], prob[:, i])
        axes[1].plot(recall, precision, label=label)
    axes[0].plot([0, 1], [0, 1], ":", color="gray")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(xlabel="Recall", ylabel="Precision")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"{title}  /  {cohort}")
    save(fig, folder, f"{name}_{cohort}_roc_pr")

    fig, ax = plt.subplots(figsize=(6, 3.8), layout="constrained")
    if cx:
        scores = record[stage]["per_class"]
        for j, (metric, color) in enumerate([("auroc", "#14588a"), ("f1", "#c55b28")]):
            ax.barh(np.arange(len(labels)) + (j - .5) * .35, [scores[k][metric] for k in labels],
                    height=.34, label=metric.upper(), color=color)
        ax.set(yticks=np.arange(len(labels)), yticklabels=labels, xlim=(0, 1))
        ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
        suffix = "per_label"
    else:
        cm = confusion_matrix(y, prob.argmax(1), labels=range(len(labels)))
        ax.imshow(cm, cmap="Blues")
        for (i, j), n in np.ndenumerate(cm):
            ax.text(j, i, str(n), ha="center", va="center", color="white" if n > cm.max()/2 else "black")
        ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
               yticklabels=labels, xlabel="Predicted", ylabel="True class")
        suffix = "confusion"
    ax.set_title(f"{title}  /  {cohort}", fontsize=10)
    save(fig, folder, f"{name}_{cohort}_{suffix}")


def plot_audit(folder, name, info):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}_split_audit.txt").write_text(json.dumps(info, indent=2), encoding="utf8")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    splits = info["split"]
    for j, key in enumerate(("images", "patients")):
        bars = axes[0].bar(np.arange(len(splits)) + (j-.5)*.36, [s[key] for s in splits.values()],
                           width=.35, label=key)
        axes[0].bar_label(bars, fontsize=8)
    axes[0].set(xticks=np.arange(len(splits)), xticklabels=list(splits), title="Patient-disjoint partitions")
    axes[0].legend()
    axes[1].bar_label(axes[1].barh(info["labels"], info["train_counts"], color="#126c79"), fmt="%.0f")
    axes[1].margins(x=.18)
    axes[1].set_title("Positive training examples")
    save(fig, folder, name + "_split_counts")


def comparison(frame, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}_summary.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(12, max(3, .39 * len(frame) + 1.2)),
                             layout="constrained", sharey=True)
    for ax, column, label in zip(axes, ["val_auroc", "train_s", "allocated_mib"],
                                 ["Validation AUROC", "Training seconds", "Peak allocated GPU MiB"]):
        if frame[column].isna().all():
            ax.text(.5, .5, "CPU run", transform=ax.transAxes, ha="center")
        else:
            bars = ax.barh(frame.method, frame[column], color="#155c77")
            ax.bar_label(bars, fmt="%.4f" if column == "val_auroc" else "%.1f", fontsize=8)
            ax.margins(x=.24)
        ax.set_title(label)
    fig.suptitle(name.replace("_", " "))
    save(fig, folder, name + "_comparison")
