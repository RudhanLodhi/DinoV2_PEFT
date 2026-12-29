"""Notebook 15 orchestration. Keep reporting independent of the fit source fingerprint."""
from contextlib import contextmanager
import gc
import json
from pathlib import Path
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src import config as cfg
from src.evaluation.plots import save
from src.models import factory
from src.training import study


@contextmanager
def backbone(key):
    """Bind the runner and factory to the same model for one sequential sweep."""
    width, depth = cfg.MODELS[key]
    old = cfg.MODEL, cfg.WIDTH, cfg.DEPTH, cfg.BACKBONE, cfg.LAYERS
    old_factory = factory.BACKBONE, factory.LAYERS
    try:
        cfg.MODEL, cfg.WIDTH, cfg.DEPTH = key, width, depth
        cfg.BACKBONE = factory.BACKBONE = f"facebook/dinov2-{key}"
        cfg.LAYERS = factory.LAYERS = cfg.layer_plan(depth)
        yield
    finally:
        cfg.MODEL, cfg.WIDTH, cfg.DEPTH, cfg.BACKBONE, cfg.LAYERS = old
        factory.BACKBONE, factory.LAYERS = old_factory


def methods():
    return ("probe", *cfg.RANK_METHODS, cfg.Sensitivity.PLACEMENT)


def validate():
    cfg.validate()
    models = cfg.Sensitivity.MODELS
    if not models or len(set(models)) != len(models) or not set(models) <= cfg.MODELS.keys():
        raise ValueError("Select distinct supported Sensitivity.MODELS")
    if cfg.Sensitivity.PLACEMENT not in cfg.LAYERS:
        raise ValueError("Choose a placement from LAYERS")
    if cfg.BACKBONE_REVISION and any(m != cfg.MODEL for m in models):
        raise ValueError("A single pinned commit cannot be shared across different backbones")


def identity(data):
    # Ignore the machine-specific MRI cache location.
    data = json.loads(json.dumps(data))
    data["config"]["dataset"].pop("image_root", None)
    return data


def read_run(folder, key, revision, protocol):
    dataset, model, method, seed = key
    if not folder.exists():
        return None
    path = folder / "results.json"
    if not path.is_file():
        if not any(folder.iterdir()):
            return None
        raise ValueError(f"Incomplete folder, inspect before continuing: {folder}")
    r = json.loads(path.read_text(encoding="utf8"))
    data = r["data"]
    if ((data["dataset"], r["model_key"], r["method"], r["seed"]) != key
            or r["source_sha256"] != revision or r["protocol"] != protocol
            or r["model"]["backbone"] != cfg.BACKBONE or r["scaling"] != cfg.SCALING
            or r["epochs"] != cfg.EPOCHS[dataset] or len(r["history"]) != r["epochs"]
            or data["preprocessing"] != "standard" or data["patient_overlap"] != 0
            or data["config"]["training"] != dict(batch_size=cfg.BATCH_SIZE, num_workers=cfg.WORKERS)
            or not np.isfinite([r["validation"]["macro_auroc"], r["validation"]["macro_f1"]]).all()):
        raise ValueError(f"Incompatible run preserved. Inspect settings and split at {path}")
    return r


def collect(dataset):
    validate()
    if dataset not in cfg.DATASETS:
        raise ValueError(dataset)
    revision = study.code_id()
    records, revisions = {}, {}
    reference = None
    for model in cfg.Sensitivity.MODELS:
        with backbone(model):
            protocol = study.protocol()
            for method in methods():
                for seed in cfg.SEEDS:
                    key = dataset, model, method, seed
                    folder = study.location(cfg.OUTPUT_ROOT, dataset, method, seed, cfg.SCALING)
                    r = records[key] = read_run(folder, key, revision, protocol)
                    if r is None:
                        continue
                    data = identity(r["data"])
                    if reference is None:
                        reference = data
                    commit = r["model"].get("revision")
                    if data != reference or revisions.setdefault(model, commit) != commit:
                        raise ValueError(f"Mixed cohorts or model revisions at {folder}")
    return records, reference, revisions


def plan(dataset):
    records, _, _ = collect(dataset)
    return pd.DataFrame([(*key, "missing" if r is None else "reuse") for key, r in records.items()],
                        columns=["dataset", "model", "method", "seed", "status"])


def run(dataset):
    records, reference, revisions = collect(dataset)
    missing = [key for key, r in records.items() if r is None]
    print(dataset, "reuse", len(records) - len(missing), "missing", len(missing))
    if missing and cfg.Sensitivity.TRAIN_MISSING:
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime or turn off Sensitivity.TRAIN_MISSING")
        loaders, data = study.prepare(dataset)
        if reference is not None and identity(data) != reference:
            raise ValueError("The current data or split differs from previous runs")
        for _, model, method, seed in missing:
            with backbone(model):
                folder = study.location(cfg.OUTPUT_ROOT, dataset, method, seed, cfg.SCALING)
                print("Training", dataset, model, method, seed, flush=True)
                gc.collect()
                with tempfile.TemporaryDirectory() as tmp:
                    r = study.fit(Path(tmp), loaders, data, method, seed, cfg.SCALING,
                                  cfg.EPOCHS[dataset], torch.device("cuda"))
                    commit = r["model"].get("revision")
                    if revisions.setdefault(model, commit) != commit:
                        raise ValueError(f"Model revision changed for {model}")
                    if folder.exists() and any(folder.iterdir()):
                        raise FileExistsError(f"Another run appeared at {folder}")
                    study.publish(Path(tmp), folder)
        records, _, _ = collect(dataset)
    return report(dataset, records)


def destination(dataset):
    models = "_".join(cfg.Sensitivity.MODELS)
    seeds = "_".join(map(str, cfg.SEEDS))
    return (cfg.OUTPUT_ROOT / "sensitivity" / dataset / cfg.SCALING /
            f"{models}_{cfg.Sensitivity.PLACEMENT}_seeds_{seeds}")


def report(dataset, records):
    folder = destination(dataset)
    folder.mkdir(parents=True, exist_ok=True)
    rows, pending = [], []
    for (_, model, method, seed), r in records.items():
        if r is None:
            pending.append((model, method, seed))
            continue
        val = r["validation"]
        rows.append(dict(model=model, method=method, seed=seed, gpu=r["hardware"]["gpu"],
                         revision=r["model"].get("revision"), precision=r["precision"],
                         split=r["data"]["split"]["validation"]["sha256"],
                         trainable=r["trainable"], train_seconds=r["train_seconds"],
                         peak_mib=r["fit"]["peak_allocated_mib"], val_auroc=val["macro_auroc"],
                         val_f1=val["macro_f1"], **{k: v for k, v in val.items()
                                                  if (k.startswith("macro_") and k not in ("macro_f1", "macro_auroc")) or k == "accuracy"}))
    name = f"{dataset}_{cfg.SCALING}_validation"
    pd.DataFrame(pending, columns=["model", "method", "seed"]).to_csv(
        folder / f"{name}_missing.csv", index=False)
    if pending:
        raise RuntimeError(f"{len(pending)} missing runs. See {folder}. Complete the grid before comparing.")
    frame = pd.DataFrame(rows)
    frame["peak_mib"] = pd.to_numeric(frame["peak_mib"])
    frame.to_csv(folder / f"{name}_per_seed.csv", index=False)
    metrics = ["trainable", "train_seconds", "peak_mib", "val_auroc", "val_f1"]
    metrics += [k for k in frame if k.startswith("macro_") and k not in ("macro_auroc", "macro_f1")]
    if "accuracy" in frame:
        metrics.append("accuracy")
    grouped = frame.groupby(["model", "method"], sort=False)
    stats = grouped[metrics].agg(["mean", "std"])
    stats.columns = ["_".join(pair) for pair in stats.columns]
    stats.insert(0, "n", grouped.size())
    stats.to_csv(folder / f"{name}_mean_std.csv")
    note = (f"Validation only. Seeds {cfg.SEEDS}. Error bars show one sample SD."
            if len(cfg.SEEDS) > 1 else "Single seed. Sample SD unavailable. No error bars.")
    hardware = frame[["gpu", "precision"]].drop_duplicates()
    if len(hardware) > 1:
        note += " Mixed hardware or precision. Interpret cost cautiously."
    print(note, folder)
    (folder / f"{name}_mean_std.txt").write_text(
        note + "\n" + hardware.to_string(index=False) + "\n\n" + stats.to_string(), encoding="utf8")
    figures(stats, folder, name, note)
    return stats


def figures(stats, folder, name, note):
    colors = {"small": "#087a71", "base": "#275da6", "large": "#b44d19"}
    models = cfg.Sensitivity.MODELS
    def finish(fig, ax, suffix):
        ax.grid(alpha=.2)
        ax.legend(frameon=False, fontsize=8)
        fig.text(.5, .015, note, ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .06, 1, 1))
        save(fig, folder, f"{name}_{suffix}")

    def error(s):
        return s.to_numpy() if s.notna().all() else None

    title = "CheXpert" if name.startswith("chexpert") else "Brain tumor MRI"
    for field, label, order, suffix in [
        ("val_auroc", "Macro AUROC", cfg.RANK_METHODS, "rank_sensitivity"),
        ("val_auroc", "Macro AUROC", methods(), "methods_auroc"),
        ("val_f1", "Macro F1", methods(), "methods_f1"),
    ]:
        fig, ax = plt.subplots(figsize=(9, 4.7))
        ranks = suffix == "rank_sensitivity"
        x = np.array([int(m[1:]) for m in order]) if ranks else np.arange(len(order))
        for i, model in enumerate(models):
            part = stats.loc[model].loc[list(order)]
            offset = 0 if ranks else .2 * (i - (len(models)-1)/2)
            ax.errorbar(x + offset, part[field+"_mean"], yerr=error(part[field+"_std"]),
                        fmt="o-" if ranks else "o", label=model.title(), color=colors[model], capsize=3)
        ax.set_xticks(x, x if ranks else [s.replace("_", " ") for s in order])
        ax.set(title=f"{title} | Internal validation", ylabel=label,
               xlabel="LoRA rank" if ranks else "Adaptation method")
        finish(fig, ax, suffix)

    for field, label in [("trainable", "Trainable parameters"), ("train_seconds", "Training time (s)"),
                         ("peak_mib", "Peak allocated GPU memory (MiB)")]:
        fig, ax = plt.subplots(figsize=(9, 5))
        for model in models:
            part = stats.loc[model].dropna(subset=[field+"_mean"])
            if part.empty:
                continue
            ax.errorbar(part[field+"_mean"], part.val_auroc_mean, xerr=error(part[field+"_std"]),
                        yerr=error(part.val_auroc_std), fmt="o", color=colors[model],
                        label=model.title(), capsize=3)
            for method, row in part.iterrows():
                ax.annotate(method.replace("_", " "), (row[field+"_mean"], row.val_auroc_mean),
                            xytext=(4, 5), textcoords="offset points", fontsize=7, color=colors[model])
        if not ax.has_data():
            plt.close(fig)
            continue
        if field == "trainable":
            ax.set_xscale("log")
        ax.margins(x=.18, y=.16)
        ax.set(title=f"{title} | Internal validation", xlabel=label, ylabel="Macro AUROC")
        finish(fig, ax, field)
