"""Shared train/validate/finalize entry points for the patient-disjoint reruns."""
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch
from torch import nn

from src import config as cfg
from src.data.pipeline import prepare
from src.evaluation.plots import comparison, plot_run, prefix
from src.evaluation.study_metrics import evaluate
from src.models.factory import CONV, DINO_FUSION, METHODS, build, seed_all
from src.utils.profiling import clock, hardware, measure


def protocol():
    excluded = {"SEEDS", "OUTPUT_ROOT", "PROJECT", "CONFIG_DIR", "MY_DRIVE", "PLOT_FORMATS"}
    values = {k: v for k, v in vars(cfg).items()
              if k.isupper() and k not in excluded and not k.startswith("FINAL_")}
    return json.loads(json.dumps(values))


def code_id():
    h = hashlib.sha256()
    source = Path(__file__).resolve().parents[1]
    for p in sorted(source.rglob("*.py")):
        # Settings are compared separately, so seed selection can change.
        if p == source / "config.py":
            continue
        h.update(p.relative_to(source).as_posix().encode())
        h.update(p.read_text(encoding="utf8").encode())
    return h.hexdigest()


def location(root, dataset, method, seed, scaling):
    if method not in METHODS or dataset not in ("chexpert", "brain_tumor"):
        raise ValueError((dataset, method))
    if scaling not in ("constant", "legacy") or not isinstance(seed, int):
        raise ValueError((seed, scaling))
    return Path(root) / f"seed_{seed}" / dataset / cfg.MODEL / scaling / method


def report(folder, record):
    """JSON is canonical. Also emit a readable text file with all metrics/settings."""
    text = json.dumps(record, indent=2, allow_nan=False)
    fit_stats = record["fit"]
    lines = [
        f"DINOv2   {record['data']['dataset']}   {record['method']}   seed {record['seed']}",
        f"Training started (UTC)   {record['created_utc']}",
        f"GPU   {record['hardware']['gpu']}    Precision   {record['precision']}",
        f"Trainable weights   {record['trainable']:,} / {record['parameters']:,}",
        f"Best epoch   {record['best_epoch']} / {record['epochs']}",
        f"Training seconds   {record['train_seconds']:.2f}",
        f"Training images/s   {record['train_images_per_second']:.2f}",
        f"Fit seconds including validation   {fit_stats['wall_seconds']:.2f}",
        f"Peak allocated GPU MiB   {fit_stats['peak_allocated_mib']}",
        f"Peak reserved GPU MiB   {fit_stats['peak_reserved_mib']}",
        f"Peak sampled host RSS MiB   {fit_stats['peak_host_rss_mib']:.1f}",
        f"Validation AUROC   {record['validation']['macro_auroc']:.6f}",
        f"Final cohort   {record.get('evaluation_cohort', 'pending')}",
    ]
    if "evaluation" in record:
        result = record["evaluation"]
        lines.extend([f"Final AUROC   {result['macro_auroc']:.6f}",
                      f"Final macro F1   {result['macro_f1']:.6f}"])
        if "patient" in result:
            lines.append(f"Patient accuracy   {result['patient']['accuracy']:.6f}")
    lines.extend(["", "Full settings and measurements", text, ""])
    for filename, contents in ((prefix(record) + "_report.txt", "\n".join(lines)), ("results.json", text)):
        tmp = folder / (filename + ".tmp")
        tmp.write_text(contents, encoding="utf8")
        tmp.replace(folder / filename)


def train_epoch(model, loader, device, loss_fn, optimizer, schedule, scaler):
    model.train()
    total = torch.zeros((), device=device)
    skipped = 0
    start = clock(device)
    for batch in loader:
        x, y = batch["pixel_values"].to(device), batch["labels"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.GRAD_CLIP)
        scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            schedule.step()
        else:
            skipped += 1
        total += loss.detach() * len(y)
    elapsed = clock(device) - start
    return dict(loss=total.item() / len(loader.dataset), train_seconds=elapsed,
                train_images_per_second=len(loader.dataset) / elapsed, skipped_steps=skipped)


def fit(folder, loaders, info, method, seed, scaling, epochs, device):
    train, valid, _ = loaders
    cx = info["dataset"] == "chexpert"
    conv = method in CONV
    baseline = method in ("baseline", "pre1", "pre2")
    lr = cfg.CONV_LR[info["dataset"]] if conv else (cfg.FULL_LR if method == "full" else cfg.ADAPTER_LR)
    head_lr = cfg.BASELINE_LR if baseline else (cfg.CONV_HEAD_LR if conv else cfg.HEAD_LR)
    decay = cfg.CONV_CXR_DECAY if conv and cx else cfg.WEIGHT_DECAY
    counts = torch.tensor(info["train_counts"], device=device, dtype=torch.float)
    if (counts <= 0).any():
        raise ValueError("Training class absent")
    if cx:
        ratio = (len(train.dataset) - counts) / counts
        weights = (ratio.sqrt().clamp(1, 2.5) if conv or method in DINO_FUSION
                   else ratio.clamp(1, 5))
        criterion = nn.BCEWithLogitsLoss(pos_weight=weights)
    else:
        weights = counts.sum() / (len(counts) * counts)
        criterion = nn.CrossEntropyLoss(weight=weights)

    seed_all(seed)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    start = clock(device)
    model, spec = build(method, cx, seed, scaling)
    model.to(device)
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    groups = [{"params": [p for k, p in params.items() if k.startswith("backbone.") == b],
               "lr": lr if b else head_lr} for b in (True, False)]
    opt = (torch.optim.SGD(params.values(), lr=head_lr, momentum=cfg.MOMENTUM, weight_decay=decay)
           if baseline else torch.optim.AdamW(groups, weight_decay=decay))
    steps = epochs * len(train)
    warm = 0 if baseline else int(steps * cfg.WARMUP)

    def multiplier(step):
        if step < warm:
            return (step + 1) / warm
        return .5 * (1 + math.cos(math.pi * (step - warm) / (steps - warm)))

    schedule = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.AMP and device.type == "cuda")
    record = dict(model_key=cfg.MODEL, protocol=protocol(), checkpoint_metric=cfg.CHECKPOINT_METRIC,
                  method=method, seed=seed, scaling=scaling, data=info, model=spec,
                  created_utc=datetime.now(timezone.utc).isoformat(), source_sha256=code_id(),
                  hardware=hardware(device), model_setup_seconds=clock(device) - start,
                  parameters=sum(p.numel() for p in model.parameters()),
                  trainable=sum(p.numel() for p in params.values()),
                  optimizer=type(opt).__name__, backbone_lr=lr if groups[0]["params"] else None, head_lr=head_lr, weight_decay=decay,
                  schedule="cosine", warmup_steps=warm, precision="fp16 AMP" if scaler.is_enabled() else "fp32",
                  loss=type(criterion).__name__, class_weights=weights.tolist(),
                  threshold=cfg.CHEXPERT_THRESHOLD if cx else "argmax", epochs=epochs, history=[])
    record["trainable_percent"] = 100 * record["trainable"] / record["parameters"]
    # Keep permutation and worker augmentation seeds independent of model RNG.
    if isinstance(train.sampler, torch.utils.data.RandomSampler):
        train.sampler.generator = torch.Generator().manual_seed(seed)
    train.generator = torch.Generator().manual_seed(seed)
    best = -math.inf
    seed_all(seed)
    with measure(device) as resources:
        for epoch in range(1, epochs + 1):
            row = train_epoch(model, train, device, criterion, opt, schedule, scaler)
            metrics, predictions = evaluate(model, valid, device, info)
            score = metrics[cfg.CHECKPOINT_METRIC]
            row.update(epoch=epoch, validation=metrics, lr_next=schedule.get_last_lr())
            record["history"].append(row)
            if score > best:
                best = score
                record.update(best_epoch=epoch, validation=metrics)
                # CPU serialization avoids retaining a duplicate GPU state.
                torch.save({k: p.detach().cpu() for k, p in params.items()}, folder / "best.pt")
                np.savez_compressed(folder / "validation.npz", **predictions)
            print(method, seed, epoch, f"val {cfg.CHECKPOINT_METRIC}={score:.5f}", flush=True)
    record.update(fit=resources, checkpoint_bytes=(folder / "best.pt").stat().st_size,
                  train_seconds=sum(r["train_seconds"] for r in record["history"]))
    record["train_images_per_second"] = epochs * len(train.dataset) / record["train_seconds"]
    plot_run(folder, record)
    report(folder, record)
    return record


def publish(local, dest):
    """Replace one completed run, never append rows or retain a stale test."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    name = prefix(json.loads((local / "results.json").read_text()))
    generated = {"best.pt", "validation.npz", "evaluation.npz", "results.json",
                 "results.json.tmp", "evaluation.tmp.npz", name + "_report.txt", name + "_report.txt.tmp"}
    for cohort in ("validation", "expert", "test"):
        for kind in ("roc_pr", "confusion", "per_label"):
            generated.update(f"{name}_{cohort}_{kind}.{ext}" for ext in ("png", "pdf"))
    generated.update(f"{name}_training.{ext}" for ext in ("png", "pdf"))
    if dest.is_symlink() or (dest.exists() and any(f.is_dir() or f.name not in generated for f in dest.iterdir())):
        raise ValueError(f"Refusing to replace unrelated files in {dest}")
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".stage-") as temp:
        new = Path(temp) / "new"
        shutil.copytree(local, new)
        backup = dest.with_name("." + dest.name + ".previous")
        if backup.exists():
            raise RuntimeError(f"Recover prior interrupted replacement at {backup}")
        if dest.exists():
            dest.rename(backup)
        try:
            new.rename(dest)
        except Exception:
            if backup.exists():
                backup.rename(dest)
            raise
        if backup.exists():
            shutil.rmtree(backup)


def train(root, dataset, methods, seeds=None, scaling=cfg.SCALING, batch_size=cfg.BATCH_SIZE,
          workers=cfg.WORKERS, epochs=None, device=None):
    """Each method starts fresh. No expert/test predictions during model selection."""
    seeds = cfg.SEEDS if seeds is None else seeds
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if (epochs is not None and epochs < 1) or not methods or not seeds:
        raise ValueError("Provide at least one method, seed and epoch")
    current = None
    for method in methods:
        pre = method if method in ("pre1", "pre2") else "standard"
        if pre != current:
            loaders, info = prepare(dataset, batch_size, workers, pre)
            current = pre
        for seed in seeds:
            dest = location(root, dataset, method, seed, scaling)
            gc.collect()
            with tempfile.TemporaryDirectory() as tmp:
                duration = cfg.BASELINE_EPOCHS if method in ("baseline", "pre1", "pre2") else cfg.EPOCHS[dataset]
                record = fit(Path(tmp), loaders, info, method, seed, scaling, epochs or duration, device)
                publish(Path(tmp), dest)
            print("Saved", dest / (prefix(record) + "_report.txt"))
    return summarize(root, dataset, scaling, seeds)


def finalize(root, dataset, methods, seeds=None, scaling=cfg.SCALING, device=None):
    """Run only after locking method choices. Rebuild the exact recorded checkpoint."""
    seeds = cfg.SEEDS if seeds is None else seeds
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    # Do not reveal any final score if the requested comparison is incomplete.
    requested = [location(root, dataset, method, seed, scaling)
                 for method in methods for seed in seeds]
    missing = [str(path) for path in requested
               if not (path / "results.json").is_file() or not (path / "best.pt").is_file()]
    if not requested or missing:
        raise ValueError(f"Check selected runs and seeds before evaluation. Missing {missing}")
    current = None
    for method in methods:
        for seed in seeds:
            folder = location(root, dataset, method, seed, scaling)
            record = json.loads((folder / "results.json").read_text())
            info = record["data"]
            training = info["config"]["training"]
            key = (info["preprocessing"], training["batch_size"], training["num_workers"])
            if key != current:
                loaders, actual = prepare(dataset, key[1], key[2], key[0])
                current = key
            if (json.dumps(actual, sort_keys=True) != json.dumps(info, sort_keys=True)
                    or protocol() != record["protocol"] or code_id() != record["source_sha256"] or record["method"] != method
                    or record["seed"] != seed or record["scaling"] != scaling):
                raise ValueError("Run definition, source or cohort changed since fitting")
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model, spec = build(method, dataset == "chexpert", seed, scaling,
                                revision=record["model"].get("revision"))
            state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
            if spec != record["model"] or set(state) != {k for k,p in model.named_parameters() if p.requires_grad}:
                raise ValueError("Checkpoint architecture mismatch")
            model.load_state_dict(state, strict=False)
            del state
            model.to(device)
            with measure(device) as resources:
                score, predictions = evaluate(model, loaders[2], device, info)
            del model
            np.savez_compressed(folder / "evaluation.tmp.npz", **predictions)
            (folder / "evaluation.tmp.npz").replace(folder / "evaluation.npz")
            record.update(evaluation=score, evaluation_resources=resources, evaluation_hardware=hardware(device),
                          evaluation_cohort="expert" if dataset == "chexpert" else "test",
                          evaluated_utc=datetime.now(timezone.utc).isoformat())
            plot_run(folder, record, "evaluation")
            report(folder, record)
            print(folder, score["macro_auroc"])


def summarize(root, dataset, scaling=cfg.SCALING, seeds=None):
    """Recreate summaries from successful runs, ignoring v1 and staging directories."""
    import pandas as pd
    seeds = cfg.SEEDS if seeds is None else seeds
    rows = []
    revision, settings = code_id(), protocol()
    for path in (location(root, dataset, method, seed, scaling) / "results.json"
                 for seed in seeds for method in METHODS):
        if not path.is_file():
            continue
        r = json.loads(path.read_text())
        if r["source_sha256"] != revision or r.get("protocol") != settings:
            print("Excluded different code revision", path)
            continue
        rows.append(dict(method=r["method"], seed=r["seed"], epochs=r["epochs"],
                         batch=r["data"]["config"]["training"]["batch_size"],
                         gpu=r["hardware"]["gpu"], trainable=r["trainable"],
                         train_s=r["train_seconds"], fit_s=r["fit"]["wall_seconds"],
                         allocated_mib=r["fit"]["peak_allocated_mib"],
                         reserved_mib=r["fit"]["peak_reserved_mib"],
                         throughput=r["train_images_per_second"], best_epoch=r["best_epoch"],
                         val_f1=r["validation"]["macro_f1"],
                         val_auroc=r["validation"]["macro_auroc"],
                         final_auroc=r.get("evaluation", {}).get("macro_auroc"),
                         final_f1=r.get("evaluation", {}).get("macro_f1"),
                         final_acc=r.get("evaluation", {}).get("accuracy"),
                         patient_acc=r.get("evaluation", {}).get("patient", {}).get("accuracy"),
                         split=r["data"]["split"]["train"]["sha256"]))
    if not rows:
        raise FileNotFoundError(f"No compatible completed runs under {root}")
    df = pd.DataFrame(rows)
    if df.split.nunique() != 1:
        raise ValueError("Mixed splits in comparison")
    for seed, frame in df.groupby("seed"):
        base = location(root, dataset, "probe", int(seed), scaling).parent
        comparison(frame, base / "summary", f"{dataset}_{cfg.MODEL}_{scaling}_seed_{seed}")
    return df.sort_values(["method", "seed"])
