"""Data preparation for the paper reruns, including stable sample and group keys."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image

from src import config as settings
from src.utils.yaml_config import load_config

from . import (build_brain_tumor_dataloaders, build_brain_tumor_transforms,
               build_chexpert_dataloaders, build_transforms)
from .brain_tumor_dataset import load_ndjson_records
from .patient_split import patient

MRI_REV = "42d58a61c6813e4800a71eca105449b4acf6f549"
MRI_REPO = "Srushrey/Figshare_Brain_Tumor"


def digest(text):
    return sha256(text.encode()).hexdigest()


def prepare_mri(manifest, cache):
    """Rebuild the same groups from public PNGs, without expired signed JPEG URLs."""
    from datasets import load_dataset, Image as HFImage

    index = cache / "index.json"
    expected = {Path(r["file"]).stem: r["label"]
                for group in load_ndjson_records(manifest) for r in group}
    cache.mkdir(exist_ok=True, parents=True)
    if index.exists():
        ids = json.loads(index.read_text())
        if ids.keys() == expected.keys() and all((cache / f"{k}.png").is_file() for k in ids):
            return ids
    ids = {}
    data = load_dataset(MRI_REPO, revision=MRI_REV)
    for shard in data.values():
        rows = shard.select_columns(["id", "pid", "label_id", "image"]).cast_column(
            "image", HFImage(decode=False))
        for r in rows:
            key = str(r["id"])
            if not r["pid"] or key in ids or expected[key] != r["label_id"] - 1:
                raise ValueError("MRI identity or class mismatch")
            ids[key] = digest("mri/" + str(r["pid"]))
            source = r["image"]
            with Image.open(BytesIO(source["bytes"]) if source["bytes"] else source["path"]) as im:
                x = np.asarray(im, dtype=np.float32)
                # Preserve relative intensity before percentile clipping on 8-bit inputs.
                x = (x - x.min()) * (255 / max(float(np.ptp(x)), 1))
                Image.fromarray(x.astype("uint8")).save(cache / f"{key}.png")
    if ids.keys() != expected.keys() or len(ids) != 3064:
        raise ValueError("Incomplete MRI mirror")
    index.write_text(json.dumps(ids))
    return ids


def prepare(dataset, batch_size=settings.BATCH_SIZE, workers=settings.WORKERS, preprocessing="standard"):
    if dataset not in ("chexpert", "brain_tumor"):
        raise ValueError(dataset)
    cfg = load_config(settings.CONFIG_DIR / f"{dataset}.yaml")
    cfg["training"] = {"batch_size": batch_size, "num_workers": workers}
    cx = dataset == "chexpert"
    p = cfg["preprocessing"]
    p["image_size"] = settings.IMAGE_SIZE
    if cx:
        cfg["subset"].update(seed=settings.SPLIT_SEED, train_size=settings.CHEXPERT_BUDGET,
                             validation_fraction=settings.VALIDATION_FRACTION)
        cfg["dataset"]["uncertainty_policy"] = settings.UNCERTAINTY_POLICY
    args = (p["image_size"], p["normalize_mean"], p["normalize_std"])
    crop = dict(crop_scale_min=p.get("crop_scale_min", .75), crop_scale_max=p.get("crop_scale_max", 1.))
    if cx:
        transforms = [build_transforms(*args, augment=a, resize_ratio=p.get("resize_ratio", 1.14),
                                       **crop) for a in (True, False)]
    else:
        transforms = build_brain_tumor_transforms(
            *args, low_pct=cfg["dataset"]["mri_clip_percentile_low"],
            high_pct=cfg["dataset"]["mri_clip_percentile_high"], **crop)
    if preprocessing != "standard":
        from .ablations import (LogTransform, MRIEnhancedPreprocessing,
                                     CLAHEUnsharpTransform, MRILogUnsharpTransform)
        choices = ([LogTransform, CLAHEUnsharpTransform] if cx
                   else [MRIEnhancedPreprocessing, MRILogUnsharpTransform])
        for transform in transforms:
            transform.transforms[:0 if cx else 1] = [choices[["pre1", "pre2"].index(preprocessing)]()]

    if cx:
        loaders = build_chexpert_dataloaders(cfg, *transforms)
        labels = cfg["dataset"]["label_names"]
        audit = loaders[0].dataset.audit
        for loader in loaders:
            ds = loader.dataset
            paths = list(ds.hf_dataset["Path"])
            ds.keys = [digest(s) for s in paths]
            ds.groups = [digest(f"cx/{patient(s)}") for s in paths]
        ds = loaders[0].dataset
        counts = [sum(ds._remap_label(x) for x in ds.hf_dataset[label]) for label in labels]
    else:
        manifest = settings.PROJECT / cfg["dataset"]["ndjson_path"]
        cache = settings.PROJECT / "data" / ("cheng_" + MRI_REV[:10] + "_" + digest(Path(manifest).read_text(encoding="utf8"))[:10])
        ids = prepare_mri(manifest, cache)
        loaders = build_brain_tumor_dataloaders(cfg, manifest, cache, *transforms)
        labels = list(cfg["dataset"]["class_names"].values())
        audit, seen = {}, set()
        for name, loader in zip(("train", "validation", "test"), loaders):
            ds = loader.dataset
            keys = [Path(r["file"]).stem for r in ds.records]
            for r, key in zip(ds.records, keys):
                r["file"] = f"{key}.png"
            ds.keys = [digest("slice/" + k) for k in keys]
            ds.groups = [ids[k] for k in keys]
            patients = set(ds.groups)
            if not patients or patients & seen:
                raise ValueError("MRI patient overlap or empty partition")
            seen.update(patients)
            audit[name] = dict(images=len(ds), patients=len(patients), sha256=digest("\n".join(keys)))
        if len(seen) != 233:
            raise ValueError("Unexpected number of MRI patients")
        counts = np.bincount([r["label"] for r in loaders[0].dataset.records], minlength=3).tolist()
        cfg["dataset"].update(source=MRI_REPO, revision=MRI_REV, image_root=str(cache))
    print(dataset, audit, dict(zip(labels, counts)))
    return loaders, dict(dataset=dataset, config=cfg, preprocessing=preprocessing, labels=labels,
                         split=audit, train_counts=counts, patient_overlap=0)
