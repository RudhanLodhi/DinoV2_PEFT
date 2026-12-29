"""Deterministic CheXpert partitions. This module only needs the standard library."""
from collections import defaultdict
import hashlib
import random
import re


def patient(path):
    matches = re.findall(r"(?:^|/)(patient\d+)(?=/)", str(path).replace("\\", "/").lower())
    if len(matches) != 1:
        raise ValueError("Missing or ambiguous patient ID in CheXpert Path")
    return int(matches[0][7:])


def partition(paths, expert_paths, size=10000, fraction=0.2, seed=42):
    """Assign whole patients first, then independently sample each pool.

    For full-data training the validation image count can differ by one group.
    The expert cohort always takes precedence over the training pool.
    """
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must lie strictly between 0 and 1")
    expert = {patient(p) for p in expert_paths}
    if not expert:
        raise ValueError("Missing expert cohort")
    groups = defaultdict(list)
    for i, path in enumerate(paths):
        pid = patient(path)
        if pid not in expert:
            groups[pid].append(i)
    available = sum(map(len, groups.values()))
    size = available if size is None else size
    n_val = round(size * fraction)
    if size > available or not 0 < n_val < size or len(groups) < 2:
        raise ValueError("Insufficient patients or invalid subset size")
    rng = random.Random(seed)
    ids = sorted(groups)
    rng.shuffle(ids)
    valid, train = [], []
    # Stop at a whole-patient boundary near the desired fraction of all rows.
    for pid in ids:
        target = valid if len(valid) < round(available * fraction) else train
        target.extend(sorted(groups[pid], key=paths.__getitem__))
    if size < available and (len(valid) < n_val or len(train) < size - n_val):
        raise ValueError("Cannot meet these quotas without splitting patients")
    if not train or not valid:
        raise ValueError("Empty patient partition")
    rng.shuffle(train)
    rng.shuffle(valid)
    if size < available:
        train, valid = train[:size - n_val], valid[:n_val]
    splits = [[paths[i] for i in idx] for idx in (train, valid)] + [expert_paths]
    audit = audit_paths(splits)
    return train, valid, audit


def audit_paths(splits):
    seen, result = set(), {}
    for name, paths in zip(("train", "validation", "expert"), splits, strict=True):
        ids = {patient(p) for p in paths}
        if not ids or ids & seen or len(paths) != len(set(paths)):
            raise ValueError(f"Overlap, duplicate or empty {name} cohort")
        seen.update(ids)
        result[name] = dict(images=len(paths), patients=len(ids),
                            sha256=hashlib.sha256("\n".join(paths).encode()).hexdigest())
    return result
