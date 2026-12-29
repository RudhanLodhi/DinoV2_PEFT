"""Keep patient-split audits usable without PyTorch or image dependencies."""
from importlib import import_module

_EXPORTS = {
    "CHEXPERT_LABEL_NAMES": ("chexpert_dataset", "LABEL_NAMES"),
    "CheXpertDataset": ("chexpert_dataset", "CheXpertDataset"),
    "BrainTumorDataset": ("brain_tumor_dataset", "BrainTumorDataset"),
    "build_chexpert_dataloaders": ("chexpert_dataset", "build_chexpert_dataloaders"),
    "build_brain_tumor_dataloaders": ("brain_tumor_dataset", "build_brain_tumor_dataloaders"),
    "build_transforms": ("transforms", "build_transforms"),
    "build_brain_tumor_transforms": ("transforms", "build_brain_tumor_transforms"),
    "MRIPercentileClip": ("transforms", "MRIPercentileClip"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    module, attr = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attr)
    globals()[name] = value
    return value
