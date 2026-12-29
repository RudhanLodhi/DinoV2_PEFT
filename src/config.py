"""Shared paper settings. Edit here before starting a new notebook kernel."""
from pathlib import Path

# Only change SEEDS to run another training replicate. Keep the partition fixed.
SEEDS = [42, 43, 44]  # All training notebooks use this list. Use [42] for a pilot.
SPLIT_SEED = 42
MODEL = "base"  # small, base or large
MODELS = {"small": (384, 12), "base": (768, 12), "large": (1024, 24)}
WIDTH, DEPTH = MODELS[MODEL]
BACKBONE = f"facebook/dinov2-{MODEL}"
BACKBONE_REVISION = None  # resolved HF commit is saved with each run

PROJECT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT / "src" / "configs"
MY_DRIVE = Path("/content/drive/MyDrive")
OUTPUT_ROOT = MY_DRIVE / "dinov2_peft" if MY_DRIVE.is_dir() else PROJECT / "outputs"
DATASETS = ("chexpert", "brain_tumor")
CHEXPERT_BUDGET = 10_000
VALIDATION_FRACTION = 0.2
UNCERTAINTY_POLICY = "u_zeros"
IMAGE_SIZE = 224
BATCH_SIZE = 32
WORKERS = 2
EPOCHS = {"chexpert": 10, "brain_tumor": 12}
BASELINE_EPOCHS = 20
BASELINE_LR = 0.01
MOMENTUM = 0.9
ADAPTER_LR = 2e-4
FULL_LR = 1e-5
HEAD_LR = 5e-3
CONV_LR = {"chexpert": 5e-5, "brain_tumor": 1e-4}
CONV_HEAD_LR = 1e-3
WEIGHT_DECAY = 1e-4
CONV_CXR_DECAY = 1e-2
WARMUP = 0.10
GRAD_CLIP = 1.0
AMP = True

# All block indices are zero-based. Last-quarter placements scale with depth.
RANKS = (4, 8, 16, 32, 48)
RANK_METHODS = tuple(f"r{r}" for r in RANKS)
DEFAULT_RANK = 16
FUSION_RANK = DEFAULT_RANK
SCALING = "constant"  # alpha = rank. "legacy" uses FIXED_ALPHA instead.
FIXED_ALPHA = 16
LORA_DROPOUT = 0.1
TARGETS = ("query", "value")
ALL_TARGETS = ("query", "key", "value", "output")


def layer_plan(depth):
    return {
        "first_quarter": (16, tuple(range(depth // 4))),
        "last_quarter": (16, tuple(range(depth * 3 // 4, depth))),
        "alternating8": (8, tuple(range(0, depth, 2))),
        "alternating": (16, tuple(range(0, depth, 2))),
        "last_third": (32, tuple(range(depth * 2 // 3, depth))),
        "all_attention": (16, tuple(range(depth))),
    }


LAYERS = layer_plan(DEPTH)
CONTROLS = ("bitfit", "full")
DINO_FUSION = ("projected", "hog", "gabor")
CONV = ("convnext", "convnext_lbp", "convnext_edge")
PROBES = ("baseline", "probe", "pre1", "pre2")
METHODS = (*PROBES, *RANK_METHODS, *LAYERS, *DINO_FUSION, *CONV, *CONTROLS)

# The same selection rule applies to both internal validation cohorts.
CHECKPOINT_METRIC = "macro_auroc"  # also macro_f1 or macro_average_precision
METRICS = ("auroc", "average_precision", "precision", "recall", "f1", "brier")
CHEXPERT_THRESHOLD = 0.5
PLOT_FORMATS = ("pdf", "png")
# Notebook 07 only. Enable after locking comparisons on internal validation.
FINAL_EVALUATION = False
FINAL_METHODS = {d: ("probe", "r4", "r16", "first_quarter", "last_quarter", "alternating8")
                 for d in DATASETS}


class Sensitivity:
    """Notebook 15 only. Use the shared SEEDS list and keep MODEL for regular runs."""
    MODELS = ["small", "base", "large"]
    PLACEMENT = "first_quarter"  # pre-specify one placement for all sizes
    TRAIN_MISSING = True  # False for reporting only, no downloads or training


def validate():
    if not SEEDS or any(type(s) is not int or not 0 <= s < 2**32 for s in SEEDS) or len(set(SEEDS)) != len(SEEDS):
        raise ValueError("SEEDS must contain distinct nonnegative 32-bit integers")
    if SCALING not in ("constant", "legacy") or not TARGETS or not set(TARGETS) <= set(ALL_TARGETS):
        raise ValueError("Invalid LoRA scaling or projection selection")
    if not RANKS or len(set(RANKS)) != len(RANKS) or any(r <= 0 for r in RANKS):
        raise ValueError("Expected distinct positive ranks")
    if not set(METRICS) <= {"auroc", "average_precision", "precision", "recall", "f1", "brier"}:
        raise ValueError("Unsupported metric")
    if not 0 <= LORA_DROPOUT < 1 or not 0 <= WARMUP < 1:
        raise ValueError("Dropout and warmup must be in [0, 1)")
    if any(r <= 0 or not blocks or min(blocks) < 0 or max(blocks) >= DEPTH
           for r, blocks in LAYERS.values()):
        raise ValueError("Check LoRA ranks and layer indices")
    if CHECKPOINT_METRIC not in {"macro_auroc", "macro_f1", "macro_average_precision"}:
        raise ValueError("Invalid checkpoint metric")
    if not {"auroc", "f1", CHECKPOINT_METRIC[6:]} <= set(METRICS) or not 0 < CHEXPERT_THRESHOLD < 1:
        raise ValueError("Keep AUROC, F1 and the checkpoint metric enabled and use a valid threshold")
    if not PLOT_FORMATS or not set(PLOT_FORMATS) <= {"png", "pdf"}:
        raise ValueError("Use png, pdf or both")


validate()
