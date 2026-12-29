"""Model definitions shared by all v2 training and evaluation notebooks."""
import random
import re

import numpy as np
import torch
from torch import nn

from src import config as cfg
from src.config import BACKBONE, CONV, DINO_FUSION, LAYERS, METHODS, PROBES


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Classifier(nn.Module):
    def __init__(self, backbone, outputs):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, outputs)

    def forward(self, x):
        return self.head(self.backbone(pixel_values=x).last_hidden_state[:, 0])


def adapt(model, method, scaling):
    from peft import LoraConfig, inject_adapter_in_model

    if method in LAYERS:
        rank, layers = LAYERS[method]
    else:
        rank = cfg.FUSION_RANK if method in DINO_FUSION else int(method[1:])
        layers = tuple(range(model.config.num_hidden_layers))
    # Explicit full names avoid adapting FFN dense layers in transformers 4.x.
    projections = cfg.ALL_TARGETS if method == "all_attention" else cfg.TARGETS
    aliases = {"query": ("query", "q_proj"), "value": ("value", "v_proj"),
               "key": ("key", "k_proj"), "output": ("dense", "o_proj", "out_proj")}
    targets = {item for target in projections for item in aliases[target]}
    names = []
    for name, mod in model.named_modules():
        match = re.search(r"(?:layer|layers)\.(\d+)\.", name)
        if not match or int(match[1]) not in layers or not isinstance(mod, nn.Linear):
            continue
        if not any(part in ("attention", "attn") for part in name.split(".")):
            continue
        if name.split(".")[-1] in targets:
            names.append(name)
    expected = len(layers) * len(projections)
    if len(names) != expected:
        raise ValueError(f"Unexpected attention layout: expected {expected}, found {names}")
    alpha = rank if scaling == "constant" else cfg.FIXED_ALPHA
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=cfg.LORA_DROPOUT,
                        target_modules=names, bias="none")
    inject_adapter_in_model(config, model)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if count != 2 * model.config.hidden_size * rank * expected:
        raise ValueError("Injected adapter parameter count mismatch")
    return dict(rank=rank, alpha=alpha, layers=list(layers), modules=names,
                adapter_parameters=count, dropout=cfg.LORA_DROPOUT)


def build(method, cx, seed, scaling, revision=None):
    if method not in METHODS or scaling not in ("constant", "legacy"):
        raise ValueError((method, scaling))
    from . import fusion
    seed_all(seed)
    outputs = 5 if cx else 3
    if method in CONV:
        stages = 1 if cx else 2
        backbone, dim = fusion.build_convnext_backbone(stages)
        extractor = {"convnext": lambda: None, "convnext_lbp": fusion.MultiScaleLBPExtractor,
                     "convnext_edge": fusion.EdgeLaplacianPyramidExtractor}[method]()
        seed_all(seed)
        model = fusion.CrossAttentionConvNeXtModel(backbone, dim, outputs, extractor,
                                                  dropout=0.25 if cx else 0.1)
        return model, dict(backbone="convnext_base", stages=stages,
                           weights=str(fusion.ConvNeXt_Base_Weights.DEFAULT))
    from transformers import AutoModel
    backbone = AutoModel.from_pretrained(BACKBONE, revision=revision or cfg.BACKBONE_REVISION)
    info = dict(backbone=BACKBONE, revision=getattr(backbone.config, "_commit_hash", None))
    if method != "full":
        backbone.requires_grad_(False)
        if method == "bitfit":
            for name, param in backbone.named_parameters():
                param.requires_grad_(name.endswith(".bias"))
        elif method not in PROBES:
            info.update(adapt(backbone, method, scaling))
    # Reinitialize the same linear head independently of adapter rank.
    seed_all(seed)
    if method in DINO_FUSION:
        extractor = {"projected": lambda: None, "hog": fusion.HOGFeatureExtractor,
                     "gabor": fusion.GaborFeatureExtractor}[method]()
        return fusion.HybridDINOv2Model(backbone, outputs, extractor), info
    return Classifier(backbone, outputs), info

