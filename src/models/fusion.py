"""Shared implementations from the original fusion runs."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import convnext_base, ConvNeXt_Base_Weights


class HOGFeatureExtractor(nn.Module):
    """Differentiable/vectorized Histogram of Oriented Gradients (HOG) extractor.

    Computes Sobel gradients on unnormalized luminance, soft-bins unsigned gradient
    orientations into `num_bins` bins over a `(grid_size x grid_size)` spatial grid,
    and applies L2 normalization.
    Output dimension: num_bins * grid_size * grid_size (default: 9 * 7 * 7 = 441).
    """

    def __init__(self, num_bins: int = 9, grid_size: int = 7) -> None:
        super().__init__()
        self.num_bins = num_bins
        self.grid_size = grid_size
        self.out_dim = num_bins * grid_size * grid_size

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

        bin_centers = torch.linspace(0.0, math.pi, num_bins + 1)[:-1] + (math.pi / (2.0 * num_bins))
        self.register_buffer("bin_centers", bin_centers.view(1, num_bins, 1, 1))
        self.bin_width = math.pi / num_bins

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        gray = 0.299 * x_raw[:, 0:1] + 0.587 * x_raw[:, 1:2] + 0.114 * x_raw[:, 2:3]

        gx = F.conv2d(gray, self.sobel_x, padding=1)
        gy = F.conv2d(gray, self.sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
        angle = torch.atan2(gy, gx) % math.pi  # unsigned orientation in [0, pi)

        # Triangular soft voting across orientation bins
        diff = torch.abs(angle - self.bin_centers)
        diff = torch.minimum(diff, math.pi - diff)
        weights = F.relu(1.0 - diff / self.bin_width)
        hist_map = mag * weights  # (B, num_bins, H, W)

        pooled = F.adaptive_avg_pool2d(hist_map, (self.grid_size, self.grid_size))
        feat = pooled.flatten(start_dim=1)  # (B, num_bins * grid_size * grid_size)
        return F.normalize(feat, p=2, dim=-1, eps=1e-6)


class GaborFeatureExtractor(nn.Module):
    """Multi-scale, multi-orientation 2D Gabor Filter Bank texture extractor.

    Applies `len(orientations) * len(wavelengths)` fixed 2D Gabor kernels to luminance,
    then pools global mean, global std, and 2x2 spatial quadrant means of filter energy.
    Output dimension: num_filters * 6 (default: 32 * 6 = 192).
    """

    def __init__(
        self,
        num_orientations: int = 8,
        wavelengths: tuple[float, ...] = (4.0, 8.0, 12.0, 16.0),
        kernel_size: int = 15,
    ) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        half = kernel_size // 2
        y, x = torch.meshgrid(
            torch.arange(-half, half + 1, dtype=torch.float32),
            torch.arange(-half, half + 1, dtype=torch.float32),
            indexing="ij",
        )

        kernels = []
        for lam in wavelengths:
            sigma = 0.56 * lam
            gamma = 0.5
            for k in range(num_orientations):
                theta = k * math.pi / num_orientations
                x_t = x * math.cos(theta) + y * math.sin(theta)
                y_t = -x * math.sin(theta) + y * math.cos(theta)
                gb = torch.exp(-(x_t**2 + (gamma**2) * (y_t**2)) / (2.0 * sigma**2)) * torch.cos(
                    2.0 * math.pi * x_t / lam
                )
                gb = gb - gb.mean()
                gb = gb / (gb.norm() + 1e-6)
                kernels.append(gb)

        kernel_bank = torch.stack(kernels, dim=0).unsqueeze(1)  # (F, 1, K, K)
        self.register_buffer("kernels", kernel_bank)
        self.padding = half
        self.out_dim = len(kernels) * 6

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        gray = 0.299 * x_raw[:, 0:1] + 0.587 * x_raw[:, 1:2] + 0.114 * x_raw[:, 2:3]

        resp = torch.abs(F.conv2d(gray, self.kernels, padding=self.padding))  # (B, F, H, W)
        g_mean = resp.mean(dim=(2, 3))
        g_std = resp.std(dim=(2, 3))
        quad = F.adaptive_avg_pool2d(resp, (2, 2)).flatten(start_dim=1)  # (B, 4*F)
        feat = torch.cat([g_mean, g_std, quad], dim=-1)
        return F.normalize(feat, p=2, dim=-1, eps=1e-6)


class HybridDINOv2Model(nn.Module):
    """DINOv2 ViT-B/14 + LoRA with optional Gated Projection-Concatenation Feature Fusion."""

    def __init__(
        self,
        backbone: nn.Module,
        num_outputs: int,
        feature_extractor: nn.Module | None = None,
        proj_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_extractor = feature_extractor
        self.deep_proj = nn.Sequential(
            nn.LayerNorm(backbone.config.hidden_size),
            nn.Linear(backbone.config.hidden_size, proj_dim),
            nn.GELU(),
        )

        if feature_extractor is not None:
            hc_dim: int = int(feature_extractor.out_dim)
            self.hc_proj = nn.Sequential(
                nn.LayerNorm(hc_dim),
                nn.Linear(hc_dim, proj_dim),
                nn.GELU(),
            )
            # Gated concatenation fusion: learns per-dimension weighting of handcrafted features
            self.fusion_gate = nn.Sequential(
                nn.Linear(proj_dim * 2, proj_dim),
                nn.Sigmoid(),
            )
            self.fusion_head = nn.Sequential(
                nn.LayerNorm(proj_dim * 2),
                nn.Dropout(dropout),
                nn.Linear(proj_dim * 2, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(proj_dim, num_outputs),
            )
        else:
            self.hc_proj = None
            self.fusion_gate = None
            self.fusion_head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(proj_dim, num_outputs),
            )

    def head_parameters(self):
        params = list(self.deep_proj.parameters()) + list(self.fusion_head.parameters())
        if self.hc_proj is not None:
            params += list(self.hc_proj.parameters())
        if self.fusion_gate is not None:
            params += list(self.fusion_gate.parameters())
        return params

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        cls_token = self.backbone(pixel_values=pixel_values).last_hidden_state[:, 0, :]
        f_deep = self.deep_proj(cls_token)

        if self.feature_extractor is not None:
            hc_raw = self.feature_extractor(pixel_values).to(f_deep.dtype)
            f_hc = self.hc_proj(hc_raw)
            gate = self.fusion_gate(torch.cat([f_deep, f_hc], dim=-1))
            fused = torch.cat([f_deep, gate * f_hc], dim=-1)
            return self.fusion_head(fused)

        return self.fusion_head(f_deep)


class MultiScaleLBPExtractor(nn.Module):
    """Multi-radius Local Binary Pattern (LBP) descriptor over radii R in (1, 2, 3).

    For each radius R, compares each pixel against 8 circularly sampled neighbors to form
    8-bit local micro-texture response maps, then pools spatial 4x4 grid statistics
    (mean & std of bit-activation energy + transition count / uniformity energy).
    Output dimension: len(radii) * 9 * 16 = 3 * 144 = 432.
    """

    def __init__(self, radii: tuple[int, ...] = (1, 2, 3), grid_size: int = 4) -> None:
        super().__init__()
        self.radii = radii
        self.grid_size = grid_size
        self.out_dim = len(radii) * 9 * (grid_size * grid_size)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        # Precompute 8 directional difference kernels for each radius
        self.num_neighbors = 8
        for r in radii:
            ksize = 2 * r + 1
            kernels = torch.zeros(8, 1, ksize, ksize, dtype=torch.float32)
            for idx in range(8):
                ang = 2.0 * math.pi * idx / 8.0
                dy = int(round(r * math.sin(ang)))
                dx = int(round(r * math.cos(ang)))
                kernels[idx, 0, r + dy, r + dx] = 1.0
                kernels[idx, 0, r, r] = -1.0
            self.register_buffer(f"lbp_k_{r}", kernels)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        gray = 0.299 * x_raw[:, 0:1] + 0.587 * x_raw[:, 1:2] + 0.114 * x_raw[:, 2:3]

        feats = []
        for r in self.radii:
            k = getattr(self, f"lbp_k_{r}")
            diffs = F.conv2d(gray, k, padding=r)  # (B, 8, H, W)
            bits = (diffs >= 0).float()  # binary neighbor indicators
            # Uniformity transitions between adjacent circular bits (captures smooth vs. noisy texture)
            transitions = torch.abs(bits - torch.roll(bits, shifts=1, dims=1)).mean(dim=1, keepdim=True)
            stacked = torch.cat([bits, transitions], dim=1)  # (B, 9, H, W)
            pooled = F.adaptive_avg_pool2d(stacked, (self.grid_size, self.grid_size)).flatten(start_dim=1)
            feats.append(pooled)

        out = torch.cat(feats, dim=-1)
        return F.normalize(out, p=2, dim=-1, eps=1e-6)


class EdgeLaplacianPyramidExtractor(nn.Module):
    """Multi-scale Edge (Sobel) + Laplacian-of-Gaussian (LoG) + Intensity Statistics descriptor.

    Evaluates 3 pyramid scales (full 224, half 112, quarter 56) extracting Sobel edge energy,
    LoG blob/contour energy, and local intensity mean/std over a 4x4 spatial grid.
    Output dimension: 3 scales * 4 channels * 16 grid cells = 192.
    """

    def __init__(self, grid_size: int = 4) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.out_dim = 3 * 4 * (grid_size * grid_size)

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]])
        log_k = torch.tensor(
            [
                [0.0, 0.0, -1.0, 0.0, 0.0],
                [0.0, -1.0, -2.0, -1.0, 0.0],
                [-1.0, -2.0, 16.0, -2.0, -1.0],
                [0.0, -1.0, -2.0, -1.0, 0.0],
                [0.0, 0.0, -1.0, 0.0, 0.0],
            ]
        ) / 16.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("log_k", log_k.view(1, 1, 5, 5))

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_raw = (x.float() * self.std + self.mean).clamp(0.0, 1.0)
        gray = 0.299 * x_raw[:, 0:1] + 0.587 * x_raw[:, 1:2] + 0.114 * x_raw[:, 2:3]

        feats = []
        cur = gray
        for s in range(3):
            if s > 0:
                cur = F.avg_pool2d(cur, kernel_size=2, stride=2)
            gx = F.conv2d(cur, self.sobel_x, padding=1)
            gy = F.conv2d(cur, self.sobel_y, padding=1)
            edge_mag = torch.sqrt(gx * gx + gy * gy + 1e-8)
            log_resp = torch.abs(F.conv2d(cur, self.log_k, padding=2))
            local_mean = F.adaptive_avg_pool2d(cur, (self.grid_size, self.grid_size))
            local_sq = F.adaptive_avg_pool2d(cur * cur, (self.grid_size, self.grid_size))
            local_std = torch.sqrt((local_sq - local_mean * local_mean).clamp(min=1e-8))
            edge_pool = F.adaptive_avg_pool2d(edge_mag, (self.grid_size, self.grid_size))
            log_pool = F.adaptive_avg_pool2d(log_resp, (self.grid_size, self.grid_size))
            feats.append(torch.cat([local_mean, local_std, edge_pool, log_pool], dim=1).flatten(start_dim=1))

        out = torch.cat(feats, dim=-1)
        return F.normalize(out, p=2, dim=-1, eps=1e-6)


def build_convnext_backbone(unfreeze_last_stages: int = 2) -> tuple[nn.Module, int]:
    """Loads pretrained ConvNeXt-Base and unfreezes the top `unfreeze_last_stages` stages."""
    model = convnext_base(weights=ConvNeXt_Base_Weights.DEFAULT)
    # Freeze all parameters first
    for p in model.parameters():
        p.requires_grad = False
    # ConvNeXt features has 8 blocks: [stem(0), stage0(1), down(2), stage1(3), down(4), stage2(5), down(6), stage3(7)]
    unfreeze_from = max(0, len(model.features) - (unfreeze_last_stages * 2))
    for idx in range(unfreeze_from, len(model.features)):
        for p in model.features[idx].parameters():
            p.requires_grad = True
    # Remove stock classifier linear layer, keep LayerNorm + Flatten
    feat_dim = model.classifier[2].in_features  # 1024
    model.classifier[2] = nn.Identity()
    return model, feat_dim


class CrossAttentionConvNeXtModel(nn.Module):
    """ConvNeXt-Base with optional Multi-Head Cross-Attention Handcrafted Feature Fusion."""

    def __init__(
        self,
        backbone: nn.Module,
        feat_dim: int,
        num_outputs: int,
        feature_extractor: nn.Module | None = None,
        proj_dim: int = 256,
        num_hc_tokens: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feature_extractor = feature_extractor
        self.proj_dim = proj_dim
        self.num_hc_tokens = num_hc_tokens

        self.deep_proj = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, proj_dim),
            nn.GELU(),
        )

        if feature_extractor is not None:
            hc_dim = int(feature_extractor.out_dim)
            self.hc_tokenizer = nn.Sequential(
                nn.LayerNorm(hc_dim),
                nn.Linear(hc_dim, proj_dim * num_hc_tokens),
                nn.GELU(),
            )
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(proj_dim)
            self.ffn = nn.Sequential(
                nn.Linear(proj_dim, proj_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(proj_dim * 2, proj_dim),
            )
            self.ffn_norm = nn.LayerNorm(proj_dim)
        else:
            self.hc_tokenizer = None
            self.cross_attn = None

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(proj_dim, num_outputs),
        )

    def head_parameters(self):
        params = list(self.deep_proj.parameters()) + list(self.classifier.parameters())
        if self.hc_tokenizer is not None:
            params += (
                list(self.hc_tokenizer.parameters())
                + list(self.cross_attn.parameters())
                + list(self.attn_norm.parameters())
                + list(self.ffn.parameters())
                + list(self.ffn_norm.parameters())
            )
        return params

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        deep_vec = self.backbone(pixel_values)  # (B, 1024)
        f_deep = self.deep_proj(deep_vec)  # (B, proj_dim)

        if self.feature_extractor is not None:
            hc_raw = self.feature_extractor(pixel_values).to(f_deep.dtype)
            hc_tokens = self.hc_tokenizer(hc_raw).view(-1, self.num_hc_tokens, self.proj_dim)
            q = f_deep.unsqueeze(1)  # (B, 1, proj_dim)
            attn_out, _ = self.cross_attn(query=q, key=hc_tokens, value=hc_tokens)
            fused = self.attn_norm(q + attn_out).squeeze(1)
            fused = self.ffn_norm(fused + self.ffn(fused))
            return self.classifier(fused)

        return self.classifier(f_deep)
