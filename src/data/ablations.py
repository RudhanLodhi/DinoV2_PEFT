"""Optional frozen-probe image transformations."""
import cv2
import numpy as np
from PIL import Image

from .transforms import MRIPercentileClip


class LogTransform:
    """Controlled logarithmic intensity transformation for 8-bit chest radiographs."""

    def __init__(
        self,
        alpha: float = 3.0,
        blend: float = 0.5,
        low_pct: float = 1.0,
        high_pct: float = 99.0,
    ) -> None:
        self.alpha: float = float(alpha)
        self.blend: float = float(blend)
        self.low_pct: float = float(low_pct)
        self.high_pct: float = float(high_pct)
        self.denom: float = float(np.log1p(self.alpha))

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("L"), dtype=np.float32)
        lo = float(np.percentile(arr, self.low_pct))
        hi = float(np.percentile(arr, self.high_pct))

        if hi > lo:
            r_norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
        else:
            r_norm = np.clip(arr / 255.0, 0.0, 1.0)

        # Controlled logarithmic mapping in [0, 1]
        s_log = np.log1p(np.multiply(self.alpha, r_norm)) / self.denom

        # Residual blend preserves bright-tissue gradients (heart/edema/effusion)
        w_orig = 1.0 - self.blend
        out = np.add(np.multiply(w_orig, r_norm), np.multiply(self.blend, s_log))
        out_u8 = np.clip(np.multiply(out, 255.0), 0.0, 255.0).astype(np.uint8)

        return Image.fromarray(out_u8).convert("RGB")


class MRIEnhancedPreprocessing:
    """Applies foreground percentile clipping, CLAHE, and morphological opening with residual blending.

    Steps:
    1. Convert input PIL Image to single-channel grayscale float32.
    2. Compute [low_pct, high_pct] intensity percentiles on foreground brain pixels (arr > 5)
       so black background pixels do not skew the clipping range, then rescale to [0, 255].
    3. Apply CLAHE (adaptive local contrast enhancement) and Morphological Opening (3x3 elliptical
       structuring element to remove isolated bright speckle noise) while keeping background masked.
    4. Alpha-blend the CLAHE+Morph image with the percentile-clipped image to preserve global
       intensity contrast for DINOv2 patch embeddings while enhancing local lesion boundaries.
    """

    def __init__(
        self,
        low_pct: float = 5.0,
        high_pct: float = 95.0,
        clahe_clip: float = 1.5,
        clahe_grid: tuple[int, int] = (8, 8),
        morph_kernel_size: int = 3,
        blend_alpha: float = 0.5,
    ) -> None:
        self.low_pct: float = low_pct
        self.high_pct: float = high_pct
        self.clahe_clip: float = clahe_clip
        self.clahe_grid: tuple[int, int] = clahe_grid
        self.morph_kernel_size: int = morph_kernel_size
        self.blend_alpha: float = blend_alpha
        self.kernel: np.ndarray = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (morph_kernel_size, morph_kernel_size),
        )

    def process_stages(
        self, img: Image.Image
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Returns (raw_gray, clipped_u8, clahe_u8, final_blended_u8) for inspection and training."""
        raw_gray: np.ndarray = np.array(img.convert("L"), dtype=np.float32)
        fg_mask: np.ndarray = raw_gray > 5.0

        if np.any(fg_mask):
            lo: float = float(np.percentile(raw_gray[fg_mask], self.low_pct))
            hi: float = float(np.percentile(raw_gray[fg_mask], self.high_pct))
        else:
            lo = float(np.percentile(raw_gray, self.low_pct))
            hi = float(np.percentile(raw_gray, self.high_pct))

        if hi > lo:
            clipped = np.clip(raw_gray, lo, hi)
            clipped = (clipped - lo) / (hi - lo) * 255.0
            clipped[~fg_mask] = 0.0
        else:
            clipped = raw_gray.copy()

        clipped_u8: np.ndarray = np.clip(clipped, 0, 255).astype(np.uint8)

        # Instantiate CLAHE locally per call for multi-worker DataLoader safety
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip, tileGridSize=self.clahe_grid)
        clahe_u8: np.ndarray = clahe.apply(clipped_u8)
        clahe_u8[~fg_mask] = 0

        morph_u8: np.ndarray = cv2.morphologyEx(clahe_u8, cv2.MORPH_OPEN, self.kernel)
        morph_u8[~fg_mask] = 0

        blended: np.ndarray = (
            (1.0 - self.blend_alpha) * clipped_u8.astype(np.float32)
            + self.blend_alpha * morph_u8.astype(np.float32)
        )
        final_u8: np.ndarray = np.clip(blended, 0, 255).astype(np.uint8)
        return raw_gray.astype(np.uint8), clipped_u8, clahe_u8, final_u8

    def __call__(self, img: Image.Image) -> Image.Image:
        _, _, _, final_u8 = self.process_stages(img)
        return Image.fromarray(final_u8).convert("RGB")


class CLAHEUnsharpTransform:
    """Applies tile-adaptive CLAHE followed by Gaussian Unsharp Masking sharpening."""
    def __init__(self, clip_limit: float = 2.0, tile_grid: tuple[int, int] = (8, 8), sharp_amount: float = 0.5) -> None:
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid
        self.sharp_amount = sharp_amount

    def __call__(self, img: Image.Image) -> Image.Image:
        gray = np.array(img.convert("L"), dtype=np.uint8)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid)
        enhanced = clahe.apply(gray)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), sigmaX=1.0)
        sharpened = cv2.addWeighted(enhanced, 1.0 + self.sharp_amount, blurred, -self.sharp_amount, 0)
        return Image.fromarray(sharpened).convert("RGB")


class MRILogUnsharpTransform:
    """Applies [5th, 95th] percentile clip -> Logarithmic intensity transform -> Gaussian Unsharp Masking."""
    def __init__(self, sharp_amount: float = 0.5) -> None:
        self.clip = MRIPercentileClip(5.0, 95.0)
        self.c = 255.0 / np.log1p(255.0)
        self.sharp_amount = sharp_amount

    def __call__(self, img: Image.Image) -> Image.Image:
        clipped = np.array(self.clip(img).convert("L"), dtype=np.float32)
        log_img = np.clip(self.c * np.log1p(clipped), 0, 255).astype(np.uint8)
        blurred = cv2.GaussianBlur(log_img, (5, 5), sigmaX=1.0)
        sharpened = cv2.addWeighted(log_img, 1.0 + self.sharp_amount, blurred, -self.sharp_amount, 0)
        return Image.fromarray(sharpened).convert("RGB")
