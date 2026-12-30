"""Step 3. Mask-guided pooling: one weighted mean of patch tokens per mask region."""
import numpy as np
from scipy import ndimage
import config as cfg


def region_weights(mask, grid=16):
    """Soft weight of every patch for each region (tumour, rim 0-3 mm, rim 3-6 mm, outside).

    mask: (160, 160) binary tumour mask of one slice. Each 14 px patch of the 224 px image covers a
    10 x 10 block of the 160 px crop, so the weight of a patch = fraction of its block inside the region.
    """
    m = mask > 0
    d_in = ndimage.binary_dilation(m, iterations=cfg.RIM_IN_PX)
    d_out = ndimage.binary_dilation(m, iterations=cfg.RIM_OUT_PX)
    regions = [m, d_in & ~m, d_out & ~d_in]
    b = mask.shape[0] // grid
    w = [r.reshape(grid, b, grid, b).mean((1, 3)).ravel() for r in regions]
    w.append(np.clip(1 - sum(w), 0, 1))                      # outside = everything else
    return np.stack(w).astype(np.float32)                    # (4, 256)


def pool_regions(cls, patches, mask):
    """cls: (768,), patches: (256, 768), mask: (160, 160) -> (6, 768) = [cls, global, tumour, rim_in, rim_out, outside]."""
    w = region_weights(mask)
    pooled = (w @ patches) / np.maximum(w.sum(1, keepdims=True), 1e-6)
    return np.vstack([cls[None], patches.mean(0, keepdims=True), pooled]).astype(np.float32)


def block(F, names=cfg.PRIMARY):
    """Pick blocks from the (N, 6, 768) feature array and flatten, e.g. the 3,840-d TMGPool descriptor."""
    return F[:, [cfg.BLOCKS.index(n) for n in names]].reshape(len(F), -1)
