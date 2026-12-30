"""Step 2. Frozen DINOv2-B encoder + Step 3 pooling: features for every tumour slice."""
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import config as cfg
from trim.pooling import pool_regions

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


@torch.no_grad()
def run(processed=cfg.PROCESSED, out=cfg.FEATURES):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = torch.hub.load("facebookresearch/dinov2", cfg.ENCODER).to(dev).eval()
    for p in enc.parameters():
        p.requires_grad = False                                # frozen: never trained
    idx = pd.read_csv(processed / "fov100" / "slices_index.csv")
    feats, keys = [], []
    for tid, g in idx.groupby("tumor_id", sort=False):
        z = np.load(processed / "fov100" / f"{tid}.npz")
        img, msk = z["img"].astype(np.float32), z["mask"]
        assert img.ndim == 3 and img.shape[1:] == (cfg.CROP_PX, cfg.CROP_PX), f"{tid}: unexpected image shape {img.shape}"
        sl = g.slice_idx.values
        for s in range(0, len(sl), cfg.BATCH):
            b = sl[s:s + cfg.BATCH]
            x = torch.from_numpy(img[b]).unsqueeze(1)
            x = F.interpolate(x, size=cfg.IMG_SIZE, mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
            o = enc.forward_features(((x - MEAN) / STD).to(dev))
            cls, pt = o["x_norm_clstoken"].float().cpu().numpy(), o["x_norm_patchtokens"].float().cpu().numpy()
            for j, si in enumerate(b):
                feats.append(pool_regions(cls[j], pt[j], msk[si])); keys.append(f"{tid}|{si}")
        print(tid, len(sl), "slices")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, F=np.stack(feats).astype(np.float16), keys=np.array(keys))
    print(f"features {np.stack(feats).shape} -> {out}")


def load(path=cfg.FEATURES):
    d = np.load(path, allow_pickle=True)
    return d["F"].astype(np.float32), {k: i for i, k in enumerate(d["keys"])}
