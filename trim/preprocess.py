"""Step 1. Preprocessing: resample, normalise, crop 100 mm around each tumour, slice filter."""
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
import config as cfg


def resample_inplane(img, spacing_mm, is_mask):
    """Resample to `spacing_mm` in-plane, keep the slice thickness."""
    sp, size = img.GetSpacing(), img.GetSize()
    new_sp = (spacing_mm, spacing_mm, sp[2])
    new_size = [int(round(size[0] * sp[0] / spacing_mm)), int(round(size[1] * sp[1] / spacing_mm)), size[2]]
    f = sitk.ResampleImageFilter()
    f.SetOutputSpacing(new_sp); f.SetSize(new_size)
    f.SetOutputOrigin(img.GetOrigin()); f.SetOutputDirection(img.GetDirection())
    f.SetInterpolator(sitk.sitkNearestNeighbor if is_mask else sitk.sitkLinear)
    f.SetDefaultPixelValue(0)
    return f.Execute(img)


def to_scalar_3d(img):
    """Some FedBCa scans are stored with an extra channel / 4th dimension: keep a plain 3D scalar volume."""
    if img.GetNumberOfComponentsPerPixel() > 1:
        img = sitk.VectorIndexSelectionCast(img, 0)
    if img.GetDimension() == 4:
        size = list(img.GetSize()); size[3] = 0
        img = sitk.Extract(img, size, [0, 0, 0, 0])
    return img


def scalar_array(img, name=""):
    """Image -> (z, y, x) float array, dropping any channel / extra axis (some Center3 scans have one)."""
    a = sitk.GetArrayFromImage(img)
    if a.ndim > 3:
        shape0 = a.shape
        a = np.squeeze(a)
        while a.ndim > 3:                                     # channel is the last axis (vector pixels) or the first (4D)
            a = a[..., 0] if a.shape[-1] <= 4 else a[0]
        print(f"  note: {name} stored as {shape0}, using channel 0 -> {a.shape}")
    return a


def normalise(vol):
    lo, hi = np.percentile(vol, cfg.CLIP_PCT)
    return np.clip((vol - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def crop_centered(arr, cy, cx, size):
    """Crop size x size around (cy, cx) on the last two axes, zero-padding at the borders."""
    h = size // 2
    out = np.zeros(arr.shape[:-2] + (size, size), arr.dtype)
    y0, x0 = cy - h, cx - h
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + size, arr.shape[-2]), min(x0 + size, arr.shape[-1])
    out[..., ys - y0:ye - y0, xs - x0:xe - x0] = arr[..., ys:ye, xs:xe]
    return out


def run(cases_csv=cfg.CASES_CSV, out_dir=cfg.PROCESSED):
    """One row of cases.csv = one tumour (FedBCa gives every tumour its own mask file).

    Writes processed/fov100/<tumor_id>.npz, processed/tumors.csv and processed/fov100/slices_index.csv.
    """
    cases = pd.read_csv(cases_csv)
    (out_dir / "fov100").mkdir(parents=True, exist_ok=True)
    tumours, slices, cache = [], [], {}
    for i, c in cases.iterrows():
        if c.image_path not in cache:                            # several tumours can share one scan
            img0 = to_scalar_3d(sitk.ReadImage(str(c.image_path)))
            cache = {c.image_path: normalise(scalar_array(resample_inplane(img0, cfg.SPACING_MM, False), c.tumor_id if 'tumor_id' in cases.columns else c.image_path).astype(np.float32))}
        img = cache[c.image_path].transpose(0, 2, 1)              # (z, x, y): slices in the same orientation as the paper
        msk0 = sitk.Cast(to_scalar_3d(sitk.ReadImage(str(c.mask_path))) > 0, sitk.sitkUInt8)   # some masks are stored as float 0/1
        sp0 = msk0.GetSpacing()                                   # (x, y, z) in mm
        m0 = scalar_array(msk0) > 0
        z0, y0, x0 = np.where(m0)
        volume_mm3 = m0.sum() * sp0[0] * sp0[1] * sp0[2]
        bbox_mm = max((np.ptp(x0) + 1) * sp0[0], (np.ptp(y0) + 1) * sp0[1], (np.ptp(z0) + 1) * sp0[2])
        comp = (scalar_array(resample_inplane(msk0, cfg.SPACING_MM, True)) > 0).transpose(0, 2, 1)
        if img.shape != comp.shape:
            raise ValueError(f"{c.image_path}: image {img.shape} and mask {comp.shape} are not on the same grid")
        zz, yy, xx = np.where(comp)
        zs = np.unique(zz)                                        # slices that contain the tumour
        cy, cx = (yy.min() + yy.max()) // 2, (xx.min() + xx.max()) // 2   # centre of the 3D bounding box
        ic = crop_centered(img[zs], cy, cx, cfg.CROP_PX)
        mc = crop_centered(comp[zs].astype(np.uint8), cy, cx, cfg.CROP_PX)
        tid = str(c.tumor_id) if "tumor_id" in cases.columns else f"{c.center}_{c.patient_id}_{i}"
        np.savez_compressed(out_dir / "fov100" / f"{tid}.npz", img=ic.astype(np.float16), mask=mc)
        area = mc.reshape(len(zs), -1).sum(1)
        for k, a in enumerate(area):
            slices.append(dict(tumor_id=tid, slice_idx=k, area_px=int(a), area_frac=float(a / max(area.max(), 1))))
        tumours.append(dict(center=c.center, patient_id=c.patient_id, tumor_id=tid, label=int(c.label),
                            n_slices=len(zs), volume_mm3=volume_mm3, bbox_mm=bbox_mm,
                            exceeds_fov=bbox_mm > cfg.CROP_PX * cfg.SPACING_MM))
        print(f"{tid}: {len(zs)} slices")
    t = pd.DataFrame(tumours)
    t["log_vol"], t["log_bbox"] = np.log1p(t.volume_mm3), np.log1p(t.bbox_mm)
    t.to_csv(out_dir / "tumors.csv", index=False)
    pd.DataFrame(slices).to_csv(out_dir / "fov100" / "slices_index.csv", index=False)
    print(f"{len(t)} tumours, {len(slices)} tumour slices -> {out_dir}")


def select_slices(idx, frac=cfg.SLICE_FRAC, min_px=cfg.SLICE_MIN_PX):
    """Slice filter: area >= frac x max area and >= min_px, plus the largest slice of every tumour."""
    keep = (idx.area_frac >= frac) & (idx.area_px >= min_px)
    keep[idx.groupby("tumor_id").area_px.idxmax().values] = True
    return idx[keep].reset_index(drop=True)
