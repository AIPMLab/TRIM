"""All paths and hyper-parameters of the TRIM pipeline in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CASES_CSV = ROOT / "data" / "cases.csv"          # one row per scan: center, patient_id, image_path, mask_path, label
PROCESSED = ROOT / "processed"                    # cropped tumour stacks + tumours.csv + slices_index.csv
FEATURES = ROOT / "features" / "dinov2_b_regions.npz"
SPLITS = ROOT / "splits" / "folds_5cv.csv"
RESULTS = ROOT / "results"

# ---------------- preprocessing
SPACING_MM = 0.625        # in-plane resampling (slice thickness is kept)
CROP_PX = 160             # 160 px x 0.625 mm = 100 mm field of view, centred on the tumour
CLIP_PCT = (1, 99)        # intensity clipping percentiles, then scaling to [0, 1]
SLICE_FRAC = 0.3          # keep slice if tumour area >= 0.3 x largest tumour area ...
SLICE_MIN_PX = 20         # ... and >= 20 px; the largest slice is always kept

# ---------------- encoder (frozen)
ENCODER = "dinov2_vitb14"  # DINOv2 ViT-B/14 from torch.hub, 86 M parameters, never trained
IMG_SIZE = 224             # 160 px crop -> 224 px, 16 x 16 patches of 14 px (= 10 crop px = 6.25 mm)
BATCH = 64

# ---------------- mask-guided pooling
RIM_IN_PX = 5              # rim 0-3 mm  (5 px x 0.625 mm)
RIM_OUT_PX = 10            # rim 3-6 mm  (10 px)
PRIMARY = ["cls", "tumour", "rim_in", "rim_out", "outside"]   # 5 x 768 = 3,840 features
BLOCKS = ["cls", "global", "tumour", "rim_in", "rim_out", "outside"]

# ---------------- splits / training
N_FOLDS = 5
SEED = 42
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 1.0]   # L2 logistic regression, picked on validation AUC

# ---------------- federated learning (FedAvg)
FL_ROUNDS = 60
FL_LOCAL_EPOCHS = 1
FL_LR = 0.05
FL_BATCH = 64
FL_WEIGHT_DECAY = [1e-4, 1e-3, 1e-2]
FL_SEEDS = [0, 1, 2]

# ---------------- evaluation
N_BOOT = 2000
