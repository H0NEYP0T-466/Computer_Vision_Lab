# %% [markdown]
# # Computer Vision Lab (2+1) — LAB MANUAL 12
# ## Semantic and Instance Segmentation: U-Net, Mask R-CNN and RoI Align
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course Instructor:** Mehmood Anwar · **Dataset:** Penn-Fudan Pedestrian
#
# Four tasks: segmentation data, metrics and losses → U-Net for semantic
# segmentation with ablations → RoI Pooling and RoI Align from scratch, verified
# against torchvision → Mask R-CNN fine-tuning, mask AP and the final U-Net vs
# Mask R-CNN comparison. **Use a GPU (T4)**; the whole notebook takes roughly
# 20–40 minutes on a T4.
#
# Everything measured is written into
# **`MuhammadFezan_Fall-23-BSCS-466_Lab12_outputs.zip`** by the last cell.

# %% ===== SETUP =====
import os, sys, json, time, random, zipfile, subprocess, warnings, importlib.util
from pathlib import Path
from collections import defaultdict

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

for mod, pkg in (("cv2", "opencv-python-headless"), ("sklearn", "scikit-learn")):
    if importlib.util.find_spec(mod) is None:       # Kaggle already ships both
        subprocess.run([sys.executable, "m", "pip", "install", "-q", pkg], check=False)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import ops

import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import jaccard_score, f1_score

torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FAST = os.environ.get("LAB_FAST", "0") == "1"
def ep(n): return max(1, n // 8) if FAST else n

NAME = "MuhammadFezan_Fall-23-BSCS-466"
LAB  = 12
ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT  = ROOT / f"{NAME}_Lab{LAB}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

T_START = time.time()
METRICS = {}
def record(k, v):
    """Store a metric. Non-finite floats become None so metrics.json stays valid JSON."""
    if isinstance(v, (np.floating, np.integer)):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        v = None
    METRICS[str(k)] = v

def savefig(fig, name, dpi=200):
    fig.tight_layout(); p = FIG / f"{name}.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight"); plt.close(fig)
    print("figure  ->", p.name); return p

def savetable(df, name):
    p = TAB / f"{name}.csv"; df.to_csv(p, index=False)
    print(f"\n--- {name} ---"); print(df.to_string(index=False)); print("table   ->", p.name)
    return p

print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| device", DEVICE)
print("outputs:", OUT)

# %% ===== DATA : Penn-Fudan Pedestrian (170 images) =====
DATA_ROOT = ROOT / "PennFudanPed"
URLS = ["https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip",
        "http://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"]

if not (DATA_ROOT / "PNGImages").exists():
    import urllib.request
    for url in URLS:
        try:
            print("downloading", url)
            zipfile_path = ROOT / "PennFudanPed.zip"
            urllib.request.urlretrieve(url, zipfile_path)
            with zipfile.ZipFile(zipfile_path) as z:
                z.extractall(ROOT)
            break
        except Exception as e:
            print("  failed:", e)

SYNTHETIC = False
if not (DATA_ROOT / "PNGImages").exists():
    # Honest fallback: a synthetic pedestrian-style stand-in with the same layout
    # (PNGImages/ + PedMasks/, instance labels 1..n). RESULTS.md says so.
    SYNTHETIC = True
    print("Penn-Fudan download failed — building a synthetic pedestrian stand-in.")
    rng_syn = np.random.default_rng(SEED)
    (DATA_ROOT / "PNGImages").mkdir(parents=True, exist_ok=True)
    (DATA_ROOT / "PedMasks").mkdir(parents=True, exist_ok=True)
    for i in range(170):
        H = int(rng_syn.integers(288, 449)); W = int(rng_syn.integers(384, 641))
        img = np.full((H, W, 3), 205, np.float32)
        img += rng_syn.normal(0, 6, img.shape).astype(np.float32)      # pavement noise
        img -= np.linspace(0, 25, W)[None, :, None].astype(np.float32) # shading gradient
        img = np.clip(img, 0, 255)
        mask = np.zeros((H, W), np.uint8)
        n_ped = int(rng_syn.integers(1, 7))
        slots = np.linspace(30, W - 30, max(n_ped, 2))
        xs = np.sort(rng_syn.choice(slots, size=n_ped, replace=False))
        for p, cx in enumerate(xs):
            h = int(rng_syn.integers(70, 170)); w = max(10, int(h * rng_syn.uniform(0.28, 0.42)))
            cy = int(rng_syn.integers(h // 2 + 8, H - h // 2 - 8))
            cx = int(np.clip(cx, w // 2 + 4, W - w // 2 - 4))
            col = tuple(int(c) for c in rng_syn.integers(40, 220, 3))
            body = (cx, cy + h // 8); head = (cx, cy - h // 2 + h // 8)
            cv2.ellipse(img, body, (w // 2, int(h * 0.42)), 0, 0, 360, col, -1)
            cv2.circle(img, head, max(4, w // 4), tuple(int(c * 0.8) for c in col), -1)
            cv2.ellipse(mask, body, (w // 2, int(h * 0.42)), 0, 0, 360, p + 1, -1)
            cv2.circle(mask, head, max(4, w // 4), p + 1, -1)
        cv2.imwrite(str(DATA_ROOT / "PNGImages" / f"syn_{i:04d}.png"),
                    np.clip(img, 0, 255).astype(np.uint8))
        cv2.imwrite(str(DATA_ROOT / "PedMasks" / f"syn_{i:04d}.png"), mask)

imgs_paths = sorted((DATA_ROOT / "PNGImages").glob("*.png"))
masks_paths = sorted((DATA_ROOT / "PedMasks").glob("*.png"))
print("images:", len(imgs_paths), "| masks:", len(masks_paths),
      "| source:", "SYNTHETIC stand-in" if SYNTHETIC else "Penn-Fudan (real)")
record("DATA_SOURCE", "synthetic-stand-in" if SYNTHETIC else "PennFudan-real")
record("DATA_n_images", len(imgs_paths))

# same split as Lab 9: seed 42 -> 120 train / 25 val / 25 test
rng_split = np.random.default_rng(SEED)
perm = rng_split.permutation(len(imgs_paths))
train_idx, val_idx, test_idx = perm[:120], perm[120:145], perm[145:170]
print(f"split: {len(train_idx)} train / {len(val_idx)} val / {len(test_idx)} test")

def load_semantic(j, size=256):
    """256x256 float image in [0,1], 256x256 binary mask, ORIGINAL instance mask.
    Masks are resized with NEAREST neighbour so labels stay valid."""
    img = Image.open(imgs_paths[j]).convert("RGB").resize((size, size), Image.BILINEAR)
    inst = np.array(Image.open(masks_paths[j]))
    sem = np.array(Image.open(masks_paths[j]).resize((size, size), Image.NEAREST))
    return np.asarray(img, np.float32) / 255.0, (sem > 0).astype(np.uint8), inst

X_tr = np.stack([load_semantic(j)[0] for j in train_idx])
Y_tr = np.stack([load_semantic(j)[1] for j in train_idx])
X_va = np.stack([load_semantic(j)[0] for j in val_idx])
Y_va = np.stack([load_semantic(j)[1] for j in val_idx])
X_te = np.stack([load_semantic(j)[0] for j in test_idx])
Y_te = np.stack([load_semantic(j)[1] for j in test_idx])
print("semantic tensors:", X_tr.shape, Y_tr.shape, X_va.shape, X_te.shape)

# %% [markdown]
# # TASK 1 — Segmentation Data, Metrics and Losses
#
# (a) dataset + foreground statistics + the background-only predictor trap
# (b) confusion-based IoU / Dice / accuracy, verified against scikit-learn
# (c) soft Dice + BCE-Dice losses and their gradients on small objects

# %% ===== TASK 1 (a) : semantic dataset, bilinear counter-example, statistics =====
# counter-example: bilinear resizing of an INSTANCE mask creates invalid labels
inst_ex = None
for j in range(len(imgs_paths)):
    m = np.array(Image.open(masks_paths[j]))
    if len(np.unique(m)) >= 3:            # background + at least 2 pedestrians
        inst_ex = m; break
near = np.array(Image.open(masks_paths[j]).resize((256, 256), Image.NEAREST))
bil  = np.array(Image.open(masks_paths[j]).resize((256, 256), Image.BILINEAR))
uniq_near, uniq_bil = np.unique(near), np.unique(bil)
print("nearest  unique labels:", uniq_near, "-> all valid integers")
print("bilinear unique labels :", np.round(uniq_bil, 3).tolist(),
      f"-> {len(uniq_bil)} values, {int((uniq_bil != np.round(uniq_bil)).sum())} NON-INTEGER (invalid labels)")
record("T1a_nearest_n_unique", int(len(uniq_near)))
record("T1a_bilinear_n_unique", int(len(uniq_bil)))
record("T1a_bilinear_n_noninteger", int((uniq_bil != np.round(uniq_bil)).sum()))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].imshow(inst_ex, cmap="nipy_spectral"); axes[0].set_title("instance mask (original labels 0..n)")
axes[1].imshow(near, cmap="nipy_spectral"); axes[1].set_title(f"nearest resize: {len(uniq_near)} valid labels")
axes[2].imshow(bil, cmap="nipy_spectral"); axes[2].set_title(f"bilinear resize: {len(uniq_bil)} values (invalid)")
for ax in axes: ax.axis("off")
savefig(fig, "task1a_bilinear_counterexample")

# foreground fraction per image over the whole dataset
fg = np.array([load_semantic(j)[1].mean() for j in range(len(imgs_paths))])
t1a = pd.DataFrame([{"mean": fg.mean(), "median": np.median(fg),
                     "min": fg.min(), "max": fg.max(), "n_images": len(fg)}])
savetable(t1a.round(4), "task1a_foreground_fraction")
record("T1a_fg_mean", float(fg.mean())); record("T1a_fg_median", float(np.median(fg)))
record("T1a_fg_min", float(fg.min())); record("T1a_fg_max", float(fg.max()))

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(fg, bins=25, color="0.6", edgecolor="k")
ax.axvline(fg.mean(), color="k", ls="--", label=f"mean {fg.mean():.3f}")
ax.set_xlabel("foreground fraction per image"); ax.set_ylabel("images")
ax.set_title("Pedestrian foreground fraction (256x256 semantic masks)"); ax.legend()
savefig(fig, "task1a_fg_fraction")

# the background-only predictor trap
bg_pred = [np.zeros_like(y) for y in Y_te]
bg_acc = float(np.mean([(p == g).mean() for p, g in zip(bg_pred, Y_te)]))
bg_iou = 0.0                       # TP = 0 for the foreground class
t1a2 = pd.DataFrame([{"predictor": "all-background", "pixel_accuracy": round(bg_acc, 4),
                      "foreground_IoU": bg_iou,
                      "note": "TP=0, FP=0, FN=fg pixels -> IoU=0"}])
savetable(t1a2, "task1a_background_predictor")
print(f"background-only predictor: pixel accuracy {bg_acc:.4f} but IoU 0.0")
record("T1a_bg_only_accuracy", bg_acc); record("T1a_bg_only_iou", bg_iou)

# %% ===== TASK 1 (b) : confusion matrix, IoU / Dice / accuracy, verification =====
def confusion(pred, gt, C):
    """Confusion matrix (C x C): ROW = ground-truth class, COLUMN = predicted class.
    Built with a single np.bincount over the joint index gt * C + pred."""
    pred = np.asarray(pred, np.int64).ravel()
    gt = np.asarray(gt, np.int64).ravel()
    return np.bincount(gt * C + pred, minlength=C * C).reshape(C, C)

def conf_stats(conf):
    """Per-class TP/FP/FN, IoU, Dice, pixel accuracy from a confusion matrix.

    Empty-mask convention (documented): a class with TP = FP = FN = 0 has an
    UNDEFINED IoU and Dice (0/0); we return NaN and EXCLUDE it from macro and
    per-image averages. A class with GT pixels but no predictions (or the
    reverse) has TP = 0 with FP or FN > 0, so IoU = Dice = 0 exactly."""
    C = conf.shape[0]
    tp = np.diag(conf).astype(np.float64)
    fp = conf.sum(0) - tp
    fn = conf.sum(1) - tp
    den_i = tp + fp + fn
    den_d = 2 * tp + fp + fn
    iou = np.where(den_i > 0, tp / np.maximum(den_i, 1e-12), np.nan)
    dice = np.where(den_d > 0, 2 * tp / np.maximum(den_d, 1e-12), np.nan)
    acc = tp.sum() / max(conf.sum(), 1)
    return iou, dice, acc, tp, fp, fn

# empty-mask demonstration (printed, with the sklearn contrast)
g_demo = np.zeros((8, 8), np.int64); g_demo[0:4, 0:4] = 1          # class 2 absent
p_demo = np.zeros((8, 8), np.int64); p_demo[2:6, 2:6] = 1          # class 1 missed, 2 hallucinated
iou_d, dice_d, acc_d, _, _, _ = conf_stats(confusion(p_demo, g_demo, 3))
print("empty-class demo: IoU per class", np.round(iou_d, 3),
      "-> class 0 is NaN (absent on both sides), excluded from macro averages")
try:
    sk_j = jaccard_score(g_demo.ravel(), p_demo.ravel(), average=None, labels=[0, 1, 2])
    print("sklearn jaccard per class (empty class -> 0 + warning):", np.round(sk_j, 3))
except Exception as e:
    print("sklearn demo failed:", e)

def seg_scores(preds, gts, C=2):
    """Micro (dataset-level, pooled confusion), macro (mean over present classes)
    and mean per-image scores. For C = 2 the foreground class is index 1."""
    big_p = np.concatenate([np.asarray(p).ravel() for p in preds])
    big_g = np.concatenate([np.asarray(g).ravel() for g in gts])
    iou_p, dice_p, acc_p, _, _, _ = conf_stats(confusion(big_p, big_g, C))
    fg = 1 if C == 2 else None
    per = [conf_stats(confusion(p, g, C)) for p, g in zip(preds, gts)]
    if C == 2:
        out = {"micro_IoU": float(iou_p[fg]), "micro_Dice": float(dice_p[fg]),
               "micro_acc": float(acc_p),
               "macro_IoU": float(np.nanmean(iou_p)), "macro_Dice": float(np.nanmean(dice_p)),
               "per_image_IoU": float(np.nanmean([x[0][fg] for x in per])),
               "per_image_Dice": float(np.nanmean([x[1][fg] for x in per])),
               "per_image_acc": float(np.nanmean([x[2] for x in per]))}
    else:
        out = {"micro_macro_IoU": float(np.nanmean(iou_p)),
               "micro_macro_Dice": float(np.nanmean(dice_p)), "micro_acc": float(acc_p)}
    return out

# --- verification against scikit-learn on a random multiclass case ---
rng_v = np.random.default_rng(7)
gt_v = rng_v.integers(0, 4, (40, 40)); pred_v = gt_v.copy()
flip = rng_v.random((40, 40)) < 0.25
pred_v[flip] = rng_v.integers(0, 4, int(flip.sum()))
iou_v, dice_v, acc_v, _, _, _ = conf_stats(confusion(pred_v, gt_v, 4))
sk_j = jaccard_score(gt_v.ravel(), pred_v.ravel(), average=None, labels=[0, 1, 2, 3])
sk_f = f1_score(gt_v.ravel(), pred_v.ravel(), average=None, labels=[0, 1, 2, 3])
dj = float(np.max(np.abs(iou_v - sk_j))); df_ = float(np.max(np.abs(dice_v - sk_f)))
print(f"sklearn verification (C=4): max |IoU - jaccard_score| {dj:.2e}, "
      f"|Dice - f1_score| {df_:.2e}")
record("T1b_sklearn_maxdiff_jaccard", dj); record("T1b_sklearn_maxdiff_f1", df_)

# --- Dice = 2 IoU / (1 + IoU) numeric identity ---
ids = []
for _ in range(200):
    a = rng_v.integers(0, 2, (32, 32)); b = rng_v.integers(0, 2, (32, 32))
    i_s, d_s, _, _, _, _ = conf_stats(confusion(b, a, 2))
    ok = np.isfinite(i_s) & np.isfinite(d_s)
    ids.append(np.max(np.abs(d_s[ok] - 2 * i_s[ok] / (1 + i_s[ok]))))
print(f"Dice = 2*IoU/(1+IoU): max abs deviation over 200 random pairs {max(ids):.2e}")
record("T1b_dice_identity_maxdiff", float(max(ids)))

# --- dataset-level vs mean per-image IoU: constructed example + real data ---
big_gt = np.zeros((100, 100), np.int64); big_gt[10:90, 10:90] = 1
big_pred = big_gt.copy(); big_pred[80:90, :] = 0                    # IoU 0.9
small_gt = np.zeros((32, 32), np.int64); small_gt[10:14, 10:14] = 1
small_pred = np.zeros((32, 32), np.int64); small_pred[10:12, 10:12] = 1   # IoU 2/16
s_big = conf_stats(confusion(big_pred, big_gt, 2))[0][1]
s_small = conf_stats(confusion(small_pred, small_gt, 2))[0][1]
constructed = seg_scores([big_pred] + [small_pred] * 9, [big_gt] + [small_gt] * 9)
print(f"constructed example: big-image IoU {s_big:.3f}, small-image IoU {s_small:.3f} -> "
      f"dataset-level {constructed['micro_IoU']:.3f} vs mean per-image {constructed['per_image_IoU']:.3f}")
record("T1b_constructed_micro_IoU", constructed["micro_IoU"])
record("T1b_constructed_perimage_IoU", constructed["per_image_IoU"])

# real data: pseudo-prediction = GT eroded by 3 px (a model that under-segments)
k3 = np.ones((7, 7), np.uint8)
preds_er, gts_er = [], []
for y in Y_va:
    g = (y > 0).astype(np.uint8)
    preds_er.append((cv2.erode(g, k3) > 0).astype(np.uint8)); gts_er.append(g)
real = seg_scores(preds_er, gts_er)
print(f"real val set, eroded-GT predictor: dataset-level IoU {real['micro_IoU']:.4f} "
      f"vs mean per-image IoU {real['per_image_IoU']:.4f}")
record("T1b_real_micro_IoU", real["micro_IoU"]); record("T1b_real_perimage_IoU", real["per_image_IoU"])

t1b = pd.DataFrame([
    {"case": "constructed (1 big + 9 tiny)", "dataset_IoU": round(constructed["micro_IoU"], 4),
     "mean_per_image_IoU": round(constructed["per_image_IoU"], 4)},
    {"case": "real val, eroded-GT predictor", "dataset_IoU": round(real["micro_IoU"], 4),
     "mean_per_image_IoU": round(real["per_image_IoU"], 4)}])
savetable(t1b, "task1b_micro_vs_perimage")

# binary summary table with all three averagings (on the eroded-GT real case)
t1b2 = pd.DataFrame([{"metric": k, "value": round(v, 4)} for k, v in real.items()])
savetable(t1b2, "task1b_averaging_summary")

# %% ===== TASK 1 (c) : soft Dice, BCE-Dice, gradient behaviour =====
def soft_dice_loss(logits, target, eps=1.0):
    """1 - (2 sum(p g) + eps) / (sum(p) + sum(g) + eps) with p = sigmoid(logits).
    eps = 1 makes an empty target with an (near-)empty prediction a PERFECT
    score (loss ~ 0) and keeps the degenerate gradient bounded."""
    p = torch.sigmoid(logits)
    num = 2.0 * (p * target).sum() + eps
    den = p.sum() + target.sum() + eps
    return 1.0 - num / den

def bce_dice_loss(logits, target, eps=1.0):
    return F.binary_cross_entropy_with_logits(logits, target) + soft_dice_loss(logits, target, eps)

# soft Dice of 0/1 predictions equals the hard Dice
rng_h = np.random.default_rng(11)
diffs_sh = []
for _ in range(100):
    g = torch.tensor(rng_h.integers(0, 2, (32, 32)), dtype=torch.float32)
    p_hard = torch.tensor(rng_h.integers(0, 2, (32, 32)), dtype=torch.float32)
    logits = (p_hard * 2 - 1) * 30.0                    # sigmoid -> exactly 0/1
    soft = 1 - (2 * (p_hard * g).sum() + 1.0) / (p_hard.sum() + g.sum() + 1.0)
    i_h, _, _, _, _, _ = conf_stats(confusion(p_hard.numpy().astype(np.int64),
                                              g.numpy().astype(np.int64), 2))
    hard = 2 * i_h[1] / (1 + i_h[1])
    diffs_sh.append(abs(float(soft) - hard))
print(f"soft Dice (0/1 predictions) vs hard Dice: max diff over 100 pairs {max(diffs_sh):.2e}")
record("T1c_soft_hard_dice_maxdiff", float(max(diffs_sh)))

# gradient norms: BCE vs soft Dice for targets covering 1% / 10% / 50%
H_ = W_ = 256
rows = []
for frac in (0.01, 0.10, 0.50):
    n_fg = int(H_ * W_ * frac)
    target = torch.zeros(1, 1, H_, W_)
    target[:, :, :int(np.sqrt(n_fg)), :int(np.ceil(n_fg / max(1, np.sqrt(n_fg))))] = 1.0
    target = target[:, :, :H_, :W_]
    n_fg = float(target.sum())
    logits = torch.zeros(1, 1, H_, W_, requires_grad=True)      # p = 0.5 everywhere
    F.binary_cross_entropy_with_logits(logits, target).backward()
    g_bce = logits.grad.norm().item(); logits.grad = None
    soft_dice_loss(logits, target, eps=1.0).backward()
    g_dice = logits.grad.norm().item()
    # per-pixel gradient on a foreground vs a background pixel (central pixels)
    with torch.no_grad():
        p = torch.full_like(target, 0.5)
        den = p.sum() + target.sum() + 1.0
        num = 2 * (p * target).sum() + 1.0
        fg_pix = torch.nonzero(target[0, 0] > 0)[0]
        bg_pix = torch.nonzero(target[0, 0] == 0)[0]
        dice_fg = ((num - 2 * den) / den ** 2).item()      # dL/dp on a fg pixel
        dice_bg = (num / den ** 2).item()
    rows.append({"foreground_fraction": frac, "fg_pixels": int(n_fg),
                 "BCE_grad_norm": g_bce, "Dice_grad_norm": g_dice,
                 "Dice_grad_fg_pixel": dice_fg, "Dice_grad_bg_pixel": dice_bg,
                 "BCE_grad_per_pixel": 0.5 / (H_ * W_)})
    print(f"fg {frac:4.0%}: BCE grad norm {g_bce:.3e} (flat), Dice grad norm {g_dice:.3e}, "
          f"Dice fg:bg per-pixel ratio {abs(dice_fg / dice_bg):.0f}:1")
t1c = pd.DataFrame(rows)
savetable(t1c, "task1c_gradient_norms")
for _, r in t1c.iterrows():
    f = f"{r.foreground_fraction:.2f}".replace("0.", "")
    record(f"T1c_bce_grad_{f}", r.BCE_grad_norm); record(f"T1c_dice_grad_{f}", r.Dice_grad_norm)
    record(f"T1c_dice_ratio_{f}", abs(r.Dice_grad_fg_pixel / r.Dice_grad_bg_pixel))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
x = np.arange(len(t1c))
axes[0].bar(x - 0.2, t1c.BCE_grad_norm, 0.4, label="BCE (mean)")
axes[0].bar(x + 0.2, t1c.Dice_grad_norm, 0.4, label="soft Dice (eps=1)")
axes[0].set_xticks(x); axes[0].set_xticklabels([f"{v:.0%}" for v in t1c.foreground_fraction])
axes[0].set_xlabel("target foreground fraction"); axes[0].set_ylabel("|gradient| w.r.t. logits")
axes[0].set_title("Gradient norm: BCE is flat, Dice scales with object size")
axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(t1c.foreground_fraction * 100, np.abs(t1c.Dice_grad_fg_pixel), "o-",
             label="Dice, fg pixel")
axes[1].plot(t1c.foreground_fraction * 100, np.abs(t1c.Dice_grad_bg_pixel), "s--",
             label="Dice, bg pixel")
axes[1].plot(t1c.foreground_fraction * 100, np.abs(t1c.BCE_grad_per_pixel) * np.ones(len(t1c)),
             "^:", label="BCE, every pixel")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("foreground fraction (%)"); axes[1].set_ylabel("|dL/dp| per pixel")
axes[1].set_title("Per-pixel gradient: Dice concentrates it on small foregrounds")
axes[1].legend(); axes[1].grid(alpha=.3, which="both")
savefig(fig, "task1c_grad_norms")

# eps choice: empty target + (near-)empty prediction
logits_empty = torch.full((1, 1, H_, W_), -20.0)             # p ~ 2e-9, sum ~ 1.4e-4
target_empty = torch.zeros(1, 1, H_, W_)
l1 = soft_dice_loss(logits_empty, target_empty, eps=1.0)
lt = soft_dice_loss(logits_empty, target_empty, eps=1e-7)
lg1 = logits_empty.clone().requires_grad_(True)
soft_dice_loss(lg1, target_empty, eps=1.0).backward()
lgt = logits_empty.clone().requires_grad_(True)
soft_dice_loss(lgt, target_empty, eps=1e-7).backward()
print(f"empty target, p~2e-9: eps=1 -> loss {float(l1):.2e} (grad norm {lg1.grad.norm():.2e}); "
      f"eps=1e-7 -> loss {float(lt):.4f} (grad norm {lgt.grad.norm():.2e})")
t1c2 = pd.DataFrame([
    {"eps": 1.0, "loss_empty_empty": round(float(l1), 8), "grad_norm": float(lg1.grad.norm()),
    "eps": 1e-7, "loss_empty_empty": round(float(lt), 6), "grad_norm": float(lgt.grad.norm())}])
savetable(t1c2, "task1c_eps_choice")
record("T1c_eps1_loss", float(l1)); record("T1c_eps1_gradnorm", float(lg1.grad.norm()))
record("T1c_epstiny_loss", float(lt)); record("T1c_epstiny_gradnorm", float(lgt.grad.norm()))

# %% [markdown]
# # TASK 2 — U-Net for Semantic Segmentation
#
# (a) architecture, both up-sampling types, switchable skips, parameter counts
# (b) 15-epoch training + threshold tuning + 8-epoch ablations
# (c) one-shot test evaluation, worst cases, boundary-band accuracy

# %% ===== TASK 2 (a) : U-Net =====
def block(cin, cout):                            # two 3x3 convolutions
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))

class UNet(nn.Module):
    """U-Net with switchable skip connections and up-sampling type. Inputs whose
    size is not a multiple of 2**depth are reflect-padded inside forward() and
    the output cropped back, so any input size is handled."""
    def __init__(self, base=16, depth=3, up="transpose", skips=True, in_ch=3):
        super().__init__()
        self.depth, self.skips = depth, skips
        self.encs = nn.ModuleList()
        cin = in_ch
        for d in range(depth):
            self.encs.append(block(cin, base * 2 ** d)); cin = base * 2 ** d
        self.bottleneck = block(cin, base * 2 ** depth)
        self.pool = nn.MaxPool2d(2)
        self.ups, self.decs = nn.ModuleList(), nn.ModuleList()
        for d in reversed(range(depth)):
            cout = base * 2 ** d
            cin_up = base * 2 ** (d + 1)
            if up == "transpose":
                self.ups.append(nn.ConvTranspose2d(cin_up, cout, kernel_size=2, stride=2))
            else:                                   # bilinear + 3x3 convolution
                self.ups.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(cin_up, cout, 3, padding=1, bias=False)))
            self.decs.append(block(cout * 2 if skips else cout, cout))
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        H0, W0 = x.shape[-2:]
        mult = 2 ** self.depth
        ph, pw = (mult - H0 % mult) % mult, (mult - W0 % mult) % mult
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        skips = []
        for enc in self.encs:
            x = enc(x); skips.append(x); x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, s in zip(self.ups, self.decs, reversed(skips)):
            x = up(x)
            if x.shape[-2:] != s.shape[-2:]:
                x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
            if self.skips:
                x = torch.cat([s, x], dim=1)
            x = dec(x)
        return self.head(x)[:, :, :H0, :W0]

model_full = UNet(base=16, depth=3, up="transpose", skips=True).to(DEVICE)
shapes = []
for hw in ((256, 256), (250, 250), (250, 251)):
    with torch.no_grad():
        o = model_full(torch.zeros(1, 3, *hw, device=DEVICE))
    shapes.append({"input": f"{hw[0]}x{hw[1]}", "output": f"{o.shape[2]}x{o.shape[3]}",
                   "size_preserved": o.shape[2] == hw[0] and o.shape[3] == hw[1]})
t2a = pd.DataFrame(shapes); savetable(t2a, "task2a_shapes")
record("T2a_shape_256_ok", bool(shapes[0]["size_preserved"]))
record("T2a_shape_250_ok", bool(shapes[1]["size_preserved"]))

# parameter counts: hand formula vs sum(p.numel())
def block_params(cin, cout):                     # 2 convs (3x3, no bias) + 2 BN
    return 9 * cin * cout + 9 * cout * cout + 4 * cout
b = 16
hand = (block_params(3, b) + block_params(b, 2 * b) + block_params(2 * b, 4 * b)
        + block_params(4 * b, 8 * b)                                  # encoder + bottleneck
        + (4 * 8 * b * 4 * b + 4 * b) + block_params(8 * b, 4 * b)    # up3 + dec3
        + (4 * 4 * b * 2 * b + 2 * b) + block_params(4 * b, 2 * b)    # up2 + dec2
        + (4 * 2 * b * b + b) + block_params(2 * b, b)                # up1 + dec1
        + b + 1)                                                      # 1x1 head
n_full = sum(p.numel() for p in model_full.parameters())
print(f"hand formula {hand:,} vs sum(p.numel()) {n_full:,} -> match: {hand == n_full}")
record("T2a_hand_params", hand); record("T2a_full_params", int(n_full))

model_noskip = UNet(base=16, depth=3, up="transpose", skips=False).to(DEVICE)
model_bilin = UNet(base=16, depth=3, up="bilinear", skips=True).to(DEVICE)
n_noskip = sum(p.numel() for p in model_noskip.parameters())
n_bilin = sum(p.numel() for p in model_bilin.parameters())
budget = []
for bb in (16, 24, 32):
    nb = sum(p.numel() for p in UNet(base=bb, depth=3).parameters())
    budget.append({"base": bb, "params": nb, "M_params": round(nb / 1e6, 3),
                   "under_2M_budget": nb < 2_000_000})
t2a2 = pd.DataFrame([
    {"variant": "full (transpose + skips)", "params": int(n_full)},
    {"variant": "no skip connections", "params": int(n_noskip)},
    {"variant": "bilinear up-sampling", "params": int(n_bilin)}] + budget)
savetable(t2a2, "task2a_params")
record("T2a_noskip_params", int(n_noskip)); record("T2a_bilinear_params", int(n_bilin))
for r in budget:
    record(f"T2a_budget_base{r['base']}", int(r["params"]))

# receptive field of the bottleneck: rf += (k-1) * jump per layer; pools double jump
rf, jump = 1, 1
for k, is_pool in [(3, False), (3, False), (2, True), (3, False), (3, False), (2, True),
                   (3, False), (3, False), (2, True), (3, False), (3, False)]:
    rf += (k - 1) * jump
    if is_pool:
        jump *= 2
print(f"receptive field of the bottleneck (base=16, depth=3): {rf} px")
record("T2a_receptive_field", rf)

# %% ===== TASK 2 (b) : training (15 epochs) + threshold tuning =====
Xtr = torch.from_numpy(X_tr).permute(0, 3, 1, 2)
Ytr = torch.from_numpy(Y_tr).float()[:, None]
Xva = torch.from_numpy(X_va).permute(0, 3, 1, 2)
Yva_t = torch.from_numpy(Y_va).float()[:, None]

def unet_probs(model, X):
    model.eval(); out = []
    if not torch.is_tensor(X):
        X = torch.from_numpy(X).permute(0, 3, 1, 2)
    with torch.no_grad():
        for i in range(0, len(X), 8):
            out.append(torch.sigmoid(model(X[i:i + 8].to(DEVICE))).cpu())
    return torch.cat(out).numpy()[:, 0]

def dataset_iou_dice(pred_bin, gt):
    tp = float(((pred_bin == 1) & (gt == 1)).sum())
    fp = float(((pred_bin == 1) & (gt == 0)).sum())
    fn = float(((pred_bin == 0) & (gt == 1)).sum())
    return tp / max(tp + fp + fn, 1), 2 * tp / max(2 * tp + fp + fn, 1)

def train_unet(model, epochs, loss_fn, tag, lr=1e-3, bs=8):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist, best = [], {"dice": -1.0, "epoch": -1, "state": None}
    for e in range(epochs):
        t0 = time.time(); model.train(); tr = 0.0
        idx = np.random.permutation(len(Xtr))
        for i in range(0, len(idx), bs):
            sel = idx[i:i + bs]
            xb, yb = Xtr[sel].clone(), Ytr[sel].clone()
            if random.random() < 0.5:                        # flip image AND mask together
                xb, yb = torch.flip(xb, [3]), torch.flip(yb, [3])
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward(); opt.step()
            tr += loss.item() * len(sel)
        pv = unet_probs(model, Xva)
        iou_v, dice_v = dataset_iou_dice((pv > 0.5).astype(np.uint8), Y_va)
        dt = time.time() - t0
        hist.append({"epoch": e + 1, "train_loss": tr / len(Xtr), "val_IoU": iou_v,
                     "val_Dice": dice_v, "s_per_epoch": dt})
        print(f"[{tag}] epoch {e+1:2d}  loss {tr/len(Xtr):.4f}  val IoU {iou_v:.4f}  "
              f"val Dice {dice_v:.4f}  ({dt:.1f}s)")
        if dice_v > best["dice"]:
            best = {"dice": dice_v, "epoch": e + 1,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
    return pd.DataFrame(hist), best

EPOCHS = ep(15)
hist_full, best_full = train_unet(model_full, EPOCHS, bce_dice_loss, "full")
savetable(hist_full.round(4), "task2b_training_log")
record("T2b_best_epoch", int(best_full["epoch"])); record("T2b_best_val_dice", float(best_full["dice"]))
model_full.load_state_dict(best_full["state"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(hist_full.epoch, hist_full.train_loss, "o-", label="train loss")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("BCE + Dice loss"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[0].set_title("U-Net training loss")
axes[1].plot(hist_full.epoch, hist_full.val_IoU, "o-", label="val IoU")
axes[1].plot(hist_full.epoch, hist_full.val_Dice, "s--", label="val Dice")
axes[1].axvline(best_full["epoch"], color="k", ls=":", label=f"best epoch {best_full['epoch']}")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("score"); axes[1].legend(); axes[1].grid(alpha=.3)
axes[1].set_title("Validation IoU / Dice per epoch")
savefig(fig, "task2b_training_curves")

# threshold tuning on the VALIDATION set
pv = unet_probs(model_full, Xva)
sweep = []
for thr in np.arange(0.05, 0.96, 0.05):
    iou_v, dice_v = dataset_iou_dice((pv > thr).astype(np.uint8), Y_va)
    sweep.append({"threshold": round(float(thr), 2), "val_IoU": iou_v, "val_Dice": dice_v})
thr_df = pd.DataFrame(sweep)
savetable(thr_df.round(4), "task2b_threshold_sweep")
best_thr = float(thr_df.loc[thr_df.val_Dice.idxmax(), "threshold"])
print(f"best validation threshold: {best_thr} (val Dice {thr_df.val_Dice.max():.4f})")
record("T2b_best_threshold", best_thr); record("T2b_val_dice_at_thr", float(thr_df.val_Dice.max()))
record("T2b_val_iou_at_thr", float(thr_df.loc[thr_df.val_Dice.idxmax(), "val_IoU"]))

# %% ===== TASK 2 (b) : ablations (8 epochs each) =====
ABL = ep(8)
abl_rows, abl_models = [], {}
specs = [("no skip connections", UNet(base=16, depth=3, up="transpose", skips=False).to(DEVICE),
          bce_dice_loss),
         ("bilinear up-sampling", UNet(base=16, depth=3, up="bilinear", skips=True).to(DEVICE),
          bce_dice_loss),
         ("BCE only", model_full, F.binary_cross_entropy_with_logits)]
for name, mdl, lf in specs:
    h, bst = train_unet(mdl, ABL, lf, name.split()[0])
    abl_models[name] = (mdl, bst)
    abl_rows.append({"model": name, "params": sum(p.numel() for p in mdl.parameters()),
                     "best_epoch": int(bst["epoch"]), "val_IoU": float(h.val_IoU.iloc[bst["epoch"] - 1]),
                     "val_Dice": float(bst["dice"]), "s_per_epoch": float(h.s_per_epoch.mean())})
    record(f"T2b_abl_{name.split()[0]}_dice", float(bst["dice"]))
    record(f"T2b_abl_{name.split()[0]}_iou", float(h.val_IoU.iloc[bst["epoch"] - 1]))
abl_rows.append({"model": "full (15 epochs, transpose + skips, BCE+Dice)",
                 "params": int(n_full), "best_epoch": int(best_full["epoch"]),
                 "val_IoU": float(hist_full.val_IoU.iloc[best_full["epoch"] - 1]),
                 "val_Dice": float(best_full["dice"]),
                 "s_per_epoch": float(hist_full.s_per_epoch.mean())})
t2b_abl = pd.DataFrame(abl_rows)
savetable(t2b_abl.round(4), "task2b_ablations")

fig, ax = plt.subplots(figsize=(8.5, 4))
xp = np.arange(len(t2b_abl))
ax.bar(xp - 0.2, t2b_abl.val_IoU, 0.4, label="val IoU")
ax.bar(xp + 0.2, t2b_abl.val_Dice, 0.4, label="val Dice")
ax.set_xticks(xp); ax.set_xticklabels(t2b_abl.model, rotation=10, ha="right", fontsize=8)
ax.set_ylim(0, 1); ax.set_ylabel("validation score"); ax.legend(); ax.grid(alpha=.3)
ax.set_title("Ablations: skips, up-sampling type and loss")
savefig(fig, "task2b_ablations")

# %% ===== TASK 2 (c) : test evaluation, worst cases, boundary accuracy =====
pte = unet_probs(model_full, X_te)
pred_te = (pte > best_thr).astype(np.uint8)
test_scores = seg_scores([p for p in pred_te], [y for y in Y_te])
t2c = pd.DataFrame([{"metric": k, "value": round(v, 4)} for k, v in test_scores.items()])
savetable(t2c, "task2c_test_metrics")
for k, v in test_scores.items():
    record(f"T2c_test_{k}", v)

# per-image IoU against foreground fraction
per_img = []
for i in range(len(Y_te)):
    iou_i, _ = dataset_iou_dice(pred_te[i:i + 1], Y_te[i:i + 1])
    per_img.append({"image": i, "fg_fraction": float(Y_te[i].mean()), "IoU": iou_i})
per_df = pd.DataFrame(per_img)
savetable(per_df.round(4), "task2c_per_image")

fig, ax = plt.subplots(figsize=(7, 4.4))
ax.scatter(per_df.fg_fraction, per_df.IoU, s=28, color="k")
r_corr = float(np.corrcoef(per_df.fg_fraction, per_df.IoU)[0, 1])
ax.set_xlabel("foreground fraction"); ax.set_ylabel("per-image IoU")
ax.set_title(f"Test set: per-image IoU vs foreground fraction (r = {r_corr:.2f})")
ax.grid(alpha=.3)
savefig(fig, "task2c_iou_vs_fg")
record("T2c_corr_iou_fg", r_corr)

worst = per_df.nsmallest(4, "IoU")
fig, axes = plt.subplots(4, 3, figsize=(11, 13))
for row, (_, r) in zip(axes, worst.iterrows()):
    i = int(r.image)
    img = X_te[i]; gt = Y_te[i]; pr = pred_te[i]
    row[0].imshow(img); row[0].set_title(f"image {i} (fg {r.fg_fraction:.3f})")
    row[1].imshow(img); row[1].imshow(gt, alpha=.35, cmap="Greens_r"); row[1].set_title("ground truth")
    row[2].imshow(img); row[2].imshow(pr, alpha=.35, cmap="Reds_r")
    row[2].set_title(f"prediction, IoU {r.IoU:.3f}")
    for axc in row: axc.axis("off")
savefig(fig, "task2c_worst4")

# boundary accuracy: IoU inside a 5 px band around the true boundary
def band_iou(pred, gt, r=5):
    g = (gt > 0).astype(np.uint8)
    k = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    band = (cv2.dilate(g, k) > 0) & ~(cv2.erode(g, k) > 0)
    if band.sum() == 0:
        return np.nan
    p = pred > 0; q = gt > 0
    tp = float((p & q & band).sum()); fp = float((p & ~q & band).sum())
    fn = float((~p & q & band).sum())
    return tp / max(tp + fp + fn, 1)

bnd_rows = []
for name, mdl in (("with skips", model_full), ("without skips", abl_models["no skip connections"][0])):
    pn = unet_probs(mdl, X_te)
    vals = [band_iou((pn[i] > 0.5), Y_te[i]) for i in range(len(Y_te))]
    vals = np.array([v for v in vals if np.isfinite(v)])
    bnd_rows.append({"model": name, "boundary_band_IoU": float(vals.mean()),
                     "boundary_band_IoU_median": float(np.median(vals))})
    record(f"T2c_band_{name.replace(' ', '_')}", float(vals.mean()))
t2c2 = pd.DataFrame(bnd_rows); savetable(t2c2.round(4), "task2c_boundary")

fig, ax = plt.subplots(figsize=(6.5, 4))
ax.bar(t2c2.model, t2c2.boundary_band_IoU, color="0.6", edgecolor="k")
for i, v in enumerate(t2c2.boundary_band_IoU):
    ax.text(i, v + 0.01, f"{v:.3f}", ha="center")
ax.set_ylabel("IoU in 5 px boundary band"); ax.set_ylim(0, 1)
ax.set_title("What the skip connections carry: boundary accuracy")
ax.grid(alpha=.3, axis="y")
savefig(fig, "task2c_boundary")

# %% [markdown]
# # TASK 3 — RoI Pooling and RoI Align from Scratch
#
# (a) my_roi_pool, verified against torchvision.ops.roi_pool
# (b) bilinear + my_roi_align, verified against torchvision.ops.roi_align
# (c) misalignment measurement and the Penn-Fudan mask-crop experiment

# %% ===== TASK 3 (a) : my_roi_pool =====
def _round_half_away(v):
    """C's round(): round half away from zero (Python's round is banker's)."""
    return int(np.floor(v + 0.5)) if v >= 0 else int(np.ceil(v - 0.5))

def my_roi_pool(feat, rois, out, scale):
    """RoI max-pooling from scratch. Loop over RoIs and bins is allowed; the
    channel dimension is vectorised. Empty bins give 0.

    Convention (found by numerical comparison with torchvision, see below):
    the box corners are rounded to the feature grid with round(); the box size
    is INCLUSIVE (end - start + 1, at least 1); bin edges are floor/ceil of the
    bin position times the bin size, clamped to the feature map."""
    N, C, H, W = feat.shape
    ph, pw = out
    K = rois.shape[0]
    res = feat.new_zeros((K, C, ph, pw))
    for k in range(K):
        r = rois[k].float()
        b = int(r[0])
        x1 = _round_half_away(float(r[1]) * scale)
        y1 = _round_half_away(float(r[2]) * scale)
        x2 = _round_half_away(float(r[3]) * scale)
        y2 = _round_half_away(float(r[4]) * scale)
        bw = max(x2 - x1 + 1, 1)
        bh = max(y2 - y1 + 1, 1)
        for i in range(ph):
            hs = int(np.floor(i * bh / ph)); he = int(np.ceil((i + 1) * bh / ph))
            hs = min(max(hs + y1, 0), H); he = min(max(he + y1, 0), H)
            if he <= hs:
                continue
            for j in range(pw):
                ws = int(np.floor(j * bw / pw)); we = int(np.ceil((j + 1) * bw / pw))
                ws = min(max(ws + x1, 0), W); we = min(max(we + x1, 0), W)
                if we <= ws:
                    continue
                res[k, :, i, j] = feat[b, :, hs:he, ws:we].amax(dim=(1, 2))
    return res

# --- discover the exact rounding convention by numerical comparison ---
def pool_variant(feat, rois, out, scale, mode):
    """Candidate conventions for the rounding of the box and the box size."""
    N, C, H, W = feat.shape
    ph, pw = out
    K = rois.shape[0]
    res = feat.new_zeros((K, C, ph, pw))
    for k in range(K):
        r = rois[k].float(); b = int(r[0])
        cx1, cy1, cx2, cy2 = [float(v) * scale for v in r[1:]]
        if mode == "round_inclusive":            # Caffe / torchvision
            x1, y1 = _round_half_away(cx1), _round_half_away(cy1)
            x2, y2 = _round_half_away(cx2), _round_half_away(cy2)
            bw, bh = max(x2 - x1 + 1, 1), max(y2 - y1 + 1, 1)
        elif mode == "round_exclusive":
            x1, y1 = _round_half_away(cx1), _round_half_away(cy1)
            x2, y2 = _round_half_away(cx2), _round_half_away(cy2)
            bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        else:                                    # floor_start_ceil_end
            x1, y1 = int(np.floor(cx1)), int(np.floor(cy1))
            x2, y2 = int(np.ceil(cx2)), int(np.ceil(cy2))
            bw, bh = max(x2 - x1, 1), max(y2 - y1, 1)
        for i in range(ph):
            hs = int(np.floor(i * bh / ph)); he = int(np.ceil((i + 1) * bh / ph))
            hs = min(max(hs + y1, 0), H); he = min(max(he + y1, 0), H)
            for j in range(pw):
                ws = int(np.floor(j * bw / pw)); we = int(np.ceil((j + 1) * bw / pw))
                ws = min(max(ws + x1, 0), W); we = min(max(we + x1, 0), W)
                if he > hs and we > ws:
                    res[k, :, i, j] = feat[b, :, hs:he, ws:we].amax(dim=(1, 2))
    return res

torch.manual_seed(3)
feat_v = torch.randn(1, 8, 20, 20)
rois_v = torch.zeros(20, 5)
rois_v[:, 1:] = torch.rand(20, 4) * 300
rois_v[:, 3] = rois_v[:, 1] + torch.rand(20) * 100 + 8
rois_v[:, 4] = rois_v[:, 2] + torch.rand(20) * 100 + 8
ref_v = ops.roi_pool(feat_v, rois_v, output_size=(7, 7), spatial_scale=1 / 16)
matches = {m: int(torch.allclose(pool_variant(feat_v, rois_v, (7, 7), 1 / 16, m), ref_v))
           for m in ("round_inclusive", "round_exclusive", "floor_start_ceil_end")}
print("convention discovery vs torchvision.ops.roi_pool:", matches)
record("T3a_roi_pool_convention", max(matches, key=matches.get))

# --- verification on 100 random RoIs, including border-touching and outside ---
torch.manual_seed(4)
feat = torch.randn(1, 8, 20, 20)
rois = torch.zeros(100, 5)
rois[:, 1] = torch.rand(100) * 320 - 10
rois[:, 2] = torch.rand(100) * 320 - 10
rois[:, 3] = rois[:, 1] + torch.rand(100) * 150 + 5
rois[:, 4] = rois[:, 2] + torch.rand(100) * 150 + 5
rois[:20, 3] = 320.0                     # boxes touching / crossing the border
rois[20:30, 1] = 0.0
rois[30:40, :] = torch.tensor([0.0, 350.0, 350.0, 400.0, 400.0])   # fully outside
mine = my_roi_pool(feat, rois, (7, 7), 1 / 16)
ref = ops.roi_pool(feat, rois, output_size=(7, 7), spatial_scale=1 / 16)
d_pool = float((mine - ref).abs().max())
print(f"my_roi_pool vs ops.roi_pool: 100 random RoIs, max |diff| = {d_pool:.2e}")
record("T3a_roi_pool_maxdiff", d_pool)
empty_bin_ok = bool((mine[30:] == 0).all())
print("RoIs fully outside the map -> all bins 0:", empty_bin_ok)
record("T3a_empty_bins_zero", empty_bin_ok)

# --- the two quantisation steps, drawn for the manual's RoI ---
feat_m = torch.randn(1, 8, 20, 20)
roi_m = torch.tensor([[0.0, 37.3, 50.8, 142.9, 181.2]])
scale_m = 1 / 16
cx1, cy1, cx2, cy2 = [v * scale_m for v in roi_m[0, 1:].tolist()]
rx1, ry1 = _round_half_away(cx1), _round_half_away(cy1)
rx2, ry2 = _round_half_away(cx2), _round_half_away(cy2)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
ax = axes[0]
ax.set_xticks(np.arange(0, 21, 1), minor=True); ax.set_yticks(np.arange(0, 21, 1), minor=True)
ax.grid(which="minor", color="0.85", lw=0.4)
ax.add_patch(plt.Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1, fill=False, ec="b", lw=2,
                           label="continuous RoI"))
ax.add_patch(plt.Rectangle((rx1, ry1), rx2 - rx1 + 1, ry2 - ry1 + 1, fill=False, ec="r",
                           ls="--", lw=2, label="rounded (inclusive)"))
ax.plot(cx1, cy1, "b+", ms=12); ax.plot(cx2, cy2, "b+", ms=12)
ax.set_xlim(0, 20); ax.set_ylim(20, 0); ax.set_aspect("equal")
ax.set_xlabel("feature cell (x)"); ax.set_ylabel("feature cell (y)")
ax.set_title("Step 1 — box quantisation: (2.33, 3.18, 8.93, 11.33) -> (2, 3, 9, 11)")
ax.legend(loc="upper right", fontsize=8)
ax = axes[1]
bw_m, bh_m = rx2 - rx1 + 1, ry2 - ry1 + 1
edges_x = [rx1 + int(np.floor(j * bw_m / 7)) for j in range(8)] + \
          [rx1 + int(np.ceil((j + 1) * bw_m / 7)) for j in range(7)]
for j in range(8):
    e = rx1 + int(np.floor(j * bw_m / 7))
    ax.axvline(e, color="r", lw=1.2)
for i in range(8):
    e = ry1 + int(np.floor(i * bh_m / 7))
    ax.axhline(e, color="r", lw=1.2)
for j in range(8):
    e = cx1 + j * (cx2 - cx1) / 7
    ax.axvline(e, color="b", ls=":", lw=1)
    e2 = cy1 + i * (cy2 - cy1) / 7
for i in range(8):
    ax.axhline(cy1 + i * (cy2 - cy1) / 7, color="b", ls=":", lw=1)
ax.add_patch(plt.Rectangle((cx1, cy1), cx2 - cx1, cy2 - cy1, fill=False, ec="b", lw=1.5))
ax.set_xlim(0, 20); ax.set_ylim(20, 0); ax.set_aspect("equal")
ax.set_xlabel("feature cell (x)"); ax.set_ylabel("feature cell (y)")
ax.set_title("Step 2 — bin edges: floor/ceil (red) vs continuous (blue dotted)")
savefig(fig, "task3a_quantisation")

# %% ===== TASK 3 (b) : bilinear + my_roi_align =====
def bilinear(feat, ys, xs):
    """Bilinear interpolation of a (C, H, W) map at continuous (y, x) positions
    (pixel i is centred at integer i). Out-of-boundary contributions are 0,
    matching torchvision's roi_align boundary rule."""
    C, H, W = feat.shape
    ys = ys.float(); xs = xs.float()
    out_of = (ys < -1) | (ys > H) | (xs < -1) | (xs > W)
    yc = ys.clamp(0.0, float(H)); xc = xs.clamp(0.0, float(W))
    yl = yc.floor().to(torch.long).clamp(max=H - 1)
    xl = xc.floor().to(torch.long).clamp(max=W - 1)
    yh = torch.where(yl >= H - 1, torch.full_like(yl, H - 1), yl + 1)
    xh = torch.where(xl >= W - 1, torch.full_like(xl, W - 1), xl + 1)
    ly = yc - yl.float(); lx = xc - xl.float()
    f = feat.permute(1, 2, 0)                                   # (H, W, C)
    v = ((1 - ly) * (1 - lx)).unsqueeze(-1) * f[yl, xl] \
        + (ly * (1 - lx)).unsqueeze(-1) * f[yh, xl] \
        + ((1 - ly) * lx).unsqueeze(-1) * f[yl, xh] \
        + (ly * lx).unsqueeze(-1) * f[yh, xh]
    return torch.where(out_of.unsqueeze(-1), torch.zeros_like(v), v)

def my_roi_align(feat, rois, out, scale, sampling_ratio=2, aligned=True):
    """RoI Align from scratch: no rounding anywhere, bins of equal size,
    sampling_ratio x sampling_ratio points at the sub-cell centres of every bin,
    bilinear interpolation, averaged. aligned=True shifts the box by half a
    pixel first (the torchvision convention)."""
    N, C, H, W = feat.shape
    ph, pw = out
    K = rois.shape[0]
    res = feat.new_zeros((K, C, ph, pw))
    off = 0.5 if aligned else 0.0
    sr = sampling_ratio
    sub = (torch.arange(sr, dtype=torch.float32, device=feat.device) + 0.5) / sr
    for k in range(K):
        r = rois[k].float()
        b = int(r[0])
        x1 = r[1] * scale - off; y1 = r[2] * scale - off
        x2 = r[3] * scale - off; y2 = r[4] * scale - off
        bw, bh = float(x2 - x1), float(y2 - y1)
        if not aligned:                       # force malformed RoIs to be 1x1
            bw, bh = max(bw, 1.0), max(bh, 1.0)
        bsw, bsh = bw / pw, bh / ph
        ys = y1 + (torch.arange(ph, dtype=torch.float32, device=feat.device)[:, None] + sub[None, :]) * bsh
        xs = x1 + (torch.arange(pw, dtype=torch.float32, device=feat.device)[:, None] + sub[None, :]) * bsw
        Y = ys.reshape(-1)[:, None].expand(ph * sr, pw * sr).reshape(-1)
        X = xs.reshape(-1)[None, :].expand(ph * sr, pw * sr).reshape(-1)
        v = bilinear(feat[b], Y, X)                          # (ph*pw*sr*sr, C)
        res[k] = v.reshape(ph, sr, pw, sr, C).mean(dim=(1, 3)).permute(2, 0, 1)
    return res

torch.manual_seed(5)
feat = torch.randn(1, 8, 20, 20)
rois = torch.zeros(100, 5)
rois[:, 1] = torch.rand(100) * 340 - 20
rois[:, 2] = torch.rand(100) * 340 - 20
rois[:, 3] = rois[:, 1] + torch.rand(100) * 160 + 4
rois[:, 4] = rois[:, 2] + torch.rand(100) * 160 + 4
rows = []
for aligned in (True, False):
    for sr in (1, 2, 4):
        mine = my_roi_align(feat, rois, (7, 7), 1 / 16, sampling_ratio=sr, aligned=aligned)
        ref = ops.roi_align(feat, rois, output_size=(7, 7), spatial_scale=1 / 16,
                            sampling_ratio=sr, aligned=aligned)
        d = float((mine - ref).abs().max())
        rows.append({"aligned": aligned, "sampling_ratio": sr, "max_abs_diff": d,
                     "below_1e-5": d < 1e-5})
        print(f"roi_align aligned={aligned} sr={sr}: max |diff| {d:.2e}")
        record(f"T3b_align_diff_{aligned}_sr{sr}", d)
t3b = pd.DataFrame(rows); savetable(t3b, "task3b_verification")

# %% ===== TASK 3 (c) : misalignment measurement + mask-crop experiment =====
def coord_feature(stride, img=256):
    """Channel 0: image x-coordinate of each cell centre; channel 1: y."""
    h = w = img // stride
    f = torch.zeros(1, 2, h, w)
    f[0, 0] = (torch.arange(w).float() + 0.5) * stride
    f[0, 1] = (torch.arange(h).float() + 0.5) * stride
    return f

torch.manual_seed(6)
n_rois = 100 if FAST else 1000
rois_r = torch.zeros(n_rois, 5)
sizes = torch.rand(n_rois) * 184 + 16                     # RoI side 16..200 px
rois_r[:, 1] = torch.rand(n_rois) * (256 - sizes - 2) + 1
rois_r[:, 2] = torch.rand(n_rois) * (256 - sizes - 2) + 1
rois_r[:, 3] = rois_r[:, 1] + sizes
rois_r[:, 4] = rois_r[:, 2] + sizes
mis_rows = []
for stride in (8, 16, 32):
    f = coord_feature(stride)
    sc = 1 / stride
    pool = my_roi_pool(f, rois_r, (7, 7), sc)[:, 0]        # (K, 7, 7) x-coords
    align = my_roi_align(f, rois_r, (7, 7), sc, sampling_ratio=1, aligned=True)[:, 0]
    x1 = rois_r[:, 1][:, None, None]; bw = (rois_r[:, 3] - rois_r[:, 1])[:, None, None]
    y1 = rois_r[:, 2][:, None, None]; bh = (rois_r[:, 4] - rois_r[:, 2])[:, None, None]
    j = torch.arange(7).float()[None, :, None]; i = torch.arange(7).float()[None, None, :]
    xc = x1 + (j + 0.5) * bw / 7                           # true bin centres (image px)
    yc = y1 + (i + 0.5) * bh / 7
    err_pool = ((pool - xc).abs()).flatten(1)
    err_align = ((align - xc).abs()).flatten(1)
    sz = (rois_r[:, 3] - rois_r[:, 1])
    for k in range(n_rois):
        mis_rows.append({"stride": stride, "method": "RoI Pool", "roi_size": float(sz[k]),
                         "mean_err": float(err_pool[k].mean()), "max_err": float(err_pool[k].max())})
        mis_rows.append({"stride": stride, "method": "RoI Align", "roi_size": float(sz[k]),
                         "mean_err": float(err_align[k].mean()), "max_err": float(err_align[k].max())})
mis = pd.DataFrame(mis_rows)
t3c = mis.groupby(["stride", "method"]).agg(mean_err=("mean_err", "mean"),
                                            max_err=("max_err", "max")).reset_index()
savetable(t3c.round(3), "task3c_misalignment")
for _, r in t3c.iterrows():
    record(f"T3c_err_{r['method'].replace(' ', '')}_s{int(r['stride'])}", float(r.mean_err))
    record(f"T3c_maxerr_{r['method'].replace(' ', '')}_s{int(r['stride'])}", float(r.max_err))

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
for ax, col, title in ((axes[0], "mean_err", "MEAN error"),
                       (axes[1], "max_err", "MAX error")):
    for stride in (8, 16, 32):
        for method, ls in (("RoI Pool", "-"), ("RoI Align", "--")):
            sub = mis[(mis.stride == stride) & (mis.method == method)]
            bins = np.linspace(16, 200, 9)
            idx = np.digitize(sub.roi_size, bins) - 1
            xs, ys_ = [], []
            for bi in range(len(bins) - 1):
                m = idx == bi
                if m.sum():
                    xs.append(sub.roi_size[m].mean()); ys_.append(sub[col][m].mean())
            ax.plot(xs, ys_, ls, marker="o", ms=4,
                    label=f"{method}, stride {stride}")
    ax.set_xlabel("RoI size (image px)"); ax.set_ylabel(f"{title} (image px)")
    ax.set_title(f"{title} of the returned bin coordinate vs true bin centre")
    ax.legend(fontsize=7); ax.grid(alpha=.3)
savefig(fig, "task3c_misalignment")

# Penn-Fudan mask -> stride-16 feature map -> 28x28 crop with both methods
j_exp = int(val_idx[0])
m_exp = np.array(Image.open(masks_paths[j_exp]))
img_exp = np.array(Image.open(imgs_paths[j_exp]).convert("RGB"))
ids_exp = np.unique(m_exp)[1:]
areas = [(m_exp == p).sum() for p in ids_exp]
p_exp = int(ids_exp[int(np.argmax(areas))])               # largest pedestrian
ys_, xs_ = np.nonzero(m_exp == p_exp)
bx1, by1, bx2, by2 = xs_.min(), ys_.min(), xs_.max() + 1, ys_.max() + 1
Hm, Wm = m_exp.shape
Hp, Wp = (Hm + 15) // 16 * 16, (Wm + 15) // 16 * 16
m_pad = np.zeros((Hp, Wp), np.float32); m_pad[:Hm, :Wm] = (m_exp == p_exp)
feat_mask = torch.from_numpy(m_pad)[None, None]
feat_mask = F.avg_pool2d(feat_mask, kernel_size=16, stride=16)     # (1,1,Hp/16,Wp/16)
roi_exp = torch.tensor([[0.0, bx1, by1, bx2, by2]])
out_pool = my_roi_pool(feat_mask, roi_exp, (28, 28), 1 / 16)[0, 0].numpy()
out_align = my_roi_align(feat_mask, roi_exp, (28, 28), 1 / 16,
                         sampling_ratio=2, aligned=True)[0, 0].numpy()
def paste28(th28):
    big = np.zeros((by2 - by1, bx2 - bx1), np.uint8)
    thumb = cv2.resize((th28 > 0.5).astype(np.uint8), (bx2 - bx1, by2 - by1),
                       interpolation=cv2.INTER_NEAREST)
    return thumb
gt_crop = (m_exp == p_exp)[by1:by2, bx1:bx2]
iou_pool = float((paste28(out_pool) & gt_crop).sum() / max((paste28(out_pool) | gt_crop).sum(), 1))
iou_align = float((paste28(out_align) & gt_crop).sum() / max((paste28(out_align) | gt_crop).sum(), 1))
print(f"mask-crop experiment (stride 16, 28x28): RoI Pool IoU {iou_pool:.4f}, "
      f"RoI Align IoU {iou_align:.4f}")
record("T3c_maskcrop_pool_iou", iou_pool); record("T3c_maskcrop_align_iou", iou_align)
t3c2 = pd.DataFrame([{"method": "RoI Pool (quantised)", "IoU_with_true_crop": round(iou_pool, 4)},
                     {"method": "RoI Align", "IoU_with_true_crop": round(iou_align, 4)}])
savetable(t3c2, "task3c_maskcrop")

fig, axes = plt.subplots(1, 4, figsize=(15, 4))
axes[0].imshow(img_exp); axes[0].add_patch(plt.Rectangle((bx1, by1), bx2 - bx1, by2 - by1,
                                                         fill=False, ec="lime", lw=2))
axes[0].set_title("pedestrian box")
axes[1].imshow(feat_mask[0, 0], cmap="viridis"); axes[1].set_title("mask avg-pooled, stride 16")
axes[2].imshow(out_pool, cmap="viridis"); axes[2].set_title(f"RoI Pool 28x28 (IoU {iou_pool:.3f})")
axes[3].imshow(out_align, cmap="viridis"); axes[3].set_title(f"RoI Align 28x28 (IoU {iou_align:.3f})")
for ax in axes: ax.axis("off")
savefig(fig, "task3c_maskcrop")

# %% [markdown]
# # TASK 4 — Mask R-CNN and Instance Evaluation
#
# (a) fine-tune with the backbone body frozen, mask AP from scratch
# (b) the 28x28 mask-head upper bound and the stride-4 RoI experiment
# (c) U-Net vs Mask R-CNN on the test set + the deployment recommendation

# %% ===== TASK 4 (a) : dataset, model, training loop =====
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

def masks_to_boxes(mask):
    """Instance mask (H, W) with labels 1..n -> (n, 4) xyxy boxes."""
    out = []
    for i in np.unique(mask)[1:]:
        ys, xs = np.nonzero(mask == i)
        out.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
    return np.asarray(out, np.float32).reshape(-1, 4)

class PennFudanDet(Dataset):
    """Original-size images + instance targets for Mask R-CNN."""
    def __init__(self, indices):
        self.idx = indices
    def __len__(self):
        return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        img = np.array(Image.open(imgs_paths[j]).convert("RGB"), np.float32) / 255.0
        m = np.array(Image.open(masks_paths[j]))
        boxes = masks_to_boxes(m)
        n = len(boxes)
        masks = np.zeros((n,) + m.shape, np.uint8)
        for p in range(n):
            masks[p] = (m == p + 1).astype(np.uint8)
        target = {"boxes": torch.as_tensor(boxes, dtype=torch.float32),
                  "labels": torch.ones((n,), dtype=torch.int64),
                  "masks": torch.as_tensor(masks, dtype=torch.uint8)}
        return torch.from_numpy(img).permute(2, 0, 1), target

def collate(batch):
    return tuple(zip(*batch))

def build_mrcnn(num_classes=2, pretrained=True):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if pretrained else None
    model = maskrcnn_resnet50_fpn(weights=weights, min_size=400, max_size=640,
                                  box_score_thresh=0.05)
    if num_classes != 91:
        in_f = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
        in_m = model.roi_heads.mask_predictor.conv5_mask.in_channels
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_m, 256, num_classes)
    return model

ds_tr_d = PennFudanDet(train_idx)
ds_va_d = PennFudanDet(val_idx)
ds_te_d = PennFudanDet(test_idx)
dl_tr_d = DataLoader(ds_tr_d, batch_size=2, shuffle=True, collate_fn=collate)

mrcnn = build_mrcnn(2, pretrained=True).to(DEVICE)
for p in mrcnn.backbone.body.parameters():        # freeze the ResNet body only
    p.requires_grad = False
trainable = [p for p in mrcnn.parameters() if p.requires_grad]
n_trainable = sum(p.numel() for p in trainable)
n_total = sum(p.numel() for p in mrcnn.parameters())
print(f"Mask R-CNN: {n_trainable/1e6:.2f}M trainable of {n_total/1e6:.2f}M "
      f"(backbone body frozen, FPN + RPN + heads trained)")
record("T4a_trainable_params", int(n_trainable)); record("T4a_total_params", int(n_total))

# the COCO-pretrained model's losses on validation data (person = COCO class 1)
coco_ref = build_mrcnn(91, pretrained=True).to(DEVICE)
coco_ref.train()
coco_losses = defaultdict(float); n_batches = 0
with torch.no_grad():
    for imgs, targets in DataLoader(ds_va_d, batch_size=2, collate_fn=collate):
        imgs = [im.to(DEVICE) for im in imgs]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
        losses = coco_ref(imgs, targets)
        for k, v in losses.items():
            coco_losses[k] += v.item()
        n_batches += 1
        if n_batches >= 4:
            break
coco_losses = {k: v / n_batches for k, v in coco_losses.items()}
print("COCO model (no training) losses on val batches:",
      {k: round(v, 4) for k, v in coco_losses.items()})
for k, v in coco_losses.items():
    record(f"T4a_coco_{k}", v)
del coco_ref
torch.cuda.empty_cache() if DEVICE == "cuda" else None

EPO = ep(3)
opt = torch.optim.SGD(trainable, lr=0.005, momentum=0.9)
loss_log = []
for e in range(EPO):
    mrcnn.train()
    sums = defaultdict(float); nb = 0
    t0 = time.time()
    for imgs, targets in dl_tr_d:
        imgs = [im.to(DEVICE) for im in imgs]
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
        losses = mrcnn(imgs, targets)
        loss = sum(losses.values())
        opt.zero_grad(); loss.backward(); opt.step()
        for k, v in losses.items():
            sums[k] += v.item()
        nb += 1
    dt = time.time() - t0
    row = {"epoch": e + 1, **{k: sums[k] / nb for k in sums}, "s_per_epoch": dt}
    loss_log.append(row)
    print(f"[mrcnn] epoch {e+1}: " +
          " ".join(f"{k}={sums[k]/nb:.4f}" for k in sorted(sums)) + f"  ({dt:.1f}s)")
t4a_loss = pd.DataFrame(loss_log)
savetable(t4a_loss.round(4), "task4a_loss_log")
for _, r in t4a_loss.iterrows():
    for k in ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"):
        if k in r:
            record(f"T4a_e{int(r.epoch)}_{k}", float(r[k]))
record("T4a_epoch_time", float(t4a_loss.s_per_epoch.mean()))

# %% ===== TASK 4 (a) : mask/box AP evaluator from scratch =====
def box_iou_matrix(a, b):
    """(N,4) x (M,4) xyxy IoU matrix, vectorised."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ax1, ay1, ax2, ay2 = a[:, 0][:, None], a[:, 1][:, None], a[:, 2][:, None], a[:, 3][:, None]
    bx1, by1, bx2, by2 = b[:, 0][None], b[:, 1][None], b[:, 2][None], b[:, 3][None]
    iw = np.clip(np.minimum(ax2, bx2) - np.maximum(ax1, bx1), 0, None)
    ih = np.clip(np.minimum(ay2, by2) - np.maximum(ay1, by1), 0, None)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / np.maximum(ua, 1e-9)

def mask_iou_matrix(pred_masks, gt_masks):
    """Vectorised mask IoU: flattened binary masks and a matrix product."""
    if len(pred_masks) == 0 or len(gt_masks) == 0:
        return np.zeros((len(pred_masks), len(gt_masks)))
    P = torch.as_tensor(np.asarray(pred_masks), dtype=torch.float32).reshape(len(pred_masks), -1)
    G = torch.as_tensor(np.asarray(gt_masks), dtype=torch.float32).reshape(len(gt_masks), -1)
    inter = P @ G.T
    union = P.sum(1)[:, None] + G.sum(1)[None, :] - inter
    return (inter / union.clamp(min=1e-9)).numpy()

def evaluate_ap(dets, gts, iou_fn, thr, n_points=101):
    """COCO 101-point AP. dets: per-image dict with 'obj' (list of objects),
    'scores'; gts: per-image list of objects. iou_fn(objs_d, objs_g) -> (N, M)."""
    records, n_gt = [], 0
    for d, g in zip(dets, gts):
        n_gt += len(g)
        if len(d["obj"]) == 0:
            continue
        order = np.argsort(-np.asarray(d["scores"]))
        matched = np.zeros(len(g), bool)
        if len(g):
            ious = iou_fn([d["obj"][i] for i in order], g)
        for rank, i in enumerate(order):
            tp = 0
            if len(g):
                j = int(np.argmax(ious[rank]))
                if ious[rank, j] >= thr and not matched[j]:
                    matched[j] = True; tp = 1
            records.append((float(d["scores"][i]), tp))
    if n_gt == 0 or not records:
        return 0.0
    records.sort(key=lambda r: -r[0])
    tp = np.array([r[1] for r in records], float)
    tp_c, fp_c = np.cumsum(tp), np.cumsum(1 - tp)
    recall = tp_c / n_gt
    precision = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    rec_grid = np.linspace(0, 1, n_points)
    prec_env = np.array([precision[recall >= r].max() if (recall >= r).any() else 0.0
                         for r in rec_grid])
    return float(prec_env.mean())

def coco_map(dets, gts, iou_fn):
    aps = [evaluate_ap(dets, gts, iou_fn, float(t)) for t in np.arange(0.5, 1.0, 0.05)]
    return float(np.mean(aps)), aps

def predict_mrcnn(model, dataset, person_only=False):
    model.eval()
    dets_box, dets_mask = [], []
    gts_box, gts_mask = [], []
    with torch.no_grad():
        for i in range(len(dataset)):
            img, t = dataset[i]
            out = model([img.to(DEVICE)])[0]
            keep = out["labels"] == 1 if person_only else torch.ones(
                len(out["labels"]), dtype=torch.bool, device=out["labels"].device)
            keep = keep & (out["scores"] > 0.05)
            boxes = out["boxes"][keep].cpu().numpy()
            scores = out["scores"][keep].cpu().numpy()
            masks = (out["masks"][keep, 0] > 0.5).cpu().numpy().astype(np.uint8)
            dets_box.append({"obj": [b for b in boxes], "scores": scores})
            dets_mask.append({"obj": [m for m in masks], "scores": scores})
            gts_box.append([b.numpy() for b in [t["boxes"]][0]] if len(t["boxes"]) else [])
            gts_mask.append([m for m in t["masks"].numpy()])
    return dets_box, dets_mask, gts_box, gts_mask

# hand-check of the mask-IoU matrix
a = np.zeros((1, 10, 10), np.uint8); a[0, 0:4, 0:4] = 1
b_ = np.zeros((2, 10, 10), np.uint8); b_[0, 0:4, 0:4] = 1; b_[1, 5:9, 5:9] = 1
mm = mask_iou_matrix(a, b_)
print("hand-check mask IoU [self, disjoint]:", np.round(mm[0], 3))
record("T4a_maskiou_handcheck", float(mm[0, 0]))

dets_box_ft, dets_mask_ft, gts_box_v, gts_mask_v = predict_mrcnn(mrcnn, ds_va_d)
map50_m_ft = evaluate_ap(dets_mask_ft, gts_mask_v, mask_iou_matrix, 0.5)
map75_m_ft = evaluate_ap(dets_mask_ft, gts_mask_v, mask_iou_matrix, 0.75)
mmap_m_ft, _ = coco_map(dets_mask_ft, gts_mask_v, mask_iou_matrix)
map50_b_ft = evaluate_ap(dets_box_ft, gts_box_v, box_iou_matrix, 0.5)
map75_b_ft = evaluate_ap(dets_box_ft, gts_box_v, box_iou_matrix, 0.75)
mmap_b_ft, _ = coco_map(dets_box_ft, gts_box_v, box_iou_matrix)
print(f"fine-tuned: mask AP50 {map50_m_ft:.4f} AP75 {map75_m_ft:.4f} mAP {mmap_m_ft:.4f} | "
      f"box AP50 {map50_b_ft:.4f} AP75 {map75_b_ft:.4f} mAP {mmap_b_ft:.4f}")

coco_zs = build_mrcnn(91, pretrained=True).to(DEVICE)
dets_box_zs, dets_mask_zs, _, _ = predict_mrcnn(coco_zs, ds_va_d, person_only=True)
map50_m_zs = evaluate_ap(dets_mask_zs, gts_mask_v, mask_iou_matrix, 0.5)
map75_m_zs = evaluate_ap(dets_mask_zs, gts_mask_v, mask_iou_matrix, 0.75)
mmap_m_zs, _ = coco_map(dets_mask_zs, gts_mask_v, mask_iou_matrix)
map50_b_zs = evaluate_ap(dets_box_zs, gts_box_v, box_iou_matrix, 0.5)
map75_b_zs = evaluate_ap(dets_box_zs, gts_box_v, box_iou_matrix, 0.75)
mmap_b_zs, _ = coco_map(dets_box_zs, gts_box_v, box_iou_matrix)
print(f"COCO zero-shot: mask AP50 {map50_m_zs:.4f} AP75 {map75_m_zs:.4f} mAP {mmap_m_zs:.4f} | "
      f"box AP50 {map50_b_zs:.4f} AP75 {map75_b_zs:.4f} mAP {mmap_b_zs:.4f}")

t4a_ap = pd.DataFrame([
    {"model": "fine-tuned (3 epochs)", "mask_AP50": map50_m_ft, "mask_AP75": map75_m_ft,
     "mask_mAP": mmap_m_ft, "box_AP50": map50_b_ft, "box_AP75": map75_b_ft, "box_mAP": mmap_b_ft},
    {"model": "COCO pretrained, no training", "mask_AP50": map50_m_zs, "mask_AP75": map75_m_zs,
     "mask_mAP": mmap_m_zs, "box_AP50": map50_b_zs, "box_AP75": map75_b_zs, "box_mAP": mmap_b_zs}])
savetable(t4a_ap.round(4), "task4a_ap_table")
for c in t4a_ap.columns[1:]:
    record(f"T4a_{c}_ft", float(t4a_ap[c].iloc[0])); record(f"T4a_{c}_coco", float(t4a_ap[c].iloc[1]))

fig, ax = plt.subplots(figsize=(9, 4.2))
for k in ("loss_classifier", "loss_box_reg", "loss_mask", "loss_objectness", "loss_rpn_box_reg"):
    ax.plot(t4a_loss.epoch, t4a_loss[k], "o-", label=k)
ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.set_title("Mask R-CNN loss components (3 epochs)")
ax.legend(fontsize=8); ax.grid(alpha=.3)
savefig(fig, "task4a_losses")
del coco_zs
torch.cuda.empty_cache() if DEVICE == "cuda" else None

# %% ===== TASK 4 (b) : mask-head upper bound + stride-4 RoI experiment =====
def mask_upper_bound(gt_mask, box, n):
    """Quantise the true mask to an n x n grid (the mask head's resolution),
    resize back to the box, paste, and measure the IoU with the true mask."""
    x1, y1, x2, y2 = [int(v) for v in box]
    crop = gt_mask[y1:y2, x1:x2].astype(np.uint8)
    if crop.size == 0:
        return np.nan
    small = cv2.resize(crop, (n, n), interpolation=cv2.INTER_NEAREST)
    back = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros_like(gt_mask, np.uint8)
    canvas[y1:y2, x1:x2] = back
    inter = float((canvas & (gt_mask > 0)).sum())
    union = float((canvas | (gt_mask > 0)).sum())
    return inter / max(ub_rows, 1) if False else inter / max(union, 1)

ub_rows = []
for i in range(len(ds_va_d)):
    _, t = ds_va_d[i]
    img_shape = t["masks"].shape[1:]
    gt_full = np.zeros(img_shape, np.uint8)
    for m in t["masks"].numpy():
        gt_full = np.maximum(gt_full, m)
    for p, b in enumerate(t["boxes"].numpy()):
        gm = t["masks"].numpy()[p]
        row = {"box_height": float(b[3] - b[1])}
        for n in (14, 28, 56):
            row[f"N{n}"] = mask_upper_bound(gm, b, n)
        ub_rows.append(row)
ub = pd.DataFrame(ub_rows)
t4b = ub.groupby(pd.cut(ub.box_height, bins=[0, 60, 90, 120, 150, 200, 400]))[
    ["N14", "N28", "N56"]].mean().reset_index()
savetable(t4b.round(4), "task4b_upper_bound")
record("T4b_upper_N14", float(ub.N14.mean())); record("T4b_upper_N28", float(ub.N28.mean()))
record("T4b_upper_N56", float(ub.N56.mean()))

# stride-4 features: avg-pooled mask, 28x28 RoI with Align vs Pool
s4_rows = []
for i in range(len(ds_va_d)):
    _, t = ds_va_d[i]
    for p, b in enumerate(t["boxes"].numpy()):
        gm = t["masks"].numpy()[p]
        Hm, Wm = gm.shape
        Hp, Wp = (Hm + 3) // 4 * 4, (Wm + 3) // 4 * 4
        pad = np.zeros((Hp, Wp), np.float32); pad[:Hm, :Wm] = gm
        f4 = F.avg_pool2d(torch.from_numpy(pad)[None, None], 4, 4)
        roi = torch.tensor([[0.0, b[0], b[1], b[2], b[3]]])
        al = my_roi_align(f4, roi, (28, 28), 0.25, sampling_ratio=2, aligned=True)[0, 0].numpy()
        pl = my_roi_pool(f4, roi, (28, 28), 0.25)[0, 0].numpy()
        x1, y1, x2, y2 = [int(v) for v in b]
        crop = gm[y1:y2, x1:x2] > 0
        for name, m28 in (("align", al), ("pool", pl)):
            back = cv2.resize((m28 > 0.5).astype(np.uint8), (x2 - x1, y2 - y1),
                              interpolation=cv2.INTER_NEAREST)
            inter = float((back & crop).sum()); union = float((back | crop).sum())
            s4_rows.append({"method": name, "box_height": float(b[3] - b[1]),
                            "IoU": inter / max(union, 1)})
s4 = pd.DataFrame(s4_rows)
t4b2 = s4.groupby("method").IoU.agg(["mean", "median"]).reset_index()
savetable(t4b2.round(4), "task4b_stride4")
record("T4b_stride4_align", float(s4[s4.method == "align"].IoU.mean()))
record("T4b_stride4_pool", float(s4[s4.method == "pool"].IoU.mean()))

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.scatter(ub.box_height, ub.N14, s=12, alpha=.5, label="upper bound 14x14")
ax.scatter(ub.box_height, ub.N28, s=12, alpha=.5, label="upper bound 28x28")
ax.scatter(ub.box_height, ub.N56, s=12, alpha=.5, label="upper bound 56x56")
al = s4[s4.method == "align"]; pl = s4[s4.method == "pool"]
ax.scatter(al.box_height, al.IoU, s=12, alpha=.5, marker="^", label="stride-4 RoI Align 28x28")
ax.scatter(pl.box_height, pl.IoU, s=12, alpha=.5, marker="v", label="stride-4 RoI Pool 28x28")
ax.set_xlabel("box height (px)"); ax.set_ylabel("mask IoU")
ax.set_title("Mask-head resolution upper bound vs box height")
ax.legend(fontsize=8); ax.grid(alpha=.3)
savefig(fig, "task4b_upper_bound")

# %% ===== TASK 4 (c) : U-Net vs Mask R-CNN on the test set =====
# semantic predictions from the best U-Net, at ORIGINAL image size
def unet_predict_full(model, img_np):
    x = torch.from_numpy(img_np).permute(2, 0, 1)[None].to(DEVICE)
    with torch.no_grad():
        return torch.sigmoid(model(x))[0, 0].cpu().numpy()

def components(pred_prob, thr, min_px=5):
    """Split a semantic probability map into instances (connected components),
    scored by the mean probability inside each component."""
    n, lab = cv2.connectedComponents((pred_prob > thr).astype(np.uint8), connectivity=8)
    out = []
    for p in range(1, n + 1):
        m = (lab == p)
        if m.sum() >= min_px:
            out.append((m.astype(np.uint8), float(pred_prob[m].mean())))
    return out

mrcnn.eval()
unet_rows, mrcnn_rows = [], []
dets_mask_un, dets_mask_ft_te = [], []
gts_mask_te, gts_count = [], []
lat_un, lat_mr = [], []
for i in range(len(test_idx)):
    j = test_idx[i]
    img_np, _, inst = load_semantic(j) if False else (None, None, None)
    img_np = np.array(Image.open(imgs_paths[j]).convert("RGB"), np.float32) / 255.0
    inst = np.array(Image.open(masks_paths[j]))
    gt_sem = (inst > 0).astype(np.uint8)
    gt_inst = [ (inst == p).astype(np.uint8) for p in np.unique(inst)[1:] ]
    gts_mask_te.append(gt_inst); gts_count.append(len(gt_inst))

    t0 = time.time(); prob = unet_predict_full(model_full, img_np); lat_un.append(time.time() - t0)
    pred_un = (prob > best_thr).astype(np.uint8)
    tp = float((pred_un & gt_sem).sum()); un = float((pred_un | gt_sem).sum())
    iou_u = tp / max(un, 1); dice_u = 2 * tp / max(tp + un, 1)
    comps = components(prob, best_thr)
    unet_rows.append({"IoU": iou_u, "Dice": dice_u, "count": len(comps)})
    dets_mask_un.append({"obj": [c[0] for c in comps], "scores": [c[1] for c in comps]})

    img_t = torch.from_numpy(img_np).permute(2, 0, 1)
    t0 = time.time()
    with torch.no_grad():
        out = mrcnn([img_t.to(DEVICE)])[0]
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    lat_mr.append(time.time() - t0)
    keep = (out["labels"] == 1) & (out["scores"] > 0.5)
    masks_kept = (out["masks"][keep, 0] > 0.5).cpu().numpy().astype(np.uint8)
    scores_kept = out["scores"][keep].cpu().numpy()
    union_m = np.zeros(gt_sem.shape, np.uint8)
    for m in masks_kept:
        union_m = np.maximum(union_m, m)
    tp = float((union_m & gt_sem).sum()); un = float((union_m | gt_sem).sum())
    mrcnn_rows.append({"IoU": tp / max(un, 1), "Dice": 2 * tp / max(tp + un, 1),
                       "count": len(masks_kept)})
    dets_mask_ft_te.append({"obj": [m for m in masks_kept], "scores": scores_kept})

un_df, mr_df = pd.DataFrame(unet_rows), pd.DataFrame(mrcnn_rows)
lat_un = np.array(lat_un); lat_mr = np.array(lat_mr)

ap50_un = evaluate_ap(dets_mask_un, gts_mask_te, mask_iou_matrix, 0.5)
ap50_mr = evaluate_ap(dets_mask_ft_te, gts_mask_te, mask_iou_matrix, 0.5)
final = pd.DataFrame([
    {"model": "U-Net (best, semantic)", "semantic_IoU": un_df.IoU.mean(), "semantic_Dice": un_df.Dice.mean(),
     "mask_AP50": ap50_un, "count_MAE": float(np.abs(un_df["count"] - np.array(gts_count)).mean()),
     "cpu_ms_per_image": lat_un.mean() * 1000},
    {"model": "Mask R-CNN (fine-tuned)", "semantic_IoU": mr_df.IoU.mean(), "semantic_Dice": mr_df.Dice.mean(),
     "mask_AP50": ap50_mr, "count_MAE": float(np.abs(mr_df["count"] - np.array(gts_count)).mean()),
     "cpu_ms_per_image": lat_mr.mean() * 1000}])
savetable(final.round(4), "task4c_final")
for c in final.columns[1:]:
    record(f"T4c_{c}_unet", float(final[c].iloc[0])); record(f"T4c_{c}_mrcnn", float(final[c].iloc[1]))

# 4 crowded test images with both predictions
crowded = np.argsort(-np.array(gts_count))[:4]
fig, axes = plt.subplots(len(crowded), 2, figsize=(11, 4.4 * len(crowded)))
for r, i in enumerate(crowded):
    j = test_idx[i]
    img_np = np.array(Image.open(imgs_paths[j]).convert("RGB"), np.float32) / 255.0
    prob = unet_predict_full(model_full, img_np)
    axes[r, 0].imshow(img_np)
    axes[r, 0].imshow((prob > best_thr), alpha=.35, cmap="Reds_r")
    n_c = len(components(prob, best_thr))
    axes[r, 0].set_title(f"U-Net: {n_c} components (GT {gts_count[i]})")
    img_t = torch.from_numpy(img_np).permute(2, 0, 1)
    with torch.no_grad():
        out = mrcnn([img_t.to(DEVICE)])[0]
    keep = (out["labels"] == 1) & (out["scores"] > 0.5)
    axes[r, 1].imshow(img_np)
    for m, s in zip((out["masks"][keep, 0] > 0.5).cpu().numpy(), out["scores"][keep].cpu().numpy()):
        axes[r, 1].imshow(m, alpha=.30, cmap="Blues_r")
    for b in out["boxes"][keep].cpu().numpy():
        axes[r, 1].add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1],
                                           fill=False, ec="lime", lw=1.5))
    axes[r, 1].set_title(f"Mask R-CNN: {int(keep.sum())} detections (GT {gts_count[i]})")
for ax in axes.ravel():
    ax.axis("off")
savefig(fig, "task4c_comparison")

# %% ===== ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2, default=str)
lines = [f"# {NAME} — Lab {LAB} results\n", "## Measured numbers\n"]
for k in sorted(METRICS):
    lines.append(f"- **{k}** = {METRICS[k]}")
if SYNTHETIC:
    lines.append("\nNOTE: the Penn-Fudan download failed on the kernel; a synthetic "
                 "pedestrian-style stand-in (170 images, same split) was used. All numbers "
                 "above refer to that stand-in.")
(OUT / "RESULTS.md").write_text("\n".join(lines))
print((OUT / "RESULTS.md").read_text()[:1500])

zip_path = ROOT / f"{NAME}_Lab{LAB}_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(OUT))
print("\nZIP:", zip_path, f"{zip_path.stat().st_size/1e6:.2f} MB")
record("wall_minutes_total", round((time.time() - T_START) / 60, 1))
print(f"ALL TASKS COMPLETE in {(time.time()-T_START)/60:.1f} minutes on {DEVICE}")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    print("(not on Colab — zip at", zip_path, ")")
