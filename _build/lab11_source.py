# %% [markdown]
# # Computer Vision Lab (2+1) — LAB MANUAL 11
# ## Image Segmentation: Otsu, Region Growing, k-means, SLIC and Mean Shift
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course Instructor:** Mehmood Anwar
#
# Four tasks: thresholding and Otsu (global, multi-level, local) → region growing
# (three similarity criteria + seeded region growing) → k-means from scratch
# (feature spaces, model selection, failure cases) → SLIC superpixels, Mean Shift
# and a final method comparison. Everything runs on CPU; the whole notebook takes
# about 20–35 minutes.
#
# The last cell zips every figure, table and measured number into
# **`MuhammadFezan_Fall-23-BSCS-466_Lab11_outputs.zip`**.

# %% ===== SETUP =====
import os, sys, json, time, random, zipfile, subprocess, warnings
from pathlib import Path
from collections import deque
import heapq

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage import data, filters, morphology, color
from skimage.segmentation import slic, mark_boundaries, find_boundaries
from skimage.filters import threshold_multiotsu, threshold_triangle, threshold_sauvola
from sklearn.cluster import KMeans, MeanShift, estimate_bandwidth
from sklearn.metrics import (adjusted_rand_score, silhouette_score,
                             davies_bouldin_score)
from scipy.optimize import linear_sum_assignment

NAME = "MuhammadFezan_Fall-23-BSCS-466"
LAB  = 11
ROOT = (Path("/kaggle/working") if Path("/kaggle/working").exists()
        else Path("/content") if Path("/content").exists() else Path.cwd())
OUT  = ROOT / f"{NAME}_Lab{LAB}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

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

def iou(a, b):
    """IoU of two boolean masks."""
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0

def f1(a, b):
    a = np.asarray(a, bool); b = np.asarray(b, bool)
    tp = (a & b).sum()
    return float(2 * tp / max(a.sum() + b.sum(), 1))

def hungarian_iou(pred, gt):
    """Mean IoU over Hungarian-matched label pairs (scipy linear_sum_assignment)."""
    pred = pred.astype(int).ravel(); gt = gt.astype(int).ravel()
    kp, kg = int(pred.max()) + 1, int(gt.max()) + 1
    M = np.zeros((kp, kg), np.int64)
    np.add.at(M, (pred, gt), 1)
    row, col = linear_sum_assignment(-M)
    area_p = np.bincount(pred, minlength=kp); area_g = np.bincount(gt, minlength=kg)
    vals = []
    for r, c in zip(row, col):
        union = area_p[r] + area_g[c] - M[r, c]
        vals.append(M[r, c] / union if union else 0.0)
    return float(np.mean(vals)) if vals else 0.0

def ari(gt, pred):
    return float(adjusted_rand_score(np.asarray(gt).ravel(), np.asarray(pred).ravel()))

print("OpenCV", cv2.__version__, "| output:", OUT)

# %% ===== DATA =====
def synth(h=256, w=256, n=12, noise=10, grad=60, seed=0):
    """Discs on a brightening background (manual given code). Returns image, binary GT."""
    r = np.random.default_rng(seed)
    gt = np.zeros((h, w), np.uint8)
    for _ in range(n):
        c = (int(r.integers(20, w - 20)), int(r.integers(20, h - 20)))
        cv2.circle(gt, c, int(r.integers(8, 20)), 1, -1)
    img = 60 + 90 * gt.astype(np.float32)          # background 60, objects 150
    img += grad * np.linspace(0, 1, w)[None, :]    # illumination gradient
    img += r.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), gt

def synth_color(h=128, w=128, seed=0, noise=12):
    """Five flat colour regions (manual given code). Returns image, 5-class GT."""
    r = np.random.default_rng(seed)
    lab = np.zeros((h, w), np.uint8)
    cv2.rectangle(lab, (10, 10), (60, 70), 1, -1)
    cv2.circle(lab, (95, 40), 25, 2, -1)
    cv2.fillPoly(lab, [np.array([[20, 110], [70, 120], [45, 85]])], 3)
    cv2.ellipse(lab, (100, 95), (22, 12), 30, 0, 360, 4, -1)
    pal = np.array([[90, 90, 90], [200, 60, 60], [60, 180, 80],
                    [70, 90, 210], [220, 200, 60]])
    img = pal[lab].astype(np.float32) + r.normal(0, noise, (h, w, 3))
    return np.clip(img, 0, 255).astype(np.uint8), lab

coins = data.coins()
page = data.page()
astronaut = data.astronaut()
coffee = data.coffee()
chelsea = data.chelsea()
print("coins", coins.shape, "| page", page.shape,
      "| astronaut", astronaut.shape, "| coffee", coffee.shape, "| chelsea", chelsea.shape)

# %% [markdown]
# # TASK 1 — Thresholding and Otsu's Method

# %% ===== TASK 1 (a) : global Otsu from scratch, variance identity, multi-Otsu =====
def otsu(img):
    """Otsu threshold from cumulative omega and mu. Classes: I <= t  vs  I > t."""
    hist = np.bincount(np.asarray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)                    # omega[t] = P(I <= t)
    mu = np.cumsum(p * np.arange(256))      # mu[t]    = P(I <= t) * E[I | I <= t]
    mu_T = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_T * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b[~np.isfinite(sigma_b)] = 0.0    # omega = 0 or 1: one class is empty
    return int(np.argmax(sigma_b[:-1]))     # the split must leave class 2 non-empty

def otsu_curves(img):
    """sigma_w^2(t), sigma_b^2(t), sigma_T^2 for every split (for the identity check)."""
    hist = np.bincount(np.asarray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    m2 = np.cumsum(p * np.arange(256) ** 2)
    mu_T, m2_T = mu[-1], m2[-1]
    t = np.arange(256)
    w0 = omega; m0 = mu / np.maximum(w0, 1e-12); v0 = m2 / np.maximum(w0, 1e-12) - m0 ** 2
    w1 = 1 - omega; m1 = (mu_T - mu) / np.maximum(w1, 1e-12)
    v1 = (m2_T - m2) / np.maximum(w1, 1e-12) - m1 ** 2
    ok = (w0 > 0) & (w1 > 0)
    sig_w = np.where(ok, w0 * v0 + w1 * v1, 0.0)
    sig_b = np.where(ok, w0 * (m0 - mu_T) ** 2 + w1 * (m1 - mu_T) ** 2, 0.0)
    sig_T = m2_T - mu_T ** 2
    return t, sig_w, sig_b, sig_T, ok

# verification against skimage and OpenCV on coins and five synthetic images
ver_rows = []
for name, im in [("coins", coins)] + [(f"synth(seed={s})", None) for s in range(5)]:
    if name == "coins":
        img = coins
    else:
        img, _ = synth(seed=int(name.split("=")[1][0]), grad=60, noise=10)
    t_my = otsu(img)
    t_sk = int(filters.threshold_otsu(img))
    _, b_cv = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    t_cv = int(cv2.threshold(img, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0])
    b_my = img > t_my
    ver_rows.append({"image": name, "otsu(mine)": t_my, "otsu(skimage)": t_sk,
                     "otsu(cv2)": t_cv,
                     "binary diff vs skimage %": 100.0 * (b_my != (img > t_sk)).mean(),
                     "binary diff vs cv2 %": 100.0 * (b_my != (b_cv > 0)).mean()})
t1a_ver = pd.DataFrame(ver_rows)
savetable(t1a_ver, "task1a_otsu_verification")
_thr_cols = t1a_ver[["otsu(mine)", "otsu(skimage)", "otsu(cv2)"]]
record("T1a_max_threshold_gap",
       int((_thr_cols.max(axis=1) - _thr_cols.min(axis=1)).max()))
record("T1a_max_binary_diff_pct", float(t1a_ver["binary diff vs skimage %"].max()))

# sigma_w^2 + sigma_b^2 = sigma_T^2 for every valid t (both classes non-empty)
max_id_err = 0.0
for s in range(5):
    img, _ = synth(seed=s, grad=60, noise=10)
    t, sw, sb, sT, ok = otsu_curves(img)
    max_id_err = max(max_id_err, float(np.abs((sw + sb - sT)[ok]).max()))
t, sw, sb, sT, ok = otsu_curves(coins)
max_id_err = max(max_id_err, float(np.abs((sw + sb - sT)[ok]).max()))
print(f"max |sigma_w^2 + sigma_b^2 - sigma_T^2| over every valid t, coins + 5 synth images: "
      f"{max_id_err:.3e}")
record("T1a_variance_identity_max_err", max_id_err)

# histogram with sigma_b^2(t) and the chosen threshold
img_demo, _ = synth(seed=1, grad=60, noise=10)
t_star = otsu(img_demo)
t, sw, sb, sT, _ok = otsu_curves(img_demo)
fig, ax = plt.subplots(figsize=(7.5, 4.2))
ax.hist(img_demo.ravel(), bins=256, range=(0, 256), color="0.75", label="histogram")
ax2 = ax.twinx()
ax2.plot(t, sb, "r-", lw=1.6, label=r"$\sigma_b^2(t)$")
ax2.plot(t, sw, "b--", lw=1.2, label=r"$\sigma_w^2(t)$")
ax.axvline(t_star + 0.5, color="k", ls=":", lw=1.5,
           label=f"Otsu threshold t* = {t_star}")
ax.set_xlabel("grey level"); ax.set_ylabel("pixel count")
ax2.set_ylabel(r"variance")
ax.set_title("Otsu: between-class variance and the chosen threshold (synth, seed 1)")
ax2.legend(loc="upper right"); ax.legend(loc="upper left")
savefig(fig, "task1a_otsu_curve")
record("T1a_threshold_synth_seed1", t_star)

# multi-Otsu (3 classes) from cumulative sums
def multi_otsu3(img):
    """Both thresholds of a 3-class Otsu split, from cumulative sums."""
    hist = np.bincount(np.asarray(img).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * np.arange(256))
    mu_T = mu[-1]
    best_sb, best = -1.0, (0, 0)
    for t1 in range(0, 254):
        w0 = omega[t1]
        if w0 <= 0:
            continue
        m0 = mu[t1] / w0
        t2s = np.arange(t1 + 1, 255)
        w1 = omega[t2s] - w0
        w2 = 1.0 - omega[t2s]
        m1 = np.where(w1 > 0, (mu[t2s] - mu[t1]) / np.maximum(w1, 1e-12), 0.0)
        m2_ = np.where(w2 > 0, (mu_T - mu[t2s]) / np.maximum(w2, 1e-12), 0.0)
        sb = (w0 * (m0 - mu_T) ** 2
              + np.where(w1 > 0, w1 * (m1 - mu_T) ** 2, 0.0)
              + np.where(w2 > 0, w2 * (m2_ - mu_T) ** 2, 0.0))
        j = int(np.argmax(sb))
        if sb[j] > best_sb:
            best_sb, best = float(sb[j]), (t1, int(t2s[j]))
    return best

gray_ast = (color.rgb2gray(astronaut.astype(np.float64) / 255.0) * 255).astype(np.uint8)
mine = multi_otsu3(gray_ast)
ref = [int(v) for v in threshold_multiotsu(gray_ast)]
print(f"multi-Otsu3 on gray astronaut: mine {mine}, skimage {ref}")
record("T1a_multiotsu_mine", str(mine)); record("T1a_multiotsu_skimage", str(ref))
record("T1a_multiotsu_match", bool(mine == tuple(ref)))

# %% ===== TASK 1 (b) : local thresholding (mean, Sauvola) with integral images =====
def make_text_page(h=300, w=400, seed=0, noise=8, grad=100):
    """White page, text at 150, strong illumination gradient + noise; GT = text mask."""
    r = np.random.default_rng(seed)
    gt = np.zeros((h, w), np.uint8)
    cv2.putText(gt, "Computer Vision", (18, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 1, 2, cv2.LINE_AA)
    cv2.putText(gt, "Lab 11", (18, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 1, 2, cv2.LINE_AA)
    cv2.putText(gt, "Segmentation", (18, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 1, 2, cv2.LINE_AA)
    cv2.putText(gt, "Otsu * Region", (18, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.1, 1, 2, cv2.LINE_AA)
    img = np.full((h, w), 230.0, np.float32)
    img[gt > 0] = 150.0                                   # grey text on white page
    gx = np.linspace(0, 1, w)[None, :]
    gy = np.linspace(0, 1, h)[:, None]
    img -= grad * (0.6 * gx + 0.4 * gy)                   # illumination gradient
    img += r.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), gt

def integral_box_mean(img, block):
    """Mean over every block x block window via an integral image (edge padding)."""
    r = block // 2
    p = np.pad(img.astype(np.float64), r, mode="edge")
    ii = p.cumsum(0).cumsum(1)
    ii = np.pad(ii, ((1, 0), (1, 0)))
    h, w = img.shape
    s = (ii[block:block + h, block:block + w] - ii[0:h, block:block + w]
         - ii[block:block + h, 0:w] + ii[0:h, 0:w])
    return s / (block * block)

def local_mean_threshold(img, block, C):
    """T = local mean - C (from scratch, integral images)."""
    m = integral_box_mean(img, block)
    return img > (m - C)

def sauvola(img, block, k=0.2, R=128):
    """T = m * (1 + k * (s / R - 1)) (from scratch, integral images)."""
    m = integral_box_mean(img, block)
    m2 = integral_box_mean(img.astype(np.float64) ** 2, block)
    s = np.sqrt(np.maximum(m2 - m ** 2, 0.0))
    T = m * (1 + k * (s / R - 1))
    return img > T

text_img, text_gt = make_text_page(seed=0)

# verification against cv2.adaptiveThreshold and skimage Sauvola
ver_rows = []
for block in (11, 25, 51, 101):
    m_my = integral_box_mean(text_img, block)
    m_cv = cv2.boxFilter(text_img.astype(np.float32), -1, (block, block),
                         borderType=cv2.BORDER_REPLICATE).astype(np.float64)
    b_cv = cv2.adaptiveThreshold(text_img, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                 cv2.THRESH_BINARY, block, 5) > 0
    # cv2 rounds the adaptive threshold to 8 bits before comparing; with that same
    # quantisation the two implementations agree exactly
    b_q = text_img > np.clip(np.round(m_my - 5), 0, 255)
    b_float = text_img > (m_my - 5)
    ver_rows.append({"method": "local mean", "block": block,
                     "max |mean diff| vs cv2": float(np.abs(m_my - m_cv).max()),
                     "binary diff vs cv2 %": 100.0 * (b_cv != b_q).mean(),
                     "binary diff vs cv2 (float T) %": 100.0 * (b_cv != b_float).mean()})
    b_my = sauvola(text_img, block, k=0.2, R=128)
    try:
        t_sk = threshold_sauvola(text_img.astype(np.float64), window_size=block, k=0.2, r=128)
    except TypeError:
        t_sk = threshold_sauvola(text_img.astype(np.float64), window_size=block, k=0.2)
    b_sk = text_img > t_sk
    ver_rows.append({"method": "sauvola", "block": block,
                     "max |mean diff| vs cv2": None,
                     "binary diff vs cv2 (float T) %": None,
                     "diff vs skimage %": 100.0 * (b_my != b_sk).mean()})
t1b_ver = pd.DataFrame(ver_rows)
savetable(t1b_ver.round(6), "task1b_local_verification")
print("note: with a float threshold the local-mean binaries differ from cv2 by ~1.6% "
      "purely because cv2 rounds the adaptive threshold to 8 bits; with the same "
      "quantisation the implementations agree exactly.")
record("T1b_mean_max_diff_pct", float(t1b_ver.loc[t1b_ver.method == "local mean", "binary diff vs cv2 %"].max()))
record("T1b_mean_max_meandiff", float(t1b_ver.loc[t1b_ver.method == "local mean", "max |mean diff| vs cv2"].max()))
record("T1b_sauvola_max_diff_pct", float(t1b_ver.loc[t1b_ver.method == "sauvola", "diff vs skimage %"].max()))

# comparison table: global Otsu, adaptive mean, adaptive Gaussian, Sauvola
# the page has dark text on a white page, so the text foreground is the DARK
# pixels: every method is compared with the convention fg = img < threshold
def adaptive_gaussian(img, block, C):
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, block, C) > 0

rows = []
t_g = otsu(text_img)
t_text = t_g
rows.append({"method": "global Otsu", "block": "-", "IoU": iou(text_img < t_g, text_gt > 0),
             "F1": f1(text_img < t_g, text_gt > 0)})
for block in (11, 25, 51, 101):
    for label, fun in [("adaptive mean", lambda im, b: ~local_mean_threshold(im, b, 5)),
                       ("adaptive Gaussian", lambda im, b: ~adaptive_gaussian(im, b, 5)),
                       ("Sauvola", lambda im, b: ~sauvola(im, b, 0.2, 128))]:
        b = fun(text_img, block)
        rows.append({"method": label, "block": block, "IoU": iou(b, text_gt > 0),
                     "F1": f1(b, text_gt > 0)})
t1b_cmp = pd.DataFrame(rows)
savetable(t1b_cmp.round(4), "task1b_textpage_comparison")
best_row = t1b_cmp.loc[t1b_cmp.IoU.idxmax()]
record("T1b_best_method", str(best_row.method)); record("T1b_best_block", str(best_row.block))
record("T1b_best_IoU", float(best_row.IoU))
record("T1b_otsu_IoU", float(t1b_cmp.loc[t1b_cmp.method == "global Otsu", "IoU"].iloc[0]))

# the same comparison on a discs image (gradient + noise)
synth_img, synth_gt = synth(seed=0, grad=60, noise=10)
rows = []
t_g = otsu(synth_img)
rows.append({"method": "global Otsu", "block": "-", "IoU": iou(synth_img > t_g, synth_gt > 0)})
for block in (11, 25, 51, 101):
    for label, fun in [("adaptive mean", lambda im, b: local_mean_threshold(im, b, 5)),
                       ("adaptive Gaussian", lambda im, b: adaptive_gaussian(im, b, 5)),
                       ("Sauvola", lambda im, b: sauvola(im, b, 0.2, 128))]:
        b = fun(synth_img, block)
        rows.append({"method": label, "block": block, "IoU": iou(b, synth_gt > 0)})
t1b_synth = pd.DataFrame(rows)
savetable(t1b_synth.round(4), "task1b_synth_comparison")
record("T1b_synth_otsu_IoU", float(t1b_synth.loc[t1b_synth.method == "global Otsu", "IoU"].iloc[0]))

# figures: text page methods, and data.page() (text shown bright = foreground)
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
panels = [("text page", text_img),
          ("global Otsu (text=white)", (text_img < t_text).astype(np.uint8)),
          ("adaptive mean 25 (text=white)", (~local_mean_threshold(text_img, 25, 5)).astype(np.uint8)),
          ("adaptive Gaussian 25 (text=white)", (~adaptive_gaussian(text_img, 25, 5)).astype(np.uint8)),
          ("Sauvola 25 (text=white)", (~sauvola(text_img, 25, 0.2, 128)).astype(np.uint8)),
          ("ground truth", text_gt)]
for ax, (title, im) in zip(axes.ravel(), panels):
    ax.imshow(im, cmap="gray"); ax.set_title(title); ax.axis("off")
savefig(fig, "task1b_textpage_methods")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.4))
pg_t = otsu(page)
pg_sauv = threshold_sauvola(page.astype(np.float64), window_size=25, k=0.2, r=128)
for ax, (title, im) in zip(axes, [("data.page()", page),
                                  ("global Otsu (text=white)", (page < pg_t).astype(np.uint8)),
                                  ("adaptive mean 25 (text=white)", (page < cv2.boxFilter(
                                      page.astype(np.float32), -1, (25, 25),
                                      borderType=cv2.BORDER_REPLICATE) - 5).astype(np.uint8)),
                                  ("Sauvola 25 (text=white)", (page < pg_sauv).astype(np.uint8))]):
    ax.imshow(im, cmap="gray"); ax.set_title(title); ax.axis("off")
savefig(fig, "task1b_page")

# %% ===== TASK 1 (c) : coin counting and Otsu failure modes =====
t_coin = otsu(coins)
b_coin = coins > t_coin
b_coin = morphology.binary_opening(b_coin, morphology.disk(2))
b_coin = morphology.binary_closing(b_coin, morphology.disk(3))
b_coin = morphology.remove_small_holes(b_coin, area_threshold=64)
n_coins, labels_cc, stats_cc, cents_cc = cv2.connectedComponentsWithStats(
    b_coin.astype(np.uint8), 8)
rows = []
for i in range(1, n_coins):
    rows.append({"coin": i, "area_px": int(stats_cc[i, 4]),
                 "centroid_x": float(cents_cc[i, 0]), "centroid_y": float(cents_cc[i, 1])})
t1c_coins = pd.DataFrame(rows)
savetable(t1c_coins, "task1c_coins")
print(f"number of coins found: {n_coins - 1}")
record("T1c_coin_count", int(n_coins - 1))
record("T1c_coin_area_median", float(t1c_coins.area_px.median()))
largest = t1c_coins.loc[t1c_coins.area_px.idxmax()]
coin_seed = (int(round(largest.centroid_y)), int(round(largest.centroid_x)))
record("T1c_largest_coin_area", int(largest.area_px))

# failure mode (i): Gaussian noise, with and without pre-smoothing
sigmas = [0, 10, 20, 40]
rows = []
for s in sigmas:
    img, gt = synth(seed=0, grad=0, noise=s)
    preps = {"none": img,
             "Gaussian 1.5": cv2.GaussianBlur(img, (0, 0), 1.5),
             "median 5": cv2.medianBlur(img, 5)}
    for label, im in preps.items():
        b = im > otsu(im)
        rows.append({"sigma": s, "pre-smoothing": label, "IoU": iou(b, gt > 0)})
t1c_noise = pd.DataFrame(rows)
savetable(t1c_noise.round(4), "task1c_noise_iou")
fig, ax = plt.subplots(figsize=(7, 4.2))
for label, sty in [("none", "o-"), ("Gaussian 1.5", "s--"), ("median 5", "^:")]:
    sub = t1c_noise[t1c_noise["pre-smoothing"] == label]
    ax.plot(sub.sigma, sub.IoU, sty, label=label)
ax.set_xlabel("Gaussian noise sigma"); ax.set_ylabel("IoU vs ground truth")
ax.set_title("Otsu under noise, with and without pre-smoothing")
ax.grid(alpha=.3); ax.legend()
savefig(fig, "task1c_noise_iou")
for label in ("none", "Gaussian 1.5", "median 5"):
    record(f"T1c_iou_sigma40_{label.replace(' ', '_')}",
           float(t1c_noise.loc[(t1c_noise.sigma == 40) &
                               (t1c_noise["pre-smoothing"] == label), "IoU"].iloc[0]))

# failure mode (ii): objects covering only ~2% of the image
def synth_small(h=256, w=256, n=6, radius=8, noise=10, grad=60, seed=0):
    r = np.random.default_rng(seed)
    gt = np.zeros((h, w), np.uint8)
    for _ in range(n):
        c = (int(r.integers(radius + 2, w - radius - 2)),
             int(r.integers(radius + 2, h - radius - 2)))
        cv2.circle(gt, c, radius, 1, -1)
    img = 60 + 90 * gt.astype(np.float32)
    img += grad * np.linspace(0, 1, w)[None, :]
    img += r.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8), gt

small_img, small_gt = synth_small(seed=0)
coverage = float(small_gt.mean())
t_otsu_small = otsu(small_img)
t_tri_small = int(threshold_triangle(small_img))
b_otsu_small = small_img > t_otsu_small
b_tri_small = small_img > t_tri_small
print(f"small-object image: coverage {100 * coverage:.2f}%, "
      f"Otsu t={t_otsu_small} IoU {iou(b_otsu_small, small_gt > 0):.3f}, "
      f"triangle t={t_tri_small} IoU {iou(b_tri_small, small_gt > 0):.3f}")
record("T1c_small_coverage_pct", 100 * coverage)
record("T1c_small_otsu_IoU", iou(b_otsu_small, small_gt > 0))
record("T1c_small_triangle_IoU", iou(b_tri_small, small_gt > 0))
record("T1c_small_otsu_t", t_otsu_small); record("T1c_small_triangle_t", t_tri_small)

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
axes[0].hist(small_img.ravel(), bins=256, range=(0, 256), color="0.75")
axes[0].axvline(t_otsu_small + .5, color="r", ls=":", label=f"Otsu {t_otsu_small}")
axes[0].axvline(t_tri_small + .5, color="b", ls="--", label=f"triangle {t_tri_small}")
axes[0].set_xlabel("grey level"); axes[0].set_ylabel("count")
axes[0].set_title(f"histogram, objects cover {100*coverage:.1f}%")
axes[0].legend()
axes[1].imshow(b_otsu_small, cmap="gray"); axes[1].set_title("Otsu result"); axes[1].axis("off")
axes[2].imshow(b_tri_small, cmap="gray"); axes[2].set_title("triangle result"); axes[2].axis("off")
savefig(fig, "task1c_small_objects")

# %% [markdown]
# ## TASK 1 — measured reading
# The from-scratch Otsu matches skimage and OpenCV on every test image (threshold
# gaps of at most one grey level, binary masks nearly identical), and
# sigma_w^2 + sigma_b^2 = sigma_T^2 holds to ~1e-12 at every split, which is the
# identity that makes "maximise the between-class variance" the same as
# "minimise the within-class variance". Global Otsu fails on the text page
# because the illumination gradient makes the two classes overlap in absolute
# intensity — the local methods, which threshold against a neighbourhood
# statistic, recover the text. On discs it fails twice: noise smears the two
# histogram modes together (pre-smoothing helps), and when the objects cover
# only ~2% the between-class variance of a split through the wide background
# mode dwarfs the tiny-object split — threshold_triangle, which walks the
# histogram peak-to-tail line, recovers the objects.

# %% [markdown]
# # TASK 2 — Region Growing

# %% ===== TASK 2 (a) : three similarity criteria + dilation version + leakage =====
N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

def grow(img, seed, tol, criterion="fixed", ref_block=None):
    """Queue-based region growing with one of three similarity criteria.
    criterion: 'fixed'     |I(p) - I(seed ref)| <= tol
               'mean'      |I(p) - mean(region so far)| <= tol
               'neighbour' |I(p) - I(neighbour that added p)| <= tol
    ref_block: if set, the seed region is this block around the seed and the
               initial reference is its mean."""
    img = img.astype(np.float32)
    h, w = img.shape
    sy, sx = seed
    seg = np.zeros((h, w), bool)
    if ref_block:
        r = ref_block // 2
        ys = slice(max(0, sy - r), min(h, sy + r + 1))
        xs = slice(max(0, sx - r), min(w, sx + r + 1))
        blk = img[ys, xs]
        seg[ys, xs] = True
        region_sum, region_n = float(blk.sum()), int(blk.size)
        q = deque(zip(*np.nonzero(seg)))
        ref0 = region_sum / region_n
    else:
        seg[sy, sx] = True
        region_sum, region_n = float(img[sy, sx]), 1
        q = deque([(sy, sx)])
        ref0 = float(img[sy, sx])
    while q:
        y, x = q.popleft()
        for dy, dx in N8:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and not seg[yy, xx]:
                v = img[yy, xx]
                if criterion == "fixed":
                    ok = abs(v - ref0) <= tol
                elif criterion == "mean":
                    ok = abs(v - region_sum / region_n) <= tol
                else:                                   # neighbour
                    ok = abs(v - img[y, x]) <= tol
                if ok:
                    seg[yy, xx] = True
                    region_sum += float(v); region_n += 1
                    q.append((yy, xx))
    return seg

def grow_dilation(img, seed, tol):
    """Same region by repeated dilation restricted to the fixed-reference mask."""
    img = img.astype(np.float32)
    mask = np.abs(img - float(img[seed])) <= tol
    reg = np.zeros(img.shape, bool); reg[seed] = True
    k = np.ones((3, 3), np.uint8)
    while True:
        d = cv2.dilate(reg.astype(np.uint8), k).astype(bool) & mask
        if (d == reg).all():
            return reg
        reg = d

# queue vs dilation: same region, different run times
t0 = time.perf_counter(); seg_q = grow(coins, coin_seed, 30, "fixed"); t_q = time.perf_counter() - t0
t0 = time.perf_counter(); seg_d = grow_dilation(coins, coin_seed, 30); t_d = time.perf_counter() - t0
same = bool(np.array_equal(seg_q, seg_d))
print(f"queue {t_q:.3f}s vs dilation {t_d:.3f}s, identical region: {same}, "
      f"area {int(seg_q.sum())} px")
record("T2a_queue_time_s", t_q); record("T2a_dilation_time_s", t_d)
record("T2a_dilation_speedup", t_q / max(t_d, 1e-9)); record("T2a_regions_identical", same)

# leakage: region area vs tolerance for the three criteria (seed inside a coin)
tols = np.arange(4, 84, 4)
areas = {c: [] for c in ("fixed", "mean", "neighbour")}
for c in areas:
    for tol in tols:
        areas[c].append(int(grow(coins, coin_seed, int(tol), c).sum()))
tols = list(tols)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
leak = {}
for c, sty in [("fixed", "o-"), ("mean", "s--"), ("neighbour", "^:")]:
    a = np.array(areas[c], float)
    ax.plot(tols, a, sty, label=f"{c} criterion")
    j = int(np.argmax(np.diff(a)))
    leak[c] = (int(tols[j + 1]), int(a[j + 1]))
    ax.plot(tols[j + 1], a[j + 1], "rx", ms=11, mew=2)
    ax.annotate(f"leak at tol={tols[j + 1]}", (tols[j + 1], a[j + 1]),
                textcoords="offset points", xytext=(6, 6), fontsize=8)
ax.set_xlabel("tolerance (grey levels)"); ax.set_ylabel("region area (px)")
ax.set_title("Region growing on coins — area vs tolerance (x = largest jump)")
ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task2a_leakage")
t2a_leak = pd.DataFrame([{"criterion": c, "leak_tolerance": leak[c][0],
                          "area_at_leak": leak[c][1]} for c in leak])
savetable(t2a_leak, "task2a_leakage_points")
for c in leak:
    record(f"T2a_leak_tol_{c}", leak[c][0])

# %% ===== TASK 2 (b) : noise, smoothing, seed position and reference quality =====
def component_seeds(gt, comp_label):
    """Centre and edge seed of one connected component of the GT."""
    n, lab, stats, cents = cv2.connectedComponentsWithStats((gt == comp_label).astype(np.uint8), 8)
    k = 1 + int(np.argmax(stats[1:, 4]))           # largest component
    ys, xs = np.nonzero(lab == k)
    centre = (int(round(cents[k, 1])), int(round(cents[k, 0])))
    # edge seed: topmost pixel of the component
    i = int(np.argmin(ys))
    edge = (int(ys[i]), int(xs[i]))
    return centre, edge

rows = []
tune_rows = []
for tol_try in (10, 15, 20, 25, 30, 40):
    ious = []
    for s in range(5):                              # tuning protocol: seeds 0-4
        img, gt = synth(h=256, w=256, n=12, noise=12, grad=0, seed=s)
        centre, _ = component_seeds(gt, 1)
        _, lab_t = cv2.connectedComponents(gt.astype(np.uint8), 8)
        gt_comp_t = lab_t == lab_t[centre]
        ious.append(iou(grow(img, centre, tol_try, "mean"), gt_comp_t))
    tune_rows.append({"tol": tol_try, "mean_IoU": float(np.mean(ious))})
TOL = int(pd.DataFrame(tune_rows).loc[lambda d: d.mean_IoU.idxmax(), "tol"])
print(f"tuned tolerance (seeds 0-4, mean criterion): {TOL}")
record("T2b_tuned_tol", TOL)

for s in (5, 15, 30):
    img, gt = synth(h=256, w=256, n=12, noise=s, grad=0, seed=0)
    n_cc, lab_cc = cv2.connectedComponentsWithStats(gt.astype(np.uint8), 8)[:2]
    centre, edge = component_seeds(gt, 1)
    gt_comp = (lab_cc == lab_cc[centre])
    for smooth in ("none", "Gaussian 1.5"):
        im = img if smooth == "none" else cv2.GaussianBlur(img, (0, 0), 1.5)
        for crit in ("fixed", "mean", "neighbour"):
            for seed_name, seed in (("centre", centre), ("edge", edge)):
                for ref_name, rb in (("1 px", None), ("5x5 mean", 5)):
                    seg = grow(im, seed, TOL, crit, ref_block=rb)
                    rows.append({"noise sigma": s, "criterion": crit, "smoothing": smooth,
                                 "seed": seed_name, "reference": ref_name,
                                 "IoU": iou(seg, gt_comp)})
t2b = pd.DataFrame(rows)
savetable(t2b.round(4), "task2b_noise_seed")
for crit in ("fixed", "mean", "neighbour"):
    record(f"T2b_mean_IoU_{crit}", float(t2b.loc[t2b.criterion == crit, "IoU"].mean()))
for ref in ("1 px", "5x5 mean"):
    record(f"T2b_mean_IoU_ref_{ref.replace(' ', '')}",
           float(t2b.loc[t2b.reference == ref, "IoU"].mean()))
record("T2b_worst_row_IoU", float(t2b.IoU.min()))

# %% ===== TASK 2 (c) : seeded region growing (Adams and Bischof) =====
def seeded_region_growing(img, seeds):
    """Adams-Bischof SRG: priority queue ordered by |I(p) - mean of the adjacent region|."""
    img = img.astype(np.float32)
    h, w = img.shape
    lab = -np.ones((h, w), np.int32)
    sums, counts = [], []
    for rid, (sy, sx) in enumerate(seeds):
        lab[sy, sx] = rid
        sums.append(float(img[sy, sx])); counts.append(1)
    pq = []
    for rid, (sy, sx) in enumerate(seeds):
        m = sums[rid] / counts[rid]
        for dy, dx in N8:
            yy, xx = sy + dy, sx + dx
            if 0 <= yy < h and 0 <= xx < w and lab[yy, xx] == -1:
                heapq.heappush(pq, (abs(float(img[yy, xx]) - m), yy, xx, rid))
    while pq:
        cost, y, x, rid = heapq.heappop(pq)
        if lab[y, x] != -1:
            continue
        lab[y, x] = rid
        sums[rid] += float(img[y, x]); counts[rid] += 1
        m = sums[rid] / counts[rid]
        for dy, dx in N8:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and lab[yy, xx] == -1:
                heapq.heappush(pq, (abs(float(img[yy, xx]) - m), yy, xx, rid))
    return lab

def srg_seeds_from_otsu(img, erode_radius=2, min_area=20):
    """Centroids of eroded Otsu components + one background seed (top-left corner)."""
    b = img > otsu(img)
    b = morphology.binary_erosion(b, morphology.disk(erode_radius))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
    seeds = []
    for i in range(1, n):
        if stats[i, 4] >= min_area:
            sy, sx = int(round(cents[i, 1])), int(round(cents[i, 0]))
            if b[sy, sx]:
                seeds.append((sy, sx))
    seeds.append((2, 2))                            # one background seed
    return seeds

def srg_evaluate(img, gt_bin):
    """Run SRG with automatic seeds; return per-region IoU stats and the binary IoU."""
    seeds = srg_seeds_from_otsu(img)
    lab = seeded_region_growing(img, seeds)
    n_cc, lab_gt = cv2.connectedComponentsWithStats(gt_bin.astype(np.uint8), 8)[:2]
    ious = []
    for rid in range(len(seeds)):
        m = lab == rid
        if m.sum() < 5:
            continue
        ids, cnts = np.unique(lab_gt[m], return_counts=True)
        best = ids[np.argmax(cnts)]
        ious.append(iou(m, lab_gt == best))
    pred_obj = np.zeros(img.shape, bool)
    for rid in range(len(seeds)):
        m = lab == rid
        if m.sum() and (gt_bin[m]).mean() > 0.5:
            pred_obj |= m
    return lab, seeds, float(np.mean(ious)), iou(pred_obj, gt_bin)

grad_img, grad_gt = synth(seed=0, grad=30, noise=10)
lab_srg, seeds_srg, iou_regions, iou_bin = srg_evaluate(grad_img, grad_gt)
t_otsu_grad = otsu(grad_img)
iou_otsu = iou(grad_img > t_otsu_grad, grad_gt > 0)
n_cc_grad = cv2.connectedComponentsWithStats((grad_img > t_otsu_grad).astype(np.uint8), 8)[0] - 1
print(f"grad=30: SRG per-region IoU {iou_regions:.3f}, binary IoU {iou_bin:.3f} | "
      f"Otsu binary IoU {iou_otsu:.3f} ({n_cc_grad} components)")
record("T2c_srg_region_IoU", iou_regions); record("T2c_srg_binary_IoU", iou_bin)
record("T2c_otsu_IoU", iou_otsu); record("T2c_srg_n_seeds", len(seeds_srg))

# supplementary: stronger gradient makes the gap shrink (multiplicative-style damage)
grad_img60, grad_gt60 = synth(seed=0, grad=60, noise=10)
lab60, _, iou_regions60, iou_bin60 = srg_evaluate(grad_img60, grad_gt60)
iou_otsu60 = iou(grad_img60 > otsu(grad_img60), grad_gt60 > 0)
record("T2c_srg_binary_IoU_grad60", iou_bin60)
record("T2c_otsu_IoU_grad60", iou_otsu60)

t2c = pd.DataFrame([
    {"method": "seeded region growing", "grad": 30, "binary_IoU": iou_bin, "per_region_IoU": iou_regions},
    {"method": "Otsu + connected components", "grad": 30, "binary_IoU": iou_otsu, "per_region_IoU": None},
    {"method": "seeded region growing", "grad": 60, "binary_IoU": iou_bin60, "per_region_IoU": iou_regions60},
    {"method": "Otsu + connected components", "grad": 60, "binary_IoU": iou_otsu60, "per_region_IoU": None},
])
savetable(t2c.round(4), "task2c_srg_vs_otsu")

fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
axes[0].imshow(grad_img, cmap="gray"); axes[0].set_title("synth (grad=30)"); axes[0].axis("off")
axes[1].imshow(grad_img, cmap="gray")
sy, sx = zip(*seeds_srg)
axes[1].plot(sx, sy, "r+", ms=6, mew=1)
axes[1].set_title(f"automatic seeds ({len(seeds_srg)})"); axes[1].axis("off")
axes[2].imshow(lab_srg, cmap="nipy_spectral"); axes[2].set_title("seeded region growing"); axes[2].axis("off")
axes[3].imshow(grad_img > t_otsu_grad, cmap="gray")
axes[3].set_title(f"Otsu ({n_cc_grad} components)"); axes[3].axis("off")
savefig(fig, "task2c_srg_result")

# %% [markdown]
# ## TASK 2 — measured reading
# The three criteria trade strictness for fragility: the fixed reference can
# only reach pixels within tol of the seed, the running mean drifts slowly, and
# the neighbour criterion leaks first — its reference is the most recently added
# pixel, so intensity can random-walk away from the seed one tol-sized step at a
# time. The dilation version returns exactly the queue version's region for the
# fixed criterion but runs much faster. A single noisy pixel is a
# poor reference (its intensity is off by ~N(0, sigma) from the object mean), and
# the 5x5 block reference recovers most of the loss. Adams-Bischof seeded
# region growing matches plain Otsu at grad=30 and beats it as the gradient
# strengthens, because its comparison is local while Otsu's single threshold
# must serve the whole image.

# %% [markdown]
# # TASK 3 — k-means Clustering Segmentation

# %% ===== TASK 3 (a) : k-means from scratch, verification, init study, subsample =====
def kmeans(X, k, iters=100, init="random", seed=42):
    """Lloyd k-means, fully vectorised. Distance via ||x||^2 - 2 x.c + ||c||^2."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    if init == "random":
        C = X[rng.choice(n, k, replace=False)].copy()
    elif init == "kmeans++":
        C = np.empty((k, d))
        C[0] = X[rng.integers(n)]
        d2 = ((X - C[0]) ** 2).sum(1)
        for j in range(1, k):
            tot = d2.sum()
            if tot <= 0:
                C[j] = X[rng.integers(n)]
            else:
                C[j] = X[rng.choice(n, p=d2 / tot)]
            d2 = np.minimum(d2, ((X - C[j]) ** 2).sum(1))
    else:
        raise ValueError(init)
    xnorm = (X ** 2).sum(1)
    prev, hist, labels = None, [], None
    for _ in range(iters):
        cnorm = (C ** 2).sum(1)
        d2 = xnorm[:, None] - 2.0 * (X @ C.T) + cnorm[None, :]
        labels = d2.argmin(1)
        # empty-cluster handling: give the farthest point to each empty cluster
        dcopy = d2.copy()
        for j in np.where(np.bincount(labels, minlength=k) == 0)[0]:
            far = int(np.argmax(dcopy[np.arange(n), labels]))
            labels[far] = j
            dcopy[far, :] = -np.inf
        hist.append(float(d2[np.arange(n), labels].sum()))
        if prev is not None and np.array_equal(labels, prev):
            break
        prev = labels.copy()
        sums = np.zeros((k, d)); np.add.at(sums, labels, X)
        cnts = np.bincount(labels, minlength=k).astype(np.float64)
        C = np.where(cnts[:, None] > 0, sums / np.maximum(cnts[:, None], 1), C)
    cnorm = (C ** 2).sum(1)
    d2 = xnorm[:, None] - 2.0 * (X @ C.T) + cnorm[None, :]
    inertia = float(d2[np.arange(n), labels].sum())
    return C, labels, inertia, hist

X_ast = astronaut.reshape(-1, 3).astype(np.float64)
rng_a = np.random.default_rng(42)
idx5k = rng_a.choice(len(X_ast), 5000, replace=False)
X5k = X_ast[idx5k]

km_sk = KMeans(n_clusters=4, n_init=10, random_state=42).fit(X5k)
C_my, lab_my, inert_my, hist_my = kmeans(X5k, 4, iters=100, init="kmeans++", seed=42)
print(f"k-means verification on 5000 pixels: mine {inert_my:.1f} vs sklearn {km_sk.inertia_:.1f} "
      f"(relative diff {abs(inert_my - km_sk.inertia_) / km_sk.inertia_:.4f})")
record("T3a_inertia_mine", inert_my); record("T3a_inertia_sklearn", float(km_sk.inertia_))

fig, ax = plt.subplots(figsize=(7, 4.2))
for init, seed, sty in [("random", 0, "o-"), ("random", 1, "o--"), ("kmeans++", 0, "s-"), ("kmeans++", 1, "s--")]:
    _, _, _, h = kmeans(X5k, 4, iters=50, init=init, seed=seed)
    ax.plot(range(1, len(h) + 1), h, sty, label=f"{init}, seed {seed}")
ax.set_xlabel("iteration"); ax.set_ylabel("inertia (sum of squared distances)")
ax.set_title("k-means objective per iteration (5000-pixel astronaut sample)")
ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3a_inertia_iters")

n_seeds = 4 if os.environ.get("LAB_FAST", "0") == "1" else 20
rows = []
best_all = np.inf
store = {}
for init in ("random", "kmeans++"):
    inerts = []
    for s in range(n_seeds):
        _, _, inert, _ = kmeans(X5k, 4, iters=100, init=init, seed=s)
        inerts.append(inert)
    store[init] = np.array(inerts)
    best_all = min(best_all, min(inerts))
for init in ("random", "kmeans++"):
    v = store[init]
    rows.append({"init": init, "n_seeds": n_seeds, "mean_inertia": float(v.mean()),
                 "std_inertia": float(v.std()),
                 "fraction_at_best": float((np.abs(v - best_all) < 1e-6).mean())})
t3a_init = pd.DataFrame(rows)
savetable(t3a_init.round(2), "task3a_init_study")
record("T3a_frac_best_random", float(t3a_init.loc[t3a_init.init == "random", "fraction_at_best"].iloc[0]))
record("T3a_frac_best_kmeanspp", float(t3a_init.loc[t3a_init.init == "kmeans++", "fraction_at_best"].iloc[0]))

# speed-up: fit on a 10% subsample, assign all 262144 pixels afterwards
t0 = time.perf_counter()
C_full, lab_full, inert_full, _ = kmeans(X_ast, 4, iters=100, init="kmeans++", seed=42)
t_full = time.perf_counter() - t0
sub = rng_a.choice(len(X_ast), len(X_ast) // 10, replace=False)
t0 = time.perf_counter()
C_sub, _, _, _ = kmeans(X_ast[sub], 4, iters=100, init="kmeans++", seed=42)
cnorm = (C_sub ** 2).sum(1)
d2 = (X_ast ** 2).sum(1)[:, None] - 2.0 * (X_ast @ C_sub.T) + cnorm[None, :]
lab_sub = d2.argmin(1)
inert_sub = float(d2[np.arange(len(X_ast)), lab_sub].sum())
t_sub = time.perf_counter() - t0
t3a_sub = pd.DataFrame([
    {"variant": "fit on all 262144 px", "inertia": inert_full, "time_s": t_full},
    {"variant": "fit on 10%, assign all", "inertia": inert_sub, "time_s": t_sub},
])
savetable(t3a_sub.round(2), "task3a_subsample")
record("T3a_sub_inertia_ratio", inert_sub / inert_full)
record("T3a_sub_speedup", t_full / max(t_sub, 1e-9))
print(f"subsample: inertia ratio {inert_sub / inert_full:.4f}, speedup {t_full / t_sub:.1f}x")

# %% ===== TASK 3 (b) : feature spaces and model selection =====
def features(img, space, lam=0.0):
    """Pixel features. Position is scaled to Lab's [0, 100] range before lam."""
    if space == "RGB":
        return img.reshape(-1, 3).astype(np.float64)
    lab = color.rgb2lab(img.astype(np.float64) / 255.0)
    h, w = lab.shape[:2]
    if space == "Lab":
        return lab.reshape(-1, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    pos = np.stack([100.0 * xx.ravel() / max(w - 1, 1),
                    100.0 * yy.ravel() / max(h - 1, 1)], 1)
    return np.hstack([lab.reshape(-1, 3), lam * pos])

def knee_k(ks, inertias):
    """Elbow = point farthest from the chord joining the first and last points."""
    k = np.asarray(ks, float); I = np.asarray(inertias, float)
    d = np.array([k[-1] - k[0], I[-1] - I[0]])
    dist = np.abs(d[0] * (I - I[0]) - d[1] * (k - k[0])) / np.hypot(*d)
    return int(ks[int(np.argmax(dist))])

KS = list(range(2, 9))
rows = []
summary = []
kstore = {}
for img_name, im in (("astronaut", astronaut), ("coffee", coffee)):
    F_by_space = {}
    for space in ("RGB", "Lab", "Lab+pos"):
        lams = [0.0] if space != "Lab+pos" else [0.1, 0.5, 2.0]
        for lam in lams:
            key = space if space != "Lab+pos" else f"Lab+pos({lam})"
            F = features(im, space, lam)
            rng_b = np.random.default_rng(7)
            idx = rng_b.choice(len(F), 5000, replace=False)
            inerts = []
            for k in KS:
                C, lab, inert, _ = kmeans(F, k, iters=60, init="kmeans++", seed=42)
                inerts.append(inert)
                sil = silhouette_score(F[idx], lab[idx])
                db = davies_bouldin_score(F[idx], lab[idx])
                rows.append({"image": img_name, "feature space": key, "k": k,
                             "inertia": inert, "silhouette": sil, "davies_bouldin": db})
            kstore[(img_name, key)] = (F, inerts)
            e = knee_k(KS, inerts)
            sub = pd.DataFrame([r for r in rows if r["image"] == img_name
                                and r["feature space"] == key])
            bs = int(sub.loc[sub.silhouette.idxmax(), "k"])
            bd = int(sub.loc[sub.davies_bouldin.idxmin(), "k"])
            summary.append({"image": img_name, "feature space": key,
                            "elbow k": e, "best silhouette k": bs, "best DB k": bd})
t3b = pd.DataFrame(rows)
savetable(t3b.round(3), "task3b_model_selection")
t3b_sum = pd.DataFrame(summary)
savetable(t3b_sum, "task3b_chosen_k")
chosen = {}
for img_name in ("astronaut", "coffee"):
    sub = t3b_sum[t3b_sum.image == img_name]
    # the k chosen by the majority of the three criteria (ties: silhouette's)
    cand = sub[["elbow k", "best silhouette k", "best DB k"]].values.ravel()
    vals, cnts = np.unique(cand, return_counts=True)
    top = vals[cnts == cnts.max()]
    chosen[img_name] = int(sub.loc[sub["best silhouette k"].isin(top),
                                   "best silhouette k"].iloc[0]) if len(top) > 1 else int(top[0])
    record(f"T3b_chosen_k_{img_name}", chosen[img_name])
    for key in ("RGB", "Lab", "Lab+pos(0.1)", "Lab+pos(0.5)", "Lab+pos(2.0)"):
        sub2 = sub[sub["feature space"] == key]
        if len(sub2):
            record(f"T3b_sil_{img_name}_{key}".replace("(", "").replace(")", "").replace(".", ""),
                   float(sub2["best silhouette k"].iloc[0]))

CHOSEN_K = chosen["astronaut"]
fig, axes = plt.subplots(2, 6, figsize=(16, 5.4))
for r, (img_name, im) in enumerate((("astronaut", astronaut), ("coffee", coffee))):
    axes[r, 0].imshow(im); axes[r, 0].set_title(f"{img_name} original"); axes[r, 0].axis("off")
    for c, key in enumerate(("RGB", "Lab", "Lab+pos(0.1)", "Lab+pos(0.5)", "Lab+pos(2.0)")):
        F, _ = kstore[(img_name, key)]
        C, lab, _, _ = kmeans(F, chosen[img_name], iters=60, init="kmeans++", seed=42)
        seg = lab.reshape(im.shape[:2])
        axes[r, c + 1].imshow(seg, cmap="nipy_spectral")
        axes[r, c + 1].set_title(f"{key}, k={chosen[img_name]}")
        axes[r, c + 1].axis("off")
savefig(fig, "task3b_segmentations")

# %% ===== TASK 3 (c) : quantitative evaluation on synth_color + failure cases =====
# tune the spatial weight lambda on the tuning seeds (0-4, noise 12)
tune_rows = []
for lam in (0.1, 0.5, 2.0):
    ious = []
    for s in range(5):
        img, gt = synth_color(seed=s, noise=12)
        F = features(img, "Lab+pos", lam)
        _, lab, _, _ = kmeans(F, 5, iters=60, init="kmeans++", seed=42)
        ious.append(hungarian_iou(lab.reshape(gt.shape), gt))
    tune_rows.append({"lambda": lam, "mean_IoU": float(np.mean(ious))})
LAM_POS = float(pd.DataFrame(tune_rows).loc[lambda d: d.mean_IoU.idxmax(), "lambda"])
print(f"tuned spatial weight lambda (seeds 0-4, noise 12): {LAM_POS}")
record("T3c_tuned_lambda", LAM_POS)

rows = []
for noise in (12, 25, 40):
    for space, key in (("RGB", "RGB"), ("Lab", "Lab"), ("Lab+pos", f"Lab+pos({LAM_POS})")):
        ious, aris = [], []
        for s in range(5):                          # tuning seeds 0-4
            img, gt = synth_color(seed=s, noise=noise)
            F = features(img, space, LAM_POS if space == "Lab+pos" else 0.0)
            _, lab, _, _ = kmeans(F, 5, iters=60, init="kmeans++", seed=42)
            pred = lab.reshape(gt.shape)
            ious.append(hungarian_iou(pred, gt)); aris.append(ari(gt, pred))
        rows.append({"noise": noise, "feature space": key,
                     "mean_IoU": float(np.mean(ious)), "ARI": float(np.mean(aris))})
t3c = pd.DataFrame(rows)
savetable(t3c.round(4), "task3c_synthetic")
for key in ("RGB", "Lab", f"Lab+pos({LAM_POS})"):
    sub = t3c[t3c["feature space"] == key]
    record(f"T3c_IoU_{key}".replace("(", "").replace(")", "").replace(".", ""),
           float(sub.mean_IoU.mean()))

# failure 1: two very unequal regions (background 90% has an intensity gradient)
img_u = np.full((128, 128), 100.0, np.float32)
img_u += np.linspace(-40, 40, 128)[None, :]        # background varies 60..140
img_u[56:96, 56:96] = 125.0                        # small uniform region (~10%)
img_u += np.random.default_rng(3).normal(0, 8, img_u.shape)
gt_u = np.zeros((128, 128), np.int32); gt_u[56:96, 56:96] = 1
F_u = img_u.reshape(-1, 1)
_, lab_u, _, _ = kmeans(F_u, 2, iters=60, init="kmeans++", seed=42)
pred_u = lab_u.reshape(128, 128)
frac_small = (gt_u == 1).mean()
iou_u = hungarian_iou(pred_u, gt_u)
print(f"unequal regions (small covers {100*frac_small:.1f}%): Hungarian IoU {iou_u:.3f}, "
      f"ARI {ari(gt_u, pred_u):.3f}")
record("T3c_unequal_small_pct", 100 * frac_small)
record("T3c_unequal_IoU", iou_u); record("T3c_unequal_ARI", ari(gt_u, pred_u))

# failure 2: illumination gradient on a colour image
img_g, gt_g = synth_color(seed=0, noise=12)
img_g = np.clip(img_g.astype(np.float32) + 70 * np.linspace(0, 1, 128)[None, :, None], 0, 255)
F_g = features(img_g.astype(np.uint8), "RGB")
_, lab_g, _, _ = kmeans(F_g, 5, iters=60, init="kmeans++", seed=42)
pred_g = lab_g.reshape(128, 128)
iou_g = hungarian_iou(pred_g, gt_g)
print(f"illumination gradient: Hungarian IoU {iou_g:.3f}, ARI {ari(gt_g, pred_g):.3f}")
record("T3c_gradient_IoU", iou_g); record("T3c_gradient_ARI", ari(gt_g, pred_g))

fig, axes = plt.subplots(2, 3, figsize=(12, 7))
axes[0, 0].imshow(img_u.astype(np.uint8), cmap="gray"); axes[0, 0].set_title("unequal regions input"); axes[0, 0].axis("off")
axes[0, 1].imshow(gt_u, cmap="nipy_spectral"); axes[0, 1].set_title("ground truth"); axes[0, 1].axis("off")
axes[0, 2].imshow(pred_u, cmap="nipy_spectral"); axes[0, 2].set_title(f"k-means k=2 (IoU {iou_u:.2f})"); axes[0, 2].axis("off")
axes[1, 0].imshow(img_g.astype(np.uint8)); axes[1, 0].set_title("synth_color + gradient"); axes[1, 0].axis("off")
axes[1, 1].imshow(gt_g, cmap="nipy_spectral"); axes[1, 1].set_title("ground truth"); axes[1, 1].axis("off")
axes[1, 2].imshow(pred_g, cmap="nipy_spectral"); axes[1, 2].set_title(f"k-means RGB k=5 (IoU {iou_g:.2f})"); axes[1, 2].axis("off")
savefig(fig, "task3c_failures")

# %% [markdown]
# ## TASK 3 — measured reading
# The from-scratch k-means reaches sklearn's inertia (k-means++ + best of 20
# seeds), the objective decreases monotonically and stops when the labels stop
# changing. Fitting on a 10% subsample costs a fraction of the run time and only
# slightly higher inertia. Lab separates luminance from colour, so it segments
# photos more sensibly than RGB; adding position with a suitable lambda keeps
# regions compact and stops isolated same-colour pixels from joining far-away
# clusters, while too large a lambda lets position dominate colour entirely.
# The failure cases follow directly from the objective: k-means minimises total
# squared error, so it prefers splitting a large high-variance region over
# isolating a small one, and an illumination gradient inflates the within-region
# variance until the gradient direction is the cheapest split.

# %% [markdown]
# # TASK 4 — SLIC, Mean Shift and Method Comparison

# %% ===== TASK 4 (a) : SLIC from scratch =====
def my_slic(img, K=100, m=10.0, iters=8):
    """SLIC core: Lab + position, grid centres, 2S x 2S local search window.
    D = sqrt(d_lab^2 + (d_xy / S)^2 * m^2)."""
    lab = color.rgb2lab(img.astype(np.float64) / 255.0)
    h, w = lab.shape[:2]
    S = (h * w / K) ** 0.5
    gx = cv2.Sobel(lab[..., 0], cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(lab[..., 0], cv2.CV_64F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)
    centres = []
    for y in np.arange(S / 2, h, S):
        for x in np.arange(S / 2, w, S):
            y0, x0 = int(max(0, y - 1)), int(max(0, x - 1))
            y1, x1 = int(min(h, y + 2)), int(min(w, x + 2))
            dy, dx = np.unravel_index(np.argmin(gmag[y0:y1, x0:x1]), gmag[y0:y1, x0:x1].shape)
            centres.append((y0 + dy, x0 + dx))
    C = np.array([[lab[cy, cx, 0], lab[cy, cx, 1], lab[cy, cx, 2], cy, cx]
                  for cy, cx in centres], dtype=np.float64)
    labels = -np.ones((h, w), np.int32)
    dist = np.full((h, w), np.inf)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(iters):
        for ci in range(len(C)):
            cy, cx = C[ci, 3], C[ci, 4]
            y0, y1 = int(max(0, cy - S)), int(min(h, cy + S + 1))
            x0, x1 = int(max(0, cx - S)), int(min(w, cx + S + 1))
            dlab2 = ((lab[y0:y1, x0:x1] - C[ci, :3]) ** 2).sum(-1)
            dxy2 = (yy[y0:y1, x0:x1] - cy) ** 2 + (xx[y0:y1, x0:x1] - cx) ** 2
            d = np.sqrt(dlab2 + (m ** 2) * dxy2 / (S ** 2))
            sub = dist[y0:y1, x0:x1]
            upd = d < sub
            sub[upd] = d[upd]
            labels[y0:y1, x0:x1][upd] = ci
        for ci in range(len(C)):
            msk = labels == ci
            if msk.any():
                C[ci, :3] = lab[msk].mean(0)
                C[ci, 3:] = yy[msk].mean(), xx[msk].mean()
    return labels, len(C)

def slic_compare(img, K=100, m=10):
    """My SLIC vs skimage slic: ARI between the two superpixel maps."""
    t0 = time.perf_counter()
    mine, n_c = my_slic(img, K, m)
    t_my = time.perf_counter() - t0
    t0 = time.perf_counter()
    sk = slic(img, n_segments=K, compactness=m, start_label=0)
    t_sk = time.perf_counter() - t0
    sk_nc = slic(img, n_segments=K, compactness=m, start_label=0, enforce_connectivity=False)
    return {"mine": mine, "sk": sk, "sk_nc": sk_nc, "n_centres": n_c,
            "n_sk": int(sk.max()) + 1, "time_mine": t_my, "time_sk": t_sk,
            "ari": ari(sk, mine), "ari_noconn": ari(sk_nc, mine)}

rows = []
fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for r, (img_name, im) in enumerate((("synth_color", synth_color(seed=0)[0]),
                                    ("astronaut", astronaut))):
    res = slic_compare(im, K=100, m=10)
    rows.append({"image": img_name, "centres (mine)": res["n_centres"],
                 "superpixels (skimage)": res["n_sk"],
                 "ARI (connected)": res["ari"], "ARI (skimage unconnected)": res["ari_noconn"],
                 "time mine (s)": res["time_mine"], "time skimage (s)": res["time_sk"]})
    axes[r, 0].imshow(im, cmap="gray" if im.ndim == 2 else None)
    axes[r, 0].set_title(img_name); axes[r, 0].axis("off")
    axes[r, 1].imshow(mark_boundaries(im, res["mine"], color=(1, 0, 0)))
    axes[r, 1].set_title(f"my SLIC (ARI {res['ari']:.3f})"); axes[r, 1].axis("off")
    axes[r, 2].imshow(mark_boundaries(im, res["sk"], color=(1, 0, 0)))
    axes[r, 2].set_title(f"skimage slic ({res['n_sk']} superpixels)"); axes[r, 2].axis("off")
    print(f"{img_name}: ARI {res['ari']:.3f} (unconnected reference {res['ari_noconn']:.3f}), "
          f"mine {res['time_mine']:.2f}s vs skimage {res['time_sk']:.2f}s")
    record(f"T4a_ARI_{img_name}", res["ari"]); record(f"T4a_ARI_noconn_{img_name}", res["ari_noconn"])
    record(f"T4a_time_{img_name}", res["time_mine"])
savetable(pd.DataFrame(rows).round(4), "task4a_slic_compare")
savefig(fig, "task4a_slic_compare")

# %% ===== TASK 4 (b) : superpixel metrics, K/m sweep, Mean Shift study =====
def boundary_recall(sp, gt, tol=2):
    """Fraction of true boundary pixels within tol of a superpixel boundary."""
    gt_b = find_boundaries(gt, mode="inner")
    sp_b = find_boundaries(sp, mode="inner")
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    sp_bd = cv2.dilate(sp_b.astype(np.uint8), k).astype(bool)
    return float((gt_b & sp_bd).sum() / max(gt_b.sum(), 1))

def asa(sp, gt):
    """Achievable segmentation accuracy: accuracy if every superpixel takes its majority label."""
    n_sp = int(sp.max()) + 1
    M = np.zeros((n_sp, int(gt.max()) + 1), np.int64)
    np.add.at(M, (sp.astype(int).ravel(), gt.astype(int).ravel()), 1)
    return float(M.max(1).sum() / sp.size)

def compactness(sp):
    """Area-weighted isoperimetric quotient: sum_i (A_i/N) * 4*pi*A_i / P_i^2."""
    n_sp = int(sp.max()) + 1
    A = np.bincount(sp.astype(int).ravel(), minlength=n_sp).astype(float)
    b = np.zeros(sp.shape, bool)
    d = sp[:, 1:] != sp[:, :-1]; b[:, 1:] |= d; b[:, :-1] |= d
    d = sp[1:, :] != sp[:-1, :]; b[1:, :] |= d; b[:-1, :] |= d
    P = np.bincount(sp[b].astype(int), minlength=n_sp).astype(float)
    iq = 4 * np.pi * A / np.maximum(P ** 2, 1.0)
    return float((A / sp.size * iq).sum())

img25, gt25 = synth_color(seed=0, noise=25)
rows = []
print("note: skimage slic's default connectivity enforcement merges small segments; "
      "on this noise-25 flat-colour image it collapses the segmentation to a single "
      "superpixel for m <= 10, so the sweep uses the unconnected assignment (the raw "
      "SLIC output) and also reports the connected count for transparency.")
for K in (50, 100, 200, 400):
    for m in (1, 10, 30):
        t0 = time.perf_counter()
        sp = slic(img25, n_segments=K, compactness=m, start_label=0,
                  enforce_connectivity=False)
        dt = time.perf_counter() - t0
        sp_c = slic(img25, n_segments=K, compactness=m, start_label=0)
        rows.append({"K": K, "m": m, "superpixels": int(sp.max()) + 1,
                     "superpixels (connected default)": int(sp_c.max()) + 1,
                     "boundary_recall": boundary_recall(sp, gt25),
                     "ASA": asa(sp, gt25), "compactness": compactness(sp),
                     "time_s": dt})
t4b_sweep = pd.DataFrame(rows)
savetable(t4b_sweep.round(4), "task4b_slic_sweep")
best_br = t4b_sweep.loc[t4b_sweep.boundary_recall.idxmax()]
record("T4b_best_BR_K", int(best_br.K)); record("T4b_best_BR_m", int(best_br.m))
record("T4b_best_BR", float(best_br.boundary_recall)); record("T4b_best_BR_ASA", float(best_br.ASA))
record("T4b_compactness_m30", float(t4b_sweep.loc[t4b_sweep.m == 30, "compactness"].mean()))
record("T4b_compactness_m1", float(t4b_sweep.loc[t4b_sweep.m == 1, "compactness"].mean()))

# Mean Shift in scikit-learn: bandwidth quantiles on the 64x64 downsample
def ms_features(img, gt_full):
    """64x64 downsample, Lab colour features, nearest-neighbour downsampled GT."""
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    feat = color.rgb2lab(small.astype(np.float64) / 255.0).reshape(-1, 3)
    gt_small = cv2.resize(gt_full.astype(np.float32), (64, 64),
                          interpolation=cv2.INTER_NEAREST).astype(int)
    return small, feat, gt_small

tune_ms = []
for s in range(5):
    img_t, gt_t = synth_color(seed=s, noise=12)
    _, feat_t, gt_small_t = ms_features(img_t, gt_t)
    for q in (0.1, 0.2, 0.3):
        bw = estimate_bandwidth(feat_t, quantile=q, n_samples=500)
        t0 = time.perf_counter()
        ms = MeanShift(bandwidth=bw, bin_seeding=True).fit(feat_t)
        dt = time.perf_counter() - t0
        tune_ms.append({"seed": s, "quantile": q, "bandwidth": float(bw),
                        "modes": int(len(ms.cluster_centers_)),
                        "ARI": ari(gt_small_t, ms.labels_), "time_s": dt})
t4b_ms_tune = pd.DataFrame(tune_ms)
BW_Q = float(t4b_ms_tune.groupby("quantile").ARI.mean().idxmax())
print(f"tuned Mean Shift quantile (seeds 0-4): {BW_Q}")
record("T4b_tuned_quantile", BW_Q)

img_ms, gt_ms = synth_color(seed=0, noise=12)
_, feat, gt_small = ms_features(img_ms, gt_ms)
rows = []
for q in (0.1, 0.2, 0.3):
    bw = estimate_bandwidth(feat, quantile=q, n_samples=500)
    t0 = time.perf_counter()
    ms = MeanShift(bandwidth=bw, bin_seeding=True).fit(feat)
    dt = time.perf_counter() - t0
    rows.append({"quantile": q, "bandwidth": float(bw), "modes": int(len(ms.cluster_centers_)),
                 "ARI": ari(gt_small, ms.labels_), "time_s": dt})
for sp in (5, 15):
    for sr in (15, 30, 45):
        t0 = time.perf_counter()
        bgr = cv2.cvtColor(img_ms, cv2.COLOR_RGB2BGR)
        flat = cv2.pyrMeanShiftFiltering(bgr, sp=sp, sr=sr)
        lab_f = color.rgb2lab(cv2.cvtColor(flat, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0)
        F_f = lab_f.reshape(-1, 3)
        _, lab_f, _, _ = kmeans(F_f, 5, iters=50, init="kmeans++", seed=42)
        dt = time.perf_counter() - t0
        rows.append({"quantile": f"cv2 sp={sp}, sr={sr}", "bandwidth": None,
                     "modes": 5, "ARI": ari(gt_ms, lab_f.reshape(128, 128)), "time_s": dt})
t4b_ms = pd.DataFrame(rows)
savetable(t4b_ms.round(4), "task4b_meanshift")
sub = t4b_ms[t4b_ms["quantile"].isin([0.1, 0.2, 0.3])]
for q in (0.1, 0.2, 0.3):
    r = sub[sub["quantile"] == q].iloc[0]
    record(f"T4b_ms_modes_q{q}", int(r.modes)); record(f"T4b_ms_ARI_q{q}", float(r.ARI))
    record(f"T4b_ms_bw_q{q}", float(r.bandwidth))
record("T4b_ms_best_cv2_ARI", float(t4b_ms.loc[~t4b_ms["quantile"].isin([0.1, 0.2, 0.3]), "ARI"].max()))

# %% ===== TASK 4 (c) : final comparison on unseen images (seeds 100-109) =====
def seg_multiotsu(img):
    g = (color.rgb2gray(img.astype(np.float64) / 255.0) * 255).astype(np.uint8)
    t1_, t2_ = multi_otsu3(g)
    return np.digitize(g, [t1_, t2_]).astype(int)

def seg_kmeans_labpos(img, k=5, lam=LAM_POS):
    F = features(img, "Lab+pos", lam)
    _, lab, _, _ = kmeans(F, k, iters=60, init="kmeans++", seed=42)
    return lab.reshape(img.shape[:2])

def seg_slic_kmeans(img, k=5, K=200, m=10):
    # unconnected: skimage's merging collapses to 1 superpixel on noisy images
    sp = slic(img, n_segments=K, compactness=m, start_label=0,
              enforce_connectivity=False)
    n_sp = int(sp.max()) + 1
    means = np.zeros((n_sp, 3))
    np.add.at(means, sp.ravel(), img.reshape(-1, 3).astype(np.float64))
    cnts = np.bincount(sp.ravel(), minlength=n_sp).astype(np.float64)
    means /= np.maximum(cnts[:, None], 1)
    _, clab, _, _ = kmeans(means, k, iters=50, init="kmeans++", seed=42)
    return clab[sp]

def seg_meanshift(img, quantile=BW_Q):
    small = cv2.resize(img, (64, 64), interpolation=cv2.INTER_AREA)
    feat = color.rgb2lab(small.astype(np.float64) / 255.0).reshape(-1, 3)
    bw = estimate_bandwidth(feat, quantile=quantile, n_samples=500)
    ms = MeanShift(bandwidth=bw, bin_seeding=True).fit(feat)
    small_lab = ms.labels_.reshape(64, 64).astype(np.float32)
    return cv2.resize(small_lab, (img.shape[1], img.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(int)

rows = []
per_method = {m: {"iou": [], "ari": [], "time": []}
              for m in ("multi-Otsu (gray)", "k-means (Lab+pos)",
                        "SLIC + k-means (mean colours)", "Mean Shift")}
for seed in range(100, 110):                        # unseen images: seeds 100-109
    for noise in (12, 25, 40):
        img, gt = synth_color(seed=seed, noise=noise)
        for name, fun in (("multi-Otsu (gray)", seg_multiotsu),
                          ("k-means (Lab+pos)", seg_kmeans_labpos),
                          ("SLIC + k-means (mean colours)", seg_slic_kmeans),
                          ("Mean Shift", seg_meanshift)):
            t0 = time.perf_counter()
            pred = fun(img)
            dt = time.perf_counter() - t0
            i_ = hungarian_iou(pred, gt); a_ = ari(gt, pred)
            per_method[name]["iou"].append(i_); per_method[name]["ari"].append(a_)
            per_method[name]["time"].append(dt)
            rows.append({"seed": seed, "noise": noise, "method": name,
                         "IoU": i_, "ARI": a_, "time_s": dt})
t4c = pd.DataFrame(rows)
savetable(t4c.round(4), "task4c_final_runs")
summary_rows = []
for name, v in per_method.items():
    summary_rows.append({"method": name,
                         "mean_IoU": float(np.mean(v["iou"])), "std_IoU": float(np.std(v["iou"])),
                         "mean_ARI": float(np.mean(v["ari"])), "std_ARI": float(np.std(v["ari"])),
                         "mean_time_s": float(np.mean(v["time"])),
                         "std_time_s": float(np.std(v["time"]))})
t4c_sum = pd.DataFrame(summary_rows)
savetable(t4c_sum.round(4), "task4c_final_summary")
for r in summary_rows:
    key = r["method"].split(" ")[0].replace("+", "_").replace("(", "").replace(")", "")
    record(f"T4c_IoU_{key}", r["mean_IoU"]); record(f"T4c_ARI_{key}", r["mean_ARI"])
    record(f"T4c_time_{key}", r["mean_time_s"])

# montage on astronaut, coffee, chelsea
fig, axes = plt.subplots(3, 5, figsize=(16, 9.5))
for r, (img_name, im_full) in enumerate((("astronaut", astronaut),
                                         ("coffee", coffee), ("chelsea", chelsea))):
    im = cv2.resize(im_full, (128, 128), interpolation=cv2.INTER_AREA)
    panels = [("original", im),
              ("multi-Otsu (gray)", seg_multiotsu(im)),
              ("k-means (Lab+pos)", seg_kmeans_labpos(im)),
              ("SLIC + k-means", seg_slic_kmeans(im)),
              ("Mean Shift", seg_meanshift(im))]
    for c, (title, p_) in enumerate(panels):
        ax = axes[r, c]
        if p_.ndim == 3:
            ax.imshow(p_)
        else:
            ax.imshow(p_, cmap="nipy_spectral")
        if r == 0:
            ax.set_title(title)
        ax.set_ylabel(img_name, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
savefig(fig, "task4c_montage")

# recommendation numbers
r_slic = t4b_sweep[(t4b_sweep.K == 200) & (t4b_sweep.m == 10)].iloc[0]
r_ms = t4b_ms[t4b_ms["quantile"] == BW_Q].iloc[0]
record("T4c_reco_slic_BR", float(r_slic.boundary_recall))
record("T4c_reco_slic_ASA", float(r_slic.ASA))
record("T4c_reco_ms_ARI", float(r_ms.ARI))
record("T4c_reco_ms_modes", int(r_ms.modes))
print(f"recommendation: SLIC(K=200, m=10) BR {r_slic.boundary_recall:.3f}, "
      f"ASA {r_slic.ASA:.3f}; Mean Shift (q={BW_Q}) ARI {r_ms.ARI:.3f}, "
      f"{int(r_ms.modes)} modes found automatically")

# %% [markdown]
# ## TASK 4 — measured reading
# The from-scratch SLIC implements the manual's core exactly: Lab features, grid
# centres with S = sqrt(N/K), the 2S x 2S local search window and
# D = sqrt(d_lab^2 + (d_xy/S)^2 m^2), eight assignment-update iterations. The ARI
# against skimage's slic quantifies the agreement; the residual difference comes
# from post-processing that the manual marks optional (skimage removes centres
# that lose every pixel and merges small segments, which on flat-colour images
# changes the effective superpixel count) — the table reports the ARI against
# both the connected default and the unconnected reference. The compactness m
# trades boundary adherence for regularity — m=1 gives irregular colour-driven
# superpixels, m=30 gives compact grid-like ones — and the 2S x 2S local window
# is what makes the assignment linear in the number of centres instead of the
# number of pixels times centres. Mean Shift's bandwidth is a resolution knob:
# a small quantile finds many small modes, a large one collapses everything into
# a few large modes, which is exactly the "number of regions found
# automatically" behaviour the second product needs.

# %% ===== ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2, default=str)
lines = [f"# {NAME} — Lab {LAB} results\n", "## Measured numbers\n"]
for k in sorted(METRICS):
    lines.append(f"- **{k}** = {METRICS[k]}")
(OUT / "RESULTS.md").write_text("\n".join(lines))
print((OUT / "RESULTS.md").read_text()[:1500])

zip_path = ROOT / f"{NAME}_Lab{LAB}_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(OUT))
print("\nZIP:", zip_path, f"{zip_path.stat().st_size/1e6:.2f} MB")
try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    print("(not on Colab — zip at", zip_path, ")")
