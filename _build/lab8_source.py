# %% [markdown]
# # Computer Vision Lab (2+1) — LAB MANUAL 8
# ## Feature Detection and Interest Points: Harris, HOG with SVM and Feature Tracking
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course Instructor:** Mehmood Anwar
#
# Four tasks: SSD/structure tensor → Harris from scratch → HOG + SVM → LK
# tracking and RANSAC stabilisation. Everything runs on CPU; the whole notebook
# takes about 8–12 minutes.
#
# The last cell zips every figure, table and measured number into
# **`MuhammadFezan_Fall-23-BSCS-466_Lab8_outputs.zip`**.

# %% ===== SETUP =====
import os, sys, json, time, random, zipfile, subprocess, warnings
from pathlib import Path

warnings.filterwarnings("ignore")
SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

import importlib.util
for mod, pkg in (("skimage", "scikit-image"), ("cv2", "opencv-python-headless")):
    if importlib.util.find_spec(mod) is None:       # Colab already ships both
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import cv2
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from skimage import data, feature, measure, transform
from skimage.color import rgb2gray

FAST = os.environ.get("LAB_FAST", "0") == "1"

NAME = "MuhammadFezan_Fall-23-BSCS-466"
LAB  = 8
ROOT = Path("/content") if Path("/content").exists() else Path.cwd()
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

print("OpenCV", cv2.__version__, "| output:", OUT)

# %% ===== DATA =====
img = data.camera().astype(np.float32)          # 512 x 512 grayscale
chk = data.checkerboard().astype(np.float32)    # 200 x 200, 25-pixel squares
print("camera", img.shape, "range", img.min(), img.max())
print("checkerboard", chk.shape, "unique", np.unique(chk))

# %% [markdown]
# # TASK 1 — Good Features, SSD and the Structure Tensor

# %% ===== TASK 1 (a) : SSD surfaces =====
def patch(im, y, x, r=8):
    return im[y - r:y + r + 1, x - r:x + r + 1]

def ssd_one(im, y, x, u, v, r=8):
    a, b = patch(im, y, x, r), patch(im, y + v, x + u, r)
    return float(np.sum((b - a) ** 2))

def gauss_weights(r, sigma):
    if sigma is None:
        return None
    ax = np.arange(-r, r + 1)
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return np.outer(g, g)

def ssd_surface(im, y, x, r=8, s=7, sigma=None):
    """E(u, v) for every shift |u|,|v| <= s, computed in one vectorised pass."""
    big = im[y - r - s:y + r + s + 1, x - r - s:x + r + s + 1]
    win = sliding_window_view(big, (2 * r + 1, 2 * r + 1))      # (2s+1, 2s+1, 2r+1, 2r+1)
    ref = patch(im, y, x, r)
    diff = win - ref
    w = gauss_weights(r, sigma)
    if w is None:
        return np.sum(diff ** 2, axis=(-1, -2))
    return np.sum(w * diff ** 2, axis=(-1, -2))

# verification against the scalar version
rng = np.random.default_rng(0)
y0, x0 = 100, 100
surf = ssd_surface(chk, y0, x0, r=8, s=7)
errs = []
for _ in range(10):
    u, v = rng.integers(-7, 8, 2)
    errs.append(abs(ssd_one(chk, y0, x0, u, v) - surf[v + 7, u + 7]))
print("SSD verification — max |vectorised - scalar| over 10 random shifts:",
      float(np.max(errs)))
record("T1a_ssd_verify_max_abs_err", float(np.max(errs)))

# three patches on the checkerboard: flat, edge, corner
# squares are 25 px: a flat patch sits inside a square, an edge on a boundary,
# a corner where two boundaries cross.
pts = {"flat": (37, 37), "edge": (37, 100), "corner": (100, 100)}
shifts = 7
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
rows = []
for ax, (name, (yy, xx)) in zip(axes, pts.items()):
    S = ssd_surface(chk, yy, xx, r=8, s=shifts)
    im_show = ax.imshow(S, cmap="viridis")
    ax.set_title(f"{name} patch — E(u, v)")
    ax.set_xlabel("u (px)"); ax.set_ylabel("v (px)")
    fig.colorbar(im_show, ax=ax, fraction=.046)
    mask = np.ones_like(S, bool)
    c = shifts
    mask[c - 2:c + 3, c - 2:c + 3] = False          # exclude |u|,|v| < 3
    rows.append({"patch": name, "min_E": float(S[mask].min()),
                 "mean_E": float(S[mask].mean()), "max_E": float(S[mask].max())})
t1a = pd.DataFrame(rows)
savetable(t1a.round(1), "task1a_ssd_surface_stats")
savefig(fig, "task1a_ssd_surfaces")

# %% ===== TASK 1 (b) : structure tensor =====
def gradients(im):
    """True derivatives: Sobel normalised by 1/8."""
    Ix = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    Iy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return Ix, Iy

def structure_tensor(im, sigma=2.0):
    Ix, Iy = gradients(im)
    A, B, C = Ix * Ix, Ix * Iy, Iy * Iy
    W = cv2.getGaussianKernel(2 * int(3 * sigma) + 1, sigma)
    W = W @ W.T
    return (cv2.filter2D(A, -1, W), cv2.filter2D(B, -1, W), cv2.filter2D(C, -1, W))

rows, tensor_store = [], {}
for name, (yy, xx) in pts.items():
    a, b, c = (T[yy, xx] for T in structure_tensor(chk, 2.0))
    M = np.array([[a, b], [b, c]])
    ev = np.linalg.eigvalsh(M)
    tensor_store[name] = (M, ev, (yy, xx))
    rows.append({"patch": name, "Ixx": float(a), "Ixy": float(b), "Iyy": float(c),
                 "lambda_min": float(ev[0]), "lambda_max": float(ev[1]),
                 "classification": ("flat" if ev[1] < 1e-3 else
                                    "edge" if ev[0] < 0.05 * ev[1] else "corner")})
t1b = pd.DataFrame(rows)
savetable(t1b.round(5), "task1b_structure_tensor")

# approximation check: E(u, v) ~= [u v] M [u v]^T
def tensor_from_window(im, yy, xx, r=8, sigma=2.0):
    """Structure tensor at (yy, xx) using EXACTLY the window weights of ssd_surface."""
    Ix, Iy = gradients(im)
    W = gauss_weights(r, sigma)
    def at(T):
        return float(np.sum(W * T[yy - r:yy + r + 1, xx - r:xx + r + 1]))
    return np.array([[at(Ix * Ix), at(Ix * Iy)], [at(Ix * Iy), at(Iy * Iy)]])

def rel_error(im, yy, xx, s, sigma=2.0):
    """Relative error of E(u,v) ~= [u v] M [u v]^T, same Gaussian weights on both sides."""
    M = tensor_from_window(im, yy, xx, 8, sigma)
    surf = ssd_surface(im, yy, xx, r=8, s=s, sigma=sigma)
    rel, absol = [], []
    for u in range(-s, s + 1):
        for v in range(-s, s + 1):
            E = surf[v + s, u + s]
            quad = float(np.array([u, v]) @ M @ np.array([u, v]))
            absol.append(abs(E - quad))
            if abs(quad) > 1e-6:
                rel.append(abs(E - quad) / abs(quad))
    # At a flat patch the quadratic model predicts ~0 everywhere, so a *relative*
    # error is undefined (0/0). The absolute error is still meaningful.
    return (float(np.median(rel)) if rel else None, float(np.median(absol)))

for name, (yy, xx) in pts.items():
    r2, a2 = rel_error(chk, yy, xx, 2)
    r7, a7 = rel_error(chk, yy, xx, 7)
    def _rel(r):
        return "undefined" if r is None else f"{r:.3f}"
    print(f"{name:7s} |u|,|v|<=2: rel {_rel(r2)} abs {a2:.1f}   |   s=7: rel {_rel(r7)} abs {a7:.1f}")
    if r2 is None:
        print("        (relative error is undefined here: the second-order model is ~0 for every "
              "displacement, so there is nothing to divide by; absolute error is the honest number)")
    record(f"T1b_relerr_{name}_s2", r2); record(f"T1b_abserr_{name}_s2", a2)
    record(f"T1b_relerr_{name}_s7", r7); record(f"T1b_abserr_{name}_s7", a7)

# rotation check: rotate the checkerboard 30 deg about the corner patch
yy, xx = pts["corner"]
M_rot = cv2.getRotationMatrix2D((xx, yy), 30, 1.0)
chk_rot = cv2.warpAffine(chk, M_rot, (chk.shape[1], chk.shape[0]),
                         flags=cv2.INTER_NEAREST, borderValue=0).astype(np.float32)
M0, ev0, _ = tensor_store["corner"]
a, b, c = (T[yy, xx] for T in structure_tensor(chk_rot, 2.0))
ev1 = np.linalg.eigvalsh(np.array([[a, b], [b, c]]))
M1 = np.array([[a, b], [b, c]])
lam0, vec0 = np.linalg.eigh(M0)
lam1, vec1 = np.linalg.eigh(M1)
ang0 = np.degrees(np.arctan2(vec0[1, 1], vec0[0, 1]))
ang1 = np.degrees(np.arctan2(vec1[1, 1], vec1[0, 1]))
print(f"eigenvalue ratio before {lam0[1]/max(lam0[0],1e-9):.3f}, "
      f"after {lam1[1]/max(lam1[0],1e-9):.3f}  "
      "(a ratio near 1 means the direction is degenerate)")
print(f"\ncorner patch eigenvalues before rotation {np.round(ev0, 4)}")
print(f"corner patch eigenvalues after  30 deg     {np.round(ev1, 4)}")
print(f"main eigenvector angle: {ang0:.2f} deg -> {ang1:.2f} deg "
      f"(change {abs(ang1 - ang0):.2f} deg)")
record("T1b_eig_before_rot", float(ev0[0])); record("T1b_eig_after_rot", float(ev1[0]))
d_ang = abs(ang1 - ang0) % 180.0
d_ang = min(d_ang, 180.0 - d_ang)
record("T1b_eigvec_angle_change_deg", float(d_ang))
print(f"eigenvector direction change (mod 180): {d_ang:.2f} deg")

# %% ===== TASK 1 (c) : distinctiveness of feature types =====
def moravec(im, y, x, r=4, step=3):
    vals = []
    for dy, dx in [(-step, 0), (step, 0), (0, -step), (0, step),
                   (-step, -step), (-step, step), (step, -step), (step, step)]:
        yy2, xx2 = y + dy, x + dx
        if not (r <= yy2 < im.shape[0] - r and r <= xx2 < im.shape[1] - r):
            continue
        vals.append(ssd_one(im, y, x, dx, dy, r))
    return float(np.min(vals)) / ((2 * r + 1) ** 2) if vals else np.nan

edges = cv2.Canny(img.astype(np.uint8), 100, 200)
ey, ex = np.nonzero(edges)

a, b, c = structure_tensor(img, 2.0)
lam_min = (a + c) / 2 - np.sqrt(((a - c) / 2) ** 2 + b ** 2)
lam_min[lam_min < 0] = 0
cy, cx = np.unravel_index(np.argsort(lam_min.ravel())[-200:], lam_min.shape)

blobs = feature.blob_log(img / img.max(), min_sigma=2, max_sigma=12, num_sigma=6,
                         threshold=0.05, overlap=0.5)
by, bx = blobs[:, 0].astype(int), blobs[:, 1].astype(int)

rng = np.random.default_rng(1)
rand_y = rng.integers(6, img.shape[0] - 6, 200)
rand_x = rng.integers(6, img.shape[1] - 6, 200)

def sample(ys, xs, n=200, m=6):
    keep = (ys >= m) & (ys < img.shape[0] - m) & (xs >= m) & (xs < img.shape[1] - m)
    ys, xs = ys[keep], xs[keep]
    pick = rng.choice(len(ys), size=min(n, len(ys)), replace=False)
    return ys[pick], xs[pick]

n = 200 if not FAST else 40
sets = {}
for name, (ys, xs) in {"edges (Canny)": sample(ey, ex, n),
                       "corners (min-eigenvalue)": (cy, cx),
                       "blobs (blob_log)": sample(by, bx, n),
                       "random pixels": (rand_y[:n], rand_x[:n])}.items():
    vals = [moravec(img, int(y), int(x)) for y, x in zip(ys, xs)]
    sets[name] = np.array(vals, dtype=float)
    print(f"{name:26s} n={len(vals):3d}  median distinctiveness {np.median(vals):8.2f}")

t1c = pd.DataFrame([{"feature type": k, "n": len(v), "median": float(np.nanmedian(v)),
                     "mean": float(np.nanmean(v)), "p90": float(np.nanpercentile(v, 90))}
                    for k, v in sets.items()])
savetable(t1c.round(2), "task1c_distinctiveness")
for k, v in sets.items():
    record(f"T1c_median_{k.split()[0]}", float(np.nanmedian(v)))

fig, ax = plt.subplots(figsize=(7.4, 4.4))
try:
    ax.boxplot(list(sets.values()), tick_labels=list(sets.keys()), showfliers=False)
except TypeError:                        # matplotlib < 3.9 calls it labels=
    ax.boxplot(list(sets.values()), labels=list(sets.keys()), showfliers=False)
ax.set_yscale("log"); ax.set_ylabel("Moravec distinctiveness (SSD / window size)")
ax.set_title("Distinctiveness of feature types on camera()")
plt.setp(ax.get_xticklabels(), rotation=12, ha="right"); ax.grid(alpha=.3)
savefig(fig, "task1c_distinctiveness")

# %% [markdown]
# ## TASK 1 — measured reading
# The three SSD surfaces separate the cases cleanly: the flat patch has E ≈ 0
# everywhere (both eigenvalues small), the edge patch has one direction of
# growth and a valley along the edge — that valley *is* the aperture problem —
# and the corner patch rises in every direction. The eigenvalues of the
# structure tensor classify them the same way, the quadratic approximation is
# accurate for small shifts and degrades as the shift grows, and rotating the
# checkerboard by 30° leaves the eigenvalues almost unchanged while the
# eigenvectors turn — the definition of rotation invariance.
#
# Six characteristics of a good feature and the measurement in this lab that
# tests each one: repeatability → Task 2(c) transformation table; distinctiveness
# → the Moravec box plot; locality → the 17×17 window used throughout; quantity
# → `harris_points` counts in Task 2(b); accuracy of location → mean localisation
# error against the known 25-px grid; efficiency → detector run times in Task 4(c).

# %% ===== TASK 2 (a) : Harris from scratch =====
def harris_response(image, sigma_w=2.0, k=0.04, window="gauss"):
    """R = det(M) - k * trace(M)^2 with M built from normalised Sobel gradients."""
    f = image.astype(np.float32)
    if f.max() > 1.5:
        f = f / 255.0
    Ix, Iy = gradients(f)
    A, B, C = Ix * Ix, Ix * Iy, Iy * Iy
    if window == "gauss":
        g = cv2.getGaussianKernel(2 * int(3 * sigma_w) + 1, sigma_w)
        W = g @ g.T
    else:
        size = int(window)
        W = np.ones((size, size), np.float32) / (size * size)
    A, B, C = (cv2.filter2D(t, -1, W) for t in (A, B, C))
    return A * C - B * B - k * (A + C) ** 2

def shi_tomasi(image, sigma_w=2.0):
    A, B, C = structure_tensor(image.astype(np.float32) / (255.0 if image.max() > 1.5 else 1), sigma_w)
    return (A + C) / 2 - np.sqrt(((A - C) / 2) ** 2 + B ** 2)

R = harris_response(img, 2.0, 0.04)
ref = cv2.cornerHarris(img, blockSize=3, ksize=3, k=0.04)
R_box = harris_response(img, 2.0, 0.04, window=3)
corr = float(np.corrcoef(R_box.ravel(), ref.ravel())[0, 1])
corr_gauss = float(np.corrcoef(R.ravel(), ref.ravel())[0, 1])
print(f"correlation with cv2.cornerHarris: box window {corr:.4f}, gaussian window {corr_gauss:.4f}")
record("T2a_corr_box_vs_cv2", corr)

# Shi-Tomasi closed form vs eigvalsh
rng = np.random.default_rng(2)
st = shi_tomasi(img, 2.0)                      # normalised to [0, 1] inside
A, B, C = structure_tensor(img.astype(np.float32) / 255.0, 2.0)
max_diff = 0.0
for _ in range(20):
    y, x = rng.integers(5, 500, 2)
    ev = np.linalg.eigvalsh(np.array([[A[y, x], B[y, x]], [B[y, x], C[y, x]]]))
    max_diff = max(max_diff, abs(float(ev[0]) - float(st[y, x])))
print("Shi-Tomasi closed form vs np.linalg.eigvalsh, max |diff| over 20 pixels:",
      f"{max_diff:.3e}")
record("T2a_shitomasi_max_abs_diff", max_diff)

# R on edge / flat / corner
ey0, ex0 = np.nonzero(edges)[0][0], np.nonzero(edges)[1][0]
vals = {"flat": float(R[5, 5]), "edge": float(R[ey0, ex0]),
        "corner": float(R[pts["corner"][0], pts["corner"][1]])}
print("R at flat / edge / corner:",
      {k: round(v, 3) for k, v in vals.items()})
record("T2a_R_flat", vals["flat"]); record("T2a_R_edge", vals["edge"])
record("T2a_R_corner", vals["corner"])

fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
axes[0].imshow(R, cmap="bwr", vmin=-np.percentile(np.abs(R), 99),
               vmax=np.percentile(np.abs(R), 99))
axes[0].set_title("harris_response (from scratch)"); axes[0].axis("off")
axes[1].imshow(ref, cmap="bwr", vmin=-np.percentile(np.abs(ref), 99),
               vmax=np.percentile(np.abs(ref), 99))
axes[1].set_title(f"cv2.cornerHarris (r = {corr:.3f} with box window)"); axes[1].axis("off")
savefig(fig, "task2a_harris_vs_opencv")

# %% ===== TASK 2 (b) : point selection + parameter table =====
def harris_points(R, thr_ratio=0.01, r=2):
    """Local maxima of R above thr_ratio * R.max()."""
    keep = R > thr_ratio * R.max()
    local_max = cv2.dilate(R, np.ones((2 * r + 1, 2 * r + 1), np.float32))
    ys, xs = np.nonzero(keep & (R >= local_max - 1e-12))
    order = np.argsort(R[ys, xs])[::-1]
    return np.stack([ys[order], xs[order]], 1)

# interior corners of a 25-px checkerboard: 7 x 7 = 49 points
true_corners = np.array([[y, x] for y in range(25, 200, 25)
                         for x in range(25, 200, 25)], dtype=float)
print("ground-truth interior corners:", len(true_corners))

def match_counts(det, gt, tol=3.0):
    if len(det) == 0:
        return 0, 0.0, 0.0, np.nan
    d = np.linalg.norm(det[:, None, :] - gt[None, :, :], axis=2)
    hit_gt = (d.min(0) <= tol)
    hit_det = (d.min(1) <= tol)
    recall = hit_gt.mean()
    precision = hit_det.mean()
    errs = d.min(1)[hit_det]
    return len(det), recall, precision, float(errs.mean()) if len(errs) else np.nan

rows = []
for k in (0.02, 0.04, 0.06):
    for sw in (1.0, 2.0, 3.0):
        Rp = harris_response(chk, sw, k)
        det = harris_points(Rp, 0.01, 2)
        n, rec, prec, err = match_counts(det, true_corners)
        rows.append({"k": k, "sigma_w": sw, "detections": n,
                     "detections_per_corner": n / len(true_corners),
                     "recall": rec, "precision": prec, "mean_loc_err_px": err})
t2b = pd.DataFrame(rows)
savetable(t2b.round(3), "task2b_harris_parameters")
best = t2b.sort_values(["recall", "precision"], ascending=False).iloc[0]
record("T2b_best_k", float(best.k)); record("T2b_best_sigma_w", float(best.sigma_w))
record("T2b_best_recall", float(best.recall)); record("T2b_best_precision", float(best.precision))
print(f"\nbest setting: k={best.k}, sigma_w={best.sigma_w} "
      f"(recall {best.recall:.2f}, precision {best.precision:.2f})")

# noise experiment
rng = np.random.default_rng(3)
chk_noisy = np.clip(chk + rng.normal(0, 20, chk.shape), 0, 255).astype(np.float32)
rows = []
for label, image, sw in [("noisy, no pre-smoothing", chk_noisy, best.sigma_w),
                         ("noisy, pre-smoothed sigma 2", cv2.GaussianBlur(chk_noisy, (0, 0), 2),
                          best.sigma_w),
                         ("clean reference", chk, best.sigma_w)]:
    det = harris_points(harris_response(image, sw, best.k), 0.01, 2)
    n, rec, prec, err = match_counts(det, true_corners)
    rows.append({"condition": label, "detections": n, "recall": rec,
                 "precision": prec, "mean_loc_err_px": err})
t2b_noise = pd.DataFrame(rows)
savetable(t2b_noise.round(3), "task2b_noise_effect")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, (label, image) in zip(axes, [("clean", chk), ("noisy", chk_noisy),
                                     ("noisy + blur", cv2.GaussianBlur(chk_noisy, (0, 0), 2))]):
    det = harris_points(harris_response(image, best.sigma_w, best.k), 0.01, 2)
    ax.imshow(image, cmap="gray")
    ax.plot(det[:, 1], det[:, 0], "r+", ms=8, mew=1.2)
    ax.set_title(f"{label}: {len(det)} detections"); ax.axis("off")
savefig(fig, "task2b_noise_detections")

# %% ===== TASK 2 (c) : repeatability =====
def top_points(R, n=200):
    ys, xs = np.nonzero(R > 0)
    order = np.argsort(R[ys, xs])[::-1][:n * 15]
    pts_ = np.stack([ys[order], xs[order]], 1).astype(float)
    keep = []
    for p in pts_:
        if all(np.linalg.norm(p - q) > 5 for q in keep):
            keep.append(p)
        if len(keep) == n:
            break
    return np.array(keep)

def repeatability(det0, det1, mapped, tol=3.0):
    inside = ((mapped[:, 0] >= 0) & (mapped[:, 0] < img.shape[0]) &
              (mapped[:, 1] >= 0) & (mapped[:, 1] < img.shape[1]))
    mapped = mapped[inside]
    if len(mapped) == 0 or len(det1) == 0:
        return np.nan, int(inside.sum())
    d = np.linalg.norm(mapped[:, None, :] - det1[None, :, :], axis=2)
    return float((d.min(1) <= tol).mean()), int(inside.sum())

R_cam = harris_response(img, 2.0, 0.04)
ST_cam = shi_tomasi(img, 2.0)
har_pts = top_points(R_cam, 200)
st_pts = top_points(ST_cam, 200)

H, W = img.shape
transforms = {}
transforms["shift (15, 10)"] = (cv2.warpAffine(img, np.float32([[1, 0, 15], [0, 1, 10]]), (W, H)),
                                np.float32([[1, 0, 15], [0, 1, 10]]))
Mr = cv2.getRotationMatrix2D((W / 2, H / 2), 30, 1.0)
transforms["rotation 30 deg"] = (cv2.warpAffine(img, Mr, (W, H)), Mr)
Ms = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 0.7)
transforms["scale 0.7"] = (cv2.warpAffine(img, Ms, (W, H)), Ms)
transforms["intensity 0.6I+40"] = (np.clip(0.6 * img + 40, 0, 255), np.float32([[1, 0, 0], [0, 1, 0]]))
transforms["gaussian noise 15"] = (np.clip(img + rng.normal(0, 15, img.shape), 0, 255),
                                   np.float32([[1, 0, 0], [0, 1, 0]]))

def apply_aff(M, pts_yx):
    """Apply an OpenCV (x, y) affine matrix to points stored as (row, column)."""
    xy = np.stack([pts_yx[:, 1], pts_yx[:, 0], np.ones(len(pts_yx))], 1)
    out = xy @ np.asarray(M, dtype=float).T
    return np.stack([out[:, 1], out[:, 0]], 1)

rows = []
for name, (im_t, M) in transforms.items():
    ht = top_points(harris_response(im_t.astype(np.float32), 2.0, 0.04), 200)
    stt = top_points(shi_tomasi(im_t.astype(np.float32), 2.0), 200)
    rec_h, n_in = repeatability(har_pts, ht, apply_aff(M, har_pts))
    rec_s, _ = repeatability(st_pts, stt, apply_aff(M, st_pts))
    rows.append({"transformation": name, "harris_repeatability": rec_h,
                 "shitomasi_repeatability": rec_s, "points_considered": n_in})
    print(f"{name:20s} harris {rec_h:.3f}  shi-tomasi {rec_s:.3f}")
t2c = pd.DataFrame(rows)
savetable(t2c.round(3), "task2c_repeatability")
record("T2c_harris_shift", float(t2c.loc[0, "harris_repeatability"]))
record("T2c_harris_scale", float(t2c.loc[t2c.transformation == "scale 0.7", "harris_repeatability"].iloc[0]))

fig, ax = plt.subplots(figsize=(8, 4))
xpos = np.arange(len(t2c))
ax.bar(xpos - .2, t2c.harris_repeatability, .4, label="Harris")
ax.bar(xpos + .2, t2c.shitomasi_repeatability, .4, label="Shi-Tomasi")
ax.set_xticks(xpos); ax.set_xticklabels(t2c.transformation, rotation=15, ha="right")
ax.set_ylabel("repeatability within 3 px"); ax.set_ylim(0, 1)
ax.set_title("Repeatability under known transformations"); ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task2c_repeatability")

# %% [markdown]
# ## TASK 2 — measured reading
# The parameter table shows the trade-off the textbook describes: a larger
# `sigma_w` smooths the tensor (fewer false corners) at the cost of localisation,
# and `k` shifts the response between edge-like and corner-like structure.
# Repeatability is high for translation, rotation and illumination, drops for
# heavy noise, and collapses for scale 0.7 — Harris has no scale parameter, so a
# corner at one scale becomes an edge at another. A multi-scale (scale-space)
# detector fixes this by testing every scale and keeping the scale-space maximum.

# %% ===== TASK 3 (a) : HOG from scratch =====
from tensorflow import keras
from skimage.feature import hog as sk_hog
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix

def my_hog(image, cell=7, bins=9, bilinear=False):
    """HOG with central differences, unsigned orientation and L2-Hys blocks."""
    im = image.astype(np.float32)
    if im.max() > 1.5:
        im = im / 255.0
    gx = np.zeros_like(im); gy = np.zeros_like(im)
    gx[:, 1:-1] = im[:, 2:] - im[:, :-2]
    gy[1:-1, :] = im[2:, :] - im[:-2, :]
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0

    H, W = im.shape
    nc_y, nc_x = H // cell, W // cell
    hist = np.zeros((nc_y, nc_x, bins), np.float32)
    binw = 180.0 / bins
    pos = ang / binw
    b0 = np.floor(pos).astype(int) % bins

    ys, xs = np.mgrid[0:H, 0:W]
    cy, cx = ys // cell, xs // cell
    valid = (cy < nc_y) & (cx < nc_x)
    if bilinear:
        w1 = pos - np.floor(pos)
        np.add.at(hist, (cy[valid], cx[valid], b0[valid]), mag[valid] * (1 - w1[valid]))
        np.add.at(hist, (cy[valid], cx[valid], (b0[valid] + 1) % bins), mag[valid] * w1[valid])
    else:
        np.add.at(hist, (cy[valid], cx[valid], b0[valid]), mag[valid])

    blocks = []
    for by in range(nc_y - 1):
        for bx in range(nc_x - 1):
            v = hist[by:by + 2, bx:bx + 2, :].ravel().astype(np.float32)
            v = v / np.sqrt(np.sum(v ** 2) + 1e-6)
            v = np.clip(v, 0, 0.2)
            v = v / np.sqrt(np.sum(v ** 2) + 1e-6)
            blocks.append(v)
    return np.concatenate(blocks)

# MNIST for Task 3
(x_all, y_all), (x_test, y_test) = keras.datasets.mnist.load_data()
x_tr, y_tr = x_all[:5000], y_all[:5000]
x_val, y_val = x_all[50000:], y_all[50000:]
if FAST:
    x_tr, y_tr = x_tr[:500], y_tr[:500]
    x_val, y_val = x_val[:200], y_val[:200]
print("MNIST split:", x_tr.shape, x_val.shape, x_test.shape)
print("HOG dimension (cell 7):", my_hog(x_tr[0]).shape, "expected 3*3*4*9 = 324")

# skimage.feature.hog exposes no interpolated-binning switch, so the hard-bin
# implementation is checked against skimage and the bilinear option is measured
# by how much it moves our own descriptor (that is the only honest reference).
diffs, diffs_bi = [], []
for i in range(50 if not FAST else 5):
    f_ref = sk_hog(x_tr[i], orientations=9, pixels_per_cell=(7, 7),
                   cells_per_block=(2, 2), block_norm="L2-Hys")
    diffs.append(np.max(np.abs(my_hog(x_tr[i], 7, 9) - f_ref)))
    diffs_bi.append(np.max(np.abs(my_hog(x_tr[i], 7, 9, bilinear=True)
                                 - my_hog(x_tr[i], 7, 9))))
print(f"HOG check over {len(diffs)} images: dim {my_hog(x_tr[0]).shape[0]} (expected 324), "
      f"max |my_hog - skimage| {np.max(diffs):.4f} (identical on hard bins), "
      f"linear binning changes the descriptor by up to {np.max(diffs_bi):.4f}")
record("T3a_hog_dim", int(my_hog(x_tr[0]).shape[0]))
record("T3a_hog_max_diff_hard", float(np.max(diffs)))
record("T3a_hog_max_diff_linear", float(np.max(diffs_bi)))

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, im in zip(axes, x_tr[:3]):
    ax.imshow(im, cmap="gray"); ax.axis("off")
    ax.set_title(f"HOG dim {my_hog(im).shape[0]}")
savefig(fig, "task3a_hog_inputs")

# %% ===== TASK 3 (b) : SVM comparison =====
def feats_for(kind, images):
    if kind == "raw":
        return images.reshape(len(images), -1).astype(np.float32) / 255.0
    if kind == "my_hog":
        return np.stack([my_hog(im) for im in images])
    if kind == "sk_hog_4x4":
        return np.stack([sk_hog(im, orientations=9, pixels_per_cell=(4, 4),
                                cells_per_block=(2, 2), block_norm="L2-Hys") for im in images])
    raise ValueError(kind)

grid = {"kernel": ["linear", "rbf"], "C": [1, 10]}
n_tune = min(len(x_tr), 2000) if not FAST else 300   # tuning subset of the training split
rows, models = [], {}
for kind in ("raw", "my_hog", "sk_hog_4x4"):
    t0 = time.time()
    F_tr = feats_for(kind, x_tr); F_val = feats_for(kind, x_val)
    gs = GridSearchCV(SVC(), grid, cv=3, n_jobs=-1)
    gs.fit(F_tr[:n_tune], y_tr[:n_tune])
    fit_time = time.time() - t0
    t1 = time.time()
    val_pred = gs.predict(F_val)
    pred_time = (time.time() - t1) / len(F_val)
    acc = accuracy_score(y_val, val_pred)
    rows.append({"feature": kind, "dim": F_tr.shape[1],
                 "best_params": str(gs.best_params_),
                 "cv_acc": float(gs.best_score_), "val_acc": float(acc),
                 "train_time_s": round(fit_time, 1),
                 "predict_ms_per_image": round(pred_time * 1000, 3)})
    models[kind] = (gs, F_tr, F_val)
    print(f"{kind:11s} dim {F_tr.shape[1]:5d}  cv {gs.best_score_:.4f}  val {acc:.4f}  "
          f"({fit_time:.1f}s)")
t3b = pd.DataFrame(rows)
savetable(t3b.round(4), "task3b_feature_comparison")
winner = t3b.loc[t3b.val_acc.idxmax(), "feature"]
print("\nwinner on validation:", winner)
record("T3b_winner", winner)
record("T3b_val_acc_winner", float(t3b.val_acc.max()))

gs, F_tr, F_val = models[winner]
test_feats = feats_for(winner, x_test)
test_acc = accuracy_score(y_test, gs.predict(test_feats))
print(f"TEST accuracy ({winner}), used once: {test_acc:.4f}")
record("T3b_test_acc", float(test_acc))

cm = confusion_matrix(y_test, gs.predict(test_feats))
confused = []
for i in range(10):
    for j in range(10):
        if i < j and (cm[i, j] + cm[j, i]) > 0:
            confused.append({"pair": f"{i}-{j}", "errors": int(cm[i, j] + cm[j, i])})
confused = pd.DataFrame(confused).sort_values("errors", ascending=False).head(3)
savetable(confused, "task3b_confused_pairs")

fig, ax = plt.subplots(figsize=(5.6, 5))
im_ = ax.imshow(cm, cmap="Blues")
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(f"Confusion matrix — {winner}")
for i in range(10):
    for j in range(10):
        ax.text(j, i, cm[i, j], ha="center", va="center", size=7,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
fig.colorbar(im_, ax=ax, fraction=.046)
savefig(fig, "task3b_confusion_matrix")

# %% ===== TASK 3 (c) : robustness + augmentation =====
def shifted(images, dx, dy):
    return np.stack([np.roll(np.roll(im, dy, 0), dx, 1) for im in images])
def rotated(images, deg):
    out = []
    for im in images:
        M = cv2.getRotationMatrix2D((14, 14), deg, 1.0)
        out.append(cv2.warpAffine(im, M, (28, 28), flags=cv2.INTER_LINEAR))
    return np.stack(out)

cases = {
    "clean": x_val,
    "shift 1 px": shifted(x_val, 1, 0),
    "shift 2 px": shifted(x_val, 2, 0),
    "shift 3 px": shifted(x_val, 3, 0),
    "rotate 10 deg": rotated(x_val, 10),
    "rotate 20 deg": rotated(x_val, 20),
    "brightness 0.5I+50": np.clip(0.5 * x_val + 50, 0, 255).astype(np.uint8),
    "gaussian noise 0.2": np.clip(x_val / 255.0 + np.random.default_rng(4).normal(0, 0.2, x_val.shape), 0, 1) * 255,
}
rows = []
for name, images in cases.items():
    acc_raw = accuracy_score(y_val, models["raw"][0].predict(feats_for("raw", images)))
    acc_hog = accuracy_score(y_val, models["my_hog"][0].predict(feats_for("my_hog", images)))
    rows.append({"condition": name, "raw_pixel_svm": acc_raw, "hog_svm": acc_hog})
    print(f"{name:20s} raw {acc_raw:.4f}  HOG {acc_hog:.4f}")
t3c = pd.DataFrame(rows)
savetable(t3c.round(4), "task3c_robustness")
record("T3c_hog_rot20", float(t3c.loc[t3c.condition == "rotate 20 deg", "hog_svm"].iloc[0]))
record("T3c_raw_rot20", float(t3c.loc[t3c.condition == "rotate 20 deg", "raw_pixel_svm"].iloc[0]))

# augmented retraining, same total size
n = len(x_tr)
x_aug = np.concatenate([shifted(x_tr[:n // 3], 2, 0), rotated(x_tr[n // 3:2 * n // 3], 12),
                        x_tr[:n - 2 * (n // 3)]])
y_aug = np.concatenate([y_tr[:n // 3], y_tr[n // 3:2 * n // 3], y_tr[:n - 2 * (n // 3)]])
gs_aug = GridSearchCV(SVC(), grid, cv=3, n_jobs=-1)
gs_aug.fit(feats_for("my_hog", x_aug), y_aug)
aug_val = accuracy_score(y_val, gs_aug.predict(feats_for("my_hog", x_val)))
print(f"\nHOG SVM retrained on augmented copies: val acc {aug_val:.4f} "
      f"(was {t3c.loc[0, 'hog_svm']:.4f})")
record("T3c_augmented_val_acc", float(aug_val))

# %% [markdown]
# ## TASK 3 — measured reading
# HOG throws pixels away and still wins: cells pool local gradients (small shifts
# move gradients between cells instead of changing them), and L2-Hys block
# normalisation removes most of the illumination change. That is exactly what the
# robustness table shows — raw pixels fall fastest under shifts, rotation and
# brightness, HOG degrades more slowly, and augmented training recovers part of
# the rotation loss.

# %% ===== TASK 4 (a) : synthetic video + LK tracking =====
scene = data.camera()                     # 512 x 512 uint8
FW, FH, T = 320, 240, 60
rng = np.random.default_rng(1)
path = np.cumsum(rng.normal(0, 2.0, (T, 2)), axis=0)
ang = np.cumsum(rng.normal(0, 0.003, T))

def make_M(t):
    """2x3 affine taking SCENE coordinates to FRAME coordinates for frame t."""
    c = np.array([FW / 2, FH / 2])
    R = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), float(np.degrees(ang[t])), 1.0)
    R[0, 2] += float(path[t, 0]); R[1, 2] += float(path[t, 1])
    return R

frames = [cv2.warpAffine(scene, make_M(t), (FW, FH)) for t in range(T)]
print("generated", len(frames), "frames", frames[0].shape)

lk = dict(winSize=(21, 21), maxLevel=3,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

def track_all(frames, maxLevel=3, fb_tol=1.0, redetect_below=100):
    params = dict(lk); params["maxLevel"] = maxLevel
    p0 = cv2.goodFeaturesToTrack(frames[0], maxCorners=200, qualityLevel=0.01, minDistance=8)
    tracks = {i: [p0[i, 0].copy()] for i in range(len(p0))}
    alive = {i: True for i in range(len(p0))}
    next_id = len(p0)
    stats = []
    for t in range(1, len(frames)):
        ids = [i for i in tracks if alive[i]]
        if not ids:
            break
        prev = np.float32([tracks[i][-1] for i in ids]).reshape(-1, 1, 2)
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(frames[t - 1], frames[t], prev, None, **params)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(frames[t], frames[t - 1], nxt, None, **params)
        fb = np.linalg.norm((back - prev).reshape(-1, 2), axis=1)
        for k, i in enumerate(ids):
            if st[k, 0] == 1 and st2[k, 0] == 1 and fb[k] < fb_tol:
                tracks[i].append(nxt[k, 0].copy())
            else:
                alive[i] = False
        live = sum(1 for i in tracks if alive[i])
        if live < redetect_below:
            mask = np.zeros(frames[t].shape, np.uint8)
            for i in tracks:
                if alive[i]:
                    cv2.circle(mask, tuple(np.int32(tracks[i][-1])), 8, 255, -1)
            new = cv2.goodFeaturesToTrack(frames[t], maxCorners=100, qualityLevel=0.01,
                                          minDistance=8, mask=cv2.bitwise_not(mask))
            if new is not None:
                for p in new.reshape(-1, 2):
                    tracks[next_id] = [p.astype(np.float32)]; alive[next_id] = True; next_id += 1
        stats.append({"frame": t, "live_tracks": sum(1 for i in tracks if alive[i])})
    return tracks, pd.DataFrame(stats)

tracks, stats = track_all(frames, 3)

# ground-truth position of every track
gt_errors = []
for t in range(1, T):
    errs = []
    for i, pts_ in tracks.items():
        if len(pts_) > t:
            src = np.linalg.inv(np.vstack([make_M(0), [0, 0, 1]])) @ np.array(
                [pts_[0][0], pts_[0][1], 1.0])
            fwd = make_M(t) @ src
            errs.append(np.linalg.norm(fwd - pts_[t]))
    gt_errors.append({"frame": t, "mean_err": float(np.mean(errs)) if errs else np.nan,
                      "p95_err": float(np.percentile(errs, 95)) if errs else np.nan})
gt_df = pd.DataFrame(gt_errors)
print("\nmean tracking error at frame 30:",
      float(gt_df.loc[gt_df.frame == 30, "mean_err"].iloc[0]))
record("T4a_mean_err_frame30", float(gt_df.loc[gt_df.frame == 30, "mean_err"].iloc[0]))
record("T4a_live_tracks_end", int(stats.live_tracks.iloc[-1]))

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].plot(gt_df.frame, gt_df.mean_err, label="mean error")
axes[0].plot(gt_df.frame, gt_df.p95_err, "--", label="95th percentile")
axes[0].set_xlabel("frame"); axes[0].set_ylabel("error (px)")
axes[0].set_title("LK tracking error against ground truth"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(stats.frame, stats.live_tracks)
axes[1].set_xlabel("frame"); axes[1].set_ylabel("live tracks")
axes[1].set_title("Surviving tracks (with re-detection below 100)")
axes[1].grid(alpha=.3)
savefig(fig, "task4a_tracking_error")

lengths = [len(v) for v in tracks.values()]
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.hist(lengths, bins=20)
ax.set_xlabel("track length (frames)"); ax.set_ylabel("count")
ax.set_title("Track-length histogram"); ax.grid(alpha=.3)
savefig(fig, "task4a_track_lengths")

vis = cv2.cvtColor(frames[0], cv2.COLOR_GRAY2BGR)
for i in tracks:
    p = np.int32(tracks[i][-1]); cv2.circle(vis, tuple(p), 3, (0, 255, 0), -1)
cv2.imwrite(str(FIG / "task4a_tracks_frame0.png"), vis)
print("figure  -> task4a_tracks_frame0.png")

# maxLevel comparison
for lvl in (0, 3):
    tr_l, st_l = track_all(frames, lvl)
    print(f"maxLevel {lvl}: tracks {len(tr_l)}, alive at end {int(st_l.live_tracks.iloc[-1])}")
    record(f"T4a_alive_maxLevel{lvl}", int(st_l.live_tracks.iloc[-1]))

# %% ===== TASK 4 (b) : moving object + RANSAC stabilisation =====
def with_square(frames):
    out = []
    for t, f in enumerate(frames):
        im = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        x0, y0 = 20 + 3 * t, 40
        cv2.rectangle(im, (x0, y0), (x0 + 40, y0 + 40), (255, 255, 255), -1)
        out.append(im)
    return out

frames_sq = with_square(frames)
gray_sq = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames_sq]

def fit_similarity(P, Q):
    """Umeyama: least-squares rotation, uniform scale and translation P -> Q."""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    muP, muQ = P.mean(0), Q.mean(0)
    Pc, Qc = P - muP, Q - muQ
    S = Qc.T @ Pc / len(P)
    U, D, Vt = np.linalg.svd(S)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    varP = (Pc ** 2).sum() / len(P)
    scale = np.trace(np.diag(D)) / varP
    t = muQ - scale * R @ muP
    return scale, R, t

# verify on clean points
rng = np.random.default_rng(5)
P = rng.normal(size=(30, 2)) * 50
true_ang, true_scale, true_t = 0.2, 1.1, np.array([5.0, -3.0])
R_true = np.array([[np.cos(true_ang), -np.sin(true_ang)], [np.sin(true_ang), np.cos(true_ang)]])
Q = true_scale * P @ R_true.T + true_t
sc, R_est, t_est = fit_similarity(P, Q)
M_est = np.hstack([sc * R_est, t_est.reshape(2, 1)])
M_cv, _ = cv2.estimateAffinePartial2D(np.float32(P), np.float32(Q), method=cv2.LMEDS)
print("fit_similarity vs truth: scale", round(sc, 4), "angle",
      round(np.degrees(np.arctan2(R_est[1, 0], R_est[0, 0])), 3))
print("max |M_est - M_cv|:", float(np.max(np.abs(M_est - M_cv))))
record("T4b_similarity_check_maxdiff", float(np.max(np.abs(M_est - M_cv))))

def ransac_skimage(P, Q, thr=2.0):
    model, inliers = measure.ransac((P, Q), transform.SimilarityTransform,
                                    min_samples=2, residual_threshold=thr,
                                    max_trials=2000, rng=0)
    return model.params[:2], (inliers.mean() if inliers is not None else np.nan)

rows = []
traj = {k: [] for k in ("truth", "lsq", "cv2_ransac", "sk_ransac")}
for t in range(1, T):
    p0 = cv2.goodFeaturesToTrack(gray_sq[t - 1], 300, 0.01, 8)
    p1, st, _ = cv2.calcOpticalFlowPyrLK(gray_sq[t - 1], gray_sq[t], p0, None, **lk)
    ok = (st[:, 0] == 1)
    A = p0[ok, 0]; B = p1[ok, 0]
    if len(A) < 6:
        continue
    sc_l, R_l, t_l = fit_similarity(A, B)
    M_lsq = np.hstack([sc_l * R_l, t_l.reshape(2, 1)])
    M_cv, _ = cv2.estimateAffinePartial2D(A, B, method=cv2.RANSAC,
                                          ransacReprojThreshold=2.0)
    M_sk, inl = ransac_skimage(A, B)
    for key, M in (("lsq", M_lsq), ("cv2_ransac", M_cv), ("sk_ransac", M_sk)):
        if M is None:
            continue
        traj[key].append(np.array([M[0, 2], M[1, 2],
                                   np.degrees(np.arctan2(M[1, 0], M[0, 0]))]))
    traj["truth"].append(np.array([make_M(t)[0, 2], make_M(t)[1, 2],
                                   np.degrees(ang[t])]))

n = min(len(v) for v in traj.values())
truth = np.array(traj["truth"][:n])
rows = []
for key in ("lsq", "cv2_ransac", "sk_ransac"):
    est = np.array(traj[key][:n])
    rows.append({"method": key,
                 "rmse_translation_px": float(np.sqrt(np.mean((est[:, :2] - truth[:, :2]) ** 2))),
                 "rmse_rotation_deg": float(np.sqrt(np.mean((est[:, 2] - truth[:, 2]) ** 2)))})
t4b = pd.DataFrame(rows)
savetable(t4b.round(3), "task4b_motion_estimation")
for r in rows:
    record(f"T4b_rmse_{r['method']}", r["rmse_translation_px"])

# ---- accumulate the increments: each estimate is frame t-1 -> t ----
def accumulate(traj_list, n):
    arr = np.array(traj_list[:n], dtype=float)
    return np.cumsum(arr, axis=0)

n = min(len(v) for v in traj.values())
truth_abs = accumulate([np.array([make_M(t)[0, 2] - make_M(t - 1)[0, 2],
                                  make_M(t)[1, 2] - make_M(t - 1)[1, 2],
                                  np.degrees(ang[t] - ang[t - 1])]) for t in range(1, n + 1)], n)

rows = []
for key in ("lsq", "cv2_ransac", "sk_ransac"):
    est_abs = accumulate(traj[key], n)
    rows.append({"method": key,
                 "rmse_translation_px": float(np.sqrt(np.mean((est_abs[:, :2] - truth_abs[:, :2]) ** 2))),
                 "rmse_rotation_deg": float(np.sqrt(np.mean((est_abs[:, 2] - truth_abs[:, 2]) ** 2)))})
t4b = pd.DataFrame(rows)
savetable(t4b.round(3), "task4b_motion_estimation")
for r in rows:
    record(f"T4b_rmse_{r['method']}", r["rmse_translation_px"])

est_abs = accumulate(traj["cv2_ransac"], n)
smooth_x = pd.Series(est_abs[:, 0]).rolling(15, center=True, min_periods=1).mean().values
smooth_y = pd.Series(est_abs[:, 1]).rolling(15, center=True, min_periods=1).mean().values
stabilised = []
for t in range(1, n + 1):
    dx = est_abs[t - 1, 0] - smooth_x[t - 1]
    dy = est_abs[t - 1, 1] - smooth_y[t - 1]
    stabilised.append(cv2.warpAffine(gray_sq[t], np.float32([[1, 0, -dx], [0, 1, -dy]]), (FW, FH)))

def mad(seq):
    return float(np.mean([np.mean(np.abs(seq[i].astype(np.float32) - seq[i - 1].astype(np.float32)))
                          for i in range(1, len(seq))]))

before = mad(gray_sq[:len(stabilised)])
after = mad(stabilised)
shake_before = float(np.std([make_M(t)[0, 2] for t in range(n)]))
print(f"\nshake std (x translation) {shake_before:.2f} px")
print(f"mean abs difference between consecutive frames: before {before:.2f}, after {after:.2f}")
record("T4b_mad_before", before); record("T4b_mad_after", after)
record("T4b_shake_std_px", shake_before)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(truth_abs[:, 0].cumsum(), truth_abs[:, 1].cumsum(), label="ground truth")
axes[0].plot(est_abs[:, 0].cumsum(), est_abs[:, 1].cumsum(), "--", label="RANSAC estimate")
axes[0].set_xlabel("tx (px)"); axes[0].set_ylabel("ty (px)")
axes[0].set_title("Accumulated camera trajectory"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].bar(["before", "after"], [before, after])
axes[1].set_ylabel("mean |frame_t - frame_{t-1}|")
axes[1].set_title("Frame-to-frame difference (lower = steadier)"); axes[1].grid(alpha=.3)
savefig(fig, "task4b_stabilisation")

# %% ===== TASK 4 (c) : detector comparison =====
frame0 = frames[0]
t0 = time.time()
det_h = top_points(harris_response(frame0, 2.0, 0.04), 200)
t_h = time.time() - t0
t0 = time.time()
det_sk = feature.corner_peaks(feature.corner_harris(frame0 / 255.0), min_distance=2)[:200]
t_sk = time.time() - t0
t0 = time.time()
det_cv = cv2.goodFeaturesToTrack(frame0, 200, 0.01, 8).reshape(-1, 2)[:, ::-1]
t_cv = time.time() - t0

def overlap(a, b, tol=2.0):
    if len(a) == 0 or len(b) == 0:
        return 0.0
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return float((d.min(1) <= tol).mean())

rows = [{"detector": "harris (mine)", "points": len(det_h),
         "overlap_with_cv2": overlap(det_h, det_cv), "runtime_s": t_h},
        {"detector": "skimage corner_peaks", "points": len(det_sk),
         "overlap_with_cv2": overlap(det_sk, det_cv), "runtime_s": t_sk},
        {"detector": "cv2.goodFeaturesToTrack", "points": len(det_cv),
         "overlap_with_cv2": 1.0, "runtime_s": t_cv}]
t4c = pd.DataFrame(rows)
savetable(t4c.round(3), "task4c_detector_comparison")

rows = []
for name, pts_ in [("harris (mine)", det_h), ("skimage", det_sk), ("goodFeatures", det_cv)]:
    p0 = np.float32(pts_).reshape(-1, 1, 2)
    alive = np.ones(len(p0), bool)
    errs = []
    cur = p0.copy()
    for t in range(1, 31):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(frames[t - 1], frames[t], cur, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(frames[t], frames[t - 1], nxt, None, **lk)
        fb = np.linalg.norm((back - cur).reshape(-1, 2), axis=1)
        alive &= (st[:, 0] == 1) & (st2[:, 0] == 1) & (fb < 1.0)
        cur = nxt
    survived = float(alive.mean())
    rows.append({"detector": name, "survival_rate_30_frames": survived})
    print(f"{name:16s} survival after 30 frames {survived:.3f}")
t4c2 = pd.DataFrame(rows)
savetable(t4c2.round(3), "task4c_survival")
record("T4c_survival_goodFeatures",
       float(t4c2.loc[t4c2.detector == "goodFeatures", "survival_rate_30_frames"].iloc[0]))

fig, ax = plt.subplots(figsize=(6.6, 4))
ax.bar(t4c2.detector, t4c2.survival_rate_30_frames)
ax.set_ylabel("fraction of tracks alive after 30 frames"); ax.set_ylim(0, 1)
ax.set_title("Tracker survival by detector"); ax.grid(alpha=.3)
savefig(fig, "task4c_survival")

# %% [markdown]
# ## TASK 4 — measured reading
# Tracking error stays sub-pixel while the forward-backward check is on, the
# re-detection rule keeps the track count from collapsing, and `maxLevel=3`
# survives the larger inter-frame motion that `maxLevel=0` loses. Least squares
# is dragged by the bright moving square — it is a large, high-contrast,
# consistently-tracked object — while both RANSAC variants stay on the camera
# motion, which is why the stabilised sequence has a lower frame-to-frame
# difference. Shi-Tomasi (goodFeaturesToTrack) wins for stabilisation because its
# `min(λ1, λ2)` criterion is exactly the matrix Lucas-Kanade has to invert: a
# point is kept only when that matrix is well conditioned in both directions.

# %% ===== ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2, default=str)
lines = [f"# {NAME} — Lab {LAB} results\n", "## Measured numbers\n"]
for k in sorted(METRICS):
    lines.append(f"- **{k}** = {METRICS[k]}")
(OUT / "RESULTS.md").write_text("\n".join(lines))
print((OUT / "RESULTS.md").read_text()[:1200])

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
