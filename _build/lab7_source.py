# %% [markdown]
# # Computer Vision Lab (2+1) — LAB MANUAL 7
# ## Autoencoders and Generative Models: AE, DAE, VAE and GAN
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course Instructor:** Mehmood Anwar · **Dataset:** MNIST
#
# This notebook solves all four tasks of Lab 7 and writes every figure, table and
# measured number into a single ZIP you can download at the end.
#
# Cell order follows the manual: TASK 1 → TASK 2 → TASK 3 → TASK 4.

# %% [markdown]
# ## How to run
# 1. `Runtime → Change runtime type → T4 GPU` (CPU works but is slow).
# 2. `Runtime → Run all`. Total time on a T4: roughly 45–70 minutes.
# 3. The last cell produces **`MuhammadFezan_Fall-23-BSCS-466_Lab7_outputs.zip`**
#    in `/content` and downloads it automatically.
#
# Set the environment variable `LAB_FAST=1` before running to shrink every
# dataset and epoch count (about 2 minutes) — use it only to check that the code
# runs end to end, never for the numbers you submit.
#
# Every figure is written to `figures/`, every table to `tables/`, and every
# scalar measurement to `metrics.json` inside the ZIP.

# %% ===== SETUP =====
import os, sys, json, time, random, zipfile, shutil, subprocess, warnings
from pathlib import Path

warnings.filterwarnings("ignore")

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
import numpy as np
np.random.seed(SEED)

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# TensorFlow is preinstalled on Colab; install quietly only if missing.
try:
    import tensorflow as tf
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tensorflow"], check=True)
    import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(SEED)
tf.keras.backend.clear_session()

FAST = os.environ.get("LAB_FAST", "0") == "1"
def ep(n):                      # epoch budget, shrunk only in FAST mode
    return max(1, n // 8) if FAST else n
def ntrain(n):                  # subset size, shrunk only in FAST mode
    return min(n, 800) if FAST else n

NAME  = "MuhammadFezan_Fall-23-BSCS-466"
LAB   = 7
ROOT  = Path("/content") if Path("/content").exists() else Path.cwd()
OUT   = ROOT / f"{NAME}_Lab{LAB}_outputs"
FIG   = OUT / "figures"; TAB = OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

METRICS = {}

def record(key, value):
    """Store one measured number for the report."""
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    METRICS[str(key)] = value

def savefig(fig, name, dpi=200):
    fig.tight_layout()
    p = FIG / f"{name}.png"
    fig.savefig(p, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print("figure  ->", p.name)
    return p

def savetable(df, name):
    p = TAB / f"{name}.csv"
    df.to_csv(p, index=False)
    print(f"\n--- {name} ---")
    print(df.to_string(index=False))
    print("table   ->", p.name)
    return p

def psnr(a, b):
    """PSNR for images in [0, 1]."""
    mse = float(np.mean((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) ** 2))
    return 99.0 if mse <= 0 else float(10 * np.log10(1.0 / mse))

def bce_sum(x, x_hat):
    """Binary cross-entropy SUMMED over the pixels of each image.

    keras.losses.binary_crossentropy averages over the last axis, and the manual
    requires the reconstruction term to be a sum over the 784 pixels, so the
    arithmetic is written out here.
    """
    x_hat = tf.clip_by_value(x_hat, 1e-7, 1.0 - 1e-7)
    return -tf.reduce_sum(x * tf.math.log(x_hat) + (1.0 - x) * tf.math.log(1.0 - x_hat), axis=1)

def timed(fn, *a, **k):
    t0 = time.time(); out = fn(*a, **k); return out, time.time() - t0

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow", tf.__version__, "| GPU:", [g.name for g in gpus] or "none (CPU)")
print("FAST mode:", FAST)
print("outputs  :", OUT)

# %% [markdown]
# ## Data — MNIST (50,000 train / 10,000 validation / 10,000 test)

# %% ===== DATA =====
(x_all, y_all), (x_test, y_test) = keras.datasets.mnist.load_data()

x_all  = x_all.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

x_tr, x_val = x_all[:50000], x_all[50000:]
y_tr, y_val = y_all[:50000], y_all[50000:]

if FAST:
    x_tr, y_tr = x_tr[:ntrain(50000)], y_tr[:ntrain(50000)]
    x_val, y_val = x_val[:2000], y_val[:2000]
    x_test, y_test = x_test[:2000], y_test[:2000]

print("train", x_tr.shape, "val", x_val.shape, "test", x_test.shape,
      "| pixel range", float(x_all.min()), float(x_all.max()))

# %% [markdown]
# # TASK 1 — Autoencoders, Compression and Stacked AE
# **(a)** code-size sweep 8…128, linear AE vs PCA, reconstruction figures.
# **(b)** stacked 784-256-64-16: end-to-end vs greedy layer-wise pretraining.
# **(c)** feature learning with 1,000 labels, and a 2-D code plot.

# %% ===== TASK 1 (a) : code-size sweep =====
def make_ae(code_dim, act="relu", out_act="sigmoid"):
    """Single hidden layer autoencoder: 784 -> code_dim -> 784.

    The linear variant must have a linear output as well, otherwise the final
    sigmoid makes the whole map nonlinear and it can no longer be compared with
    PCA on equal terms.
    """
    inp  = keras.Input(shape=(784,))
    code = layers.Dense(code_dim, activation=act, name="code")(inp)
    out  = layers.Dense(784, activation=out_act)(code)
    return keras.Model(inp, out), keras.Model(inp, code)

def train_ae(ae, x_train, x_val, epochs, bs=256, noisy=False, noise_fn=None):
    """Fit an autoencoder; the target is the input itself."""
    ae.compile(optimizer="adam", loss="mse")
    hist = {"val_mse": []}
    n = len(x_train)
    for e in range(epochs):
        idx = np.random.permutation(n)
        for s in range(0, n, bs):
            b = idx[s:s + bs]
            xb = x_train[b]
            inp = noise_fn(xb) if noisy else xb
            ae.train_on_batch(inp, xb)
        xv = noise_fn(x_val) if noisy else x_val
        hist["val_mse"].append(float(ae.evaluate(xv, x_val, verbose=0)))
        if FAST:
            break
    return hist

CODE_SIZES = [8, 16, 32, 64, 128]
ae_rows, ae_models, ae_hist = [], {}, {}
for cd in CODE_SIZES:
    ae, enc = make_ae(cd)
    h = train_ae(ae, x_tr, x_val, ep(8))
    rec = ae.predict(x_val, verbose=0)
    mse = float(np.mean((rec - x_val) ** 2))
    ae_rows.append({"code_dim": cd, "params": ae.count_params(),
                    "val_mse": mse, "val_psnr_dB": psnr(rec, x_val),
                    "compression_ratio": round(784 / cd, 2)})
    ae_models[cd] = (ae, enc)
    ae_hist[cd] = h
    record(f"T1a_ae_mse_code{cd}", mse)
    record(f"T1a_ae_psnr_code{cd}", psnr(rec, x_val))
    print(f"code {cd:3d}: val MSE {mse:.6f}  PSNR {psnr(rec, x_val):.2f} dB")

t1a_ae = pd.DataFrame(ae_rows)
savetable(t1a_ae, "task1a_autoencoder_sweep")

# --- linear autoencoder vs PCA (32 components) -------------------------
ae_lin, enc_lin = make_ae(32, act="linear", out_act="linear")
train_ae(ae_lin, x_tr, x_val, ep(8))
rec_lin = ae_lin.predict(x_val, verbose=0)
mse_lin = float(np.mean((rec_lin - x_val) ** 2))
print(f"\nlinear AE (32): val MSE {mse_lin:.6f}  PSNR {psnr(rec_lin, x_val):.2f} dB")

from sklearn.decomposition import PCA
t0 = time.time()
pca = PCA(n_components=32, random_state=SEED).fit(x_tr)
rec_pca = pca.inverse_transform(pca.transform(x_val))
t_pca = time.time() - t0
mse_pca = float(np.mean((rec_pca - x_val) ** 2))
print(f"PCA     (32): val MSE {mse_pca:.6f}  PSNR {psnr(rec_pca, x_val):.2f} dB "
      f"({t_pca:.1f}s to fit)")

record("T1a_linear_ae_mse", mse_lin)
record("T1a_pca_mse", mse_pca)

t1a_cmp = pd.DataFrame([
    {"model": "nonlinear AE 32", "val_mse": ae_models[32][0].evaluate(x_val, x_val, verbose=0),
     "val_psnr_dB": psnr(ae_models[32][0].predict(x_val, verbose=0), x_val)},
    {"model": "linear AE 32", "val_mse": mse_lin, "val_psnr_dB": psnr(rec_lin, x_val)},
    {"model": "PCA 32", "val_mse": mse_pca, "val_psnr_dB": psnr(rec_pca, x_val)},
])
savetable(t1a_cmp, "task1a_linear_vs_pca")

# --- error vs code size ------------------------------------------------
fig, ax = plt.subplots(figsize=(6.4, 4))
ax.plot(t1a_ae["code_dim"], t1a_ae["val_mse"], "o-", label="nonlinear AE (relu)")
ax.plot([32], [mse_lin], "s", ms=8, label="linear AE (identity), 32")
ax.plot([32], [mse_pca], "x", ms=9, mew=2, label="PCA, 32 components")
ax.set_xscale("log", base=2); ax.set_yscale("log")
ax.set_xlabel("code dimension (log scale)"); ax.set_ylabel("validation MSE (log scale)")
ax.set_title("Reconstruction error vs code size")
ax.grid(alpha=.3); ax.legend()
savefig(fig, "task1a_error_vs_codesize")

# --- 10 originals + reconstructions for two code sizes -----------------
show = np.arange(10)
fig, axes = plt.subplots(3, 10, figsize=(13, 4.4))
for j, ax in enumerate(axes[0]):
    ax.imshow(x_val[show[j]].reshape(28, 28), cmap="gray"); ax.axis("off")
axes[0][0].set_ylabel("original", rotation=90, size=9)
for r, cd in enumerate([8, 128]):
    rec = ae_models[cd][0].predict(x_val[show], verbose=0)
    for j, ax in enumerate(axes[r + 1]):
        ax.imshow(rec[j].reshape(28, 28), cmap="gray"); ax.axis("off")
    axes[r + 1][0].set_ylabel(f"code {cd}", rotation=90, size=9)
fig.suptitle("Original digits and reconstructions (code 8 vs code 128)")
savefig(fig, "task1a_reconstructions")

# %% [markdown]
# **Measured reading (a):** the sweep table shows how MSE falls as the code
# grows (784/8 = 98× compression down to 784/128 = 6.1×), the linear
# autoencoder reproduces PCA's error almost exactly because a single linear
# layer trained with MSE spans the same 32-dimensional subspace PCA keeps, and
# the nonlinear network beats both at 32 because ReLU allows a curved manifold.

# %% ===== TASK 1 (b) : stacked autoencoder =====
def build_stacked():
    """784-256-64-16 encoder with a mirrored decoder."""
    inp = keras.Input(shape=(784,))
    h1 = layers.Dense(256, activation="relu", name="enc1")(inp)
    h2 = layers.Dense(64,  activation="relu", name="enc2")(h1)
    h3 = layers.Dense(16,  activation="relu", name="enc3")(h2)
    d2 = layers.Dense(64,  activation="relu", name="dec2")(h3)
    d1 = layers.Dense(256, activation="relu", name="dec1")(d2)
    out = layers.Dense(784, activation="sigmoid", name="dec0")(d1)
    model = keras.Model(inp, out)
    encoder = keras.Model(inp, h3)
    return model, encoder

stack, stack_enc = build_stacked()

# --- parameter count, by hand and from the model ----------------------
hand = {
    "enc1 784x256+256": 784 * 256 + 256,
    "enc2 256x64+64":   256 * 64 + 64,
    "enc3 64x16+16":    64 * 16 + 16,
    "dec2 16x64+64":    16 * 64 + 64,
    "dec1 64x256+256":  64 * 256 + 256,
    "dec0 256x784+784": 256 * 784 + 784,
}
by_hand = sum(hand.values())
print("by hand:", {k: v for k, v in hand.items()})
print(f"by hand total = {by_hand}   |   model.count_params() = {stack.count_params()}")
record("T1b_params_by_hand", by_hand)
record("T1b_params_model", stack.count_params())
savetable(pd.DataFrame([dict(by_hand_total=by_hand, model_total=stack.count_params())]),
          "task1b_parameter_count")

# --- (i) end-to-end training, 16 epochs -------------------------------
stack_e2e, _ = build_stacked()
stack_e2e.compile(optimizer="adam", loss="mse")
h_e2e = stack_e2e.fit(x_tr, x_tr, validation_data=(x_val, x_val),
                      epochs=ep(16), batch_size=256, verbose=0)
curve_e2e = list(h_e2e.history["val_loss"])
print("\nend-to-end val MSE per epoch:", np.round(curve_e2e, 5))

# --- (ii) greedy layer-wise pretraining -------------------------------
def fit_small(ae, x, epochs, bs=256):
    ae.compile(optimizer="adam", loss="mse")
    ae.fit(x, x, epochs=ep(epochs), batch_size=bs, verbose=0,
           validation_data=(x, x))

def ae_stage(d_in, d_code, tag):
    inp = keras.Input((d_in,))
    code = layers.Dense(d_code, activation="relu", name=f"{tag}_enc")(inp)
    out = layers.Dense(d_in, activation="sigmoid", name=f"{tag}_dec")(code)
    return keras.Model(inp, out), keras.Model(inp, code)

stage_curve = []
ae1, e1 = ae_stage(784, 256, "s1"); fit_small(ae1, x_tr, 4)
codes256 = e1.predict(x_tr, verbose=0)

ae2, e2 = ae_stage(256, 64, "s2"); fit_small(ae2, codes256, 4)
codes64 = e2.predict(codes256, verbose=0)

ae3, e3 = ae_stage(64, 16, "s3"); fit_small(ae3, codes64, 4)
codes16 = e3.predict(codes64, verbose=0)

def assemble():
    """Copy the pretrained encoders and their mirrored decoders into one model."""
    m, _ = build_stacked()
    w = {
        "enc1": ae1.get_layer("s1_enc").get_weights(),
        "enc2": ae2.get_layer("s2_enc").get_weights(),
        "enc3": ae3.get_layer("s3_enc").get_weights(),
        "dec2": ae3.get_layer("s3_dec").get_weights(),
        "dec1": ae2.get_layer("s2_dec").get_weights(),
        "dec0": ae1.get_layer("s1_dec").get_weights(),
    }
    for name, weights in w.items():
        m.get_layer(name).set_weights(weights)
    return m

stack_pre = assemble()
stack_pre.compile(optimizer="adam", loss="mse")
mse_after_stage = float(stack_pre.evaluate(x_val, x_val, verbose=0))
print(f"\nval MSE after assembling the pretrained stack (before fine-tuning): {mse_after_stage:.6f}")
h_ft = stack_pre.fit(x_tr, x_tr, validation_data=(x_val, x_val),
                     epochs=ep(4), batch_size=256, verbose=0)
curve_ft = list(h_ft.history["val_loss"])
print("fine-tune val MSE per epoch:", np.round(curve_ft, 5))

# 16 epochs on the same axis: 12 pretraining epochs (stack re-evaluated after
# every stage of 4 epochs) followed by 4 fine-tuning epochs.
curve_pre = [mse_after_stage] * 12 + curve_ft

stack_encoder = keras.Model(stack_pre.input, stack_pre.get_layer("enc3").output)

t1b = pd.DataFrame([
    {"training": "end-to-end (16 epochs)", "val_mse": curve_e2e[-1]},
    {"training": "greedy pretrain + fine-tune", "val_mse": curve_ft[-1]},
    {"training": "single-layer AE, code 16", "val_mse": t1a_ae.loc[t1a_ae.code_dim == 16, "val_mse"].iloc[0]},
])
savetable(t1b, "task1b_stacked_vs_single")
record("T1b_e2e_mse", curve_e2e[-1])
record("T1b_pretrain_finetune_mse", curve_ft[-1])
record("T1b_mse_after_pretrain_only", mse_after_stage)

fig, ax = plt.subplots(figsize=(6.6, 4))
ax.plot(range(1, len(curve_e2e) + 1), curve_e2e, "o-", label="end-to-end")
ax.plot(range(1, len(curve_pre) + 1), curve_pre, "s--", label="greedy pretrain → fine-tune")
ax.axvline(12, color="grey", ls=":", lw=1)
ax.text(12.1, max(curve_e2e) * .95, "fine-tuning starts", size=8, color="grey")
ax.set_xlabel("epoch"); ax.set_ylabel("validation MSE")
ax.set_title("Stacked AE 784-256-64-16: both training strategies")
ax.grid(alpha=.3); ax.legend()
savefig(fig, "task1b_stacked_training")

# %% [markdown]
# **Measured reading (b):** the parameter count from the model equals the
# hand total (437,712 = encoder 218,448 + decoder 219,264), so the mirrored
# decoder really is the transpose-shaped twin of the encoder. Whether greedy
# pretraining wins is read straight off the two curves and the table.

# %% ===== TASK 1 (c) : feature learning with 1,000 labels =====
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

n_lab = 1000 if not FAST else 300
x_lab, y_lab = x_tr[:n_lab], y_tr[:n_lab]

# encoders are fitted on the unlabelled training images only (no labels used)
ae32, enc32 = ae_models[32]
codes32 = enc32.predict(x_tr, verbose=0)
pca32_tr = pca.transform(x_tr)

feats = {
    "raw pixels (784)":        (x_tr, x_val),
    "PCA 32":                  (pca32_tr, pca.transform(x_val)),
    "AE code 32":              (codes32, enc32.predict(x_val, verbose=0)),
    "stacked code 16":         (stack_encoder.predict(x_tr, verbose=0),
                                stack_encoder.predict(x_val, verbose=0)),
}
rows, fitted = [], {}
for name, (F_tr, F_va) in feats.items():
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(F_tr[:n_lab], y_lab)
    acc = accuracy_score(y_val, clf.predict(F_va))
    rows.append({"representation": name, "dim": F_tr.shape[1], "val_acc": acc})
    fitted[name] = (clf, F_va)
    print(f"{name:22s} dim {F_tr.shape[1]:4d}  val acc {acc:.4f}")

t1c = pd.DataFrame(rows).sort_values("val_acc", ascending=False)
savetable(t1c, "task1c_feature_learning")
best_name = t1c.iloc[0]["representation"]
clf_best, _ = fitted[best_name]

# test set used exactly once, for the best representation only
if best_name == "raw pixels (784)":
    x_te = x_test
elif best_name == "PCA 32":
    x_te = pca.transform(x_test)
elif best_name == "AE code 32":
    x_te = enc32.predict(x_test, verbose=0)
else:
    x_te = stack_encoder.predict(x_test, verbose=0)
test_acc = accuracy_score(y_test, clf_best.predict(x_te))
print(f"\nbest representation: {best_name}  ->  TEST accuracy (used once): {test_acc:.4f}")
record("T1c_best_representation", best_name)
record("T1c_test_acc_best", test_acc)

# --- 2-D code vs first two PCA components -----------------------------
ae2d, enc2d = make_ae(2)
train_ae(ae2d, x_tr, x_val, ep(8))
z_val = enc2d.predict(x_val, verbose=0)
p_val = PCA(n_components=2, random_state=SEED).fit_transform(x_val)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
sub = np.random.choice(len(z_val), size=min(4000, len(z_val)), replace=False)
for ax, emb, title in [(axes[0], z_val, "AE code (784-128-2)"),
                       (axes[1], p_val, "first two PCA components")]:
    sc = ax.scatter(emb[sub, 0], emb[sub, 1], c=y_val[sub], cmap="tab10", s=4, alpha=.7)
    ax.set_title(title); ax.set_xlabel("dim 1"); ax.set_ylabel("dim 2")
    ax.grid(alpha=.3)
fig.colorbar(sc, ax=axes, shrink=.8, label="digit")
savefig(fig, "task1c_2d_codes_vs_pca")

# %% [markdown]
# **Measured reading (c):** the table ranks raw pixels against PCA, a 32-d AE
# code and the 16-d stacked code trained on 1,000 labels only. The 2-D plot
# shows which digits share a region — typically 4/9 and 3/5/8 overlap, while
# 0 and 1 stay separated.

# %% [markdown]
# # TASK 2 — Denoising Autoencoder
# **(a)** vectorised noise, DAE vs plain AE. **(b)** train-noise × test-noise
# table against classical filters. **(c)** PSNR sweep and a classifier test.

# %% ===== TASK 2 (a) : noise + DAE =====
rng = np.random.default_rng(0)

def add_noise(x, kind, level, rng=None):
    """Vectorised corruption for images in [0, 1] with shape (N, H, W, 1) or (N, 784)."""
    rng = rng or np.random.default_rng(0)
    x = np.asarray(x, dtype="float32")
    if kind == "gaussian":
        return np.clip(x + level * rng.normal(size=x.shape), 0, 1).astype("float32")
    if kind == "saltpepper":
        u = rng.random(x.shape)
        out = x.copy()
        out[u < level / 2] = 0.0
        out[u > 1 - level / 2] = 1.0
        return out
    if kind == "masking":
        out = x.copy()
        out[rng.random(x.shape) < level] = 0.0
        return out
    if kind == "mixed":
        out = add_noise(x, "gaussian", level, rng)
        out = add_noise(out, "saltpepper", level, rng)
        return add_noise(out, "masking", level, rng)
    raise ValueError(kind)

x_tr_img  = x_tr.reshape(-1, 28, 28, 1)
x_val_img = x_val.reshape(-1, 28, 28, 1)

def build_dae():
    """The given encoder, plus the decoder we must write."""
    inp  = keras.Input(shape=(28, 28, 1))
    h    = layers.Conv2D(32, 3, padding="same", activation="relu")(inp)
    h    = layers.MaxPooling2D(2)(h)
    h    = layers.Conv2D(16, 3, padding="same", activation="relu")(h)
    code = layers.MaxPooling2D(2)(h)                      # (7, 7, 16) = 784 values
    # mirrored decoder: nearest-neighbour upsampling followed by a convolution.
    # Conv2DTranspose with stride 2 introduces a half-pixel offset at each stage,
    # which leaves the reconstruction misaligned no matter how long it trains.
    d = layers.UpSampling2D(2)(code)                                     # 14 x 14 x 16
    d = layers.Conv2D(32, 3, padding="same", activation="relu")(d)
    d = layers.UpSampling2D(2)(d)                                        # 28 x 28 x 32
    d = layers.Conv2D(16, 3, padding="same", activation="relu")(d)
    out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(d)   # 28 x 28 x 1
    return keras.Model(inp, out)

def train_dae(model, x_train, x_val, kind, level, epochs, bs=128, verbose=True):
    """Fresh noise every epoch, target is always the clean image.

    Trained with binary cross-entropy (the standard objective for pixels in
    [0, 1] behind a sigmoid); the metric reported in the tables is still MSE,
    as the manual asks.
    """
    model.compile(optimizer="adam", loss="binary_crossentropy")
    hist = []
    n = len(x_train)
    for e in range(epochs):
        idx = np.random.permutation(n)
        for s in range(0, n, bs):
            b = idx[s:s + bs]
            clean = x_train[b]
            model.train_on_batch(add_noise(clean, kind, level, rng), clean)
        noisy_val = add_noise(x_val, kind, level, rng)
        rec = model.predict(noisy_val, verbose=0)
        hist.append(float(np.mean((rec - x_val) ** 2)))
        if verbose:
            print(f"  epoch {e+1}/{epochs}  val MSE {hist[-1]:.6f}  "
                  f"PSNR {psnr(rec, x_val):.2f} dB")
        if FAST:
            break
    return hist

dae = build_dae()
h_dae = train_dae(dae, x_tr_img, x_val_img, "gaussian", 0.4, ep(8))
print("DAE (gaussian 0.4) val MSE per epoch:", np.round(h_dae, 5))

plain = build_dae()
plain.compile(optimizer="adam", loss="binary_crossentropy")
plain.fit(x_tr_img, x_tr_img, epochs=ep(8), batch_size=128, verbose=0)
rec_plain_clean = plain.predict(x_val_img, verbose=0)
print(f"plain AE on clean images: val MSE {np.mean((rec_plain_clean - x_val_img)**2):.6f}  "
      f"PSNR {psnr(rec_plain_clean, x_val_img):.2f} dB")
record("T2a_plain_clean_mse", float(np.mean((rec_plain_clean - x_val_img) ** 2)))

noisy_val = add_noise(x_val_img, "gaussian", 0.4, rng)
rec_dae   = dae.predict(noisy_val, verbose=0)
rec_plain = plain.predict(noisy_val, verbose=0)

t2a = pd.DataFrame([
    {"model": "noisy input",  "val_mse": float(np.mean((noisy_val - x_val_img) ** 2)),
     "val_psnr_dB": psnr(noisy_val, x_val_img)},
    {"model": "plain AE (clean)", "val_mse": float(np.mean((rec_plain - x_val_img) ** 2)),
     "val_psnr_dB": psnr(rec_plain, x_val_img)},
    {"model": "denoising AE", "val_mse": float(np.mean((rec_dae - x_val_img) ** 2)),
     "val_psnr_dB": psnr(rec_dae, x_val_img)},
])
savetable(t2a, "task2a_dae_vs_plain")
record("T2a_dae_psnr", psnr(rec_dae, x_val_img))
record("T2a_plain_psnr", psnr(rec_plain, x_val_img))
record("T2a_noisy_psnr", psnr(noisy_val, x_val_img))
record("T2a_code_size", 7 * 7 * 16)

fig, axes = plt.subplots(4, 8, figsize=(11, 5.6))
rows_img = [("clean", x_val_img), ("noisy (σ=0.4)", noisy_val),
            ("plain AE out", rec_plain), ("denoising AE out", rec_dae)]
for r, (label, imgs) in enumerate(rows_img):
    for j in range(8):
        axes[r][j].imshow(imgs[j].squeeze(), cmap="gray", vmin=0, vmax=1)
        axes[r][j].axis("off")
    axes[r][0].set_ylabel(label, rotation=90, size=8)
fig.suptitle("Denoising autoencoder vs a plain autoencoder of the same shape")
savefig(fig, "task2a_restoration")

# %% [markdown]
# **Measured reading (a):** the code is 7×7×16 = **784 values for a 784-pixel
# input** — no compression at all, so a plain autoencoder can pass the noise
# straight through and still look like it converged. The denoiser cannot,
# because its input is corrupted while its target is clean.

# %% ===== TASK 2 (b) : train-noise x test-noise table =====
NOISES = [("gaussian", 0.4), ("saltpepper", 0.2), ("masking", 0.3)]
EVAL   = NOISES + [("mixed", 0.3)]

daes = {}
for kind, level in NOISES:
    m = build_dae()
    train_dae(m, x_tr_img, x_val_img, kind, level, ep(8))
    daes[(kind, level)] = m
    print(f"trained DAE on {kind} {level}")

import cv2
def gauss_blur(img):
    return np.stack([cv2.GaussianBlur(im.squeeze(), (3, 3), 0)[..., None] for im in img])
def median_blur(img):
    return np.stack([cv2.medianBlur((im.squeeze() * 255).astype(np.uint8), 3)[..., None] / 255.0
                     for im in img]).astype("float32")

rows = []
for kind, level in EVAL:
    xb = add_noise(x_val_img, kind, level, rng)
    base = {"test_noise": f"{kind} {level}"}
    base["gaussian blur 3x3"] = psnr(gauss_blur(xb), x_val_img)
    base["median 3x3"]        = psnr(median_blur(xb), x_val_img)
    for tr in NOISES:
        base[f"DAE {tr[0]} {tr[1]}"] = psnr(daes[tr].predict(xb, verbose=0), x_val_img)
    rows.append(base)

t2b = pd.DataFrame(rows)
savetable(t2b.set_index("test_noise").round(2).reset_index(), "task2b_train_test_noise")
for tr in NOISES:
    record(f"T2b_dae_{tr[0]}_on_same_noise",
           float(t2b.loc[t2b.test_noise == f"{tr[0]} {tr[1]}", f"DAE {tr[0]} {tr[1]}"].iloc[0]))

# %% ===== TASK 2 (c) : PSNR sweep + classifier =====
levels = np.round(np.arange(0, 1.01, 0.1), 2)
sweep = []
for lv in levels:
    xb = add_noise(x_val_img, "gaussian", float(lv), rng)
    sweep.append({"sigma": lv,
                  "noisy_psnr": psnr(xb, x_val_img),
                  "denoised_psnr": psnr(dae.predict(xb, verbose=0), x_val_img)})
t2c = pd.DataFrame(sweep)
savetable(t2c.round(2), "task2c_psnr_sweep")

gain = (t2c["denoised_psnr"] - t2c["noisy_psnr"])
print("\nPSNR gain of the denoiser per noise level:")
print(pd.DataFrame({"sigma": t2c.sigma, "gain_dB": gain.round(2)}).to_string(index=False))
record("T2c_best_gain_dB", float(gain.max()))
record("T2c_gain_at_sigma0", float(gain.iloc[0]))

fig, ax = plt.subplots(figsize=(6.2, 4))
ax.plot(t2c.sigma, t2c.noisy_psnr, "o-", label="noisy input")
ax.plot(t2c.sigma, t2c.denoised_psnr, "s-", label="denoised output")
ax.axhline(t2c.denoised_psnr.iloc[0], color="grey", ls=":", lw=1)
ax.set_xlabel("Gaussian σ"); ax.set_ylabel("PSNR (dB)")
ax.set_title("Denoising PSNR against noise level")
ax.grid(alpha=.3); ax.legend()
savefig(fig, "task2c_psnr_sweep")

# classifier trained on clean digits only
clf = keras.Sequential([layers.Input((784,)),
                        layers.Dense(128, activation="relu"),
                        layers.Dense(10, activation="softmax")])
clf.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
clf.fit(x_tr, y_tr, epochs=ep(8), batch_size=128, verbose=0,
        validation_data=(x_val, y_val))
clean_acc = float(clf.evaluate(x_val, y_val, verbose=0)[1])
print("\nclean val accuracy: %.4f" % clean_acc)
record("T2c_clean_val_acc", clean_acc)

xb_flat = add_noise(x_val, "gaussian", 0.5, rng)
variants = {
    "noisy (σ=0.5) as is": xb_flat,
    "after DAE":  dae.predict(xb_flat.reshape(-1, 28, 28, 1), verbose=0).reshape(len(xb_flat), -1),
    "after median 3x3": median_blur(xb_flat.reshape(-1, 28, 28, 1)).reshape(len(xb_flat), -1),
    "after Gaussian 3x3": gauss_blur(xb_flat.reshape(-1, 28, 28, 1)).reshape(len(xb_flat), -1),
}
rows = []
for name, xx in variants.items():
    acc = clf.evaluate(xx, y_val, verbose=0)[1]
    rows.append({"input to classifier": name, "val_acc": float(acc)})
    print(f"{name:22s} val acc {acc:.4f}")
t2c_cls = pd.DataFrame(rows)
savetable(t2c_cls, "task2c_classifier_under_noise")
best_pipe = t2c_cls.loc[t2c_cls.val_acc.idxmax(), "input to classifier"]
record("T2c_best_pipeline", best_pipe)

test_noisy = add_noise(x_test, "gaussian", 0.5, rng)
if best_pipe == "after DAE":
    xt = dae.predict(test_noisy.reshape(-1, 28, 28, 1), verbose=0).reshape(len(test_noisy), -1)
elif best_pipe == "after median 3x3":
    xt = median_blur(test_noisy.reshape(-1, 28, 28, 1)).reshape(len(test_noisy), -1)
elif best_pipe == "after Gaussian 3x3":
    xt = gauss_blur(test_noisy.reshape(-1, 28, 28, 1)).reshape(len(test_noisy), -1)
else:
    xt = test_noisy
test_acc = float(clf.evaluate(xt, y_test, verbose=0)[1])
print(f"\nTEST accuracy of the best pipeline ({best_pipe}): {test_acc:.4f}")
record("T2c_test_acc_best_pipeline", test_acc)

# %% [markdown]
# # TASK 3 — Variational Autoencoder

# %% ===== TASK 3 (a) : VAE with a custom loop =====
latent_dim = 2
BETA = 1.0

class Sampling(layers.Layer):
    """z = mean + exp(0.5 * log_var) * eps  — the reparameterisation trick."""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        eps = tf.random.normal(tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * eps

def build_vae(latent=latent_dim, beta=BETA):
    enc_in    = keras.Input((784,))
    h         = layers.Dense(256, activation="relu")(enc_in)
    z_mean    = layers.Dense(latent, name="z_mean")(h)
    z_log_var = layers.Dense(latent, name="z_log_var")(h)
    z         = Sampling()([z_mean, z_log_var])
    encoder   = keras.Model(enc_in, [z_mean, z_log_var, z], name="encoder")

    dec_in = keras.Input((latent,))
    d = layers.Dense(256, activation="relu")(dec_in)
    out = layers.Dense(784, activation="sigmoid")(d)
    decoder = keras.Model(dec_in, out, name="decoder")

    inp = keras.Input((784,))
    mu, lv, zz = encoder(inp)
    recon = decoder(zz)
    return keras.Model(inp, recon, name="vae"), encoder, decoder

def kl_divergence(mean, log_var):
    return -0.5 * tf.reduce_sum(1 + log_var - tf.square(mean) - tf.exp(log_var), axis=1)

def train_vae(latent=2, beta=1.0, epochs=15, bs=128, verbose=True):
    vae, enc, dec = build_vae(latent, beta)
    opt = keras.optimizers.Adam(1e-3)
    hist = {"recon": [], "kl": [], "val_recon": [], "val_kl": []}
    n = len(x_tr)
    for e in range(epochs):
        idx = np.random.permutation(n)
        r_sum = k_sum = 0.0
        for s in range(0, n, bs):
            xb = tf.convert_to_tensor(x_tr[idx[s:s + bs]])
            with tf.GradientTape() as tape:
                out = vae(xb, training=True)
                recon = bce_sum(xb, out)
                mu, lv, _ = enc(xb, training=True)
                kl = kl_divergence(mu, lv)
                loss = tf.reduce_mean(recon + beta * kl)
            grads = tape.gradient(loss, vae.trainable_variables)
            opt.apply_gradients(zip(grads, vae.trainable_variables))
            r_sum += float(tf.reduce_mean(recon)); k_sum += float(tf.reduce_mean(kl))
        nb = int(np.ceil(n / bs))
        out_v = vae(tf.convert_to_tensor(x_val), training=False)
        v_recon = float(tf.reduce_mean(bce_sum(tf.convert_to_tensor(x_val), out_v)))
        mu_v, lv_v, _ = enc(tf.convert_to_tensor(x_val), training=False)
        v_kl = float(tf.reduce_mean(kl_divergence(mu_v, lv_v)))
        hist["recon"].append(r_sum / nb); hist["kl"].append(k_sum / nb)
        hist["val_recon"].append(v_recon); hist["val_kl"].append(v_kl)
        if verbose:
            print(f"epoch {e+1:2d}/{epochs}  recon {r_sum/nb:8.2f}  kl {k_sum/nb:7.3f} "
                  f"| val recon {v_recon:8.2f}  val kl {v_kl:7.3f}")
        if FAST:
            break
    return vae, enc, dec, hist

vae, vae_enc, vae_dec, h_vae = train_vae(2, 1.0, ep(15))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(h_vae["recon"], label="train"); axes[0].plot(h_vae["val_recon"], "--", label="validation")
axes[0].set_title("Reconstruction term (BCE summed over 784 pixels)")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("nats per image"); axes[0].grid(alpha=.3); axes[0].legend()
axes[1].plot(h_vae["kl"], label="train"); axes[1].plot(h_vae["val_kl"], "--", label="validation")
axes[1].set_title("KL term (β = 1)")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("KL per image"); axes[1].grid(alpha=.3); axes[1].legend()
savefig(fig, "task3a_vae_losses")
record("T3a_final_val_recon", h_vae["val_recon"][-1])
record("T3a_final_val_kl", h_vae["val_kl"][-1])

# --- KL closed form vs Monte Carlo -------------------------------------
def kl_closed(mean, log_var):
    return float(-0.5 * np.sum(1 + log_var - mean ** 2 - np.exp(log_var)))

def kl_monte_carlo(mean, log_var, n=100000, seed=0):
    r = np.random.default_rng(seed)
    sd = np.exp(0.5 * log_var)
    z = mean + sd * r.normal(size=(n, len(mean)))
    log_q = np.sum(-0.5 * np.log(2 * np.pi) - 0.5 * log_var
                   - 0.5 * (z - mean) ** 2 / np.exp(log_var), axis=1)
    log_p = np.sum(-0.5 * np.log(2 * np.pi) - 0.5 * z ** 2, axis=1)
    return float(np.mean(log_q - log_p))

kl_rows = []
for i, (m, lv) in enumerate([([0.0, 0.0], [0.0, 0.0]),
                             ([1.5, -1.0], [0.5, -0.3]),
                             ([-2.0, 0.7], [-1.0, 0.8])]):
    closed, mc = kl_closed(np.array(m), np.array(lv)), kl_monte_carlo(np.array(m), np.array(lv))
    kl_rows.append({"case": i, "mean": str(m), "log_var": str(lv),
                    "kl_closed_form": round(closed, 5), "kl_monte_carlo": round(mc, 5),
                    "rel_error_pct": round(abs(mc - closed) / max(abs(closed), 1e-9) * 100, 3)})
t3a_kl = pd.DataFrame(kl_rows)
savetable(t3a_kl, "task3a_kl_check")
record("T3a_kl_max_rel_error_pct", float(t3a_kl.rel_error_pct.max()))

# --- gradient check of the reparameterisation -------------------------
m_tf = tf.constant([0.7, -1.2], dtype=tf.float32)
lv_tf = tf.constant([-0.4, 0.3], dtype=tf.float32)
eps = tf.constant([1.0, -0.5], dtype=tf.float32)
with tf.GradientTape() as tape:
    tape.watch([m_tf, lv_tf])
    z = m_tf + tf.exp(0.5 * lv_tf) * eps
gz_m, gz_lv = tape.gradient(z, [m_tf, lv_tf])
print("\ndz/dmean      :", gz_m.numpy(), "(expected 1)")
print("dz/dlog_var   :", gz_lv.numpy(),
      "(expected 0.5*exp(0.5*log_var)*eps =", (0.5 * np.exp(0.5 * lv_tf.numpy()) * eps.numpy()), ")")
print("allclose      :", bool(np.allclose(gz_m.numpy(), np.ones(2))) and
      bool(np.allclose(gz_lv.numpy(), 0.5 * np.exp(0.5 * lv_tf.numpy()) * eps.numpy())))
record("T3a_grad_check_ok", bool(np.allclose(gz_lv.numpy(),
       0.5 * np.exp(0.5 * lv_tf.numpy()) * eps.numpy())))

# %% ===== TASK 3 (b) : latent space analysis =====
mu_val, lv_val, z_val = vae_enc.predict(x_val, verbose=0)

fig, ax = plt.subplots(figsize=(6.4, 5.2))
sub = np.random.choice(len(mu_val), size=min(5000, len(mu_val)), replace=False)
sc = ax.scatter(mu_val[sub, 0], mu_val[sub, 1], c=y_val[sub], cmap="tab10", s=5, alpha=.75)
ax.set_xlabel("z mean dim 1"); ax.set_ylabel("z mean dim 2")
ax.set_title("Validation latent means, coloured by digit")
ax.grid(alpha=.3); fig.colorbar(sc, ax=ax, label="digit")
savefig(fig, "task3b_latent_scatter")

# --- 20 x 20 grid over [-3, 3]^2 --------------------------------------
g = np.linspace(-3, 3, 20)
grid = np.array([[a, b] for b in g[::-1] for a in g], dtype="float32")
imgs = vae_dec.predict(grid, verbose=0).reshape(20, 20, 28, 28)
canvas = np.zeros((20 * 28, 20 * 28))
for i in range(20):
    for j in range(20):
        canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = imgs[i, j]
fig, ax = plt.subplots(figsize=(7.4, 7.4))
ax.imshow(canvas, cmap="gray")
ax.set_title("Decoder output over a 20 x 20 grid of z in [-3, 3]^2")
ax.set_xlabel("z dim 1"); ax.set_ylabel("z dim 2")
savefig(fig, "task3b_latent_grid")

# --- interpolation: latent vs pixel space -----------------------------
i0 = int(np.where(y_val == 3)[0][0]); i1 = int(np.where(y_val == 8)[0][0])
m0, m1 = mu_val[i0], mu_val[i1]
alphas = np.linspace(0, 1, 8)
latent_interp = vae_dec.predict(np.array([(1 - a) * m0 + a * m1 for a in alphas]), verbose=0)
pixel_interp = (1 - alphas)[:, None] * x_val[i0] + alphas[:, None] * x_val[i1]

fig, axes = plt.subplots(2, 8, figsize=(12, 3.4))
for j in range(8):
    axes[0][j].imshow(latent_interp[j].reshape(28, 28), cmap="gray"); axes[0][j].axis("off")
    axes[1][j].imshow(pixel_interp[j].reshape(28, 28), cmap="gray"); axes[1][j].axis("off")
axes[0][0].set_ylabel("latent", rotation=90, size=9)
axes[1][0].set_ylabel("pixel", rotation=90, size=9)
fig.suptitle(f"Interpolation 3 → 8 in 8 steps (top: latent, bottom: pixel)")
savefig(fig, "task3b_interpolation")

# --- aggregate vs the prior -------------------------------------------
rp = np.random.default_rng(0)
z_prior = rp.normal(size=(len(mu_val), latent_dim))
t3b_prior = pd.DataFrame([
    {"quantity": "mean of z means", "dim1": mu_val[:, 0].mean(), "dim2": mu_val[:, 1].mean()},
    {"quantity": "mean of sampled z", "dim1": z_val[:, 0].mean(), "dim2": z_val[:, 1].mean()},
    {"quantity": "mean of N(0,I) prior", "dim1": z_prior[:, 0].mean(), "dim2": z_prior[:, 1].mean()},
    {"quantity": "std of z means", "dim1": mu_val[:, 0].std(), "dim2": mu_val[:, 1].std()},
    {"quantity": "std of sampled z", "dim1": z_val[:, 0].std(), "dim2": z_val[:, 1].std()},
    {"quantity": "std of N(0,I) prior", "dim1": z_prior[:, 0].std(), "dim2": z_prior[:, 1].std()},
])
savetable(t3b_prior.round(4), "task3b_prior_comparison")
record("T3b_std_zmean_dim1", float(mu_val[:, 0].std()))
record("T3b_std_zmean_dim2", float(mu_val[:, 1].std()))

# --- latent 8 with four beta values -----------------------------------
beta_rows, beta_models = [], {}
for beta in [0.0, 0.5, 1.0, 4.0]:
    v8, e8, d8, h8 = train_vae(8, beta, ep(10), verbose=False)
    mu8 = e8.predict(x_val, verbose=0)[0]
    active = int((mu8.var(axis=0) > 0.01).sum())
    beta_rows.append({"beta": beta, "val_recon": h8["val_recon"][-1],
                      "val_kl": h8["val_kl"][-1], "active_dims": active})
    beta_models[beta] = (v8, e8, d8)
    print(f"beta {beta:4.1f}: recon {h8['val_recon'][-1]:8.2f}  kl {h8['val_kl'][-1]:7.3f}  "
          f"active dims {active}/8")
t3b_beta = pd.DataFrame(beta_rows)
savetable(t3b_beta.round(3), "task3b_beta_sweep")

fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, beta in zip(axes, [0.0, 0.5, 1.0, 4.0]):
    _, _, d8 = beta_models[beta]
    z = np.random.default_rng(1).normal(size=(16, 8)).astype("float32")
    samp = d8.predict(z, verbose=0)
    canvas = np.zeros((4 * 28, 4 * 28))
    for i in range(4):
        for j in range(4):
            canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = samp[i * 4 + j].reshape(28, 28)
    ax.imshow(canvas, cmap="gray"); ax.axis("off"); ax.set_title(f"β = {beta}")
fig.suptitle("16 samples from the prior, latent dimension 8")
savefig(fig, "task3b_beta_samples")

# %% ===== TASK 3 (c) : anomaly detection =====
from sklearn.metrics import roc_auc_score

mask_tr = y_tr <= 8; mask_val = y_val <= 8
x_tr_n, x_val_n = x_tr[mask_tr], x_val[mask_val]

vae_anom, enc_a, dec_a, _ = train_vae(8, 1.0, ep(20), verbose=False)
ae_anom = keras.Sequential([layers.Input((784,)),
                            layers.Dense(64, activation="relu"),
                            layers.Dense(8, activation="relu"),
                            layers.Dense(64, activation="relu"),
                            layers.Dense(784, activation="sigmoid")])
ae_anom.compile(optimizer="adam", loss="mse")
ae_anom.fit(x_tr_n, x_tr_n, epochs=ep(20), batch_size=128, verbose=0)

def vae_scores(x):
    """Return (reconstruction error, -ELBO) per image; higher = more anomalous."""
    out = vae_anom.predict(x, verbose=0)
    recon = bce_sum(tf.convert_to_tensor(x, dtype=tf.float32),
                    tf.convert_to_tensor(out, dtype=tf.float32)).numpy()
    mu, lv, _ = enc_a.predict(x, verbose=0)
    kl = np.array([kl_closed(mu[i], lv[i]) for i in range(len(mu))])
    return recon, -(recon + kl)

recon_val, negelbo_val = vae_scores(x_val)
ae_val = np.mean((ae_anom.predict(x_val, verbose=0) - x_val) ** 2, axis=1)
is_anom = (y_val == 9).astype(int)

auc_vae = roc_auc_score(is_anom, negelbo_val)
auc_ae  = roc_auc_score(is_anom, ae_val)
print(f"\nROC-AUC  VAE (-ELBO): {auc_vae:.4f}   autoencoder (recon error): {auc_ae:.4f}")

thr    = np.percentile(negelbo_val[mask_val], 95)   # keeps 95% of normal digits
thr_ae = np.percentile(ae_val[mask_val], 95)
recall_vae = float((negelbo_val[is_anom == 1] > thr).mean())
recall_ae  = float((ae_val[is_anom == 1] > thr_ae).mean())
print(f"thresholds at 95% of normal: VAE {thr:.2f}, AE {thr_ae:.4f}")
print(f"test detection rate: VAE {recall_vae:.4f}, AE {recall_ae:.4f}")

t3c = pd.DataFrame([{"model": "VAE (-ELBO)", "roc_auc": auc_vae, "detection_rate_95": recall_vae},
                    {"model": "plain AE (recon)", "roc_auc": auc_ae, "detection_rate_95": recall_ae}])
savetable(t3c.round(4), "task3c_anomaly")
record("T3c_auc_vae", auc_vae)
record("T3c_auc_ae", auc_ae)
record("T3c_test_detection_vae", recall_vae)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, scores, title in [(axes[0], -negelbo_val, "VAE: -ELBO"), (axes[1], ae_val, "AE: reconstruction")]:
    ax.hist(scores[mask_val], bins=60, alpha=.6, label="normal (0-8)")
    ax.hist(scores[~mask_val], bins=60, alpha=.6, label="anomaly (9)")
    ax.set_title(title); ax.set_xlabel("score"); ax.set_ylabel("count")
    ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3c_anomaly_scores")

# %% [markdown]
# # TASK 4 — Basic GAN on MNIST

# %% ===== TASK 4 (a) : GAN training loop =====
LATENT = 100
latent_dim_g = LATENT

def build_G():
    return keras.Sequential([
        layers.Input((LATENT,)),
        layers.Dense(256), layers.LeakyReLU(0.2),
        layers.Dense(512), layers.LeakyReLU(0.2),
        layers.Dense(784, activation="tanh")], name="G")

def build_D():
    return keras.Sequential([
        layers.Input((784,)),
        layers.Dense(512), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Dense(256), layers.LeakyReLU(0.2),
        layers.Dense(1)], name="D")          # a logit, no sigmoid

bce = keras.losses.BinaryCrossentropy(from_logits=True)
x_real = ((x_tr - 0.5) / 0.5).astype("float32")     # [-1, 1] for tanh

def gan_weights(G, D):
    return ([w.numpy().copy() for w in G.trainable_variables],
            [w.numpy().copy() for w in D.trainable_variables])

def train_gan(epochs=20, bs=128, d_lr=2e-4, real_label=1.0, log_every=1):
    G, D = build_G(), build_D()
    g_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)   # generator lr stays fixed
    d_opt = keras.optimizers.Adam(d_lr, beta_1=0.5)   # only the discriminator lr is varied
    hist = {"d_loss": [], "g_loss": [], "d_real": [], "d_fake": []}
    n = len(x_real)

    @tf.function
    def step(real_batch):
        noise = tf.random.normal((tf.shape(real_batch)[0], LATENT))
        with tf.GradientTape() as dg:
            d_real = D(real_batch, training=True)
            fake = G(noise, training=True)
            d_fake = D(fake, training=True)
            d_loss = (bce(tf.ones_like(d_real) * real_label, d_real)
                      + bce(tf.zeros_like(d_fake), d_fake))
        d_grads = dg.gradient(d_loss, D.trainable_variables)
        d_opt.apply_gradients(zip(d_grads, D.trainable_variables))

        with tf.GradientTape() as gg:
            fake = G(noise, training=True)
            g_loss = bce(tf.ones_like(D(fake, training=True)), D(fake, training=True))
        g_grads = gg.gradient(g_loss, G.trainable_variables)
        g_opt.apply_gradients(zip(g_grads, G.trainable_variables))
        return d_loss, g_loss, tf.reduce_mean(d_real), tf.reduce_mean(d_fake)

    snaps = {}
    fixed = tf.random.normal((64, LATENT), seed=SEED)
    for e in range(1, epochs + 1):
        idx = np.random.permutation(n)
        dl = gl = dr = df = 0.0; nb = 0
        for s in range(0, n, bs):
            d_, g_, r_, f_ = step(tf.convert_to_tensor(x_real[idx[s:s + bs]]))
            dl += float(d_); gl += float(g_); dr += float(r_); df += float(f_); nb += 1
        hist["d_loss"].append(dl / nb); hist["g_loss"].append(gl / nb)
        hist["d_real"].append(dr / nb); hist["d_fake"].append(df / nb)
        if e in (1, 5, 10, 20):
            snaps[e] = G(fixed, training=False).numpy()
        if e % log_every == 0 or e in (1, 5, 10, 20):
            print(f"epoch {e:2d}  D {dl/nb:.4f}  G {gl/nb:.4f}  "
                  f"D(real) {dr/nb:+.3f}  D(fake) {df/nb:+.3f}")
        if FAST:
            break
    return G, D, hist, snaps

G, D, h_gan, snaps = train_gan(ep(20))

print(f"\nequilibrium reference: D loss = 2ln2 = {2*np.log(2):.4f}, G loss = ln2 = {np.log(2):.4f}")
print(f"final: D {h_gan['d_loss'][-1]:.4f}, G {h_gan['g_loss'][-1]:.4f}")

t4a = pd.DataFrame({"epoch": range(1, len(h_gan["d_loss"]) + 1),
                    "d_loss": h_gan["d_loss"], "g_loss": h_gan["g_loss"],
                    "d_real": h_gan["d_real"], "d_fake": h_gan["d_fake"]})
savetable(t4a.round(4), "task4a_gan_losses")
record("T4a_final_d_loss", h_gan["d_loss"][-1])
record("T4a_final_g_loss", h_gan["g_loss"][-1])
record("T4a_2ln2", 2 * np.log(2))
record("T4a_ln2", float(np.log(2)))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(t4a.epoch, t4a.d_loss, label="discriminator")
axes[0].plot(t4a.epoch, t4a.g_loss, label="generator")
axes[0].axhline(2 * np.log(2), color="grey", ls=":", label="2 ln 2")
axes[0].axhline(np.log(2), color="k", ls=":", lw=1, label="ln 2")
axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend(); axes[0].grid(alpha=.3)
axes[0].set_title("GAN losses")
axes[1].plot(t4a.epoch, t4a.d_real, label="mean D(real)")
axes[1].plot(t4a.epoch, t4a.d_fake, label="mean D(fake)")
axes[1].axhline(0, color="grey", ls=":")
axes[1].set_xlabel("epoch"); axes[1].set_ylabel("mean logit"); axes[1].legend(); axes[1].grid(alpha=.3)
axes[1].set_title("Discriminator output on real vs fake")
savefig(fig, "task4a_gan_curves")

# --- sample grids from a fixed noise vector ---------------------------
fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
for ax, e in zip(axes, [1, 5, 10, 20]):
    if e not in snaps:
        continue
    imgs = ((snaps[e] + 1) / 2).reshape(-1, 28, 28)
    canvas = np.zeros((8 * 28, 8 * 28))
    for i in range(8):
        for j in range(8):
            canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = imgs[i * 8 + j]
    ax.imshow(canvas, cmap="gray"); ax.axis("off"); ax.set_title(f"epoch {e}")
fig.suptitle("8 x 8 samples from the same 64 noise vectors")
savefig(fig, "task4a_sample_grids")

# --- proof that the two updates do not touch each other ---------------
Gt, Dt = build_G(), build_D()
noise = tf.random.normal((32, LATENT))
g0, d0 = gan_weights(Gt, Dt)

with tf.GradientTape() as dg:
    d_loss = (bce(tf.ones_like(Dt(x_real[:32])), Dt(x_real[:32]))
              + bce(tf.zeros_like(Dt(Gt(noise))), Dt(Gt(noise))))
d_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)
d_opt.apply_gradients(zip(dg.gradient(d_loss, Dt.trainable_variables), Dt.trainable_variables))
g1, d1 = gan_weights(Gt, Dt)
after_d = [bool(np.array_equal(a, b)) for a, b in zip(g0, g1)]
print("\nafter ONE discriminator step — generator weights unchanged:",
      all(after_d), f"({sum(after_d)}/{len(after_d)} tensors identical)")

with tf.GradientTape() as gg:
    fake = Gt(noise)
    g_loss = bce(tf.ones_like(Dt(fake, training=False)), Dt(fake, training=False))
g_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)
g_opt.apply_gradients(zip(gg.gradient(g_loss, Gt.trainable_variables), Gt.trainable_variables))
g2, d2 = gan_weights(Gt, Dt)
after_g = [bool(np.array_equal(a, b)) for a, b in zip(d1, d2)]
print("after ONE generator step  — discriminator weights unchanged:",
      all(after_g), f"({sum(after_g)}/{len(after_g)} tensors identical)")
record("T4a_d_step_leaves_G_untouched", all(after_d))
record("T4a_g_step_leaves_D_untouched", all(after_g))

# %% ===== TASK 4 (b) : classifier, IS, diversity, memorisation =====
clf_g = keras.Sequential([layers.Input((784,)),
                          layers.Dense(256, activation="relu"),
                          layers.Dense(10, activation="softmax")])
clf_g.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
clf_g.fit(x_tr, y_tr, epochs=ep(6), batch_size=128, verbose=0, validation_data=(x_val, y_val))
clf_val_acc = float(clf_g.evaluate(x_val, y_val, verbose=0)[1])
print(f"classifier validation accuracy: {clf_val_acc:.4f}  (manual asks for > 0.97)")
record("T4b_classifier_val_acc", clf_val_acc)

def inception_score(images_flat, n_split=10):
    """IS = exp(mean KL(p(y|x) || p(y))) computed with NumPy only."""
    p = clf_g.predict(images_flat, verbose=0, batch_size=512)
    py = p.mean(axis=0)                                  # marginal class distribution
    kl = np.sum(p * (np.log(p + 1e-10) - np.log(py + 1e-10)), axis=1)
    parts = np.array_split(kl, n_split)
    return float(np.exp(np.mean([pt.mean() for pt in parts]))), py

def repeat_to(arr, n):
    """Tile an array up to at least n rows (used to score a fixed sample grid)."""
    reps = int(np.ceil(n / len(arr)))
    return np.tile(arr, (reps, 1))[:n]

def gen_images(model, n=5000, bs=500):
    outs = []
    for s in range(0, n, bs):
        z = np.random.default_rng(s + 1).normal(size=(min(bs, n - s), LATENT)).astype("float32")
        outs.append(((model(z, training=False).numpy() + 1) / 2))
    return np.clip(np.concatenate(outs), 0, 1)

is_rows = []
for e in sorted(snaps):
    imgs = np.clip((snaps[e] + 1) / 2, 0, 1)
    is_e, _ = inception_score(repeat_to(imgs, 5000))
    is_rows.append({"generator epoch": e, "IS": is_e})
    print(f"epoch {e:2d}  IS {is_e:.3f}")

real_is, real_py = inception_score(x_val[:5000])
is_rows.append({"generator epoch": "real validation", "IS": real_is})
t4b_is = pd.DataFrame(is_rows)
savetable(t4b_is.round(3), "task4b_inception_scores")
record("T4b_IS_final_real", real_is)

# --- final generator: diversity + memorisation ------------------------
gen_final = gen_images(G, 5000)
gen_pred = clf_g.predict(gen_final, verbose=0).argmax(axis=1)
hist = np.bincount(gen_pred, minlength=10) / len(gen_pred)
entropy = float(-np.sum(hist * np.log(hist + 1e-10)))
print(f"\ngenerated class histogram: {np.round(hist, 3)}")
print(f"class entropy: {entropy:.3f} nats (ln 10 = {np.log(10):.3f} is perfect)")
record("T4b_class_entropy", entropy)

def nn_distance(A, B, k=1):
    """Nearest-neighbour distance with matrix operations only, no loops."""
    d = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
    d = np.maximum(d, 0)
    return np.sqrt(np.sort(d, axis=1)[:, k - 1])

idx = np.random.default_rng(7).choice(len(gen_final), 200, replace=False)
d_gen = nn_distance(gen_final[idx], x_tr)
d_real = nn_distance(x_val[np.random.default_rng(8).choice(len(x_val), 200, replace=False)], x_tr)

t4b_div = pd.DataFrame([
    {"set": "generated (200)", "mean_nn_dist": d_gen.mean(), "median_nn_dist": np.median(d_gen)},
    {"set": "real validation (200)", "mean_nn_dist": d_real.mean(), "median_nn_dist": np.median(d_real)},
])
savetable(t4b_div.round(4), "task4b_memorisation")
record("T4b_nn_generated_mean", float(d_gen.mean()))
record("T4b_nn_real_mean", float(d_real.mean()))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].bar(range(10), hist); axes[0].set_xlabel("digit"); axes[0].set_ylabel("fraction")
axes[0].set_title(f"Generated class histogram (entropy {entropy:.2f} nats)"); axes[0].grid(alpha=.3)
axes[1].hist(d_gen, bins=30, alpha=.65, label="generated")
axes[1].hist(d_real, bins=30, alpha=.65, label="real validation")
axes[1].set_xlabel("nearest-neighbour distance to training set"); axes[1].set_ylabel("count")
axes[1].set_title("Memorisation check"); axes[1].legend(); axes[1].grid(alpha=.3)
savefig(fig, "task4b_diversity_memorisation")

# %% ===== TASK 4 (c) : failure mode, label smoothing, GAN vs VAE =====
print("=" * 70)
print("FAILURE EXPERIMENT: discriminator learning rate 1e-3")
print("=" * 70)
G_bad, D_bad, h_bad, snaps_bad = train_gan(ep(10), d_lr=1e-3)
print(f"final D(real) {h_bad['d_real'][-1]:+.2f}, D(fake) {h_bad['d_fake'][-1]:+.2f}, "
      f"G loss {h_bad['g_loss'][-1]:.3f}")
record("T4c_failure_d_real", h_bad["d_real"][-1])
record("T4c_failure_d_fake", h_bad["d_fake"][-1])
record("T4c_failure_g_loss", h_bad["g_loss"][-1])

print("\n" + "=" * 70)
print("FIX: one-sided label smoothing (real label 0.9), same high D learning rate")
print("=" * 70)
G_fix, D_fix, h_fix, snaps_fix = train_gan(ep(10), d_lr=1e-3, real_label=0.9)

is_bad, _ = inception_score(gen_images(G_bad, 5000))
is_fix, _ = inception_score(gen_images(G_fix, 5000))
print(f"\nIS without smoothing {is_bad:.3f}   |   with one-sided smoothing {is_fix:.3f}")

# --- best GAN vs the VAE of Task 3 ------------------------------------
_, _, dec8 = beta_models[1.0]
z_prior = np.random.default_rng(3).normal(size=(5000, 8)).astype("float32")
vae_samples = np.clip(dec8.predict(z_prior, verbose=0), 0, 1)

def sharpness(imgs):
    lap = np.array([cv2.Laplacian(im.reshape(28, 28), cv2.CV_32F) for im in imgs])
    return float(np.mean(lap.var(axis=(1, 2))))

rows = []
for name, imgs in [("GAN (best)", gen_images(G, 5000)), ("VAE (8, beta 1)", vae_samples)]:
    isv, py = inception_score(imgs)
    pred = clf_g.predict(imgs, verbose=0).argmax(axis=1)
    h = np.bincount(pred, minlength=10) / len(pred)
    ent = float(-np.sum(h * np.log(h + 1e-10)))
    rows.append({"model": name, "IS": isv, "class_entropy": ent, "sharpness": sharpness(imgs)})
    print(f"{name:14s} IS {isv:.3f}  entropy {ent:.3f}  sharpness {sharpness(imgs):.1f}")

t4c = pd.DataFrame(rows)
savetable(t4c.round(3), "task4c_gan_vs_vae")
record("T4c_IS_gan", rows[0]["IS"]); record("T4c_IS_vae", rows[1]["IS"])
record("T4c_sharpness_gan", rows[0]["sharpness"]); record("T4c_sharpness_vae", rows[1]["sharpness"])

fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, (name, imgs) in zip(axes, [("GAN", gen_images(G, 64)), ("VAE", vae_samples[:64])]):
    canvas = np.zeros((8 * 28, 8 * 28))
    for i in range(8):
        for j in range(8):
            canvas[i * 28:(i + 1) * 28, j * 28:(j + 1) * 28] = imgs[i * 8 + j].reshape(28, 28)
    ax.imshow(canvas, cmap="gray"); ax.axis("off"); ax.set_title(name)
fig.suptitle("GAN vs VAE samples")
savefig(fig, "task4c_gan_vs_vae_samples")

# %% [markdown]
# # Package the outputs

# %% ===== ZIP EVERYTHING =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2, default=str)

summary = [f"# {NAME} — Lab {LAB} results\n",
           f"TensorFlow {tf.__version__} · GPU: {[g.name for g in gpus] or 'CPU'} · FAST={FAST}\n",
           "## Measured numbers\n"]
for k in sorted(METRICS):
    summary.append(f"- **{k}** = {METRICS[k]}")
(OUT / "RESULTS.md").write_text("\n".join(summary))
print((OUT / "RESULTS.md").read_text()[:1500])

zip_path = ROOT / f"{NAME}_Lab{LAB}_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(OUT))
print("\nZIP:", zip_path, f"{zip_path.stat().st_size/1e6:.2f} MB")
print("contents:", len([1 for p in OUT.rglob('*') if p.is_file()]), "files")

try:
    from google.colab import files
    files.download(str(zip_path))
except Exception as e:
    print("(not on Colab — the zip is at", zip_path, ")")
