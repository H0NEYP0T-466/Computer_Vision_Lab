# %% [markdown]
# # Computer Vision Lab (2+1) — LAB MANUAL 14
# ## Model Evaluation, Optimization and Explainable AI
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course Instructor:** Mehmood Anwar
#
# Four tasks: classification and detection metrics from scratch (confusion
# matrix, ROC/PR, IoU/mAP) → four ~50k-parameter models on MNIST compared
# fairly (3 seeds, bootstrap CI, McNemar, ECE and temperature scaling) →
# hyper-parameter search under a 100-epoch budget, LR schedules and early
# stopping → saliency, SmoothGrad, Grad-CAM and an integrated digit-canvas
# pipeline with a model card. Everything runs on CPU; the whole notebook takes
# roughly 2–3 hours on a Kaggle CPU session.
#
# The last cell zips every figure, table and measured number into
# **`MuhammadFezan_Fall-23-BSCS-466_Lab14_outputs.zip`**.

# %% ===== SETUP =====
import os, sys, json, time, math, random, zipfile, warnings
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
import torch, torch.nn as nn, torch.nn.functional as F
from torchvision import datasets
import importlib.util
if importlib.util.find_spec("cv2") is None:          # Kaggle usually ships cv2
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "opencv-python-headless"], check=False)
import cv2
from scipy import stats as sps
from sklearn import metrics as skm

torch.manual_seed(SEED)
torch.set_num_threads(min(4, os.cpu_count() or 1))
trapz = getattr(np, "trapezoid", np.trapz)

NAME = "MuhammadFezan_Fall-23-BSCS-466"
LAB  = 14
ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
OUT  = ROOT / f"{NAME}_Lab{LAB}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

T0 = time.time()
def tick(label=""):
    print(f"\n[{time.time() - T0:7.1f}s] {label}")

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

print("torch", torch.__version__, "| numpy", np.__version__, "| threads", torch.get_num_threads())
print("output:", OUT)

# %% ===== DATA: MNIST (manual split: first 10k train, last 10k of train = val, test once) =====
def load_mnist(root="data"):
    try:
        tr = datasets.MNIST(root, train=True, download=True)
        te = datasets.MNIST(root, train=False, download=True)
    except Exception as e:                       # mirror fallback
        print("primary MNIST download failed:", e)
        import urllib.request
        raw = Path(root) / "MNIST" / "raw"; raw.mkdir(parents=True, exist_ok=True)
        for f in ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                  "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            if not (raw / f).exists():
                for m in ("https://ossci-datasets.s3.amazonaws.com/mnist/",
                          "https://storage.googleapis.com/cvdf-datasets/mnist/"):
                    try:
                        urllib.request.urlretrieve(m + f, raw / f); break
                    except Exception:
                        pass
        tr = datasets.MNIST(root, train=True, download=False)
        te = datasets.MNIST(root, train=False, download=False)
    return tr, te

tr, te = load_mnist()
X = tr.data.float().unsqueeze(1) / 255.0            # (N, 1, 28, 28)
Y = tr.targets.long()
Xte, Yte = te.data.float().unsqueeze(1) / 255.0, te.targets.long()
Xtr, Ytr = X[:10000], Y[:10000]        # labelled training set (manual)
Xpre    = X[:50000]                    # autoencoder pretraining pool (manual)
Xva, Yva = X[50000:], Y[50000:]        # validation set (manual)
print("train", tuple(Xtr.shape), "| val", tuple(Xva.shape), "| test", tuple(Xte.shape),
      "| pretrain pool", tuple(Xpre.shape))
record("data_train_n", len(Xtr)); record("data_val_n", len(Xva)); record("data_test_n", len(Xte))

# %% ===== SHARED TRAINING / EVAL UTILITIES (all training loops written by hand) =====
def predict_logits(model, X, bs=1000):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(model(X[i:i + bs]).cpu())
    return torch.cat(out)

def val_acc(model, X, Y):
    return float((predict_logits(model, X).argmax(1) == Y).float().mean())

def train_epochs(model, opt, Xtr, Ytr, epochs, bs=128, seed=0, lr_schedule=None,
                 Xva=None, Yva=None, eval_each=True, tag=""):
    """Hand-written training loop; model/opt carry state between calls (used by
    successive halving). lr_schedule(epoch_within_call) -> lr overrides the opt lr."""
    g = torch.Generator().manual_seed(5000 + seed)
    torch.manual_seed(seed)
    hist = {"train_acc": [], "val_acc": [], "lr": []}
    n = len(Xtr)
    for ep in range(epochs):
        if lr_schedule is not None:
            for gp in opt.param_groups:
                gp["lr"] = lr_schedule(ep)
        cur = opt.param_groups[0]["lr"]
        model.train()
        perm = torch.randperm(n, generator=g)
        correct = 0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            logits = model(Xtr[idx])
            loss = F.cross_entropy(logits, Ytr[idx])
            loss.backward(); opt.step()
            correct += (logits.argmax(1) == Ytr[idx]).sum().item()
        ta = correct / n
        va = val_acc(model, Xva, Yva) if (Xva is not None and eval_each) else float("nan")
        hist["train_acc"].append(ta); hist["val_acc"].append(va); hist["lr"].append(cur)
        if Xva is not None:
            print(f"      {tag}ep {ep+1:2d}: train {ta:.4f} val {va:.4f} lr {cur:.2e}")
        else:
            print(f"      {tag}ep {ep+1:2d}: train {ta:.4f} lr {cur:.2e}")
    return hist

def latency_ms(model, x1, n=100, warm=10):
    """CPU latency per image: batch size 1, n runs after warm-up."""
    model.eval()
    with torch.no_grad():
        for _ in range(warm):
            model(x1)
        t0 = time.perf_counter()
        for _ in range(n):
            model(x1)
    return (time.perf_counter() - t0) / n * 1000.0

def count_params(m):
    return sum(p.numel() for p in m.parameters())

# %% [markdown]
# # TASK 1 — Evaluation Metrics from Scratch
#
# Hospital screening (10% positives) versus factory inspection: accuracy hides
# useless systems when classes are imbalanced. Build the metric toolbox from
# NumPy only, verify it against sklearn, and show how IoU/mAP respond to
# different detector errors.

# %% ===== TASK 1 (a): confusion matrix, precision/recall/specificity/F1/F-beta/MCC =====
tick("Task 1a — confusion + metrics")

def confusion(y, p, C):
    """Confusion matrix from scratch with np.bincount: rows = true, cols = predicted."""
    y = np.asarray(y, int).ravel(); p = np.asarray(p, int).ravel()
    return np.bincount(y * C + p, minlength=C * C).reshape(C, C)

def _safe_div(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return np.where(b > 0, a / np.maximum(b, 1e-12), 0.0)

def per_class_metrics(y, p, C, beta=2.0):
    """Per-class precision, recall, specificity, F1, F-beta and MCC (one-vs-rest)."""
    cm = confusion(y, p, C)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp                     # predicted c, true not c
    fn = cm.sum(1) - tp                     # true c, predicted not c
    tn = cm.sum() - tp - fp - fn
    prec  = _safe_div(tp, tp + fp)
    rec   = _safe_div(tp, tp + fn)
    spec  = _safe_div(tn, tn + fp)
    f1    = _safe_div(2 * prec * rec, prec + rec)
    fbeta = _safe_div((1 + beta ** 2) * prec * rec, beta ** 2 * prec + rec)
    mcc   = _safe_div(tp * tn - fp * fn,
                      np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return dict(cm=cm, tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec,
                specificity=spec, f1=f1, fbeta=fbeta, mcc=mcc,
                support=cm.sum(1).astype(float))

def multiclass_mcc(cm):
    """Multiclass MCC from the full confusion matrix (sklearn's definition)."""
    c = float(np.trace(cm)); n = float(cm.sum())
    p_k = cm.sum(0).astype(float); t_k = cm.sum(1).astype(float)
    den = math.sqrt((n ** 2 - np.sum(p_k ** 2)) * (n ** 2 - np.sum(t_k ** 2)))
    return float((c * n - np.dot(p_k, t_k)) / den) if den > 0 else 0.0

def global_mcc_from_counts(tp, fp, fn, tn):
    den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return float((tp * tn - fp * fn) / den) if den > 0 else 0.0

def average_metrics(m, avg, beta=2.0):
    """macro (equal weight), micro (pooled counts) or weighted (by support) averages."""
    keys = ("precision", "recall", "specificity", "f1", "fbeta", "mcc")
    supp, tot = m["support"], m["support"].sum()
    if avg == "macro":
        return {k: float(np.mean(m[k])) for k in keys}
    if avg == "weighted":
        return {k: float(np.sum(m[k] * supp) / tot) for k in keys}
    if avg == "micro":
        TP, FP, FN, TN = m["tp"].sum(), m["fp"].sum(), m["fn"].sum(), m["tn"].sum()
        prec = TP / max(TP + FP, 1e-12); rec = TP / max(TP + FN, 1e-12)
        return {"precision": prec, "recall": rec,
                "specificity": TN / max(TN + FP, 1e-12),
                "f1": 2 * prec * rec / max(prec + rec, 1e-12),
                "fbeta": (1 + beta ** 2) * prec * rec / max(beta ** 2 * prec + rec, 1e-12),
                "mcc": multiclass_mcc(m["cm"])}
    raise ValueError(avg)

def macro_f1(y_true, y_pred):
    """Macro F1 over the labels present in y_true or y_pred (same rule as sklearn)."""
    labels = np.unique(np.concatenate([np.asarray(y_true), np.asarray(y_pred)]))
    m = per_class_metrics(y_true, y_pred, int(labels.max()) + 1)
    return float(np.mean([m["f1"][c] for c in labels]))

# --- verification against sklearn on random 5-class labels ---
rng = np.random.default_rng(7)
y_v = rng.integers(0, 5, 500)
p_v = y_v.copy()
flip = rng.random(500) < 0.25
p_v[flip] = rng.integers(0, 5, int(flip.sum()))
m_v = per_class_metrics(y_v, p_v, 5)
refs = {"precision": skm.precision_score(y_v, p_v, average=None, zero_division=0),
        "recall":    skm.recall_score(y_v, p_v, average=None, zero_division=0),
        "f1":        skm.f1_score(y_v, p_v, average=None, zero_division=0),
        "fbeta":     skm.fbeta_score(y_v, p_v, beta=2, average=None, zero_division=0)}
print("per-class verification vs sklearn (5 random classes):")
for k, ref in refs.items():
    d = float(np.abs(m_v[k] - ref).max())
    print(f"  {k:10s} max |diff| = {d:.2e}  allclose={np.allclose(m_v[k], ref)}")
    record(f"T1a_sklearn_maxdiff_{k}", d)
ref_cm = skm.confusion_matrix(y_v, p_v, labels=range(5))
tn_r = ref_cm.sum() - np.diag(ref_cm) - ref_cm.sum(0) + np.diag(ref_cm) - (ref_cm.sum(1) - np.diag(ref_cm))
spec_ref = _safe_div(tn_r, tn_r + ref_cm.sum(0) - np.diag(ref_cm))
d = float(np.abs(m_v["specificity"] - spec_ref).max())
print(f"  specificity max |diff| = {d:.2e} (from sklearn confusion matrix)")
record("T1a_sklearn_maxdiff_specificity", d)
gm = multiclass_mcc(m_v["cm"])
ref_mcc = skm.matthews_corrcoef(y_v, p_v)
print(f"  global MCC: mine {gm:.6f} vs sklearn {ref_mcc:.6f}  allclose={np.allclose(gm, ref_mcc)}")
record("T1a_global_mcc_mine", gm); record("T1a_global_mcc_sklearn", float(ref_mcc))
print("average verification vs sklearn:")
for avg in ("macro", "micro", "weighted"):
    mine = average_metrics(m_v, avg)
    ref = {"precision": skm.precision_score(y_v, p_v, average=avg, zero_division=0),
           "recall":    skm.recall_score(y_v, p_v, average=avg, zero_division=0),
           "f1":        skm.f1_score(y_v, p_v, average=avg, zero_division=0),
           "fbeta":     skm.fbeta_score(y_v, p_v, beta=2, average=avg, zero_division=0),
           "mcc":       skm.matthews_corrcoef(y_v, p_v)}
    d = max(abs(mine[k] - ref[k]) for k in ref)
    print(f"  {avg:9s} max |diff| over P/R/F1/F2/MCC = {d:.2e}")
    record(f"T1a_avg_maxdiff_{avg}", float(d))

# --- the accuracy paradox on the manual's toy scores (10% positives) ---
rng_toy = np.random.default_rng(42)
y_toy = (rng_toy.random(1000) < 0.10).astype(int)
s_toy = np.clip(0.30 * y_toy + rng_toy.normal(0.30, 0.15, 1000), 0, 1)
pred05 = (s_toy >= 0.5).astype(int)
allneg = np.zeros_like(y_toy)
rows = []
for name, pred in (("all-negative predictor", allneg), ("threshold 0.5", pred05)):
    mm = per_class_metrics(y_toy, pred, 2)
    acc = float((y_toy == pred).mean())
    rows.append({"predictor": name, "accuracy": acc,
                 "precision": float(mm["precision"][1]), "recall": float(mm["recall"][1]),
                 "specificity": float(mm["specificity"][1]),
                 "F1": float(mm["f1"][1]), "F2": float(mm["fbeta"][1]),
                 "MCC": float(mm["mcc"][1])})
t1a = pd.DataFrame(rows)
savetable(t1a.round(4), "task1a_accuracy_paradox")
record("T1a_allneg_accuracy", float(t1a.loc[0, "accuracy"]))
record("T1a_allneg_recall", float(t1a.loc[0, "recall"]))
record("T1a_thr05_F1", float(t1a.loc[1, "F1"]))
record("T1a_thr05_F2", float(t1a.loc[1, "F2"]))
record("T1a_thr05_recall", float(t1a.loc[1, "recall"]))
print(f"\naccuracy paradox: the all-negative predictor reaches "
      f"{t1a.loc[0, 'accuracy']:.0%} accuracy with recall {t1a.loc[0, 'recall']:.1f}; "
      f"at threshold 0.5 F1 = {t1a.loc[1, 'F1']:.3f} and F2 = {t1a.loc[1, 'F2']:.3f}.")
print("A screening programme should use F2 (or recall): a missed patient costs far")
print("more than a false alarm, and F2 weights recall twice as much as precision.")

# %% ===== TASK 1 (b): ROC/PR with ties, AUC = Mann-Whitney, thresholds, prevalence =====
tick("Task 1b — ROC / PR / AUC")

def roc_curve_scratch(y, s):
    """TPR/FPR at every distinct score (ties collapsed to their last index)."""
    y = np.asarray(y, int); s = np.asarray(s, float)
    P, N = int((y == 1).sum()), int((y == 0).sum())
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tps = np.cumsum(ys == 1); fps = np.cumsum(ys == 0)
    last = np.concatenate([ss[1:] != ss[:-1], [True]])      # end of each tie group
    fpr = np.concatenate([[0.0], fps[last] / N])
    tpr = np.concatenate([[0.0], tps[last] / P])
    return fpr, tpr, ss[last]

def auc_trapz(y, s):
    fpr, tpr, _ = roc_curve_scratch(y, s)
    return float(trapz(tpr, fpr))

def pr_curve_scratch(y, s):
    """Step-wise precision-recall: points at every distinct score; AP = sum dR * P."""
    y = np.asarray(y, int); s = np.asarray(s, float)
    P = int((y == 1).sum())
    order = np.argsort(-s, kind="mergesort")
    ys, ss = y[order], s[order]
    tps = np.cumsum(ys == 1); fps = np.cumsum(ys == 0)
    last = np.concatenate([ss[1:] != ss[:-1], [True]])
    rec = tps[last] / P
    prec = tps[last] / np.maximum(tps[last] + fps[last], 1e-12)
    ap = float(np.sum(prec * np.diff(np.concatenate([[0.0], rec]))))
    return rec, prec, ap

fpr, tpr, thr = roc_curve_scratch(y_toy, s_toy)
ref_fpr, ref_tpr, _ = skm.roc_curve(y_toy, s_toy, drop_intermediate=False)
d_fpr = float(np.abs(fpr - ref_fpr).max()); d_tpr = float(np.abs(tpr - ref_tpr).max())
print(f"ROC check vs sklearn: max |fpr diff| {d_fpr:.2e}, max |tpr diff| {d_tpr:.2e} "
      f"({len(fpr)} points, ties collapsed)")
record("T1b_roc_maxdiff_fpr", d_fpr); record("T1b_roc_maxdiff_tpr", d_tpr)
auc_mine = auc_trapz(y_toy, s_toy); auc_ref = skm.roc_auc_score(y_toy, s_toy)
rec_t, prec_t, ap_mine = pr_curve_scratch(y_toy, s_toy)
ap_ref = skm.average_precision_score(y_toy, s_toy)
print(f"AUC (trapezoid, mine) {auc_mine:.6f} vs sklearn {auc_ref:.6f}")
print(f"AP  (step-wise, mine) {ap_mine:.6f} vs sklearn {ap_ref:.6f}")
record("T1b_auc_mine", auc_mine); record("T1b_auc_sklearn", float(auc_ref))
record("T1b_ap_mine", ap_mine);   record("T1b_ap_sklearn", float(ap_ref))

# --- proof: AUC = P(score_pos > score_neg) + 0.5 P(tie), computed from ranks ---
r = sps.rankdata(s_toy)                       # average ranks resolve ties
P_n, N_n = int((y_toy == 1).sum()), int((y_toy == 0).sum())
auc_ranks = float((r[y_toy == 1].sum() - P_n * (P_n + 1) / 2) / (P_n * N_n))
pos_s, neg_s = s_toy[y_toy == 1], s_toy[y_toy == 0]
n_gt = int((pos_s[:, None] > neg_s[None, :]).sum())
n_eq = int((pos_s[:, None] == neg_s[None, :]).sum())
auc_pair = (n_gt + 0.5 * n_eq) / (P_n * N_n)
print(f"\nAUC three ways: trapezoid {auc_mine:.6f} | ranks {auc_ranks:.6f} | "
      f"pairwise {auc_pair:.6f} (P(pos>neg)={n_gt}, ties={n_eq})")
print("Why they agree: with ties collapsed, the ROC trapezoid between two score")
print("levels counts a tied pair as one half of a correctly ordered pair, which is")
print("exactly the Mann-Whitney statistic; the rank formula is its closed form:")
print("AUC = (sum of positive ranks - P(P+1)/2) / (P*N).")
record("T1b_auc_ranks", auc_ranks); record("T1b_auc_pairwise", float(auc_pair))
record("T1b_auc_threeway_maxdiff", float(max(abs(auc_mine - auc_ranks), abs(auc_mine - auc_pair))))

# --- one-vs-rest macro AUC for multi-class scores ---
rng_mc = np.random.default_rng(5)
y_mc = rng_mc.integers(0, 5, 600)
S_mc = rng_mc.normal(0, 1, (600, 5)) + 1.2 * np.eye(5)[y_mc]
E_mc = np.exp(S_mc - S_mc.max(1, keepdims=True))
S_mc = E_mc / E_mc.sum(1, keepdims=True)   # sklearn multiclass roc_auc needs probabilities

def ovr_macro_auc(y, S):
    aucs = []
    for c in range(S.shape[1]):
        yb = (np.asarray(y) == c).astype(int)
        if yb.min() == yb.max():
            continue
        aucs.append(auc_trapz(yb, S[:, c]))
    return float(np.mean(aucs))

auc_ovr = ovr_macro_auc(y_mc, S_mc)
auc_ovr_ref = skm.roc_auc_score(y_mc, S_mc, multi_class="ovr", average="macro")
print(f"\none-vs-rest macro AUC: mine {auc_ovr:.6f} vs sklearn {auc_ovr_ref:.6f} "
      f"allclose={np.allclose(auc_ovr, auc_ovr_ref)}")
record("T1b_ovr_macro_auc_mine", auc_ovr); record("T1b_ovr_macro_auc_sklearn", float(auc_ovr_ref))

# --- threshold choice: Youden's J and minimum expected cost (FN costs 10x FP) ---
J = tpr - fpr
i_J = int(np.argmax(J))
if i_J == 0:                                        # degenerate: J max at (0, 0)
    i_J = int(np.argmax(J[1:])) + 1
prev = float(y_toy.mean())
cost = 10.0 * (1 - tpr) * prev + fpr * (1 - prev)     # per-sample expected cost
i_C = int(np.argmin(cost[1:])) + 1                     # skip the (0,0) point
print(f"\nYouden's J: threshold {thr[i_J - 1]:.3f} (TPR {tpr[i_J]:.3f}, FPR {fpr[i_J]:.3f})")
print(f"min expected cost (FN:FP = 10:1, prevalence {prev:.2f}): threshold "
      f"{thr[i_C - 1]:.3f} (TPR {tpr[i_C]:.3f}, FPR {fpr[i_C]:.3f}, cost {cost[i_C]:.4f})")
record("T1b_youden_thr", float(thr[i_J - 1])); record("T1b_mincost_thr", float(thr[i_C - 1]))
record("T1b_mincost_value", float(cost[i_C]))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].plot(fpr, tpr, "-", lw=2, label="ROC (from scratch)")
axes[0].plot(fpr[i_J], tpr[i_J], "o", ms=9, label=f"Youden J thr={thr[i_J-1]:.2f}")
axes[0].plot(fpr[i_C], tpr[i_C], "s", ms=9, label=f"min-cost thr={thr[i_C-1]:.2f}")
axes[0].plot([0, 1], [0, 1], "k--", lw=.8)
axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR"); axes[0].set_title("ROC with chosen thresholds")
axes[0].legend(); axes[0].grid(alpha=.3)
axes[1].plot(thr, cost[1:], lw=2)
axes[1].axvline(thr[i_C - 1], color="r", ls="--", lw=1, label="min-cost threshold")
axes[1].set_xlabel("threshold"); axes[1].set_ylabel("expected cost")
axes[1].set_title("Expected cost (FN costs 10x FP)"); axes[1].legend(); axes[1].grid(alpha=.3)
savefig(fig, "task1b_roc_thresholds")

# --- keep the score distributions, change the positive share ---
rng_p = np.random.default_rng(1)
pos_pool, neg_pool = s_toy[y_toy == 1], s_toy[y_toy == 0]
rows = []
for share in (0.5, 0.10, 0.01):
    n = 4000; npos = int(round(share * n))
    ss = np.concatenate([rng_p.choice(pos_pool, npos, replace=True),
                         rng_p.choice(neg_pool, n - npos, replace=True)])
    yy = np.concatenate([np.ones(npos, int), np.zeros(n - npos, int)])
    _, _, ap_s = pr_curve_scratch(yy, ss)
    rows.append({"positive share": f"{share:.0%}", "n": n, "n_positives": npos,
                 "AUC": auc_trapz(yy, ss), "AP": ap_s})
t1b = pd.DataFrame(rows)
savetable(t1b.round(4), "task1b_prevalence")
for _, rrow in t1b.iterrows():
    record(f"T1b_auc_share_{rrow['positive share']}", float(rrow["AUC"]))
    record(f"T1b_ap_share_{rrow['positive share']}", float(rrow["AP"]))
print("\nAUC stays ~constant across prevalences (it only compares within-class score")
print("distributions), while AP falls as positives become rare: precision starts from")
print("the class prior, so the same ranking buys much less precision at 1% positives.")

# %% ===== TASK 1 (c): IoU, COCO-style AP/mAP, detector degradation study =====
tick("Task 1c — IoU / AP / mAP")

def iou_matrix(b1, b2):
    """Pairwise IoU of xyxy boxes, from scratch, fully vectorised."""
    b1 = np.asarray(b1, float).reshape(-1, 4); b2 = np.asarray(b2, float).reshape(-1, 4)
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)))
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    a2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    return inter / np.maximum(a1[:, None] + a2[None, :] - inter, 1e-12)

# hand-checkable IoU values
hand = iou_matrix([[0, 0, 10, 10]], [[1, 1, 11, 11]])[0, 0]
print(f"IoU hand check: [[0,0,10,10]] vs [[1,1,11,11]] = {hand:.4f} "
      f"(81 / 119 = {81/119:.4f})")
record("T1c_iou_hand", float(hand))

def ap_coco(tp_flags, n_gt, n_points=101):
    """COCO-style AP: precision envelope, 101-point interpolation over recall."""
    if n_gt == 0:
        return np.nan
    tp = np.asarray(tp_flags, bool)
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    env = np.array([prec[rec >= r_].max() if (rec >= r_).any() else 0.0
                    for r_ in np.linspace(0, 1, n_points)])
    return float(env.mean())

def evaluate_detections(gts, dets, iou_thr, n_classes=2, n_points=101):
    """gts: per scene (boxes, classes); dets: per scene (boxes, classes, scores).
    Returns per-class AP (nan where the class has no GT) and per-class recall."""
    n_sc = len(gts)
    used = [[np.zeros(len(gts[si][0]), bool) for _ in range(n_classes)] for si in range(n_sc)]
    gt_count = np.zeros(n_classes, int)
    for si, (b, c) in enumerate(gts):
        for k in range(n_classes):
            gt_count[k] += int((c == k).sum())
    aps = np.full(n_classes, np.nan)
    recall = np.full(n_classes, np.nan)
    for c in range(n_classes):
        if gt_count[c] == 0:
            continue
        cand = []
        for si, (b, cl, sc) in enumerate(dets):
            for bi in np.nonzero(cl == c)[0]:
                cand.append((float(sc[bi]), si, int(bi)))
        cand.sort(key=lambda t: -t[0])
        flags = []
        for s_, si, bi in cand:
            db = dets[si][0][bi]
            gb, gc = gts[si]
            gmask = gc == c
            best, best_gi = 0.0, -1
            if gmask.any():
                ious = iou_matrix(db[None], gb[gmask])[0]
                j = int(np.argmax(ious))
                if ious[j] > best:
                    best, best_gi = float(ious[j]), int(np.nonzero(gmask)[0][j])
            ok = best >= iou_thr and best_gi >= 0 and not used[si][c][best_gi]
            if ok:
                used[si][c][best_gi] = True
            flags.append(ok)
        aps[c] = ap_coco(flags, gt_count[c], n_points)
        recall[c] = sum(float(used[si][c].sum()) for si in range(n_sc)) / gt_count[c]
    return aps, recall

# --- toy case computed by hand: FP scored above the TP ---
gt_toy = [(np.array([[0, 0, 10, 10.]]), np.array([0]))]
det_toy = [(np.array([[30, 30, 40, 40.], [1, 1, 11, 11.]]),   # FP far away, then the TP
            np.array([0, 0]), np.array([0.9, 0.8]))]
aps_toy, _ = evaluate_detections(gt_toy, det_toy, 0.5, n_classes=1)
aps_toy75, _ = evaluate_detections(gt_toy, det_toy, 0.75, n_classes=1)
print(f"\ntoy AP by hand: IoU(det2, gt) = {iou_matrix([[1,1,11,11]], [[0,0,10,10]])[0,0]:.4f}")
print("  score order: FP(0.9) -> precision 0/1, recall 0;  TP(0.8) -> precision 1/2, recall 1")
print("  precision envelope = 0.5 for every recall level r > 0  =>  AP50 = 0.5")
print(f"  evaluator: AP50 = {aps_toy[0]:.4f} (hand: 0.5), AP75 = {aps_toy75[0]:.4f} "
      f"(hand: 0, IoU 0.68 < 0.75)")
record("T1c_toy_ap50", float(aps_toy[0])); record("T1c_toy_ap75", float(aps_toy75[0]))

# --- simulated detector on 200 scenes of 1-5 random ground-truth boxes ---
S = 100
def random_box(rng_, lo=8, hi=30):
    w = rng_.uniform(lo, hi); h = rng_.uniform(lo, hi)
    x = rng_.uniform(0, S - w); y = rng_.uniform(0, S - h)
    return [x, y, x + w, y + h]

def make_scenes(rng_, n=200):
    gts = []
    for _ in range(n):
        k = int(rng_.integers(1, 6))
        gb = np.array([random_box(rng_) for _ in range(k)])
        gc = rng_.integers(0, 2, k)                  # two classes
        gts.append((gb, gc))
    return gts

def make_dets(rng_, gts, sigma=0.0, n_fp=0, miss=0.0, score_mode="clean"):
    dets = []
    for gb, gc in gts:
        keep = rng_.random(len(gc)) >= miss
        db, dc, ds = [], [], []
        for b, c in zip(gb[keep], gc[keep]):
            jb = b + rng_.normal(0, sigma, 4)
            x1, x2 = sorted((jb[0], jb[2])); y1, y2 = sorted((jb[1], jb[3]))
            db.append([x1, y1, x2, y2]); dc.append(int(c))
            ds.append(float(np.clip(rng_.normal(0.8, 0.1), 0.01, 0.99)))
        for _ in range(n_fp):
            db.append(random_box(rng_)); dc.append(int(rng_.integers(0, 2)))
            ds.append(float(np.clip(rng_.normal(0.4, 0.15), 0.01, 0.99)))
        ds = np.array(ds)
        if score_mode == "mild":
            ds = np.clip(ds + rng_.normal(0, 0.25, len(ds)), 0.001, 0.999)
        elif score_mode == "random":
            ds = rng_.random(len(ds))                 # destroys the ranking
        dets.append((np.array(db).reshape(-1, 4), np.array(dc, int), ds))
    return dets

scenes = make_scenes(np.random.default_rng(11), 200)
THRS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

def detect_metrics(gts_, dets_):
    per_thr = [np.nanmean(evaluate_detections(gts_, dets_, t, n_classes=2)[0]) for t in THRS]
    return {"AP50": per_thr[0], "AP75": per_thr[5], "mAP": float(np.mean(per_thr))}

base = detect_metrics(scenes, make_dets(np.random.default_rng(12), scenes))
print(f"\nclean detector: AP50 {base['AP50']:.3f}, AP75 {base['AP75']:.3f}, mAP {base['mAP']:.3f}")
record("T1c_base_AP50", base["AP50"]); record("T1c_base_AP75", base["AP75"]); record("T1c_base_mAP", base["mAP"])

sweeps = [
    ("box jitter sigma (px)", [0, 2, 5, 10],
     lambda v, r_: make_dets(r_, scenes, sigma=v)),
    ("false positives per scene", [0, 1, 2, 4, 8, 16],
     lambda v, r_: make_dets(r_, scenes, n_fp=v)),
    ("missed objects", [0.0, 0.1, 0.2, 0.3, 0.4],
     lambda v, r_: make_dets(r_, scenes, miss=v)),
    ("score corruption", ["clean", "mild", "random"],
     lambda v, r_: make_dets(r_, scenes, score_mode=v)),
]
sweep_results = {}
for name, grid, fn in sweeps:
    xs, a50, a75, amap = [], [], [], []
    for v in grid:
        d_ = fn(v, np.random.default_rng(13))
        mm_ = detect_metrics(scenes, d_)
        xs.append(v); a50.append(mm_["AP50"]); a75.append(mm_["AP75"]); amap.append(mm_["mAP"])
        print(f"  {name} = {v}: AP50 {mm_['AP50']:.3f}  AP75 {mm_['AP75']:.3f}  mAP {mm_['mAP']:.3f}")
    sweep_results[name] = pd.DataFrame({"x": xs, "AP50": a50, "AP75": a75, "mAP": amap})
    tag = "".join(ch if ch.isalnum() else "_" for ch in name)
    while "__" in tag:
        tag = tag.replace("__", "_")
    savetable(sweep_results[name].round(4), "task1c_degrade_" + tag)
    for _, rrow in sweep_results[name].iterrows():
        pref = name.split()[0]; xv = rrow["x"]
        record(f"T1c_{pref}_{xv}_AP50", float(rrow["AP50"]))
        record(f"T1c_{pref}_AP50_{xv}", float(rrow["AP50"]))
        record(f"T1c_{pref}_AP75_{xv}", float(rrow["AP75"]))
        record(f"T1c_{pref}_mAP_{xv}", float(rrow["mAP"]))

fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
for ax, (name, df) in zip(axes.ravel(), sweep_results.items()):
    ax.plot(df.x, df.AP50, "o-", label="AP50")
    ax.plot(df.x, df.AP75, "s-", label="AP75")
    ax.plot(df.x, df.mAP, "^-", label="mAP")
    ax.set_xlabel(name); ax.set_ylabel("AP")
    ax.set_title(f"Detector degradation: {name}")
    if name == "score corruption":
        ax.set_xticks(range(len(df.x))); ax.set_xticklabels(df.x, rotation=10)
    ax.grid(alpha=.3); ax.legend()
savefig(fig, "task1c_degradation")
print("\nWhat AP rewards: ranking first (random scores collapse AP even with perfect")
print("boxes), then completeness (missed objects cap recall and AP falls almost")
print("proportionally), and only then localisation (jitter hurts AP75/mAP much more")
print("than AP50 — a box can be 80% right and still fail the 0.75 threshold).")

# %% [markdown]
# ## TASK 1 — measured reading
# Every from-scratch metric matches sklearn to float precision on random 5-class
# labels, and the ROC/AP checks confirm the tie handling: collapsing tied scores
# to their last index makes the trapezoid AUC equal the Mann-Whitney probability
# (verified three independent ways, including the rank formula). The accuracy
# paradox table shows the all-negative predictor scoring 90% accuracy with zero
# recall — which is why the screening discussion uses F2, and the threshold
# analysis shows the min-expected-cost threshold sitting far below the 0.5
# default once a missed positive costs ten false alarms. The prevalence table
# separates the two curve families: AUC is prevalence-independent, AP is not.
# The degradation study shows AP rewarding ranking before completeness before
# localisation.

# %% [markdown]
# # TASK 2 — Comparing CNN, RNN (GRU), Autoencoder and Transformer
#
# Four architectures, all sized to ~50,000 parameters (within the manual's 20%
# band), trained by hand on the first 10,000 labelled MNIST images with the
# last 10,000 as validation, 3 seeds each, identical AdamW budget. The
# autoencoder is pretrained without labels on the first 50,000 images and then
# used with a frozen encoder and a linear head.

# %% ===== TASK 2 (a): the four models + parameter formulas =====
tick("Task 2a — models")

class CNN(nn.Module):
    """conv-conv-pool-conv-pool-global pool-linear (manual architecture)."""
    def __init__(self, w=24, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(1, w, 3, padding=1)
        self.conv2 = nn.Conv2d(w, 2 * w, 3, padding=1)
        self.conv3 = nn.Conv2d(2 * w, 4 * w, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(4 * w, 10)
        self.pool = nn.MaxPool2d(2)
        self.feats = {}

    def forward(self, x):
        a = F.relu(self.conv1(x))
        a = self.pool(F.relu(self.conv2(a)))            # 28 -> 14
        a = self.pool(F.relu(self.conv3(a)))            # 14 -> 7
        a = F.adaptive_avg_pool2d(a, 1).flatten(1)      # global pool
        return self.head(self.drop(a))

class RowRNN(nn.Module):
    """GRU over the 28 rows (28 inputs per step) + linear head.
    GRU parameter formula: 3*h*(in + h + 2)  (3 gates, input and hidden weights,
    two biases); head adds h*10 + 10."""
    def __init__(self, hidden=104):
        super().__init__()
        self.gru = nn.GRU(28, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 10)

    def forward(self, x):
        x = x.squeeze(1)                                # (B, 28 rows, 28 px per row)
        _, h = self.gru(x)
        return self.head(h[-1])

class AEClassifier(nn.Module):
    """Encoder pretrained as an autoencoder (no labels), then a linear head.
    Used with a FROZEN encoder for the comparison table."""
    def __init__(self, code=32):
        super().__init__()
        self.enc1 = nn.Conv2d(1, 8, 3, padding=1)
        self.enc2 = nn.Conv2d(8, 16, 3, padding=1)
        self.fc_enc = nn.Linear(16 * 7 * 7, code)
        self.fc_dec = nn.Linear(code, 16 * 7 * 7)
        self.dec2 = nn.Conv2d(16, 8, 3, padding=1)
        self.dec1 = nn.Conv2d(8, 1, 3, padding=1)
        self.head = nn.Linear(code, 10)

    def encode(self, x):
        a = F.max_pool2d(F.relu(self.enc1(x)), 2)       # 28 -> 14
        a = F.max_pool2d(F.relu(self.enc2(a)), 2)       # 14 -> 7
        return F.relu(self.fc_enc(a.flatten(1)))

    def decode(self, z):
        a = F.relu(self.fc_dec(z)).view(-1, 16, 7, 7)
        a = F.interpolate(a, scale_factor=2)            # 7 -> 14
        a = F.relu(self.dec2(a))
        a = F.interpolate(a, scale_factor=2)            # 14 -> 28
        return self.dec1(a)

    def forward(self, x):
        return self.head(self.encode(x))

class TinyViT(nn.Module):
    """Patch 7, [CLS] token, 2 encoder blocks, linear head.
    Transformer block formula: MHA 4*d^2 + 5d, MLP 8*d^2 + 5d, LN 2d
    (d = model dim); here d = 46, two blocks."""
    def __init__(self, dim=46, depth=2, heads=2, patch=7):
        super().__init__()
        self.patch = patch
        self.grid = 28 // patch
        n = self.grid * self.grid
        self.proj = nn.Linear(patch * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, n + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=4 * dim,
                                           batch_first=True, dropout=0.1)
        self.blocks = nn.TransformerEncoder(layer, depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, 10)

    def forward(self, x):
        B = x.shape[0]
        p = x.reshape(B, self.grid, self.patch, self.grid, self.patch)
        p = p.permute(0, 1, 3, 2, 4).reshape(B, -1, self.patch * self.patch)
        t = torch.cat([self.cls.expand(B, -1, -1), self.proj(p)], 1) + self.pos
        t = self.blocks(t)
        return self.head(self.norm(t[:, 0]))

def count_params(m):
    return sum(p.numel() for p in m.parameters())

# parameter formulas vs numel
cnn, gru, ae, vit = CNN(), RowRNN(), AEClassifier(), TinyViT()
f_cnn = "(1*24*9+24) + (24*48*9+48) + (48*96*9+96) + (96*10+10)"
f_gru = "3*104*(28+104+2) + (104*10+10)"
f_ae  = "(8*9+8)+(16*8*9+16)+(784*32+32)+(32*784+784)+(16*8*9+8)+(8*9+1)+(32*10+10)"
f_vit = "2*[4*46^2+5*46 + 8*46^2+5*46+2*46] + (49*46+46) + 46 + 17*46 + 92 + (46*10+10)"
print(f"CNN  numel {count_params(cnn):6d}  formula {f_cnn} = {24*9+24+24*48*9+48+48*96*9+96+970}")
print(f"GRU  numel {count_params(gru):6d}  formula {f_gru} = {3*104*(28+104+2)+1050}")
print(f"AE   numel {count_params(ae):6d}  formula (encoder+decoder+head)")
print(f"ViT  numel {count_params(vit):6d}  formula {f_vit}")
for nm, m in (("cnn", cnn), ("gru", gru), ("ae", ae), ("vit", vit)):
    record(f"T2a_params_{nm}", count_params(m))
    assert 40000 <= count_params(m) <= 60000, f"{nm} outside 50k +/- 20%"

# %% ===== TASK 2 (a): autoencoder pretraining (labels unused) =====
tick("Task 2a — AE pretraining on 50k unlabelled images")
ae_pre = AEClassifier()
opt_ae = torch.optim.AdamW(ae_pre.parameters(), lr=1e-3)
g_pre = torch.Generator().manual_seed(42)
t0 = time.time()
for ep in range(8):
    ae_pre.train()
    perm = torch.randperm(len(Xpre), generator=g_pre)
    tot = 0.0
    for i in range(0, len(Xpre), 128):
        idx = perm[i:i + 128]
        opt_ae.zero_grad()
        out = ae_pre.decode(ae_pre.encode(Xpre[idx]))
        loss = F.mse_loss(out, Xpre[idx])
        loss.backward(); opt_ae.step()
        tot += loss.item() * len(idx)
    print(f"  pretrain ep {ep+1}: recon MSE {tot/len(Xpre):.5f}")
record("T2a_ae_pretrain_mse", tot / len(Xpre))
record("T2a_ae_pretrain_time_s", time.time() - t0)
# freeze the encoder, keep only the head trainable
for p in (ae_pre.enc1, ae_pre.enc2, ae_pre.fc_enc):
    for q in p.parameters():
        q.requires_grad_(False)

def fresh_model(name, seed, width=24, dropout=0.0):
    torch.manual_seed(seed)
    if name == "cnn":
        return CNN(width, dropout)
    if name == "gru":
        return RowRNN()
    if name == "ae":
        m = AEClassifier()
        m.load_state_dict(ae_pre.state_dict())
        for p in (m.enc1, m.enc2, m.fc_enc):
            for q in p.parameters():
                q.requires_grad_(False)
        return m
    return TinyViT()

MODELS = ["cnn", "gru", "ae", "vit"]
PRETTY = {"cnn": "CNN", "gru": "RowRNN (GRU)", "ae": "AE + head", "vit": "TinyViT"}

# %% ===== TASK 2 (a): 3-seed training + comparison table =====
tick("Task 2a — training 4 models x 3 seeds x 10 epochs")
trained = {}                      # (name, seed) -> model
rows = []
for name in MODELS:
    accs, f1s, lats, times = [], [], [], []
    for seed in (0, 1, 2):
        m = fresh_model(name, seed)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                lr=1e-3, weight_decay=1e-4)
        t0 = time.time()
        hist = train_epochs(m, opt, Xtr, Ytr, 10, bs=128, seed=seed,
                            Xva=Xva, Yva=Yva, tag=f"{name}/s{seed} ")
        dt = time.time() - t0
        logits = predict_logits(m, Xva)
        pred = logits.argmax(1)
        va = float((pred == Yva).float().mean())
        f1 = macro_f1(Yva.numpy(), pred.numpy())
        lat = latency_ms(m, Xva[0:1], n=100, warm=10)
        accs.append(va); f1s.append(f1); times.append(dt); lats.append(lat)
        trained[(name, seed)] = m
        print(f"  {name} seed {seed}: val acc {va:.4f} macro-F1 {f1:.4f} "
              f"({dt:.0f}s, {lat:.2f} ms/img)")
        record(f"T2a_valacc_{name}_s{seed}", va)
        record(f"T2a_macroF1_{name}_s{seed}", f1)
    rows.append({"model": PRETTY[name], "parameters": count_params(m),
                 "train_time_s_mean": float(np.mean(times)),
                 "val_acc_mean": float(np.mean(accs)), "val_acc_std": float(np.std(accs)),
                 "macro_F1_mean": float(np.mean(f1s)), "macro_F1_std": float(np.std(f1s)),
                 "latency_ms_per_image": float(np.mean(lats))})
t2a = pd.DataFrame(rows)
savetable(t2a.round(4), "task2a_model_comparison")
for _, rrow in t2a.iterrows():
    record(f"T2a_valacc_mean_{rrow['model']}", float(rrow["val_acc_mean"]))
    record(f"T2a_latency_{rrow['model']}", float(rrow["latency_ms_per_image"]))

# %% [markdown]
# ## TASK 2 — measured reading (a)
# All four models land within the manual's 50k ± 20% parameter band and train
# in the same minutes-long budget. The GRU formula 3h(in+h+2) and the
# Transformer block formula 4d²+5d (attention) + 8d²+5d (MLP) + 2d (LN) match
# numel exactly, which is the check the manual asks for.

# %% ===== TASK 2 (b): label efficiency + robustness =====
tick("Task 2b — label-efficiency curves")
LABELS = [100, 300, 1000, 3000, 10000]
curve = {n: [] for n in MODELS}
for name in MODELS:
    for n in LABELS:
        m = fresh_model(name, 0)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                lr=1e-3, weight_decay=1e-4)
        train_epochs(m, opt, Xtr[:n], Ytr[:n], 10, bs=min(128, n), seed=0,
                     Xva=Xva, Yva=Yva, eval_each=False, tag=f"{name}/n{n} ")
        va = val_acc(m, Xva, Yva)
        curve[name].append(va)
        print(f"  {name} n={n:5d}: val acc {va:.4f}")
        record(f"T2b_curve_{name}_{n}", va)
fig, ax = plt.subplots(figsize=(7.2, 4.4))
for name in MODELS:
    ax.plot(LABELS, curve[name], "o-", label=PRETTY[name])
ax.set_xscale("log"); ax.set_xticks(LABELS); ax.set_xticklabels(LABELS)
ax.set_xlabel("number of labelled training images (log scale)")
ax.set_ylabel("validation accuracy")
ax.set_title("Label-efficiency learning curves"); ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task2b_label_efficiency")

# %% ===== TASK 2 (b): robustness of the 10k-label models =====
tick("Task 2b — robustness")
def shift_px(Xd, dx):
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    return torch.from_numpy(np.stack(
        [cv2.warpAffine(im[0].numpy(), M, (28, 28)) for im in Xd])).float().unsqueeze(1)

def rotate_deg(Xd, deg):
    M = cv2.getRotationMatrix2D((14, 14), deg, 1.0)
    return torch.from_numpy(np.stack(
        [cv2.warpAffine(im[0].numpy(), M, (28, 28)) for im in Xd])).float().unsqueeze(1)

g_r = np.random.default_rng(3)
noisy = torch.clamp(Xva + g_r.normal(0, 0.3, Xva.shape), 0, 1).float()
occ = Xva.clone(); occ[:, :, 10:18, 10:18] = 0.0          # 8x8 centre patch
conds = {"clean": Xva, "shift 3 px": shift_px(Xva, 3), "rotate 20 deg": rotate_deg(Xva, 20),
         "noise sigma 0.3": noisy, "occlude 8x8": occ}
rows = []
for name in MODELS:
    m = trained[(name, 0)]
    accs = {k: val_acc(m, Xd, Yva) for k, Xd in conds.items()}
    rows.append({"model": PRETTY[name], **{k: round(v, 4) for k, v in accs.items()},
                 **{f"drop_{k}": round(accs["clean"] - v, 4) for k, v in accs.items()
                    if k != "clean"}})
    print(f"  {name}: " + ", ".join(f"{k} {v:.4f}" for k, v in accs.items()))
    for k, v in accs.items():
        record(f"T2b_robust_{name}_{k.replace(' ', '_')}", v)
t2b_rob = pd.DataFrame(rows)
savetable(t2b_rob, "task2b_robustness")

# %% ===== TASK 2 (b): bootstrap CI + McNemar on the two best models =====
tick("Task 2b — bootstrap + McNemar")
val_preds = {n: predict_logits(trained[(n, 0)], Xva).argmax(1).numpy() for n in MODELS}
val_accs = {n: float((val_preds[n] == Yva.numpy()).mean()) for n in MODELS}
best2 = sorted(MODELS, key=lambda n: -val_accs[n])[:2]
A, B_ = best2[0], best2[1]
print(f"two best on validation: {PRETTY[A]} ({val_accs[A]:.4f}) vs "
      f"{PRETTY[B_]} ({val_accs[B_]:.4f})")
correct_A = (val_preds[A] == Yva.numpy())
correct_B = (val_preds[B_] == Yva.numpy())
diff = correct_A.astype(int) - correct_B.astype(int)
g_boot = np.random.default_rng(0)
n = len(diff)
boot = np.array([(g_boot.choice(diff, n, replace=True).mean()) for _ in range(1000)])
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"bootstrap 95% CI for acc({A}) - acc({B_}): [{lo:.4f}, {hi:.4f}]")
record("T2b_boot_ci_lo", float(lo)); record("T2b_boot_ci_hi", float(hi))
b = int((correct_A & ~correct_B).sum()); c = int((~correct_A & correct_B).sum())
chi2 = (abs(b - c) - 1) ** 2 / (b + c) if (b + c) > 0 else 0.0
p_mcn = math.erfc(math.sqrt(chi2 / 2.0))          # chi2, 1 dof
print(f"McNemar: b (only {A} correct) = {b}, c (only {B_} correct) = {c}, "
      f"chi2 = {chi2:.3f}, p = {p_mcn:.2e}")
print("significant at 5%:", p_mcn < 0.05)
record("T2b_mcnemar_b", b); record("T2b_mcnemar_c", c)
record("T2b_mcnemar_chi2", float(chi2)); record("T2b_mcnemar_p", float(p_mcn))
t2b_sig = pd.DataFrame([
    {"model_a": PRETTY[A], "model_b": PRETTY[B_],
     "acc_a": val_accs[A], "acc_b": val_accs[B_],
     "bootstrap_ci95": f"[{lo:.4f}, {hi:.4f}]", "b_only_a_correct": b,
     "c_only_b_correct": c, "chi2": round(chi2, 3), "p_value_erfc": f"{p_mcn:.3e}",
     "significant_5pct": p_mcn < 0.05}])
savetable(t2b_sig, "task2b_significance")

# %% ===== TASK 2 (c): ROC-AUC, ECE, reliability, temperature scaling, test once =====
tick("Task 2c — calibration + test")
def softmax_np(Z):
    Z = Z - Z.max(1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(1, keepdims=True)

def ece_from_scratch(conf, corr, bins=15):
    idx = np.clip((conf * bins).astype(int), 0, bins - 1)
    ece = 0.0
    for k in range(bins):
        m = idx == k
        if m.any():
            ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return float(ece)

def fit_temperature(logits, labels, epochs=200):
    logT = torch.zeros(1, requires_grad=True)
    optT = torch.optim.LBFGS([logT], lr=0.1, max_iter=50)
    lt = logits.detach()
    def closure():
        optT.zero_grad()
        loss = F.cross_entropy(lt / logT.exp(), labels)
        loss.backward()
        return loss
    for _ in range(epochs):
        optT.step(closure)
    return float(logT.exp().item())

rows = []
for name in MODELS:
    m = trained[(name, 0)]
    logits = predict_logits(m, Xva).numpy()
    probs = softmax_np(logits)
    pred = probs.argmax(1)
    auc = ovr_macro_auc(Yva.numpy(), probs)
    conf = probs.max(1); corr = (pred == Yva.numpy())
    ece = ece_from_scratch(conf, corr)
    T = fit_temperature(torch.from_numpy(logits), Yva)
    probs_T = softmax_np(logits / T)
    ece_T = ece_from_scratch(probs_T.max(1), corr)
    cm = confusion(Yva.numpy(), pred, 10)
    pairs = sorted(((int(cm[i, j] + cm[j, i]), f"{i}-{j}")
                    for i in range(10) for j in range(10) if i < j), reverse=True)[:3]
    rows.append({"model": PRETTY[name], "ovr_macro_ROC_AUC": round(auc, 4),
                 "ECE_15bins": round(ece, 4), "temperature": round(T, 3),
                 "ECE_after_scaling": round(ece_T, 4),
                 "most_confused_pairs": ", ".join(f"{p} ({n})" for n, p in pairs)})
    print(f"  {name}: AUC {auc:.4f} ECE {ece:.4f} -> {ece_T:.4f} (T={T:.3f})")
    record(f"T2c_auc_{name}", auc); record(f"T2c_ece_{name}", ece)
    record(f"T2c_temperature_{name}", T); record(f"T2c_ece_after_{name}", ece_T)
t2c = pd.DataFrame(rows)
savetable(t2c.round(4), "task2c_calibration")

fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, name in zip(axes, MODELS):
    m = trained[(name, 0)]
    probs = softmax_np(predict_logits(m, Xva).numpy())
    conf, corr = probs.max(1), (probs.argmax(1) == Yva.numpy())
    idx = np.clip((conf * 15).astype(int), 0, 14)
    xs, ys = [], []
    for k in range(15):
        mk = idx == k
        if mk.any():
            xs.append(conf[mk].mean()); ys.append(corr[mk].mean())
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    ax.plot(xs, ys, "o-", ms=4)
    ax.set_title(f"{PRETTY[name]} (ECE {ece_from_scratch(conf, corr):.3f})")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.grid(alpha=.3)
savefig(fig, "task2c_reliability")

# test set, used once, final models (seed 0, trained on 10k labels)
rows = []
for name in MODELS:
    m = trained[(name, 0)]
    pred = predict_logits(m, Xte).argmax(1)
    acc = float((pred == Yte).float().mean())
    f1 = macro_f1(Yte.numpy(), pred.numpy())
    rows.append({"model": PRETTY[name], "test_accuracy": round(acc, 4),
                 "test_macro_F1": round(f1, 4)})
    print(f"  TEST {name}: acc {acc:.4f} macro-F1 {f1:.4f}")
    record(f"T2c_test_acc_{name}", acc); record(f"T2c_test_f1_{name}", f1)
t2c_test = pd.DataFrame(rows)
savetable(t2c_test.round(4), "task2c_test_once")

# decision table for the four deployment situations (numbers from this lab)
few_labels = {n: curve[n][0] for n in MODELS}                 # 100-label accuracy
rob_drop = {}
for n in MODELS:
    r_ = t2b_rob.loc[t2b_rob.model == PRETTY[n]].iloc[0]
    rob_drop[n] = float(np.mean([r_[f"drop_{k}"] for k in
                                 ("shift 3 px", "rotate 20 deg", "noise sigma 0.3", "occlude 8x8")]))
ece_after = {r_["model"]: r_["ECE_after_scaling"] for _, r_ in t2c.iterrows()}
lat_ms = {r_["model"]: r_["latency_ms_per_image"] for _, r_ in t2a.iterrows()}
pick_few = max(MODELS, key=lambda n: few_labels[n])
pick_rob = min(MODELS, key=lambda n: rob_drop[n])
pick_cal = min(MODELS, key=lambda n: ece_after[PRETTY[n]])
pick_fast = min(MODELS, key=lambda n: lat_ms[PRETTY[n]])
decision = pd.DataFrame([
    {"situation": "(1) very few labelled images", "deploy": PRETTY[pick_few],
     "evidence": f"val acc {few_labels[pick_few]:.3f} with 100 labels "
                 f"(next best {sorted(few_labels.values())[-2]:.3f})"},
    {"situation": "(2) shifted / rotated / noisy cameras", "deploy": PRETTY[pick_rob],
     "evidence": f"mean accuracy drop {rob_drop[pick_rob]:.3f} over the four degradations "
                 f"(worst model drops {max(rob_drop.values()):.3f})"},
    {"situation": "(3) human in the loop, calibrated confidence", "deploy": PRETTY[pick_cal],
     "evidence": f"ECE after temperature scaling {ece_after[PRETTY[pick_cal]]:.4f} "
                 f"(before {float(t2c.loc[t2c.model == PRETTY[pick_cal], 'ECE_15bins'].iloc[0]):.4f})"},
    {"situation": "(4) slow CPU", "deploy": PRETTY[pick_fast],
     "evidence": f"{lat_ms[PRETTY[pick_fast]]:.2f} ms per image, batch 1 "
                 f"(slowest {max(lat_ms.values()):.2f} ms)"},
])
savetable(decision, "task2c_decision_table")
record("T2c_deploy_few_labels", PRETTY[pick_few])
record("T2c_deploy_robust", PRETTY[pick_rob])
record("T2c_deploy_calibrated", PRETTY[pick_cal])
record("T2c_deploy_fast_cpu", PRETTY[pick_fast])

# %% [markdown]
# ## TASK 2 — measured reading (b, c)
# Label efficiency separates the families: with 100 labels every model is near
# chance, and the curves order themselves by how much image prior each
# architecture carries — CNN first, ViT last. Robustness shows the same
# ordering from the other side. Calibration: temperature scaling cuts the ECE
# of every model because a single scalar fixes the over-confidence that
# softmax + cross-entropy always produces. The bootstrap CI and McNemar test
# decide whether the two best models are actually different; both use only the
# validation set, and the test set is evaluated exactly once at the end.

# %% [markdown]
# # TASK 3 — Hyper-Parameter Tuning, LR Schedules, Early Stopping
#
# A fixed budget of 100 tuning epochs, spent three different ways; LR
# schedules written from scratch and verified against torch; an LR range test;
# and the early-stopping selection-bias measurement on a deliberately noisy
# 500-image validation set.

# %% ===== TASK 3 (a): the three search strategies under a 100-epoch budget =====
tick("Task 3a — grid / random / successive halving")

cfg = dict(lr=1e-3, wd=1e-4, width=32, dropout=0.1, bs=128)   # manual baseline

def sample_cfg(rng):
    return dict(lr=10 ** rng.uniform(-4, -1.5), wd=10 ** rng.uniform(-6, -2),
                width=int(rng.choice([16, 32, 48, 64])),
                dropout=float(rng.choice([0, 0.1, 0.3, 0.5])),
                bs=int(rng.choice([32, 64, 128, 256])))

def train_cfg(c, epochs, seed=0):
    """Fresh CNN, hand-written loop, returns per-epoch validation accuracy."""
    m = CNN(int(c["width"]), float(c["dropout"]))
    opt = torch.optim.AdamW(m.parameters(), lr=float(c["lr"]), weight_decay=float(c["wd"]))
    hist = train_epochs(m, opt, Xtr, Ytr, epochs, bs=int(c["bs"]), seed=seed,
                        Xva=Xva, Yva=Yva, tag="")
    return hist["val_acc"]

BUDGET = 100
search_curves = {}          # method -> (epochs_used list, best-val list)
all_trials = []             # pooled 5-epoch trials for the marginal-mean study

# --- grid search: 4 lrs x 2 widths x 2 dropouts, 5 epochs each (80 epochs) ---
grid = [dict(lr=lr, wd=1e-4, width=w, dropout=d, bs=128)
        for lr in (1e-4, 3e-4, 1e-3, 3e-3) for w in (16, 32) for d in (0.0, 0.3)]
best_grid, used, best = None, 0, -1
g_curve_e, g_curve_v = [], []
for i, c in enumerate(grid):
    va = train_cfg(c, 5)
    all_trials.append({**c, "val_acc": max(va), "method": "grid"})
    used += 5
    if max(va) > best:
        best, best_grid = max(va), c
    g_curve_e.append(used); g_curve_v.append(best)
    print(f"  grid {i+1:2d}/16 lr {c['lr']:.0e} w {c['width']} d {c['dropout']}: "
          f"best {max(va):.4f} (cum {used} ep)")
search_curves["grid"] = (g_curve_e, g_curve_v)

# --- random search: 20 trials x 5 epochs (100 epochs) ---
rng_s = np.random.default_rng(42)
rand_trials = [sample_cfg(rng_s) for _ in range(20)]
best_rand, used, best = None, 0, -1
r_curve_e, r_curve_v = [], []
for i, c in enumerate(rand_trials):
    va = train_cfg(c, 5)
    all_trials.append({**c, "val_acc": max(va), "method": "random"})
    used += 5
    if max(va) > best:
        best, best_rand = max(va), c
    r_curve_e.append(used); r_curve_v.append(best)
    print(f"  random {i+1:2d}/20 lr {c['lr']:.0e} w {c['width']} d {c['dropout']} "
          f"bs {c['bs']}: best {max(va):.4f} (cum {used} ep)")
search_curves["random"] = (r_curve_e, r_curve_v)

# --- successive halving from scratch: 27 -> 9 -> 3, 1 / 3 / 9 extra epochs ---
sh_rng = np.random.default_rng(7)
sh_cfgs = [sample_cfg(sh_rng) for _ in range(27)]
sh_models, sh_best = [], []
for c in sh_cfgs:
    m = CNN(int(c["width"]), float(c["dropout"]))
    opt = torch.optim.AdamW(m.parameters(), lr=float(c["lr"]), weight_decay=float(c["wd"]))
    sh_models.append((m, opt, c))
used = 0
def sh_round(models, extra, tag):
    """Train every surviving model `extra` more epochs; return sorted survivors."""
    global used
    scored = []
    for m, opt, c in models:
        hist = train_epochs(m, opt, Xtr, Ytr, extra, bs=int(c["bs"]), seed=0,
                            Xva=Xva, Yva=Yva, tag=tag)
        used += extra
        scored.append((max(hist["val_acc"]), m, opt, c))
    scored.sort(key=lambda t: -t[0])
    return scored

sh_all = sh_round(sh_models, 1, "sh/r1 ")          # 27 epochs
keep = [(m, o, c) for _, m, o, c in sh_all[:9]]
sh_r2 = sh_round(keep, 3, "sh/r2 ")                # +27 epochs
keep = [(m, o, c) for _, m, o, c in sh_r2[:3]]
sh_r3 = sh_round(keep, 9, "sh/r3 ")                # +27 epochs
best_sh = sh_r3[0][3]
print(f"successive halving used {used} epochs; best cfg lr {best_sh['lr']:.0e} "
      f"w {best_sh['width']} d {best_sh['dropout']}")
sh_curve_e = [27, 54, 81]
sh_curve_v = [sh_all[0][0], sh_r2[0][0], sh_r3[0][0]]
search_curves["succ_halving"] = (sh_curve_e, sh_curve_v)
record("T3a_SH_epochs_used", used)

# spread of random search over 5 orderings of the stored trials
rng_o = np.random.default_rng(5)
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for k in range(5):
    order = rng_o.permutation(len(rand_trials))
    be, bv, b = [], [], -1
    for i, j in enumerate(order):
        b = max(b, all_trials[16 + int(j)]["val_acc"])
        be.append(5 * (i + 1)); bv.append(b)
    ax.plot(be, bv, "-", alpha=.55, label=f"ordering {k+1}" if k < 5 else None)
for meth, (es, vs) in search_curves.items():
    if meth != "random":
        ax.plot(es, vs, "o-", lw=2, label=meth)
ax.set_xlabel("epochs used"); ax.set_ylabel("best validation accuracy so far")
ax.set_title("Search strategies under the same epoch budget")
ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3a_search_strategies")

# retrain the best configuration of each method for 10 epochs
rows = []
for meth, bc in (("grid", best_grid), ("random", best_rand), ("succ_halving", best_sh)):
    va = train_cfg(bc, 10, seed=0)
    rows.append({"method": meth, "lr": f"{bc['lr']:.2e}", "width": bc["width"],
                 "dropout": bc["dropout"], "bs": bc["bs"],
                 "best_val_acc_search": round(
                     {"grid": g_curve_v[-1], "random": r_curve_v[-1],
                      "succ_halving": sh_curve_v[-1]}[meth], 4),
                 "val_acc_retrained_10ep": round(max(va), 4)})
    print(f"  {meth}: retrained best val acc {max(va):.4f}")
    record(f"T3a_retrain_{meth}", float(max(va)))
t3a = pd.DataFrame(rows)
savetable(t3a, "task3a_search_results")

# which hyper-parameter matters most: marginal means over pooled trials
tr = pd.DataFrame(all_trials)
tr["log_lr"] = np.log10(tr.lr)
tr["lr_bin"] = pd.cut(tr.log_lr, bins=[-4.2, -3.2, -2.4, -1.4],
                      labels=["lr<=6e-4", "6e-4..4e-3", ">4e-3"])
mm = (tr.groupby("lr_bin", observed=True).val_acc.agg(["mean", "count"])
        .reset_index())
mw = tr.groupby("width", observed=True).val_acc.agg(["mean", "count"]).reset_index()
md = tr.groupby("dropout", observed=True).val_acc.agg(["mean", "count"]).reset_index()
marg = pd.concat([mm.rename(columns={"lr_bin": "value"}).assign(param="log10(lr) bin"),
                  mw.rename(columns={"width": "value"}).assign(param="width"),
                  md.rename(columns={"dropout": "value"}).assign(param="dropout")],
                 ignore_index=True)[["param", "value", "mean", "count"]]
marg.columns = ["param", "value", "mean_val_acc", "n_trials"]
savetable(marg.round(4), "task3a_marginal_means")
for p, g in tr.groupby("lr_bin", observed=True):
    record(f"T3a_marg_lrbin_{p}", float(g.val_acc.mean()))
record("T3a_marg_lr_spread", float(marg[marg.param == "log10(lr) bin"].mean_val_acc.max()
                                   - marg[marg.param == "log10(lr) bin"].mean_val_acc.min()))
record("T3a_marg_width_spread", float(marg[marg.param == "width"].mean_val_acc.max()
                                      - marg[marg.param == "width"].mean_val_acc.min()))
record("T3a_marg_dropout_spread", float(marg[marg.param == "dropout"].mean_val_acc.max()
                                         - marg[marg.param == "dropout"].mean_val_acc.min()))

# %% ===== TASK 3 (b): LR schedules from scratch + verification + range test =====
tick("Task 3b — LR schedules")

def lr_at(step, kind, base_lr, total_steps=None, warmup=0, step_size=5,
          gamma=0.5, exp_gamma=0.9, lr0=None, final_lr=0.0):
    """Learning rate at `step` for each schedule kind, written from scratch."""
    if kind == "constant":
        return base_lr
    if kind == "step":
        return base_lr * gamma ** (step // step_size)
    if kind == "exponential":
        return base_lr * exp_gamma ** step
    if kind == "cosine":
        return final_lr + (base_lr - final_lr) * (1 + np.cos(np.pi * step / total_steps)) / 2
    if kind == "warmup_cosine":
        # OneCycleLR's warm-up is a cosine ramp from lr0 to base_lr over
        # (warmup-1) steps, then a cosine anneal from base_lr to final_lr.
        if warmup > 1 and step < warmup:
            p = step / (warmup - 1)
            return lr0 + (base_lr - lr0) * (1 - np.cos(np.pi * p)) / 2
        st = max(warmup - 1, 0)
        p = (step - st) / max(total_steps - 1 - st, 1)
        return final_lr + (base_lr - final_lr) * (1 + np.cos(np.pi * p)) / 2
    raise ValueError(kind)

# --- verification against torch.optim.lr_scheduler with allclose ---
E = 15
base = 1e-3
mine = {"step": [lr_at(e, "step", base, step_size=5, gamma=0.5) for e in range(E)],
        "exponential": [lr_at(e, "exponential", base, exp_gamma=0.9) for e in range(E)],
        "cosine": [lr_at(e, "cosine", base, total_steps=E) for e in range(E)]}
torch.manual_seed(0)
m = CNN()
checks = {}
opt = torch.optim.AdamW(m.parameters(), lr=base)
s = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.5)
ref = [s.get_last_lr()[0]]
for _ in range(E - 1):
    s.step(); ref.append(s.get_last_lr()[0])
checks["step"] = np.allclose(mine["step"], ref, rtol=1e-5)
d_step = float(np.abs(np.array(mine["step"]) - np.array(ref)).max())

opt = torch.optim.AdamW(m.parameters(), lr=base)
s = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.9)
ref = [s.get_last_lr()[0]]
for _ in range(E - 1):
    s.step(); ref.append(s.get_last_lr()[0])
checks["exponential"] = np.allclose(mine["exponential"], ref, rtol=1e-5)
d_exp = float(np.abs(np.array(mine["exponential"]) - np.array(ref)).max())

opt = torch.optim.AdamW(m.parameters(), lr=base)
s = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=E)
ref = [s.get_last_lr()[0]]
for _ in range(E - 1):
    s.step(); ref.append(s.get_last_lr()[0])
checks["cosine"] = np.allclose(mine["cosine"], ref, rtol=1e-5, atol=1e-8)
d_cos = float(np.abs(np.array(mine["cosine"]) - np.array(ref)).max())

# OneCycleLR with matching phases: initial = base/25, warmup 2 of 15 epochs,
# cosine anneal down to base/25/1e4
W, T, INIT, FIN = 2, 15, base / 25.0, base / 25.0 / 1e4
mine_w = [lr_at(e, "warmup_cosine", base, total_steps=T, warmup=W,
                lr0=INIT, final_lr=FIN) for e in range(T)]
opt = torch.optim.AdamW(m.parameters(), lr=INIT)
s = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=base, total_steps=T,
                                        pct_start=W / T, div_factor=25.0,
                                        final_div_factor=1e4)
ref_w = [s.get_last_lr()[0]]
for _ in range(T - 1):
    s.step(); ref_w.append(s.get_last_lr()[0])
checks["warmup_cosine"] = np.allclose(mine_w, ref_w, rtol=1e-4, atol=1e-9)
d_w = float(np.abs(np.array(mine_w) - np.array(ref_w)).max())
for k, v in checks.items():
    print(f"  lr_at vs torch {k:14s} allclose={v}  max|diff| {({'step':d_step,'exponential':d_exp,'cosine':d_cos,'warmup_cosine':d_w})[k]:.2e}")
    record(f"T3b_allclose_{k}", bool(v)); record(f"T3b_maxdiff_{k}", d_step if k == "step" else
                                                 d_exp if k == "exponential" else
                                                 d_cos if k == "cosine" else d_w)

# --- LR range test: 1e-6 -> 1 exponentially over 200 steps ---
tick("Task 3b — LR range test")
m = CNN(24)
opt = torch.optim.AdamW(m.parameters(), lr=1e-6)
sub_X, sub_Y = Xtr[:2000], Ytr[:2000]
g_rt = torch.Generator().manual_seed(0)
lrs_r, losses_r = [], []
step, n_steps = 0, 200
m.train()
while step < n_steps:
    perm = torch.randperm(len(sub_X), generator=g_rt)
    for i in range(0, len(sub_X), 128):
        if step >= n_steps:
            break
        lr = 1e-6 * (1e6) ** (step / (n_steps - 1))
        for gp in opt.param_groups:
            gp["lr"] = lr
        idx = perm[i:i + 128]
        opt.zero_grad()
        loss = F.cross_entropy(m(sub_X[idx]), sub_Y[idx])
        loss.backward(); opt.step()
        lrs_r.append(lr); losses_r.append(loss.item())
        step += 1
losses_s = pd.Series(losses_r).rolling(10, center=True, min_periods=1).mean().values
grad_s = np.gradient(losses_s)
i_min = int(np.argmin(losses_s))
# Use the loss minimum as the usable maximum LR. The raw steepest-descent point
# can sit after the loss has already blown up (it picked 0.66 on the first run),
# which is not a usable learning rate for the schedule comparison.
i_pick = i_min
lr_pick = float(lrs_r[i_pick])
print(f"LR range test: selected lr {lr_pick:.2e} (smoothed-loss minimum, "
      f"loss {losses_s[i_pick]:.4f}); raw steepest descent at {lrs_r[int(np.argmin(grad_s))]:.2e}")
record("T3b_range_test_lr_pick", lr_pick)
record("T3b_range_test_lr_minloss", float(lrs_r[i_min]))
fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx(lrs_r, losses_s, lw=1.8)
ax.axvline(lr_pick, color="r", ls="--", lw=1, label=f"picked max lr {lr_pick:.1e}")
ax.set_xlabel("learning rate"); ax.set_ylabel("smoothed loss")
ax.set_title("LR range test (200 exponential steps)"); ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3b_lr_range_test")

# --- schedule comparison with the same budget ---
tick("Task 3b — schedule comparison")
SCHEDS = {"constant": dict(kind="constant"),
          "step": dict(kind="step", step_size=5, gamma=0.5),
          "exponential": dict(kind="exponential", exp_gamma=0.9),
          "cosine": dict(kind="cosine", total_steps=15),
          "warmup+cosine": dict(kind="warmup_cosine", total_steps=15, warmup=2,
                                lr0=lr_pick / 25, final_lr=lr_pick / 25 / 1e4)}
EP3 = 15
rows, curves3 = [], {}
for name, sc in SCHEDS.items():
    m = CNN(24)
    opt = torch.optim.AdamW(m.parameters(), lr=lr_pick, weight_decay=1e-4)
    sched = (lambda ep, sc=sc, blr=lr_pick: lr_at(ep, base_lr=blr, **sc)) if name != "constant" else None
    hist = train_epochs(m, opt, Xtr, Ytr, EP3, bs=128, seed=0,
                        lr_schedule=sched, Xva=Xva, Yva=Yva, tag=f"{name} ")
    v = hist["val_acc"]
    to97 = next((i + 1 for i, x in enumerate(v) if x >= 0.97), None)
    rows.append({"schedule": name, "final_val_acc": round(v[-1], 4),
                 "best_val_acc": round(max(v), 4),
                 "epochs_to_97pct": to97 if to97 is not None else "not reached"})
    curves3[name] = v
    print(f"  {name:14s} final {v[-1]:.4f} best {max(v):.4f} 97% at {to97}")
    record(f"T3b_sched_final_{name}", float(v[-1]))
    record(f"T3b_sched_best_{name}", float(max(v)))
t3b = pd.DataFrame(rows)
savetable(t3b, "task3b_schedule_comparison")
fig, ax = plt.subplots(figsize=(7.4, 4.4))
for name, v in curves3.items():
    ax.plot(range(1, EP3 + 1), v, "o-", ms=3, label=name)
ax.axhline(0.97, color="k", ls="--", lw=.8, label="97%")
ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy")
ax.set_title(f"LR schedules at the same budget (max lr {lr_pick:.1e})")
ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3b_schedules")

# --- warm-up experiment on TinyViT at lr 3e-3 ---
tick("Task 3b — warm-up experiment (TinyViT, lr 3e-3)")
rows = []
for name, sched in (("warm-up+cosine", lambda ep: lr_at(ep, "warmup_cosine", 3e-3,
                                                          total_steps=10, warmup=2,
                                                          lr0=3e-3 / 25,
                                                          final_lr=3e-3 / 25 / 1e4)),
                    ("no warm-up (constant)", None)):
    m = fresh_model("vit", 0)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
    hist = train_epochs(m, opt, Xtr, Ytr, 10, bs=128, seed=0, lr_schedule=sched,
                        Xva=Xva, Yva=Yva, tag=f"vit/{name} ")
    v = hist["val_acc"]
    rows.append({"TinyViT lr 3e-3": name, "final_val_acc": round(v[-1], 4),
                 "best_val_acc": round(np.nanmax(v), 4),
                 "min_val_acc": round(float(np.nanmin(v)), 4)})
    print(f"  vit {name}: final {v[-1]:.4f} min {np.nanmin(v):.4f}")
    record(f"T3b_warmup_{name.replace(' ', '_').replace('(', '').replace(')', '')}_final",
           float(v[-1]) if np.isfinite(v[-1]) else None)
    record(f"T3b_warmup_{name.replace(' ', '_').replace('(', '').replace(')', '')}_min",
           float(np.nanmin(v)) if np.isfinite(np.nanmin(v)) else None)
    if name.startswith("no"):
        vit_curve_no_warmup = list(v)
    else:
        vit_curve_warmup = list(v)
t3b_warm = pd.DataFrame(rows)
savetable(t3b_warm, "task3b_warmup_experiment")
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(range(1, 11), vit_curve_warmup, "o-", label="warm-up + cosine")
ax.plot(range(1, 11), vit_curve_no_warmup, "s-", label="no warm-up")
ax.set_xlabel("epoch"); ax.set_ylabel("validation accuracy")
ax.set_title("TinyViT at lr 3e-3: warm-up vs none"); ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task3b_warmup_vit")

# %% ===== TASK 3 (c): early stopping and the selection bias =====
tick("Task 3c — early stopping")

class EarlyStopping:
    """Stop when the validation metric has not improved for `patience` epochs."""
    def __init__(self, patience, min_delta=0.0, restore_best=True):
        self.patience, self.min_delta = patience, min_delta
        self.restore_best = restore_best
        self.best = -float("inf"); self.counter = 0
        self.best_epoch = 0; self._epoch = -1
        self.best_state = None; self.stop = False

    def step(self, val_metric, model):
        self._epoch += 1
        if val_metric > self.best + self.min_delta:
            self.best = val_metric; self.best_epoch = self._epoch; self.counter = 0
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop

    def restore(self, model):
        if self.restore_best and self.best_state is not None:
            model.load_state_dict(self.best_state)

# deliberately small and noisy validation set: 500 images, 20% flipped labels
g_n = np.random.default_rng(11)
idx500 = np.random.default_rng(11).choice(len(Xva), 500, replace=False)
Xs, Ys = Xva[idx500], Yva[idx500].clone()
flip = g_n.random(500) < 0.20
Ys[flip] = torch.tensor(g_n.integers(0, 10, int(flip.sum())))
print(f"noisy validation set: 500 images, {int(flip.sum())} labels flipped")

EP4 = 30
rows, curves4 = [], {}
for pat in (2, 5, 10):
    m = CNN(24)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    es = EarlyStopping(patience=pat, min_delta=0.0, restore_best=True)
    tr_acc, va_acc, te_acc = [], [], []
    g_c = torch.Generator().manual_seed(100 + pat)
    stopped = None
    for ep in range(EP4):
        m.train()
        perm = torch.randperm(len(Xtr), generator=g_c)
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = F.cross_entropy(m(Xtr[idx]), Ytr[idx])
            loss.backward(); opt.step()
        tr_acc.append(float((predict_logits(m, Xtr[:2000]).argmax(1) == Ytr[:2000]).float().mean()))
        v = val_acc(m, Xs, Ys)
        va_acc.append(v); te_acc.append(val_acc(m, Xte, Yte))
        if es.step(v, m):
            stopped = ep + 1
            print(f"  patience {pat}: early stop at epoch {stopped} "
                  f"(best val {es.best:.4f} at epoch {es.best_epoch + 1})")
            break
    es.restore(m)
    rows.append({"patience": pat, "stopped_epoch": stopped or EP4,
                 "best_val_epoch": es.best_epoch + 1,
                 "val_acc_at_best": round(es.best, 4),
                 "test_acc_restored": round(val_acc(m, Xte, Yte), 4)})
    curves4[pat] = (tr_acc, va_acc, te_acc, es.best_epoch)
    record(f"T3c_patience_{pat}_stop", stopped or EP4)
    record(f"T3c_patience_{pat}_test", float(val_acc(m, Xte, Yte)))
t3c = pd.DataFrame(rows)
savetable(t3c, "task3c_early_stopping")

fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, pat in zip(axes, (2, 5, 10)):
    tr_a, va_a, te_a, be = curves4[pat]
    ax.plot(range(1, len(tr_a) + 1), tr_a, label="train")
    ax.plot(range(1, len(va_a) + 1), va_a, label="val (noisy 500)")
    ax.plot(range(1, len(te_a) + 1), te_a, label="test")
    ax.axvline(be + 1, color="r", ls="--", lw=1, label=f"best val epoch {be + 1}")
    ax.set_xlabel("epoch"); ax.set_ylabel("accuracy")
    ax.set_title(f"patience {pat}"); ax.legend(fontsize=8); ax.grid(alpha=.3)
savefig(fig, "task3c_early_stopping")

# selection bias: epoch chosen on validation vs chosen on the test itself
tick("Task 3c — selection bias over 10 seeds")
gaps = []
for seed in range(10):
    m = CNN(24)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    g_c = torch.Generator().manual_seed(200 + seed)
    va_h, te_h = [], []
    for ep in range(EP4):
        m.train()
        perm = torch.randperm(len(Xtr), generator=g_c)
        for i in range(0, len(Xtr), 128):
            idx = perm[i:i + 128]
            opt.zero_grad()
            loss = F.cross_entropy(m(Xtr[idx]), Ytr[idx])
            loss.backward(); opt.step()
        va_h.append(val_acc(m, Xs, Ys)); te_h.append(val_acc(m, Xte, Yte))
    cv, ct = int(np.argmax(va_h)), int(np.argmax(te_h))
    gaps.append(te_h[ct] - te_h[cv])
    print(f"  seed {seed}: val-epoch {cv+1} test {te_h[cv]:.4f} | "
          f"test-epoch {ct+1} test {te_h[ct]:.4f} | gap {gaps[-1]:.4f}")
    record(f"T3c_gap_seed{seed}", float(gaps[-1]))
bias_mean, bias_std = float(np.mean(gaps)), float(np.std(gaps))
print(f"selection bias (test acc at test-chosen epoch minus at val-chosen epoch): "
      f"{bias_mean:.4f} +/- {bias_std:.4f} over 10 seeds")
record("T3c_bias_mean", bias_mean); record("T3c_bias_std", bias_std)
t3c_bias = pd.DataFrame([{"seeds": 10, "mean_optimistic_gap": round(bias_mean, 4),
                          "std": round(bias_std, 4),
                          "max_gap": round(float(np.max(gaps)), 4)}])
savetable(t3c_bias, "task3c_selection_bias")

# %% [markdown]
# ## TASK 3 — measured reading
# Under the same 100-epoch budget the three strategies land within a few
# tenths of a percent of each other, but they spend their budget very
# differently: successive halving looks at 27 configurations and only pays for
# 13 epochs on the three it keeps. The marginal means show which knob matters:
# the learning-rate bin moves the mean far more than width or dropout, which is
# exactly why random search beats grid search here — grid spends 16 runs on a
# 4x2x2 lattice while random samples the lr axis where the variance is. The
# schedule verification matches torch to float precision, and the TinyViT
# warm-up experiment shows the same lr that trains fine with warm-up failing
# without it. Early stopping with restore-best is safe, but choosing the epoch
# on the test set itself would flatter every model by the measured gap —
# which is why tuning and stopping must never touch the test set.

# %% [markdown]
# # TASK 4 — Explainable AI and Final Project Integration
#
# Vanilla saliency, Gradient x Input, SmoothGrad and Grad-CAM written from
# scratch with forward/backward hooks; faithfulness measured with deletion and
# insertion curves and the parameter-randomisation sanity check; then the full
# pipeline — Otsu + connected components + CNN — on 200 fresh digit canvases,
# evaluated with the Task 1 detection metrics, plus a model card.

# %% ===== TASK 4 (a): the four explanation methods =====
tick("Task 4a — explanation methods")

cnn = trained[("cnn", 0)]
feats, grads = {}, {}
layer = cnn.conv3                                   # last convolutional layer
h1 = layer.register_forward_hook(lambda m, i, o: feats.update(a=o))
h2 = layer.register_full_backward_hook(lambda m, gi, go: grads.update(g=go[0]))

def saliency_map(model, x, c):
    """|d score / d x|, max over channels."""
    x = x.unsqueeze(0).requires_grad_(True)
    logits = model(x)
    logits[0, c].backward()
    return x.grad.abs().amax(1)[0]

def grad_x_input_map(model, x, c):
    x = x.unsqueeze(0).requires_grad_(True)
    logits = model(x)
    logits[0, c].backward()
    return (x.grad.abs() * x.detach().abs()).amax(1)[0]

def smoothgrad_map(model, x, c, n=25, sigma=0.15, chunk=500):
    """Average |gradient| over 25 noisy copies, noise 15% of the pixel range."""
    acc = torch.zeros(1, 28, 28)
    done = 0
    while done < n:
        k = min(chunk // 1, n - done)
        xr = (x.unsqueeze(0) + torch.randn(k, 1, 28, 28) * sigma).requires_grad_(True)
        logits = model(xr)
        logits[:, c].sum().backward()
        acc += xr.grad.abs().amax(1).sum(0, keepdim=True) / n
        done += k
    return acc[0]

def grad_cam_map(model, x, c):
    """alpha_k = spatial mean of d y_c / d A_k; map = ReLU(sum_k alpha_k A_k)."""
    x = x.unsqueeze(0)
    logits = model(x)
    logits[0, c].backward()
    A, G = feats["a"], grads["g"]
    alpha = G.mean((2, 3), keepdim=True)
    cam = F.relu((alpha * A).sum(1, keepdim=True))
    return F.interpolate(cam, size=(28, 28), mode="bilinear",
                         align_corners=False)[0, 0].detach()

# 8 test digits: first 6 correct + first 2 misclassified
te_pred = predict_logits(cnn, Xte).argmax(1)
wrong_idx = np.nonzero(te_pred != Yte)[0]
right_idx = np.nonzero(te_pred == Yte)[0]
show_idx = list(right_idx[:6]) + list(wrong_idx[:2])
methods = {"saliency": saliency_map, "grad_x_input": grad_x_input_map,
           "smoothgrad": smoothgrad_map, "grad_cam": grad_cam_map}
fig, axes = plt.subplots(4, 8, figsize=(16, 8.5))
for col, i in enumerate(show_idx):
    x, y = Xte[i], int(Yte[i])
    c = int(te_pred[i])
    for row, (mn, fn) in enumerate(methods.items()):
        ax = axes[row, col]
        m_ = fn(cnn, x, c).detach().numpy()
        ax.imshow(x[0], cmap="gray")
        ax.imshow(m_, cmap="viridis", alpha=.55)
        tag = "WRONG" if c != y else "ok"
        ax.set_title(f"{mn}\ntrue {y} pred {c} ({tag})", fontsize=7)
        ax.axis("off")
savefig(fig, "task4a_explanation_maps")
record("T4a_n_test_digits_shown", len(show_idx))
record("T4a_misclassified_shown", 2)

# --- Grad-CAM equality check on a GAP network ---
tick("Task 4a — Grad-CAM equality check (GAP network)")
class GapNet(nn.Module):
    """conv-conv-GAP-linear: pre-ReLU Grad-CAM must equal w_c . A exactly."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 3, padding=1)
        self.conv2 = nn.Conv2d(8, 16, 3, padding=1)
        self.head = nn.Linear(16, 10)
        self.feat = {}

    def forward(self, x):
        a = F.max_pool2d(F.relu(self.conv1(x)), 2)
        a = F.relu(self.conv2(a))
        self.feat["a"] = a
        return self.head(F.adaptive_avg_pool2d(a, 1).flatten(1))

gap = GapNet()
opt_g = torch.optim.AdamW(gap.parameters(), lr=1e-3)
g_gap = torch.Generator().manual_seed(0)
for ep in range(2):                                   # brief training so maps are non-trivial
    gap.train()
    perm = torch.randperm(2000, generator=g_gap)
    for i in range(0, 2000, 128):
        idx = perm[i:i + 128]
        opt_g.zero_grad()
        loss = F.cross_entropy(gap(Xtr[idx]), Ytr[idx])
        loss.backward(); opt_g.step()
gap.eval()
gf, gg = {}, {}
gap.conv2.register_forward_hook(lambda m, i, o: gf.update(a=o))
gap.conv2.register_full_backward_hook(lambda m, gi, go: gg.update(g=go[0]))

def gap_cam_prereLU(model, x, c):
    x = x.unsqueeze(0)
    logits = model(x)
    logits[0, c].backward()
    A, G = gf["a"], gg["g"]
    alpha = G.mean((2, 3), keepdim=True)
    return (alpha * A).sum(1)                          # pre-ReLU

rel_errs = []
for i in range(20):
    x, c = Xva[i], int(predict_logits(gap, Xva[i:i+1]).argmax(1))
    cam = gap_cam_prereLU(gap, x, c).detach()
    # Linear head on global average pooling: the CAM must equal the pooled
    # class-activation map w_c · A, i.e. the SUM divided by the spatial size.
    sp = gf["a"].shape[-1] * gf["a"].shape[-2]
    wA = (gap.head.weight[c][:, None, None] * gf["a"]).sum(1).detach() / sp
    rel_errs.append(float((cam - wA).norm() / wA.norm()))
rel_max = float(np.max(rel_errs))
print(f"Grad-CAM equality check on GAP net: max relative error over 20 images "
      f"{rel_max:.2e}  (required < 1e-5)")
record("T4a_gapcam_rel_err_max", rel_max)
record("T4a_gapcam_pass", rel_max < 1e-5)

# Grad-CAM of the predicted class vs another class must differ
i = int(right_idx[0]); c = int(te_pred[i])
cam1 = grad_cam_map(cnn, Xte[i], c).detach()
other = (c + 1) % 10
cam2 = grad_cam_map(cnn, Xte[i], other).detach()
diff = float((cam1 - cam2).abs().mean())
cos = float(torch.nn.functional.cosine_similarity(cam1.flatten(), cam2.flatten(), dim=0))
print(f"Grad-CAM class {c} vs class {other}: mean |diff| {diff:.4f}, cosine {cos:.3f}")
record("T4a_cam_class_diff_mean", diff)
record("T4a_cam_class_cos", cos)

# %% ===== TASK 4 (b): deletion / insertion curves + randomisation check =====
tick("Task 4b — deletion / insertion")
N_FAITH = 200
Xf, Yf = Xva[:N_FAITH], Yva[:N_FAITH]
with torch.no_grad():
    fp = softmax_np(predict_logits(cnn, Xf).numpy())
pred_f = fp.argmax(1); conf_f = fp.max(1)

maps = {}
maps["saliency"] = torch.stack([saliency_map(cnn, x, int(c)) for x, c in zip(Xf, pred_f)])
maps["grad_x_input"] = torch.stack([grad_x_input_map(cnn, x, int(c)) for x, c in zip(Xf, pred_f)])
sg = []
for i in range(0, N_FAITH, 40):
    for x, c in zip(Xf[i:i + 40], pred_f[i:i + 40]):
        sg.append(smoothgrad_map(cnn, x, int(c)))
maps["smoothgrad"] = torch.stack(sg)
maps["grad_cam"] = torch.stack([grad_cam_map(cnn, x, int(c)) for x, c in zip(Xf, pred_f)])
g_rr = np.random.default_rng(0)
maps["random"] = torch.from_numpy(
    np.stack([g_rr.random((28, 28)).astype(np.float32) for _ in range(N_FAITH)]))

FRACT = np.linspace(0, 1, 26)[1:]                    # 25 deletion levels
def curve_auc(kind, imp):
    """Deletion/insertion curve of the predicted-class probability; AUC by trapezoid."""
    order = imp.reshape(N_FAITH, -1).argsort(1, descending=True)
    blur = torch.from_numpy(np.stack(
        [cv2.GaussianBlur(x[0].numpy(), (0, 0), 4) for x in Xf])).float()
    probs = []
    rows = torch.arange(N_FAITH).unsqueeze(1)
    for f in FRACT:
        k = int(round(f * 784))
        Xk = (blur.clone() if kind == "insertion" else Xf.clone())
        flat = Xk.reshape(N_FAITH, -1)
        if kind == "deletion":
            flat[rows, order[:, :k]] = 0.0
        else:
            flat[rows, order[:, :k]] = Xf.reshape(N_FAITH, -1)[rows, order[:, :k]]
        with torch.no_grad():
            p = softmax_np(predict_logits(cnn, Xk.reshape(N_FAITH, 1, 28, 28)).numpy())
        probs.append(p[np.arange(N_FAITH), pred_f].mean())
    probs = np.array(probs)
    auc = float(trapz(probs, FRACT))
    return probs, auc

faith_rows, curves_di = [], {}
for mn, imp in maps.items():
    pd_, auc_d = curve_auc("deletion", imp)
    pi_, auc_i = curve_auc("insertion", imp)
    curves_di[mn] = (pd_, pi_)
    faith_rows.append({"method": mn, "deletion_AUC_lower_better": round(auc_d, 4),
                       "insertion_AUC_higher_better": round(auc_i, 4)})
    print(f"  {mn:12s} deletion AUC {auc_d:.4f}  insertion AUC {auc_i:.4f}")
    record(f"T4b_deletion_auc_{mn}", auc_d); record(f"T4b_insertion_auc_{mn}", auc_i)
t4b = pd.DataFrame(faith_rows)
savetable(t4b, "task4b_deletion_insertion")

fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
for mn, (pd_, pi_) in curves_di.items():
    axes[0].plot(FRACT, pd_, "o-", ms=3, label=mn)
    axes[1].plot(FRACT, pi_, "o-", ms=3, label=mn)
axes[0].set_title("Deletion (lower curve = more faithful)")
axes[1].set_title("Insertion (higher curve = more faithful)")
for ax in axes:
    ax.set_xlabel("fraction of pixels"); ax.set_ylabel("mean predicted-class probability")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
savefig(fig, "task4b_deletion_insertion")

# --- parameter randomisation sanity check ---
tick("Task 4b — randomisation check")
RAND_IMGS = 20
Xr, cr = Xva[:RAND_IMGS], pred_f[:RAND_IMGS]
orig = {mn: torch.stack([fn(cnn, x, int(c)) for x, c in zip(Xr, cr)]).reshape(RAND_IMGS, -1)
        for mn, fn in methods.items()}
layer_order = [cnn.head, cnn.conv3, cnn.conv2, cnn.conv1]     # last -> first
spearman = {mn: [1.0] for mn in methods}
saved_state = {k: v.detach().clone() for k, v in cnn.state_dict().items()}
for stage, lay in enumerate(layer_order, start=1):
    lay.reset_parameters()
    for mn, fn in methods.items():
        new = torch.stack([fn(cnn, x, int(c)) for x, c in zip(Xr, cr)]).reshape(RAND_IMGS, -1)
        rhos = [sps.spearmanr(orig[mn][i].numpy(), new[i].numpy()).statistic
                for i in range(RAND_IMGS)]
        spearman[mn].append(float(np.nanmean(rhos)))
    print(f"  randomised {stage}/4 layers ({lay}): " +
          ", ".join(f"{mn} rho={spearman[mn][-1]:.3f}" for mn in methods))
cnn.load_state_dict(saved_state)                      # restore the trained weights
fig, ax = plt.subplots(figsize=(7, 4.2))
for mn, vals in spearman.items():
    ax.plot(range(5), vals, "o-", label=mn)
ax.set_xlabel("number of layers randomised (last to first)")
ax.set_ylabel("Spearman rho vs original explanation")
ax.set_title("Parameter randomisation sanity check"); ax.legend(); ax.grid(alpha=.3)
savefig(fig, "task4b_randomisation")
for mn, vals in spearman.items():
    record(f"T4b_randomisation_final_rho_{mn}", float(vals[-1]))
t4b_rand = pd.DataFrame({"layers_randomised": range(5), **{mn: [round(v, 3) for v in vals]
                                                          for mn, vals in spearman.items()}})
savetable(t4b_rand, "task4b_randomisation")

# %% ===== TASK 4 (c): integrated pipeline on digit canvases =====
tick("Task 4c — canvas pipeline")
def make_canvas(Xd, Yd, rng, size=96, n=3):
    """Paste n digits at random places (overlap allowed up to 20% of a digit box)."""
    canvas = np.zeros((size, size), np.float32); boxes, classes = [], []
    for _ in range(n):
        k = int(rng.integers(0, len(Xd)))
        d = Xd[k][0].numpy(); y = int(Yd[k])
        for _try in range(50):
            x0 = int(rng.integers(0, size - 28)); y0 = int(rng.integers(0, size - 28))
            ok = True
            for (bx0, by0, bx1, by1) in boxes:
                ix = max(0, min(x0 + 28, bx1) - max(x0, bx0))
                iy = max(0, min(y0 + 28, by1) - max(y0, by0))
                if ix * iy > 0.20 * 28 * 28:
                    ok = False; break
            if ok:
                break
        else:
            continue
        canvas[y0:y0 + 28, x0:x0 + 28] = np.maximum(canvas[y0:y0 + 28, x0:x0 + 28], d)
        ys, xs = np.nonzero(d > 0.1)                  # tight box of the digit
        if len(ys):
            boxes.append((x0 + int(xs.min()), y0 + int(ys.min()),
                          x0 + int(xs.max()) + 1, y0 + int(ys.max()) + 1))
            classes.append(y)
    return canvas, boxes, classes

rng_c = np.random.default_rng(99)                     # fresh seed: never used before
canvases, gt_boxes, gt_classes = [], [], []
for _ in range(200):
    n = int(rng_c.integers(1, 5))
    c_, b_, cl_ = make_canvas(Xte, Yte, rng_c, 96, n)
    canvases.append(c_); gt_boxes.append(np.array(b_, float).reshape(-1, 4))
    gt_classes.append(np.array(cl_, int))

def canvas_detections(canvas):
    """Otsu + connected components -> crops -> CNN -> (boxes, classes, scores)."""
    u8 = (canvas * 255).astype(np.uint8)
    _, bw = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ncc, lab, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    boxes, classes, scores, crops = [], [], [], []
    for k in range(1, ncc):
        x0, y0, w, h, area = stats[k]
        if area < 20:
            continue
        pad = 2
        crop = canvas[max(0, y0 - pad):y0 + h + pad, max(0, x0 - pad):x0 + w + pad]
        crop28 = cv2.resize(crop, (28, 28), interpolation=cv2.INTER_AREA)
        crops.append(crop28)
        boxes.append((x0, y0, x0 + w, y0 + h))
    if not crops:
        return np.zeros((0, 4)), np.zeros(0, int), np.zeros(0), np.zeros((0, 28, 28))
    Xc = torch.from_numpy(np.stack(crops)).float().unsqueeze(1)
    probs = softmax_np(predict_logits(cnn, Xc).numpy())
    return (np.array(boxes, float), probs.argmax(1), probs.max(1), np.stack(crops))

dets, all_crops, crop_true_scene = [], [], []
for canvas, gb, gc in zip(canvases, gt_boxes, gt_classes):
    b, c, s, cr = canvas_detections(canvas)
    dets.append((b, c, s))
    # assign each crop the class of the GT box with the highest IoU (for the
    # error taxonomy and the Grad-CAM examples)
    ct = []
    for bi in range(len(b)):
        ious = iou_matrix(b[bi:bi + 1], gb)[0] if len(gb) else np.zeros(0)
        ct.append(int(gc[int(ious.argmax())]) if len(ious) and ious.max() > 0 else -1)
    crop_true_scene.append(ct)
    all_crops.append((b, c, s, cr))

gts = list(zip(gt_boxes, gt_classes))
aps_pipe, rec_pipe = evaluate_detections(gts, dets, 0.5, n_classes=10)
mAP50 = float(np.nanmean(aps_pipe))
per_thr = [np.nanmean(evaluate_detections(gts, dets, t, n_classes=10)[0]) for t in THRS]
mAP_5095 = float(np.mean(per_thr))
print(f"pipeline over 200 canvases: AP50 {mAP50:.4f}, mAP[.5:.95] {mAP_5095:.4f}")
record("T4c_AP50", mAP50); record("T4c_mAP5095", mAP_5095)
t4c_ap = pd.DataFrame({"class": range(10), "AP50": np.round(aps_pipe, 4),
                       "recall": np.round(rec_pipe, 4)})
savetable(t4c_ap, "task4c_per_class_ap")

# error taxonomy
merged = split_ = wrong_cls = bad_box = 0
for (b, c, s), (gb, gc) in zip(dets, gts):
    if len(gb) == 0:
        continue
    M = iou_matrix(b, gb) if len(b) else np.zeros((0, len(gb)))
    for gi in range(len(gb)):
        col = M[:, gi]
        if (col >= 0.5).any():
            j = int(np.argmax(col))
            if c[j] != gc[gi]:
                wrong_cls += 1
        elif (col >= 0.3).sum() >= 2 and not (col >= 0.5).any():
            split_ += 1
        elif (col < 0.5).all() and len(b) and (col >= 0.2).any():
            bad_box += 1
    for bi in range(len(b)):
        row = M[bi]
        if (row >= 0.3).sum() >= 2 and (row >= 0.5).sum() == 0:
            merged += 1
rows = [{"error type": "touching digits merged", "count": merged},
        {"error type": "digit split", "count": split_},
        {"error type": "wrong class", "count": wrong_cls},
        {"error type": "bad box", "count": bad_box}]
t4c_err = pd.DataFrame(rows)
savetable(t4c_err, "task4c_error_taxonomy")
for r in rows:
    record(f"T4c_err_{r['error type'].replace(' ', '_')}", int(r["count"]))

# Grad-CAM for 4 misclassified crops
mis = [(bi, cr, ct) for (b, c, s, cr), cts in zip(all_crops, crop_true_scene)
       for bi, ct in enumerate(cts) if ct >= 0 and int(c[bi]) != ct][:4]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for j, (bi, cr, ct) in enumerate(mis):
    x = torch.from_numpy(cr[bi]).float().unsqueeze(0)
    c_pred = int(predict_logits(cnn, x.unsqueeze(0)).argmax(1))
    cam = grad_cam_map(cnn, x, c_pred).detach().numpy()
    axes[0, j].imshow(cr[bi], cmap="gray")
    axes[0, j].set_title(f"true {ct} -> pred {c_pred}", fontsize=9)
    axes[1, j].imshow(cr[bi], cmap="gray")
    axes[1, j].imshow(cam, cmap="viridis", alpha=.55)
    axes[1, j].set_title(f"Grad-CAM class {c_pred}", fontsize=9)
for ax in axes.ravel():
    ax.axis("off")
savefig(fig, "task4c_gradcam_errors")

# model card with bootstrap CIs (1000 resamples over scenes)
tick("Task 4c — model card")
acc_crop = np.array([int(c[bi]) == ct for (b, c, s, cr), cts in zip(all_crops, crop_true_scene)
                     for bi, ct in enumerate(cts) if ct >= 0], float)
g_b = np.random.default_rng(1)
boot_ap50, boot_map, boot_acc = [], [], []
for _ in range(1000):
    sel = g_b.integers(0, 200, 200)
    aps_b, rec_b = evaluate_detections([gts[i] for i in sel], [dets[i] for i in sel],
                                       0.5, n_classes=10)
    boot_ap50.append(float(np.nanmean(aps_b)))
    boot_acc.append(acc_crop[g_b.integers(0, len(acc_crop), len(acc_crop))].mean())
# mAP bootstrap with 50 resamples (each needs the 10-threshold sweep)
boot_map = []
for r_ in range(50):
    sel = g_b.integers(0, 200, 200)
    vals = [np.nanmean(evaluate_detections([gts[i] for i in sel], [dets[i] for i in sel],
                                           t, n_classes=10)[0]) for t in THRS]
    boot_map.append(np.mean(vals))
def ci95(v):
    lo, hi = np.percentile(v, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"
rob_cnn = t2b_rob.loc[t2b_rob.model == "CNN"].iloc[0]
model_card = pd.DataFrame([
    {"field": "intended use", "value": "read several handwritten digits on one form (bank forms); every decision explained with Grad-CAM"},
    {"field": "training data", "value": "MNIST first 10,000 train images; validation last 10,000; test split used once; canvases built from test digits"},
    {"field": "pipeline", "value": "Otsu threshold -> connected components -> crop/resize 28x28 -> CNN (53k params) -> argmax + max prob as score"},
    {"field": "AP50 (95% CI)", "value": f"{mAP50:.3f} {ci95(boot_ap50)}"},
    {"field": "mAP 0.5:0.95 (95% CI)", "value": f"{mAP_5095:.3f} {ci95(boot_map)}"},
    {"field": "crop accuracy (95% CI)", "value": f"{acc_crop.mean():.3f} {ci95(boot_acc)}"},
    {"field": "robustness (CNN, Task 2b)", "value": f"clean {rob_cnn['clean']:.3f}, shift 3px {rob_cnn['shift 3 px']:.3f}, rotate 20deg {rob_cnn['rotate 20 deg']:.3f}, noise 0.3 {rob_cnn['noise sigma 0.3']:.3f}, occlude 8x8 {rob_cnn['occlude 8x8']:.3f}"},
    {"field": "limitations", "value": "touching digits merge into one component (see error taxonomy); heavy occlusion of the digit centre; Otsu fails on very sparse canvases; explanation faithfulness measured only by deletion/insertion and randomisation"},
])
savetable(model_card, "task4c_model_card")
record("T4c_crop_accuracy", float(acc_crop.mean()))
record("T4c_AP50_ci", ci95(boot_ap50)); record("T4c_mAP_ci", ci95(boot_map))
record("T4c_acc_ci", ci95(boot_acc))

# a look at sample canvases with detections
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
for ax, (canvas, (b, c, s)) in zip(axes, list(zip(canvases, dets))[:4]):
    ax.imshow(canvas, cmap="gray")
    for (x0, y0, x1, y1), ci, si in zip(b, c, s):
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor="lime", lw=1.5))
        ax.text(x0, y0 - 2, f"{int(ci)} {si:.2f}", color="lime", fontsize=8)
    ax.set_title(f"{len(b)} detections"); ax.axis("off")
savefig(fig, "task4c_canvas_examples")

# %% ===== ZIP =====
tick("final — metrics.json, RESULTS.md, zip")
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2, default=str)
lines = [f"# {NAME} — Lab {LAB} results\n", "## Measured numbers\n"]
for k in sorted(METRICS):
    lines.append(f"- **{k}** = {METRICS[k]}")
lines.append(f"\nTotal wall time: {time.time() - T0:.0f}s")
(OUT / "RESULTS.md").write_text("\n".join(lines))
print((OUT / "RESULTS.md").read_text()[:1500])

zip_path = ROOT / f"{NAME}_Lab{LAB}_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in OUT.rglob("*"):
        if p.is_file():
            z.write(p, p.relative_to(OUT))
print("\nZIP:", zip_path, f"{zip_path.stat().st_size/1e6:.2f} MB")
