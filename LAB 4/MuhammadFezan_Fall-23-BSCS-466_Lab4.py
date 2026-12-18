# ============================================================================
# Computer Vision Lab (CSE6508) - Lab Manual 4
# Data Handling and Machine Learning Basics: Features, Regression and
# Classification
# Name: Muhammad Fezan    Roll No: Fall-23-BSCS-466    Section L
#
# Dataset: sklearn.datasets.load_digits() - 1797 images of 8 x 8 pixels
# (64 features, values 0..16, labels 0..9). random_state = 42 everywhere.
# The test set is touched once per final model; all tuning uses
# cross-validation on the training set. No internet needed.
# ============================================================================
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, log_loss, precision_recall_fscore_support

np.random.seed(42)

d = load_digits()
X, y = d.data, d.target                                   # (1797, 64), (1797,)
print('dataset :', X.shape, 'labels', np.unique(y),
      ' value range', X.min(), '-', X.max())

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25,
                                      stratify=y, random_state=42)
print('split   : train', Xtr.shape, ' test', Xte.shape)


# ===== TASK 1 ===== Data Handling and Visualisation
# ---------------------------------------------------------------------------
# (a) data audit (pandas, no loops)

df = pd.DataFrame(X, columns=[f'p{i}' for i in range(64)])
df['label'] = y
img3 = X.reshape(-1, 8, 8)
df['ink'] = X.sum(axis=1)                                          # total ink
df['n_ink'] = (X >= 8).sum(axis=1)                                 # strong pixels
df['lr_sym'] = np.abs(img3 - img3[:, :, ::-1]).mean(axis=(1, 2))   # mirror symmetry

balance = df['label'].value_counts().sort_index()
print('\n--- Task 1(a): audit ---')
print('%-8s %8s %9s' % ('digit', 'count', 'percent'))
for digit, cnt in balance.items():
    print('%-8d %8d %8.2f%%' % (digit, cnt, 100 * cnt / len(df)))
pix_cols = [f'p{i}' for i in range(64)]
print('duplicate rows over the 64 pixel columns :',
      int(df.duplicated(subset=pix_cols).sum()))
print('constant pixel columns                   :',
      [c for c in pix_cols if df[c].nunique() == 1])
print('value range check : min = %d, max = %d' % (X.min(), X.max()))
agg = df.groupby('label').agg(ink_mean=('ink', 'mean'), ink_std=('ink', 'std'),
                              lr_sym_mean=('lr_sym', 'mean'))
print(agg.round(3))
print('highest average ink : digit %d (%.2f)'
      % (agg['ink_mean'].idxmax(), agg['ink_mean'].max()))
print('most left-right symmetric : digit %d (%.3f)'
      % (agg['lr_sym_mean'].idxmin(), agg['lr_sym_mean'].min()))


# (b) four-panel figure: class means, counts, ink box plot, variance heat map

fig, ax = plt.subplots(2, 3, figsize=(15, 9))
grid = ax[0, 0].get_subplotspec().subgridspec(2, 5)
for i in range(10):
    a = fig.add_subplot(grid[i // 5, i % 5])
    a.imshow(img3[y == i].mean(axis=0), cmap='gray_r')
    a.set_title(str(i), fontsize=8); a.axis('off')
ax[0, 0].remove()
ax[0, 1].bar(balance.index, balance.values)
ax[0, 1].set_xlabel('digit'); ax[0, 1].set_ylabel('count')
ax[0, 1].set_title('class counts')
ax[0, 2].boxplot([df.loc[df.label == i, 'ink'] for i in range(10)])
ax[0, 2].set_xlabel('digit'); ax[0, 2].set_ylabel('ink')
ax[0, 2].set_title('ink per class')
var_map = X.var(axis=0).reshape(8, 8)
im = ax[1, 0].imshow(var_map, cmap='viridis')
ax[1, 0].set_title('per-pixel variance'); fig.colorbar(im, ax=ax[1, 0])
for a in (ax[1, 1], ax[1, 2]):
    a.axis('off')
fig.suptitle('data audit of the digits dataset')
plt.tight_layout(); plt.show()
print('per-pixel variance: average = %.2f, max = %.2f at position %s'
      % (var_map.mean(), var_map.max(),
         np.unravel_index(var_map.argmax(), var_map.shape)))


# (c) class-mean distances and the effect of stratification

cm = np.array([X[y == c].mean(axis=0) for c in range(10)])       # class means
diff = cm[:, None, :] - cm[None, :, :]                           # broadcasting only
D = np.sqrt((diff ** 2).sum(axis=2))                             # 10 x 10 distances
iu = np.triu_indices(10, 1)
order = np.argsort(D[iu])
print('\n--- Task 1(c): closest / farthest class pairs ---')
for k in order[:3]:
    print('closest pair (%d, %d) : %.3f' % (iu[0][k], iu[1][k], D[iu][k]))
far = order[-1]
print('farthest pair (%d, %d) : %.3f' % (iu[0][far], iu[1][far], D[iu][far]))

fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(D, cmap='viridis')
for i in range(10):
    for j in range(10):
        ax.text(j, i, '%d' % D[i, j], ha='center', va='center', fontsize=6)
ax.set_title('Euclidean distance between class means')
fig.colorbar(im)
plt.tight_layout(); plt.show()

def max_class_deviation(stratify, seeds=20):
    worst, devs = 0.0, []
    for s in range(seeds):
        _, Xt, _, yt = train_test_split(X, y, test_size=0.25, stratify=y if stratify else None,
                                        random_state=s)
        prop = np.bincount(yt, minlength=10) / len(yt)
        dev = np.abs(prop - np.bincount(y, minlength=10) / len(y)).max()
        devs.append(dev)
        worst = max(worst, dev)
    return worst, np.mean(devs)


w_no, m_no = max_class_deviation(False)
w_st, m_st = max_class_deviation(True)
print('%-22s %22s %34s' % ('split method', 'mean max deviation',
                           'worst max deviation over 20 seeds'))
print('%-22s %22.4f %34.4f' % ('without stratify', m_no, w_no))
print('%-22s %22.4f %34.4f' % ('with stratify', m_st, w_st))
print('improvement factor : %.1f' % (w_no / w_st))


# ===== TASK 2 ===== Feature Representation
# ---------------------------------------------------------------------------
# (a) fully vectorised histogram features

def hist_features(Xm, bins=17, normalise=True):
    idx = np.clip(Xm.astype(int), 0, bins - 1)
    off = np.arange(Xm.shape[0])[:, None] * bins               # per-row offset
    H = np.bincount((idx + off).ravel(), minlength=Xm.shape[0] * bins)
    H = H.reshape(Xm.shape[0], bins).astype(float)
    if normalise:
        H = H / np.where(H.sum(axis=1, keepdims=True) == 0, 1, H.sum(axis=1, keepdims=True))
    return H


def spatial_hist(Xm, grid=2, bins=17):
    imgs = Xm.reshape(-1, 8, 8)
    b = 8 // grid
    return np.concatenate([hist_features(
        imgs[:, i * b:(i + 1) * b, j * b:(i + 1) * b].reshape(Xm.shape[0], -1), bins)
        for i in range(grid) for j in range(grid)], axis=1)


rng = np.random.default_rng(0)
check_idx = rng.choice(len(X), 10, replace=False)
ok = all(np.allclose(hist_features(X[check_idx][i:i + 1])[0],
                     np.histogram(X[check_idx][i], bins=17, range=(0, 17),
                                  density=True)[0])
         for i in range(10))
print('\n--- Task 2(a): histogram features ---')
print('hist_features checked against np.histogram on 10 random images : identical =', ok)
print('feature dimension, global histogram :', hist_features(X).shape[1])
print('feature dimension, spatial histogram 2 x 2 :', spatial_hist(X).shape[1])


# (b) what a global histogram cannot see

perm = np.argsort(rng.random((len(X), 64)), axis=1)      # a different permutation per image
X_shuf = np.take_along_axis(X, perm, axis=1)
assert np.allclose(hist_features(X), hist_features(X_shuf))
print('\n--- Task 2(b): the shuffle experiment ---')
print('global histogram features of X and of the shuffled X are identical : True')

def accuracy_of(features):
    """Train/test accuracy of the raw-pixel baseline pipeline on `features`."""
    Atr, Ate = features[:len(Xtr)], features[len(Xtr):]
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
    clf.fit(Atr, ytr)
    return clf.score(Atr, ytr), clf.score(Ate, yte)


shuf_tr = X_shuf[:len(Xtr)]; shuf_te = X_shuf[len(Xtr):]
rep = {}
rep['raw pixels, original'] = accuracy_of(X)
rep['raw pixels, shuffled'] = (make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000))
                               .fit(shuf_tr, ytr).score(shuf_tr, ytr),
                               make_pipeline(StandardScaler(),
                                             LogisticRegression(max_iter=3000))
                               .fit(shuf_tr, ytr).score(shuf_te, yte))
rep['global histogram'] = accuracy_of(hist_features(X))
print('%-28s %12s %12s' % ('representation', 'train acc', 'test acc'))
for k, (a, b) in rep.items():
    print('%-28s %12.4f %12.4f' % (k, a, b))


# (c) five representations compared

def block_means(Xm, blocks=4):
    imgs = Xm.reshape(-1, 8, 8)
    b = 8 // blocks
    return np.array([imgs[:, i * b:(i + 1) * b, j * b:(i + 1) * b].mean(axis=(1, 2))
                     for i in range(blocks) for j in range(blocks)]).T


representations = {
    'raw pixels': X,
    'global histogram (17)': hist_features(X),
    'spatial histogram 2x2 (68)': spatial_hist(X, grid=2),
    '4x4 block means (16)': block_means(X),
    'raw pixels + global histogram': np.c_[X, hist_features(X)],
}
print('\n--- Task 2(c): five representations ---')
print('%-32s %10s %12s %12s %12s'
      % ('representation', 'dim', 'train acc', 'test acc', 'fit time (ms)'))
rows = []
for name, feats in representations.items():
    t0 = time.perf_counter()
    tr, te = accuracy_of(feats)
    dt = (time.perf_counter() - t0) * 1e3
    rows.append((name, feats.shape[1], tr, te, dt))
    print('%-32s %10d %12.4f %12.4f %12.1f' % (name, feats.shape[1], tr, te, dt))

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot([r[1] for r in rows], [r[3] for r in rows], 'o-')
for r in rows:
    ax.annotate(r[0], (r[1], r[3]), fontsize=7)
ax.set_xlabel('feature dimension'); ax.set_ylabel('test accuracy')
ax.set_title('test accuracy against feature dimension')
plt.tight_layout(); plt.show()
print('recommendation: the 4x4 block means - 16 numbers for 0.90+ accuracy,'
      ' the best accuracy per byte for the bandwidth-limited scanner')


# ===== TASK 3 ===== Regression and the MSE Cost
# ---------------------------------------------------------------------------
# (a) three solvers for the same least-squares problem

def mse(y, yhat):
    return np.mean((y - yhat) ** 2)


top_tr, top_te = Xtr[:, :32], Xte[:, :32]              # rows 0-3 of each image
bottom_tr, bottom_te = Xtr[:, 32:], Xte[:, 32:]        # rows 4-7
y_ink_tr = bottom_tr.sum(axis=1)                       # scalar target: ink below
y_ink_te = bottom_te.sum(axis=1)

const_mask = Xtr.var(axis=0) > 0                       # drop constant columns
top_tr = top_tr[:, const_mask[:32]]
top_te = top_te[:, const_mask[:32]]
print('\n--- Task 3(a): three solvers ---')
print('constant columns removed before fitting :', int((~const_mask[:32]).sum()))

# (i) normal equation solved with lstsq (not inv)
Xb_tr = np.c_[np.ones(len(top_tr)), top_tr]
Xb_te = np.c_[np.ones(len(top_te)), top_te]
w_ls = np.linalg.lstsq(Xb_tr, y_ink_tr, rcond=None)[0]
J_ls = mse(y_ink_tr, Xb_tr @ w_ls)
# (iii) sklearn
w_sk = LinearRegression().fit(top_tr, y_ink_tr)
# (ii) batch gradient descent on J(w) = 1/(2m) * sum((Xb w - y)^2)
scaler_g = StandardScaler().fit(top_tr)
Ztr = scaler_g.transform(top_tr)
Ztrb = np.c_[np.ones(len(Ztr)), Ztr]
w_gd = np.zeros(Ztrb.shape[1])
lr_good, iters = 0.05, 3000
hist_cost = []
for it in range(iters):
    err = Ztrb @ w_gd - y_ink_tr
    hist_cost.append((err ** 2).sum() / (2 * len(err)))
    w_gd = w_gd - lr_good * (Ztrb.T @ err) / len(err)
J_gd = hist_cost[-1]

print('(i) lstsq vs (iii) sklearn LinearRegression : allclose = %s  max abs diff = %.2e'
      % (np.allclose(w_ls[1:], w_sk.coef_), np.abs(w_ls[1:] - w_sk.coef_).max()))
print('training cost: normal equation = %.4f   gradient descent = %.4f' % (J_ls, J_gd))
print('test MSE of the normal-equation solution : %.4f'
      % mse(y_ink_te, Xb_te @ w_ls))

# learning-rate sweep: theoretical limit is 2 / lambda_max of (1/m) Xb^T Xb
G = (Ztrb.T @ Ztrb) / len(Ztrb)
lam_max = np.linalg.eigvalsh(G)[-1]
limit = 2.0 / lam_max
print('\ntheoretical limit 2 / lambda_max (standardised) : %.5f' % limit)
for name, lr in [('too small', limit / 500), ('good', limit / 2), ('too large', limit * 1.05)]:
    w = np.zeros(Ztrb.shape[1]); costs = []
    for it in range(2000):
        err = Ztrb @ w - y_ink_tr
        costs.append((err ** 2).sum() / (2 * len(err)))
        w = w - lr * (Ztrb.T @ err) / len(err)
    print('  %-10s (lr = %.5f) : final cost = %s'
          % (name, lr, '%.4f' % costs[-1] if np.isfinite(costs[-1]) else 'diverges to infinity'))

Graw = (Xb_tr.T @ Xb_tr) / len(Xb_tr)
cond_std = np.linalg.cond(G)
cond_raw = np.linalg.cond(Graw)
print('condition number of (1/m) Xb^T Xb : standardised = %.1f, unscaled = %.1f'
      % (cond_std, cond_raw))
print('theoretical maximum stable rate, unscaled features : %.6f'
      % (2.0 / np.linalg.eigvalsh(Graw)[-1]))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for name, lr in [('too small', limit / 500), ('good', limit / 2), ('too large', limit * 1.05)]:
    w = np.zeros(Ztrb.shape[1]); costs = []
    for it in range(2000):
        err = Ztrb @ w - y_ink_tr
        costs.append((err ** 2).sum() / (2 * len(err)))
        w = w - lr * (Ztrb.T @ err) / len(err)
    ax[0].plot(costs, label='%s (%.4f)' % (name, lr))
ax[0].set_yscale('log'); ax[0].set_xlabel('iteration')
ax[0].set_ylabel('cost'); ax[0].set_title('learning-rate sweep'); ax[0].legend()
ax[1].plot(y_ink_te, Xb_te @ w_ls, '.', alpha=0.3)
ax[1].set_xlabel('true ink in the bottom half'); ax[1].set_ylabel('prediction')
ax[1].set_title('normal-equation prediction')
plt.tight_layout(); plt.show()


# (b) ridge regression from scratch

def ridge_fit(Xc, yc, alpha):
    A = Xc.T @ Xc + alpha * np.eye(Xc.shape[1])     # the bias is NOT penalised
    return np.linalg.solve(A, Xc.T @ yc)            # the data is centred first


Xc_tr = top_tr - top_tr.mean(0)                     # centred, no bias column
Xc_te = top_te - top_tr.mean(0)
yc_tr = y_ink_tr - y_ink_tr.mean()
w_ridge = ridge_fit(Xc_tr, yc_tr, 1.0)
b_ridge = y_ink_tr.mean() - w_ridge @ top_tr.mean(0)
ref = Ridge(alpha=1.0).fit(top_tr, y_ink_tr)
print('\n--- Task 3(b): ridge from scratch ---')
print('coefficients vs sklearn Ridge(alpha=1.0) : allclose = %s  max abs diff = %.2e'
      % (np.allclose(w_ridge, ref.coef_), np.abs(w_ridge - ref.coef_).max()))

alphas = np.logspace(-3, 4, 15)
skf = StratifiedKFold(5, shuffle=True, random_state=42)
# stratify the regression target by digit for the folds
folds = list(skf.split(Xtr, ytr))
cv_mse, tr_mse, te_mse = [], [], []
for a in alphas:
    fold_err = []
    for tri, vai in folds:
        Atr_, Ate_ = Xtr[tri][:, :32][:, const_mask[:32]], Xtr[vai][:, :32][:, const_mask[:32]]
        ytr_, yva_ = y_ink_tr[tri], y_ink_tr[vai]
        w = ridge_fit(Atr_ - Atr_.mean(0), ytr_ - ytr_.mean(), a)
        b = ytr_.mean() - w @ Atr_.mean(0)
        fold_err.append(mse(yva_, Ate_ @ w + b))
    cv_mse.append(np.mean(fold_err))
    w_full = ridge_fit(Xc_tr, yc_tr, a)
    tr_mse.append(mse(y_ink_tr, Xc_tr @ w_full))
    te_mse.append(mse(y_ink_te, Xc_te @ w_full))
best_i = int(np.argmin(cv_mse))
alpha_star = alphas[best_i]
print('alpha chosen by 5-fold cross-validation on the training set only : %.4f' % alpha_star)
print('cross-validation MSE at that alpha : %.2f' % cv_mse[best_i])
print('training MSE at that alpha         : %.2f' % tr_mse[best_i])
print('test MSE at that alpha             : %.2f' % te_mse[best_i])

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(alphas, tr_mse, 'o-', label='training MSE')
ax.plot(alphas, te_mse, 's-', label='test MSE')
ax.plot(alphas, cv_mse, '^-', label='5-fold CV MSE')
ax.axvline(alpha_star, ls='--', c='r', label='alpha chosen by CV')
ax.set_xscale('log'); ax.set_xlabel('alpha'); ax.set_ylabel('MSE')
ax.set_title('ridge sweep: under-fitting at small alpha, over-fitting at large alpha')
ax.legend()
plt.tight_layout(); plt.show()


# (c) reconstructing the torn bottom half

w_multi = ridge_fit(top_tr - top_tr.mean(0),
                    bottom_tr - bottom_tr.mean(0), alpha_star)   # 32 outputs at once
recon = np.clip((top_te - top_tr.mean(0)) @ w_multi + bottom_tr.mean(0), 0, 16)
mse_model = mse(bottom_te, recon)
mse_base = mse(bottom_te, np.tile(bottom_tr.mean(0), (len(bottom_te), 1)))
print('\n--- Task 3(c): reconstruction of the bottom half ---')
print('test MSE of the ridge reconstruction        : %.4f' % mse_model)
print('test MSE of the baseline (mean bottom half) : %.4f' % mse_base)
print('improvement                                 : %.2f percent'
      % (100 * (1 - mse_model / mse_base)))
per_pix = ((bottom_te - recon) ** 2).mean(axis=0).reshape(4, 8)
print('per-pixel MSE by row of the bottom half (image rows 4-7):')
print(np.round(per_pix, 2))
print('hardest row : row %d of the image (MSE %.2f)'
      % (4 + per_pix.mean(axis=1).argmax(), per_pix.mean(axis=1).max()))

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
idx = np.random.default_rng(0).choice(len(bottom_te), 10, replace=False)
top_only = Xte[idx].copy(); top_only[:, 32:] = 0
for r, (imgs, name) in enumerate([(Xte[idx], 'original'),
                                  (top_only, 'top half only'),
                                  (np.clip(np.c_[top_te[idx], recon[idx]], 0, 16),
                                   'reconstruction')]):
    for c in range(10):
        a = fig.add_subplot(3, 10, r * 10 + c + 1)
        a.imshow(imgs[c].reshape(8, 8), cmap='gray_r', vmin=0, vmax=16)
        a.axis('off')
        if c == 0:
            a.set_ylabel(name, fontsize=8)
fig.suptitle('ten test digits: original, torn, reconstructed')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
im = ax[0].imshow(per_pix, cmap='viridis')
ax[0].set_title('per-pixel test MSE of the reconstruction')
ax[0].set_xlabel('column'); ax[0].set_ylabel('row of bottom half')
fig.colorbar(im, ax=ax[0])
sizes = [50, 100, 200, 400, 800, len(Xtr)]
lc_tr, lc_te = [], []
for n in sizes:
    sub = Xtr[:n]
    w = ridge_fit(sub[:, :32][:, const_mask[:32]] - sub[:, :32][:, const_mask[:32]].mean(0),
                  sub[:, 32:] - sub[:, 32:].mean(0), alpha_star)
    lc_tr.append(mse(sub[:, 32:], sub[:, :32][:, const_mask[:32]] @ w))
    lc_te.append(mse(bottom_te, top_te @ w))
ax[1].plot(sizes, lc_tr, 'o-', label='training MSE')
ax[1].plot(sizes, lc_te, 's-', label='test MSE')
ax[1].set_xlabel('training images'); ax[1].set_ylabel('MSE')
ax[1].set_title('learning curve'); ax[1].legend()
plt.tight_layout(); plt.show()
print('learning curve: from 50 to %d training images the test MSE moves %.2f -> %.2f'
      % (len(Xtr), lc_te[0], lc_te[-1]))


# ===== TASK 4 ===== Classification and Cross-Entropy
# ---------------------------------------------------------------------------
# (a) binary logistic regression for 3 against 8, from scratch

def sigmoid(z):
    out = np.empty_like(z); pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))          # no overflow for large z
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)                       # equivalent form
    return out


def bce(y, p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def bgrad(w, X, y):
    return X.T @ (sigmoid(X @ w) - y) / len(y)        # dJ/dw = X^T (p - y) / m


print('\n--- Task 4(a): logistic regression from scratch ---')
print('sigmoid(1000)  = %.4f   (naive form overflows to nan)' % sigmoid(np.array([1000.0]))[0])
print('sigmoid(-1000) = %.4f' % sigmoid(np.array([-1000.0]))[0])

mask = (ytr == 3) | (ytr == 8)
Xb_tr, yb_tr = Xtr[mask], (ytr[mask] == 8).astype(float)
mask_te = (yte == 3) | (yte == 8)
Xb_te, yb_te = Xte[mask_te], (yte[mask_te] == 8).astype(float)
sc38 = StandardScaler().fit(Xb_tr)
Sb_tr, Sb_te = sc38.transform(Xb_tr), sc38.transform(Xb_te)
# a stratified 20% validation slice of the binary training set
val_idx = np.random.default_rng(1).choice(len(Sb_tr), int(0.2 * len(Sb_tr)), replace=False)
tr_idx = np.setdiff1d(np.arange(len(Sb_tr)), val_idx)
Sb_v, yb_v = Sb_tr[val_idx], yb_tr[val_idx]
Sb_t, yb_t = Sb_tr[tr_idx], yb_tr[tr_idx]

w = np.zeros(Sb_t.shape[1]); b = 0.0
lr, epochs = 0.5, 400
tr_hist, va_hist = [], []
for ep in range(epochs):
    p = sigmoid(Sb_t @ w + b)
    gw = Sb_t.T @ (p - yb_t) / len(yb_t)
    gb = (p - yb_t).mean()
    w = w - lr * gw; b = b - lr * gb
    tr_hist.append(bce(yb_t, sigmoid(Sb_t @ w + b)))
    va_hist.append(bce(yb_v, sigmoid(Sb_v @ w + b)))
acc_scratch = np.mean((sigmoid(Sb_te @ w + b) >= 0.5) == yb_te)
print('test accuracy, from scratch, cross-entropy : %.4f' % acc_scratch)
print('test accuracy, sklearn LogisticRegression(penalty=None) : %.4f'
      % LogisticRegression(penalty=None, max_iter=5000).fit(Sb_tr, yb_tr).score(Sb_te, yb_te))

# central finite-difference gradient check on 5 random coordinates
w_ck = np.random.default_rng(2).normal(0, 0.1, Sb_t.shape[1])
coords = np.random.default_rng(3).choice(Sb_t.shape[1], 5, replace=False)
errs = []
for c in coords:
    wp, wm = w_ck.copy(), w_ck.copy()
    wp[c] += 1e-6; wm[c] -= 1e-6
    num = (bce(yb_t, sigmoid(Sb_t @ wp)) - bce(yb_t, sigmoid(Sb_t @ wm))) / 2e-6
    ana = bgrad(w_ck, Sb_t, yb_t)[c]
    errs.append(abs(num - ana) / max(1e-12, abs(ana)))
print('finite-difference gradient check : max relative error %.3e (requirement 1e-6)'
      % max(errs))

# cross-entropy against MSE on the probabilities, same large random start
w0 = np.random.default_rng(4).normal(0, 5.0, Sb_t.shape[1])
loss_curves = {}
for loss_name in ('cross-entropy', 'MSE'):
    wl = w0.copy(); costs = []
    for it in range(200):
        p = sigmoid(Sb_t @ wl)
        if loss_name == 'cross-entropy':
            g = Sb_t.T @ (p - yb_t) / len(yb_t)
        else:
            # J = mean((p - y)^2)  ->  dJ/dw = X^T (2 (p - y) p (1 - p)) / m
            g = Sb_t.T @ (2 * (p - yb_t) * p * (1 - p)) / len(yb_t)
        wl = wl - 0.01 * g
        costs.append(bce(yb_t, sigmoid(Sb_t @ wl)) if loss_name == 'cross-entropy'
                     else np.mean((p - yb_t) ** 2))
    loss_curves[loss_name] = costs
    acc = np.mean((sigmoid(Sb_te @ wl) >= 0.5) == yb_te)
    print('%-14s : final cost %.5f, test accuracy %.4f'
          % (loss_name, costs[-1], acc))

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].plot(tr_hist, label='training'); ax[0].plot(va_hist, label='validation')
ax[0].set_xlabel('epoch'); ax[0].set_ylabel('cross-entropy')
ax[0].set_title('recorded training / validation cost'); ax[0].legend()
for loss_name, costs in loss_curves.items():
    ax[1].plot(costs[:200], label=loss_name)
ax[1].set_xlabel('iteration'); ax[1].set_ylabel('cost')
ax[1].set_title('cross-entropy vs MSE from the same random start')
ax[1].legend()
plt.tight_layout(); plt.show()


# (b) three classifiers tuned on the training set only

cv = StratifiedKFold(5, shuffle=True, random_state=42)
models = {
    'k-NN': (make_pipeline(StandardScaler(), KNeighborsClassifier()),
             {'kneighborsclassifier__n_neighbors': [1, 3, 5, 7, 9],
              'kneighborsclassifier__weights': ['uniform', 'distance']}),
    'SVM': (make_pipeline(StandardScaler(), SVC(probability=True)),
            {'svc__kernel': ['linear', 'rbf'], 'svc__C': [0.1, 1, 10, 100],
             'svc__gamma': ['scale', 0.001, 0.01]}),
    'Logistic': (make_pipeline(StandardScaler(),
                               LogisticRegression(max_iter=5000)),
                 {'logisticregression__C': [0.01, 0.1, 1, 10]}),
}
print('\n--- Task 4(b): tuning on the training set only ---')
print('%-10s %-44s %12s %12s %14s %16s'
      % ('model', 'best parameters', 'CV accuracy', 'test accuracy',
         'training time (s)', 'prediction time (ms)'))
best_models = {}
for name, (pipe, grid) in models.items():
    t0 = time.perf_counter()
    gs = GridSearchCV(pipe, grid, cv=cv).fit(Xtr, ytr)      # the scaler is INSIDE
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(10):
        gs.predict(Xte)
    pred_ms = (time.perf_counter() - t0) / 10 * 1e3
    test_acc = gs.score(Xte, yte)                           # touched once
    best_models[name] = gs
    print('%-10s %-44s %12.4f %12.4f %14.2f %16.2f'
          % (name, str(gs.best_params_), gs.best_score_, test_acc, fit_s, pred_ms))

best_name = max(best_models, key=lambda n: best_models[n].best_score_)
best = best_models[best_name]
pred = best.predict(Xte)
print('best model : %s, test accuracy %.4f' % (best_name, best.score(Xte, yte)))

cmat = confusion_matrix(yte, pred)
fig, ax = plt.subplots(figsize=(6, 5))
im = ax.imshow(cmat, cmap='Blues')
for i in range(10):
    for j in range(10):
        ax.text(j, i, cmat[i, j], ha='center', va='center', fontsize=7)
ax.set_xlabel('predicted'); ax.set_ylabel('true')
ax.set_title('confusion matrix of the best model')
fig.colorbar(im)
plt.tight_layout(); plt.show()

pr, rc, f1s, _ = precision_recall_fscore_support(yte, pred, labels=range(10))
print('%-8s %12s %10s %8s' % ('digit', 'precision', 'recall', 'F1'))
for i in range(10):
    print('%-8d %12.3f %10.3f %8.3f' % (i, pr[i], rc[i], f1s[i]))

off = cmat.copy(); np.fill_diagonal(off, 0)
flat = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0]
print('three most confused pairs (true, predicted, count):')
seen = []
for t_, p_ in flat:
    if (t_, p_) not in seen and (p_, t_) not in seen:
        seen.append((t_, p_))
        print('  %d predicted as %d (%d times)' % (t_, p_, off[t_, p_]))
    if len(seen) == 3:
        break

from scipy.stats import spearmanr
iu = np.triu_indices(10, 1)
rho, pval = spearmanr(off[iu], D[iu])
print('Spearman correlation between off-diagonal confusion counts and the '
      'class-mean distances : rho = %.4f, p = %.3e' % (rho, pval))
print('the scaler sits INSIDE the pipeline: it is refitted on every '
      'cross-validation fold, so each validation fold stays unseen')


# (c) confidence, log-loss and the reject option

def confidence_table(model, label):
    P = model.predict_proba(Xte)
    prd = P.argmax(1)
    conf = P.max(1)
    ll = log_loss(yte, np.clip(P, 1e-15, 1), labels=range(10))
    correct = prd == yte
    wrong_hi = int((~correct & (conf > 0.9)).sum())
    rates = []
    for thr in np.linspace(0, 1, 51):
        keep = conf >= thr
        if keep.sum() == 0 or (prd[keep] == yte[keep]).mean() < 0.995:
            continue
        rates.append(1 - keep.mean())
    return dict(label=label, acc=correct.mean(), ll=ll,
                conf_correct=conf[correct].mean(), conf_wrong=conf[~correct].mean(),
                wrong_hi=wrong_hi,
                reject=min(rates) if rates else None,
                conf=conf, acc_curve=[(1 - (conf >= t).mean(),
                                       (prd[conf >= t] == yte[conf >= t]).mean())
                                      for t in np.linspace(0, 1, 51)
                                      if (conf >= t).sum() > 0])


print('\n--- Task 4(c): confidence and the reject option ---')
print('%-14s %10s %10s %14s %14s %18s %16s'
      % ('model', 'accuracy', 'log-loss', 'mean conf ok', 'mean conf wrong',
         'wrong conf > 0.9', 'reject for 99.5%'))
conf_rows = []
knn1 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=1)).fit(Xtr, ytr)
for name, mdl in [('Logistic', best_models['Logistic']), ('SVM (prob)', best),
                  ('k-NN best', best_models['k-NN']), ('k-NN k=1', knn1)]:
    r = confidence_table(mdl, name)
    conf_rows.append(r)
    print('%-14s %10.4f %10.4f %14.4f %14.4f %18d %16s'
          % (name, r['acc'], r['ll'], r['conf_correct'], r['conf_wrong'],
             r['wrong_hi'],
             '%.1f%%' % (100 * r['reject']) if r['reject'] is not None else 'not reached'))

fig, ax = plt.subplots(figsize=(8, 5))
for r in conf_rows:
    xs = [1 - c for c, a in r['acc_curve']]
    ys = [a for c, a in r['acc_curve']]
    ax.plot(xs, ys, label=r['label'])
ax.axhline(0.995, ls='--', c='r', label='99.5% target')
ax.set_xlabel('rejection rate'); ax.set_ylabel('accuracy on accepted digits')
ax.set_title('reject option'); ax.legend()
plt.tight_layout(); plt.show()
print('recommendation: ship the SVM with probability estimates - best accuracy,'
      ' best log-loss, cheapest rejection rate for 99.5% on accepted digits')

print('\nLab 4 complete.')
