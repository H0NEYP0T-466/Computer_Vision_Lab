# ============================================================================
# Computer Vision Lab (CSE6508) - Lab Manual 2
# Image Digitization, Histograms, Noise Modelling and Linear Image Filtering
# Name: Muhammad Fezan    Roll No: Fall-23-BSCS-466    Section L
#
# Test images (supplied by the instructor, must sit next to this file):
#   input.png  - 512 x 512 grayscale
#   color.png  - 512 x 512 colour (loaded by OpenCV as B, G, R)
#
# Coding rule followed: every filter/statistic is written by hand.
# cv2 / scipy are used ONLY to verify the hand-written results.
# ============================================================================
import numpy as np
import cv2 as cv2
import matplotlib.pyplot as plt
import scipy.signal as ss
import time

np.random.seed(42)

img   = cv2.imread('input.png', cv2.IMREAD_GRAYSCALE)      # 512 x 512, uint8
color = cv2.imread('color.png')                            # 512 x 512 x 3, BGR
H, W  = img.shape
print('input.png :', img.shape, img.dtype, ' min/max:', img.min(), img.max())
print('color.png :', color.shape, color.dtype)


def psnr(a, b):
    """Peak signal-to-noise ratio in dB and the MSE, as a tuple (dB, MSE)."""
    mse = np.mean((a.astype(float) - b.astype(float)) ** 2)
    if mse == 0:
        return float('inf'), 0.0
    return 10.0 * np.log10(255.0 ** 2 / mse), mse


def box(n):
    """n x n box (mean) kernel, normalised to sum 1."""
    return np.ones((n, n), float) / (n * n)


# ===== TASK 1 ===== Digitization, Histogram and RGB Channels
# ---------------------------------------------------------------------------
# (a) digitize(img, s, L): sampling + quantisation, rebuilt with np.repeat

def digitize(im, s, L):
    down = im[::s, ::s]                                    # sample the domain
    step = 256.0 / L                                       # quantise the range
    q = np.clip(np.floor(down / step), 0, L - 1)
    q = (q + 0.5) * step                                   # centre of the bin
    q = np.clip(q, 0, 255).astype(np.uint8)
    up = np.repeat(np.repeat(q, s, axis=0), s, axis=1)     # NOT cv2.resize
    return up[:im.shape[0], :im.shape[1]]


def storage_kb(shape, s, L):
    return (shape[0] / s) * (shape[1] / s) * np.log2(L) / 8.0 / 1024.0


s_vals = [1, 2, 4, 8]
L_vals = [256, 64, 16, 4]
print('\n--- Task 1(a): sampling / quantisation table ---')
print('%4s %5s %12s %12s %10s %10s' % ('s', 'L', 'storage %', 'PSNR dB', 'MSE', 'KB'))
best = None
for s in s_vals:
    for L in L_vals:
        rec = digitize(img, s, L)
        p, m = psnr(img, rec)
        kb = storage_kb(img.shape, s, L)
        pct = 100.0 * kb / storage_kb(img.shape, 1, 256)
        print('%4d %5d %11.2f%% %12.2f %10.2f %10.2f' % (s, L, pct, p, m, kb))
        if p >= 30.0 and (best is None or kb < best[2]):
            best = (s, L, kb, p)
print('cheapest setting with PSNR >= 30 dB : s=%d  L=%d  -> %.2f KB  (%.2f dB)'
      % (best[0], best[1], best[2], best[3]))

fig, axes = plt.subplots(4, 4, figsize=(10, 10))
for i, s in enumerate(s_vals):
    for j, L in enumerate(L_vals):
        rec = digitize(img, s, L)
        p, _ = psnr(img, rec)
        ax = axes[i, j]
        ax.imshow(rec, cmap='gray', vmin=0, vmax=255)
        ax.set_title('s=%d L=%d  %.1f dB' % (s, L, p), fontsize=8)
        ax.axis('off')
fig.suptitle('All 16 combinations of sampling s and quantisation L')
fig.tight_layout()
plt.show()


# (b) image_stats(hist): every statistic from the 256-bin histogram alone

def image_stats(hist):
    hist = np.asarray(hist, dtype=np.float64)
    g = np.arange(hist.size, dtype=np.float64)
    n = hist.sum()
    mean = (g * hist).sum() / n
    var = ((g - mean) ** 2 * hist).sum() / n
    nz = np.nonzero(hist)[0]
    mode = int(np.argmax(hist))
    return dict(count=int(n), mean=mean, std=np.sqrt(var),
                min=int(nz[0]), max=int(nz[-1]),
                mode=mode, mode_count=int(hist[mode]))


hist = np.histogram(img, bins=256, range=(0, 256))[0]
st = image_stats(hist)
print('\n--- Task 1(b): statistics from the histogram only ---')
for k, v in st.items():
    print('  %-11s: %s' % (k, v))
print('  NumPy check : mean=%.4f std=%.4f min=%d max=%d'
      % (img.mean(), img.std(), img.min(), img.max()))

rois = {'bright ROI (100 x 100)': img[100:200, 100:200],
        'dark ROI (100 x 100)':   img[300:400, 300:400]}
print('  %-26s %8s %9s %8s %6s %6s %6s'
      % ('region', 'count', 'mean', 'std', 'min', 'max', 'mode'))
for name, roi in rois.items():
    h = np.histogram(roi, bins=256, range=(0, 256))[0]
    r = image_stats(h)
    print('  %-26s %8d %9.2f %8.2f %6d %6d %6d'
          % (name, r['count'], r['mean'], r['std'], r['min'], r['max'], r['mode']))

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].imshow(img, cmap='gray')
ax[0].add_patch(plt.Rectangle((100, 100), 100, 100, fill=False, color='r'))
ax[0].add_patch(plt.Rectangle((300, 300), 100, 100, fill=False, color='b'))
ax[0].set_title('image with the two ROIs'); ax[0].axis('off')
ax[1].bar(range(256), hist, width=1); ax[1].set_title('256-bin histogram')
for name, roi in rois.items():
    h = np.histogram(roi, bins=256, range=(0, 256))[0]
    ax[2].plot(range(256), h, label=name)
ax[2].set_title('ROI histograms'); ax[2].legend()
plt.tight_layout(); plt.show()


# (c) RGB channels, two gray conversions and the staircase effect

B, G, R = color[:, :, 0], color[:, :, 1], color[:, :, 2]   # OpenCV loads BGR
gray_mean = (R.astype(float) + G + B) / 3.0                # simple mean
gray_w = 0.299 * R + 0.587 * G + 0.114 * B                 # weighted mean
mad = np.mean(np.abs(gray_mean - gray_w))
print('\n--- Task 1(c): channels and gray conversions ---')
print('mean of the simple-mean gray : %.2f' % gray_mean.mean())
print('mean of the weighted gray    : %.2f' % gray_w.mean())
print('mean absolute difference     : %.3f gray levels' % mad)

r1, r2 = int(H / 4), int(3 * H / 4)                        # rows 128 and 384
prof1 = gray_w[r1, :].astype(float)
prof2 = gray_w[r2, :].astype(float)
q4 = np.clip((np.floor(prof2 / (256.0 / 4)) + 0.5) * (256.0 / 4), 0, 255)
print('profile rows used            : %d and %d' % (r1, r2))
print('4-level quantiser levels     :', np.unique(q4))

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for i, (ch, name) in enumerate([(B, 'blue'), (G, 'green'), (R, 'red')]):
    tint = np.zeros_like(color); tint[:, :, i] = ch
    ax[i].imshow(tint); ax[i].set_title('%s channel' % name); ax[i].axis('off')
ax[3].plot(prof2, label='row %d' % r2)
ax[3].plot(q4, label='4-level quantised')
ax[3].set_title('intensity profile and its staircase'); ax[3].legend()
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].imshow(gray_w, cmap='gray'); ax[0].set_title('weighted gray'); ax[0].axis('off')
ax[1].plot(prof1, label='row %d' % r1); ax[1].plot(prof2, label='row %d' % r2)
ax[1].set_title('profiles of rows %d and %d' % (r1, r2)); ax[1].legend()
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for i, (ch, name) in enumerate([(B, 'B'), (G, 'G'), (R, 'R')]):
    h = np.histogram(ch, bins=256, range=(0, 256))[0]
    ax[0].plot(range(256), h, label=name)
ax[0].set_title('three channel histograms'); ax[0].legend()
ax[1].imshow(gray_mean, cmap='gray'); ax[1].set_title('simple-mean gray'); ax[1].axis('off')
ax[2].imshow(gray_w, cmap='gray'); ax[2].set_title('weighted gray'); ax[2].axis('off')
plt.tight_layout(); plt.show()


# ===== TASK 2 ===== Noise Modelling
# ---------------------------------------------------------------------------
# (a) four fully vectorised noise functions (no loop over any pixel)

def add_gaussian(im, sigma, seed=None):
    n = np.random.default_rng(seed).normal(0.0, sigma, im.shape)
    return np.clip(im.astype(float) + n, 0, 255).astype(np.uint8)


def add_uniform(im, a, b, seed=None):
    n = np.random.default_rng(seed).uniform(a, b, im.shape)
    return np.clip(im.astype(float) + n, 0, 255).astype(np.uint8)


def add_multiplicative(im, sigma, seed=None):
    n = np.random.default_rng(seed).normal(1.0, sigma, im.shape)
    return np.clip(im.astype(float) * n, 0, 255).astype(np.uint8)


def add_salt_pepper(im, p, seed=None):
    r = np.random.default_rng(seed).random(im.shape)
    out = im.copy()
    out[r < p / 2.0] = 0                                   # pepper
    out[(r >= p / 2.0) & (r < p)] = 255                    # salt
    return out


# (b) statistical verification on a constant 128 image (no clipping possible)

const = np.full((512, 512), 128, np.uint8)
g = add_gaussian(const, 20, seed=1)
u = add_uniform(const, -40, 40, seed=1)
m = add_multiplicative(const, 0.10, seed=1)
s = add_salt_pepper(const, 0.10, seed=1)

print('\n--- Task 2(b): measured vs theoretical noise statistics ---')
print('%-34s %14s %13s %14s %13s'
      % ('noise', 'measured mean', 'theory mean', 'measured std', 'theory std'))
print('%-34s %14.3f %13.3f %14.3f %13.3f'
      % ('Gaussian, sigma = 20', g.mean(), 128.0, g.std(), 20.0))
print('%-34s %14.3f %13.3f %14.3f %13.3f'
      % ('Uniform, a = -40, b = 40', u.mean(), 128.0, u.std(), 80.0 / np.sqrt(12)))
print('%-34s %14.3f %13.3f %14.3f %13.3f'
      % ('Multiplicative, sigma = 0.10', m.mean(), 128.0, m.std(), 12.8))
print('salt and pepper, target total fraction p = 0.10')
print('  measured fraction of pure black (0)   = %.5f' % np.mean(s == 0))
print('  measured fraction of pure white (255) = %.5f' % np.mean(s == 255))
print('  total corrupted fraction              = %.5f' % np.mean((s == 0) | (s == 255)))

fig, ax = plt.subplots(1, 4, figsize=(18, 4))
for a, noisy, name in zip(ax, [g, u, m, s],
                          ['Gaussian', 'Uniform', 'Multiplicative', 'Salt & pepper']):
    a.hist(noisy.ravel(), bins=256, range=(0, 256))
    a.set_title(name)
fig.suptitle('noise added to a constant 128 image')
plt.tight_layout(); plt.show()


# (c) realistic mixture and the effect of the random seed

gn = add_gaussian(img, 15, seed=7)
spn = add_salt_pepper(img, 0.03, seed=7)
mix = add_salt_pepper(add_gaussian(img, 15, seed=7), 0.03, seed=8)

print('\n--- Task 2(c): PSNR of the noisy versions ---')
print('Gaussian noise (sigma = 15)        : %.2f dB' % psnr(img, gn)[0])
print('salt and pepper (p = 0.03)         : %.2f dB' % psnr(img, spn)[0])
print('mixture                            : %.2f dB' % psnr(img, mix)[0])

vals = np.array([psnr(img, add_gaussian(img, 15, seed=k))[0] for k in range(50)])
print('Gaussian over 50 seeds             : mean = %.2f dB, std = %.3f dB, '
      'range = %.2f to %.2f dB' % (vals.mean(), vals.std(), vals.min(), vals.max()))

fig, ax = plt.subplots(1, 4, figsize=(18, 5))
for a, im, name in zip(ax, [img, gn, spn, mix],
                       ['clean', 'Gaussian', 'salt & pepper', 'mixture']):
    a.imshow(im, cmap='gray'); a.set_title(name); a.axis('off')
plt.tight_layout(); plt.show()


# ===== TASK 3 ===== Correlation, Convolution and Filter Properties
# ---------------------------------------------------------------------------
# (a) correlate2d and convolve2d built from correlate_at

def correlate_at(f, h, m, n):
    """Output at one pixel: sum_{k,l} h[k,l] * f[m+k, n+l] (odd square kernel)."""
    r = h.shape[0] // 2
    patch = f[m - r:m + r + 1, n - r:n + r + 1]
    return float(np.sum(patch * h))


# lecture example: this must print 5.0
I = np.array([[1, 3, 0], [2, 10, 2], [4, 1, 1]], float)
K = np.array([[1, 0, -1], [1, 0.1, -1], [1, 0, -1]])
print('\n--- Task 3(a): from-first-principles filters ---')
print('lecture example correlate_at(I, K, 1, 1) =', correlate_at(I, K, 1, 1))


def correlate2d(f, h):                    # zero padding, same output size
    r = h.shape[0] // 2
    pad = np.pad(f.astype(float), r, mode='constant')
    out = np.zeros_like(f, dtype=float)
    for m in range(f.shape[0]):
        for n in range(f.shape[1]):
            out[m, n] = correlate_at(pad, h, m + r, n + r)
    return out


def convolve2d(f, h):
    return correlate2d(f, h[::-1, ::-1])                  # flip in X and Y


rng = np.random.default_rng(3)
f64 = rng.random((64, 64))
print('%-42s %10s %14s' % ('comparison', 'allclose', 'max abs error'))
for ksize in (3, 5):
    h = rng.random((ksize, ksize))
    mine = correlate2d(f64, h)
    ref = cv2.filter2D(f64, -1, h)
    print('%-42s %10s %14.2e'
          % ('correlate2d vs cv2.filter2D (%dx%d)' % (ksize, ksize),
             np.allclose(mine, ref), np.abs(mine - ref).max()))
    mine = convolve2d(f64, h)
    ref = ss.convolve2d(f64, h, mode='same')
    print('%-42s %10s %14.2e'
          % ('convolve2d vs scipy.signal.convolve2d (%dx%d)' % (ksize, ksize),
             np.allclose(mine, ref), np.abs(mine - ref).max()))


# (b) the shift kernel: correlation against convolution

shift = np.array([[0, 0, 0],
                  [0, 0, 1],
                  [0, 0, 0]])
patch_img = img[:32, :32].astype(float)
cor = correlate2d(patch_img, shift)
con = convolve2d(patch_img, shift)
print('\n--- Task 3(b): the shift kernel ---')
print('correlation shifts the image LEFT  :',
      np.allclose(cor[:, :-1], patch_img[:, 1:32]))
print('convolution shifts the image RIGHT :',
      np.allclose(con[:, 1:], patch_img[:, :-1]))
print('the two outputs are identical      :', np.allclose(cor, con))


# (c) conv_full and the seven filter properties

def conv_full(f, h):
    """Full convolution: pad by kernel_size-1 zeros so no border sample is lost."""
    r = h.shape[0] // 2
    fp = np.pad(f.astype(float), h.shape[0] - 1, mode='constant')
    out = convolve2d(fp, h)
    m = f.shape[0] + h.shape[0] - 1
    n = f.shape[1] + h.shape[1] - 1
    return out[r:r + m, r:r + n]


a = rng.random((40, 40)); b = rng.random((36, 36)); c = rng.random((32, 32))
k1 = rng.random((5, 5)); k2 = rng.random((5, 5)); k3 = rng.random((5, 5))
delta = np.zeros((3, 3)); delta[1, 1] = 1.0
shift_amt = (3, 2)


def shift_arr(x):
    return np.roll(x, shift_amt, axis=(0, 1))


print('\n--- Task 3(c): the seven properties (full convolution) ---')
print('%-58s %14s' % ('property', 'max abs error'))
print('%-58s %14.3e' % ('1. commutative   k1*k3 = k3*k1',
                        np.abs(conv_full(k1, k3) - conv_full(k3, k1)).max()))
print('%-58s %14.3e' % ('2. associative   (a*k1)*k2 = a*(k1*k2)',
                        np.abs(conv_full(conv_full(a, k1), k2)
                               - conv_full(a, conv_full(k1, k2))).max()))
print('%-58s %14.3e' % ('3. distributive  a*(k1+k3) = a*k1 + a*k3',
                        np.abs(conv_full(a, k1 + k3)
                               - conv_full(a, k1) - conv_full(a, k3)).max()))
print('%-58s %14.3e' % ('4. scalar        (k*a)*k1 = a*(k*k1) = k*(a*k1)',
                        max(np.abs(conv_full(2.5 * a, k1) - 2.5 * conv_full(a, k1)).max(),
                            np.abs(conv_full(a, 2.5 * k1) - 2.5 * conv_full(a, k1)).max())))
print('%-58s %14.3e' % ('5. linearity     (a+b)*k1 = a*k1 + b*k1',
                        np.abs(conv_full(a + b, k1)
                               - conv_full(a, k1) - conv_full(b, k1)).max()))
print('%-58s %14.3e' % ('6. shift inv.    shift(a*k1) = shift(a)*k1',
                        np.abs(shift_arr(conv_full(a, k1))
                               - conv_full(shift_arr(a), k1)).max()))
print('%-58s %14.3e' % ('7. identity      a*delta = a (interior)',
                        np.abs(conv_full(a, delta)[1:-1, 1:-1] - a).max()))

# the same two properties with zero-padded same-size output: they fail at borders
same_assoc = np.abs(convolve2d(convolve2d(a, k1), k2)
                    - convolve2d(a, conv_full(k1, k2))).max()
same_shift = np.abs(shift_arr(convolve2d(a, k1))
                    - convolve2d(shift_arr(a), k1)).max()
print('%-58s %14.3e' % ('associativity, zero-padded same output', same_assoc))
print('%-58s %14.3e' % ('shift invariance, zero-padded same output', same_shift))

# one equivalent kernel of two successive 3x3 box filters
b1, b2 = box(3), box(3)
b_casc = ss.convolve2d(b1, b2, mode='full')            # the single 5x5 kernel
print('\nequivalent kernel of two 3x3 box filters (5x5, triangular):')
print(np.round(b_casc, 4))
print('kernel sum = %.6f' % b_casc.sum())
f64b = img[:64, :64].astype(float)
two_step = conv_full(conv_full(f64b, b1), b2)
one_pass = conv_full(f64b, b_casc)
print('sequential full convolution vs one pass with the merged kernel : '
      'identical = %s (error %.2e)'
      % (np.allclose(two_step, one_pass), np.abs(two_step - one_pass).max()))


# ===== TASK 4 ===== Filtering Kernels and the Edge Pipeline
# ---------------------------------------------------------------------------
# (a) which filter suits which noise

def gauss_kernel_1d(n, sigma):
    x = np.arange(n) - (n - 1) / 2.0
    g = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return g / g.sum()


g5 = np.outer(gauss_kernel_1d(5, 1.0), gauss_kernel_1d(5, 1.0))   # no getGaussianKernel

noisy_g = add_gaussian(img, 20, seed=2)          # Gaussian, sigma = 20
noisy_sp = add_salt_pepper(img, 0.05, seed=2)    # salt and pepper, p = 0.05
filters = [('3x3 box', box(3)), ('5x5 box', box(5)), ('5x5 Gaussian', g5)]

print('\n--- Task 4(a): PSNR after filtering (dB) ---')
print('%-28s %14s %14s %14s' % ('noise', '3x3 box', '5x5 box', '5x5 Gaussian'))
for name, noisy in [('Gaussian noise (sigma=20)', noisy_g),
                    ('Salt and pepper (p=0.05)', noisy_sp)]:
    row = []
    for fname, k in filters:
        out = cv2.filter2D(noisy.astype(np.float32), -1, k)
        row.append(psnr(noisy, np.clip(out, 0, 255).astype(np.uint8))[0])
    print('%-28s %14.2f %14.2f %14.2f' % (name, row[0], row[1], row[2]))

# the same two noisy images through a median filter, for comparison
for name, noisy in [('Gaussian noise (sigma=20)', noisy_g),
                    ('Salt and pepper (p=0.05)', noisy_sp)]:
    med = cv2.medianBlur(noisy, 5)
    print('%-28s %14.2f'
          % (name + ' + 5x5 median', psnr(noisy, med)[0]))

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
for i, (name, noisy) in enumerate([('Gaussian', noisy_g), ('salt & pepper', noisy_sp)]):
    for j, (fname, k) in enumerate(filters):
        out = cv2.filter2D(noisy.astype(np.float32), -1, k)
        axes[i, j].imshow(np.clip(out, 0, 255).astype(np.uint8), cmap='gray')
        axes[i, j].set_title('%s noise, %s' % (name, fname), fontsize=9)
        axes[i, j].axis('off')
fig.suptitle('the two noise types filtered with the three linear kernels')
fig.tight_layout(); plt.show()


# (b) separability and the cost per pixel

lect = np.array([0.011, 0.13, 0.6, 1.0, 0.6, 0.13, 0.011])
lect = lect / lect.sum()
g2d = np.outer(lect, lect)                       # 2D kernel as an outer product

big = np.tile(img, (2, 2)).astype(np.float32)    # 1024 x 1024 test image
r2d = cv2.filter2D(big, -1, g2d)                                # one 2D pass
rsep = cv2.filter2D(cv2.filter2D(big, -1, lect[None, :]),
                    -1, lect[:, None])                          # rows then columns
print('\n--- Task 4(b): separability ---')
print('2D pass equals the two 1D passes : %s (max abs error %.2e)'
      % (np.allclose(r2d, rsep), np.abs(r2d - rsep).max()))
print('kernel sum                       : %.6f' % g2d.sum())

for k, tap in [(7, lect), (15, gauss_kernel_1d(15, 4.0))]:
    k2 = np.outer(tap, tap)
    t0 = time.perf_counter()
    for _ in range(5):
        cv2.filter2D(big, -1, k2)
    t2d = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter()
    for _ in range(5):
        cv2.filter2D(cv2.filter2D(big, -1, tap[None, :]), -1, tap[:, None])
    tsep = (time.perf_counter() - t0) / 5
    print('%2d tap kernel on a 1024x1024 image' % k)
    print('   one 2D pass   : %7.2f ms   cost per pixel = k^2 = %d multiplications'
          % (t2d * 1e3, k * k))
    print('   two 1D passes : %7.2f ms   cost per pixel = 2k  = %d multiplications'
          % (tsep * 1e3, 2 * k))
    print('   measured speedup : %.2fx   (theory k/2 = %.1fx)' % (t2d / tsep, k / 2.0))

# convolving the 1D Gaussian with itself gives sigma_new = sqrt(2) * sigma
def kernel_std(k1d):
    x = np.arange(k1d.size) - (k1d.size - 1) / 2.0
    return np.sqrt(np.sum(k1d * x ** 2) / k1d.sum())


s_in = kernel_std(lect)
s_out = kernel_std(np.convolve(lect, lect, 'full'))
print('std of the 1D kernel            : %.4f' % s_in)
print('std after convolving with itself: %.4f   ratio = %.4f (sqrt(2) = %.4f)'
      % (s_out, s_out / s_in, np.sqrt(2)))

fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].stem(lect); ax[0].set_title('1D lecture kernel (normalised)')
ax[1].imshow(g2d, cmap='viridis'); ax[1].set_title('2D outer product')
ax[2].bar(['1D', 'convolved'], [s_in, s_out])
ax[2].set_title('std before / after self-convolution')
plt.tight_layout(); plt.show()


# (c) sharpening, Sobel edges and the merged kernel

ident3 = np.zeros((3, 3)); ident3[1, 1] = 1.0
sharp_k = 2 * ident3 - box(3)                            # kernel arithmetic
sharp_arith = img.astype(float) + (
    img.astype(float) - cv2.filter2D(img.astype(np.float32), -1, box(3)))

print('\n--- Task 4(c): sharpening and Sobel ---')
print('sharpening kernel 2*I - box3 :\n', np.round(sharp_k, 4))
print('kernel sum                       = %.4f' % sharp_k.sum())
sharp_filtered = cv2.filter2D(img.astype(np.float32), -1, sharp_k)
print('matches img + (img - blurred)    = %s (max abs error %.2e)'
      % (np.allclose(sharp_filtered, sharp_arith),
         np.abs(sharp_filtered - sharp_arith).max()))

gx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
mag = np.hypot(gx, gy)
ang = np.degrees(np.arctan2(gy, gx)) % 180
print('Sobel Gx range                   : [%.1f, %.1f], %d negative pixels'
      % (gx.min(), gx.max(), int((gx < 0).sum())))
print('gradient magnitude               : max = %.2f, mean = %.2f'
      % (mag.max(), mag.mean()))

smooth15 = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.5)
print('%-52s %14s' % ('edge pixels (magnitude above 100)', 'count'))
print('%-52s %14d' % ('clean image', int((mag > 100).sum())))
gxs = cv2.Sobel(smooth15, cv2.CV_32F, 1, 0, ksize=3)
gys = cv2.Sobel(smooth15, cv2.CV_32F, 0, 1, ksize=3)
mags = np.hypot(gxs, gys)
print('%-52s %14d' % ('clean image after Gaussian smoothing (sigma = 1.5)',
                      int((mags > 100).sum())))
gxn = cv2.Sobel(noisy_sp.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
gyn = cv2.Sobel(noisy_sp.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
magn = np.hypot(gxn, gyn)
print('%-52s %14d' % ('salt and pepper (p = 0.05), no smoothing',
                      int((magn > 100).sum())))
smooth_sp = cv2.GaussianBlur(noisy_sp.astype(np.float32), (0, 0), 1.5)
gxns = cv2.Sobel(smooth_sp, cv2.CV_32F, 1, 0, ksize=3)
gyns = cv2.Sobel(smooth_sp, cv2.CV_32F, 0, 1, ksize=3)
magsn = np.hypot(gxns, gyns)
print('%-52s %14d' % ('salt and pepper after Gaussian smoothing',
                      int((magsn > 100).sum())))

# merge Gaussian 9x9 with Sobel 3x3 into one 11x11 kernel via conv_full
g9 = np.outer(gauss_kernel_1d(9, 2.0), gauss_kernel_1d(9, 2.0))
sobel_x = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]], np.float32)
merged = conv_full(g9.astype(np.float64), sobel_x.astype(np.float64))
f48 = img[:48, :48].astype(float)
two_step = conv_full(conv_full(f48, g9), sobel_x)
one_merged = conv_full(f48, merged)
print('\nmerged kernel : Gaussian 9x9 convolved with Sobel 3x3 ->', merged.shape)
print('two-step pipeline output shape :', two_step.shape)
print('one merged kernel output shape :', one_merged.shape)
print('maximum absolute difference    : %.2e' % np.abs(two_step - one_merged).max())
print('identical                      : %s' % np.allclose(two_step, one_merged))

fig, ax = plt.subplots(1, 4, figsize=(20, 5))
ax[0].imshow(img, cmap='gray'); ax[0].set_title('original'); ax[0].axis('off')
ax[1].imshow(np.clip(sharp_filtered, 0, 255).astype(np.uint8), cmap='gray')
ax[1].set_title('sharpened'); ax[1].axis('off')
ax[2].imshow(mag, cmap='hot'); ax[2].set_title('gradient magnitude'); ax[2].axis('off')
ax[3].imshow(magsn > 100, cmap='gray')
ax[3].set_title('S&P after smoothing, mag > 100'); ax[3].axis('off')
plt.tight_layout(); plt.show()

print('\nLab 2 complete.')
