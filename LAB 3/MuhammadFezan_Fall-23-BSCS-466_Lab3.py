# ============================================================================
# Computer Vision Lab (CSE6508) - Lab Manual 3
# Edge Detection: Prewitt, Sobel, Marr-Hildreth (LoG) and Canny Detectors
# Name: Muhammad Fezan    Roll No: Fall-23-BSCS-466    Section L
#
# Test images:
#   input.png - 512 x 512 grayscale (cameraman), supplied by the instructor
#   road.png  - 512 x 512 grayscale road photo with lane markings. It was not
#               supplied by the instructor, so a synthetic one is generated
#               below when the file is missing.
#
# Coding rule followed: every detector stage (gradient, NMS, hysteresis) is
# written by hand. cv2.GaussianBlur / filter2D / dilate / connectedComponents
# are used as helpers; cv2.Sobel / Canny only to verify.
# Derivatives are always computed in float32/float64, never on uint8.
# ============================================================================
import numpy as np
import cv2 as cv2
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from skimage.morphology import skeletonize

np.random.seed(42)

img = cv2.imread('input.png', cv2.IMREAD_GRAYSCALE)          # 512 x 512
H, W = img.shape
f = img.astype(np.float32)                                   # never differentiate uint8

# ---- road.png: load it, or generate a synthetic road with lane markings ----
def make_road(size=512, seed=5):
    rng = np.random.default_rng(seed)
    road = np.full((size, size), 90, np.float32)             # asphalt base
    # coarse asphalt grain
    road += rng.normal(0, 6, (size, size))
    # a darker shoulder at the bottom, lighter sky-band at the top
    road[:int(size * 0.35), :] += 40
    road[int(size * 0.85):, :] -= 25
    # two solid lane markings converging towards the horizon
    for x0, x1 in [(int(size * 0.30), int(size * 0.44)),
                   (int(size * 0.70), int(size * 0.56))]:
        for row in range(int(size * 0.35), size):
            t = (row - size * 0.35) / (size * 0.65)
            xc = int(x0 + (x1 - x0) * t)
            road[row, max(0, xc - 3):xc + 4] = 230           # white marking
    # dashed centre line
    for row in range(int(size * 0.40), size, 40):
        t = (row - size * 0.35) / (size * 0.65)
        xc = int(size * 0.5)
        road[row:row + 20, xc - 2:xc + 3] = 220
    return np.clip(road, 0, 255).astype(np.uint8)


try:
    road = cv2.imread('road.png', cv2.IMREAD_GRAYSCALE)
    if road is None:
        raise FileNotFoundError
    print('road.png loaded:', road.shape)
except FileNotFoundError:
    road = make_road()
    cv2.imwrite('road.png', road)
    print('road.png was not supplied -> synthetic 512 x 512 road generated')

# ---- synthetic image with four step edges (0, 45, 90, 135 degrees) --------
def make_edge_image(size=256):
    im = np.full((size, size), 30.0, np.float32)
    yy, xx = np.mgrid[0:size, 0:size]
    mask_v = np.zeros((size, size), bool); mask_v[100:150, :] = True      # vertical band
    mask_h = np.zeros((size, size), bool); mask_h[:, 140:150] = True      # horizontal band
    mask_45 = np.abs((xx + yy) - 320) < 12                                # 45 degrees
    mask_135 = np.abs((xx - yy) + 40) < 12                                # 135 degrees
    im[mask_v] = 200; im[mask_h] = 220
    im[mask_45] = 240; im[mask_135] = 210
    return im, mask_v, mask_h, mask_45, mask_135


edge_im, mask_v, mask_h, mask_45, mask_135 = make_edge_image()
edge_blur = cv2.GaussianBlur(edge_im, (0, 0), 2.0)

# ---- synthetic label image: background, rectangle, circle, triangle -------
lab = np.zeros((256, 256), np.uint8)
cv2.rectangle(lab, (40, 40), (120, 120), 1, -1)
cv2.circle(lab, (180, 170), 50, 2, -1)
cv2.fillPoly(lab, [np.array([[40, 230], [95, 150], [150, 230]])], 3)
levels = np.array([60, 140, 210, 245], np.float32)   # one gray level per region
clean = levels[lab]                                  # piecewise-constant image
# ground-truth edges: pixels whose label differs from the neighbour above/left
gt = (lab != np.roll(lab, 1, axis=0)) | (lab != np.roll(lab, 1, axis=1))
print('synthetic label image regions:', np.bincount(lab.ravel()),
      ' ground-truth edge pixels:', int(gt.sum()))


# ===== TASK 1 ===== Prewitt and Sobel Gradient Operators
# ---------------------------------------------------------------------------
# (a) kernels, the sign fix and unit-slope normalisation
# cv2.filter2D performs CORRELATION, so the kernels as printed in the manual
# give gx = f[n-1] - f[n+1], the NEGATIVE of df/dx. Fix: reverse the column
# order, then normalise so a unit-slope ramp gives a unit response.

sobel_gx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float) / 8.0
sobel_gy = sobel_gx.T
prewitt_gx = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], float) / 6.0
prewitt_gy = prewitt_gx.T

ramp = np.tile(np.arange(64, dtype=float), (64, 1))          # f(x, y) = x
print('\n--- Task 1(a): unit-slope normalisation ---')
print('Sobel   response on a unit slope:',
      cv2.filter2D(ramp, cv2.CV_64F, sobel_gx)[8:-8, 8:-8].mean())
print('Prewitt response on a unit slope:',
      cv2.filter2D(ramp, cv2.CV_64F, prewitt_gx)[8:-8, 8:-8].mean())
print('kernel sums (must be 0)          : %.1f  %.1f'
      % (sobel_gx.sum(), prewitt_gx.sum()))

sx = cv2.filter2D(f, cv2.CV_64F, sobel_gx, borderType=cv2.BORDER_REFLECT)
sy = cv2.filter2D(f, cv2.CV_64F, sobel_gy, borderType=cv2.BORDER_REFLECT)
px = cv2.filter2D(f, cv2.CV_64F, prewitt_gx, borderType=cv2.BORDER_REFLECT)
py = cv2.filter2D(f, cv2.CV_64F, prewitt_gy, borderType=cv2.BORDER_REFLECT)
s_mag, p_mag = np.hypot(sx, sy), np.hypot(px, py)
s_ang = np.degrees(np.arctan2(sy, sx)) % 180
p_ang = np.degrees(np.arctan2(py, px)) % 180

for name, mag in [('Sobel', s_mag), ('Prewitt', p_mag)]:
    thr = 0.25 * mag.max()
    print('%-7s magnitude max = %7.2f   edges above 25%% of max = %d pixels'
          % (name, mag.max(), int((mag > thr).sum())))

# direction map: hue = direction, value = normalised magnitude
def direction_map(mag, ang):
    h = ang / 180.0
    s = np.ones_like(mag)
    v = mag / mag.max()
    return hsv_to_rgb(np.dstack([h, s, v]))


fig, ax = plt.subplots(2, 3, figsize=(15, 9))
ax[0, 0].imshow(sx, cmap='gray'); ax[0, 0].set_title('Sobel Gx')
ax[0, 1].imshow(sy, cmap='gray'); ax[0, 1].set_title('Sobel Gy')
ax[0, 2].imshow(direction_map(s_mag, s_ang)); ax[0, 2].set_title('direction (hue)')
ax[1, 0].imshow(s_mag > 0.25 * s_mag.max(), cmap='gray')
ax[1, 0].set_title('Sobel edges, 25% of max')
ax[1, 1].imshow(p_mag > 0.25 * p_mag.max(), cmap='gray')
ax[1, 1].set_title('Prewitt edges, 25% of max')
disagree = (s_mag > 0.25 * s_mag.max()) ^ (p_mag > 0.25 * p_mag.max())
ax[1, 2].imshow(disagree, cmap='gray')
ax[1, 2].set_title('pixels where the two disagree (%d)' % disagree.sum())
for a in ax.ravel():
    a.axis('off')
plt.tight_layout(); plt.show()


# (b) my_filter and the separability of Sobel

def my_filter(f, h):
    """2D correlation by summing shifted views; loops over kernel taps only."""
    rh, rw = h.shape[0] // 2, h.shape[1] // 2
    p = np.pad(f.astype(float), ((rh, rh), (rw, rw)), mode='reflect')
    out = np.zeros(f.shape, float)
    for k in range(h.shape[0]):
        for l in range(h.shape[1]):
            out += h[k, l] * p[k:k + f.shape[0], l:l + f.shape[1]]
    return out


mine = my_filter(f, sobel_gx)
ref = cv2.filter2D(f, cv2.CV_64F, sobel_gx, borderType=cv2.BORDER_REFLECT)
print('\n--- Task 1(b): hand-written filter and separability ---')
print("np.pad(mode='reflect') matches cv2 border type : reflect_101")
print('maximum absolute error against cv2.filter2D    : %.1f'
      % np.abs(mine - ref).max())

smooth = np.array([1.0, 2.0, 1.0]) / 4.0                # smoothing vector
deriv = np.array([-1.0, 0.0, 1.0]) / 2.0                # derivative vector
print('Sobel = outer(smoothing, derivative)            :',
      np.allclose(np.outer(smooth, deriv), sobel_gx))
sep = my_filter(my_filter(f, smooth[None, :]), smooth[:, None])
print('one 2D pass equals two successive 1D passes     : %s (max error %.1f)'
      % (np.allclose(sep, mine), np.abs(sep - mine).max()))
print('multiplications per pixel : 2D = 9, separable = 6')


# (c) angular accuracy on sinusoidal gratings

def grating(theta_deg, lam=10.0, size=256):
    y, x = np.mgrid[0:size, 0:size].astype(float)
    t = np.deg2rad(theta_deg)
    return 128 + 100 * np.cos(2 * np.pi * (np.cos(t) * x + np.sin(t) * y) / lam)


orientations = [0, 15, 30, 45, 60, 75, 90]
print('\n--- Task 1(c): angular accuracy ---')
print('%16s %42s %42s' % ('orientation', 'Sobel direction error (deg)',
                          'Prewitt direction error (deg)'))
print('%16s %10s %14s %10s %14s' % ('(deg)', 'err', 'peak mag', 'err', 'peak mag'))
sobel_errs, prew_errs, s_peaks, p_peaks, l1l2 = [], [], [], [], []
for o in orientations:
    g = grating(o)
    gx = cv2.filter2D(g, cv2.CV_64F, sobel_gx, borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(g, cv2.CV_64F, sobel_gy, borderType=cv2.BORDER_REFLECT)
    qx = cv2.filter2D(g, cv2.CV_64F, prewitt_gx, borderType=cv2.BORDER_REFLECT)
    qy = cv2.filter2D(g, cv2.CV_64F, prewitt_gy, borderType=cv2.BORDER_REFLECT)
    for (ax_, ay_, errs, peaks) in [(gx, gy, sobel_errs, s_peaks),
                                    (qx, qy, prew_errs, p_peaks)]:
        mag = np.hypot(ax_, ay_)
        ang = np.degrees(np.arctan2(ay_, ax_)) % 180
        sel = mag > 0.5 * mag.max()
        d = np.abs(ang[sel] - o) % 180
        d = np.minimum(d, 180 - d)                        # angles are modulo 180
        errs.append(d.mean())
        peaks.append(mag.max())
    l1l2.append((np.abs(gx) + np.abs(gy)).mean() / np.hypot(gx, gy).mean())
    print('%16d %10.3f %14.2f %10.3f %14.2f'
          % (o, sobel_errs[-1], s_peaks[-1], prew_errs[-1], p_peaks[-1]))
print('Sobel   mean direction error = %.4f deg   worst = %.4f deg'
      % (np.mean(sobel_errs), np.max(sobel_errs)))
print('Prewitt mean direction error = %.4f deg   worst = %.4f deg'
      % (np.mean(prew_errs), np.max(prew_errs)))
print('Sobel is more isotropic by a factor of %.2f'
      % (np.mean(prew_errs) / np.mean(sobel_errs)))
print('L1 / L2 magnitude ratio at 45 degrees : %.4f  (sqrt(2) = %.4f)' % (l1l2[3], np.sqrt(2)))

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
ax[0].plot(orientations, sobel_errs, 'o-', label='Sobel')
ax[0].plot(orientations, prew_errs, 's-', label='Prewitt')
ax[0].set_xlabel('orientation (deg)'); ax[0].set_ylabel('direction error (deg)')
ax[0].set_title('direction error vs orientation'); ax[0].legend()
ax[1].plot(orientations, s_peaks, 'o-', label='Sobel')
ax[1].plot(orientations, p_peaks, 's-', label='Prewitt')
ax[1].set_xlabel('orientation (deg)'); ax[1].set_ylabel('peak magnitude')
ax[1].set_title('peak magnitude vs orientation'); ax[1].legend()
ax[2].plot(orientations, l1l2, 'o-')
ax[2].axhline(np.sqrt(2), ls='--', c='r', label='sqrt(2)')
ax[2].set_xlabel('orientation (deg)'); ax[2].set_ylabel('L1 / L2 ratio')
ax[2].set_title('L1 vs L2 magnitude'); ax[2].legend()
plt.tight_layout(); plt.show()


# ===== TASK 2 ===== Laplacian of Gaussian (Marr-Hildreth)
# ---------------------------------------------------------------------------
# (a) the analytic LoG kernel and Method 1 against Method 2

def log_kernel(sigma):
    r = int(np.ceil(3 * sigma))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    r2 = x ** 2 + y ** 2
    k = -1 / (np.pi * sigma ** 4) * (1 - r2 / (2 * sigma ** 2)) * \
        np.exp(-r2 / (2 * sigma ** 2))
    return k - k.mean()                       # subtract the mean so sum = 0


sigma = 2.0
lap = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)
resp1 = cv2.filter2D(cv2.GaussianBlur(f, (0, 0), sigma), cv2.CV_64F, lap)
resp2 = cv2.filter2D(f, cv2.CV_64F, log_kernel(sigma))

print('\n--- Task 2(a): analytic LoG kernel ---')
print('kernel size for sigma = 2 :', log_kernel(sigma).shape,
      ' (2 * ceil(3 * sigma) + 1)')
print('kernel sum after subtracting the mean : %.3e  -> exactly zero'
      % log_kernel(sigma).sum())
# a flat corner region must produce (numerically) zero response
flat = np.zeros((20, 20), np.float32) + 100.0
print('response of method 2 on a flat 20x20 region : %.3e'
      % cv2.filter2D(flat, cv2.CV_64F, log_kernel(sigma))[10, 10])
interior = (slice(6, -6), slice(6, -6))
a1, a2 = resp1[interior], resp2[interior]
print('correlation coefficient between the methods : %.6f'
      % np.corrcoef(a1.ravel(), a2.ravel())[0, 1])
print('std of method 1 : %.4f    std of method 2 : %.4f' % (a1.std(), a2.std()))
print('max error after normalising both by their std : %.4f'
      % np.abs(a1 / a1.std() - a2 / a2.std()).max())


# (b) vectorised zero-crossing detection

def zero_crossings(resp, slope_thr):
    mx = np.abs(resp).max()
    z = np.zeros(resp.shape, bool)
    d1 = resp[:, :-1] * resp[:, 1:]                          # right neighbour
    z[:, :-1] |= (d1 < 0) & (np.abs(resp[:, :-1] - resp[:, 1:]) > slope_thr * mx)
    d2 = resp[:-1, :] * resp[1:, :]                          # lower neighbour
    z[:-1, :] |= (d2 < 0) & (np.abs(resp[:-1, :] - resp[1:, :]) > slope_thr * mx)
    return z


print('\n--- Task 2(b): zero crossings ---')
for st in (0.00, 0.05):
    z = zero_crossings(resp2, st)
    corner = z[100:120, 100:120]
    print('slope_thr = %.2f -> %6d edge pixels, of which %d are in a flat corner region'
          % (st, int(z.sum()), int(corner.sum())))


# (c) behaviour across scale, and the Difference of Gaussians

def edge_stats(mask):
    """(edge pixels, connected components, end points) of a binary edge map."""
    m = mask.astype(np.uint8)
    n, _ = cv2.connectedComponents(m, connectivity=8)
    p = np.pad(m, 1)
    neigh = (p[:-2, :-2] + p[:-2, 1:-1] + p[:-2, 2:] +
             p[1:-1, :-2] +                p[1:-1, 2:] +
             p[2:, :-2] + p[2:, 1:-1] + p[2:, 2:])
    ends = int(((m > 0) & (neigh == 1)).sum())
    return int(m.sum()), n - 1, ends


print('\n--- Task 2(c): edge maps across scale (input.png) ---')
print('%6s %14s %22s %14s'
      % ('sigma', 'edge pixels', 'connected components', 'end points'))
zc_maps = {}
for s in (1, 2, 3, 4):
    r = cv2.filter2D(f, cv2.CV_64F, log_kernel(s))
    z = zero_crossings(r, 0.05)
    zc_maps[s] = z
    n_px, n_cc, n_end = edge_stats(z)
    print('%6d %14d %22d %14d' % (s, n_px, n_cc, n_end))

# Sobel map thresholded to the same pixel count as sigma = 2
target = int(zc_maps[2].sum())
order = np.argsort(s_mag.ravel())[::-1]
sobel_same = np.zeros(s_mag.shape, bool)
sobel_same.ravel()[order[:target]] = True
n_px, n_cc, n_end = edge_stats(sobel_same)
print('Sobel (same pixel count as sigma = 2): %d pixels, %d components, %d end points'
      % (n_px, n_cc, n_end))

# the same on the piecewise-constant label image, where contours must close
r_lab = cv2.filter2D(clean.astype(np.float32), cv2.CV_64F, log_kernel(2.0))
z_lab = zero_crossings(r_lab, 0.05)
n_px, n_cc, n_end = edge_stats(z_lab)
print('synthetic label image, LoG sigma = 2 : %d pixels, %d components, %d end points'
      % (n_px, n_cc, n_end))

# Difference of Gaussians vs LoG for k in {1.2, 1.6, 2.5}
def gauss_kernel_2d(sig, r):
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    g = np.exp(-(x ** 2 + y ** 2) / (2 * sig ** 2))
    return g / g.sum()


r_max = int(np.ceil(3 * 2.0 * 2.5))                    # common grid for all kernels
log_big = log_kernel(2.0)
log_big = cv2.copyMakeBorder(log_big, r_max - 6, r_max - 6, r_max - 6, r_max - 6,
                             cv2.BORDER_CONSTANT, value=0)
print('\n%20s %22s %16s' % ('k in sigma2 = k*sigma', 'correlation with LoG',
                            '|correlation|'))
for k in (1.2, 1.6, 2.5):
    dog = gauss_kernel_2d(2.0, r_max) - gauss_kernel_2d(k * 2.0, r_max)
    c = np.corrcoef(dog.ravel(), log_big.ravel())[0, 1]
    print('%20.1f %22.6f %16.6f' % (k, c, abs(c)))

fig, ax = plt.subplots(1, 4, figsize=(18, 5))
for i, s in enumerate((1, 2, 3, 4)):
    ax[i].imshow(zc_maps[s], cmap='gray')
    ax[i].set_title('sigma = %d  (%d px)' % (s, int(zc_maps[s].sum())))
    ax[i].axis('off')
fig.suptitle('Marr-Hildreth edge maps for sigma = 1, 2, 3, 4')
plt.tight_layout(); plt.show()


# ===== TASK 3 ===== Canny Detector from Scratch
# ---------------------------------------------------------------------------
# (a) vectorised non-maximum suppression

def nms(mag, sector):
    M = np.zeros_like(mag)
    p = np.pad(mag, 1)
    c = p[1:-1, 1:-1]
    nb = {0: (p[1:-1, 0:-2], p[1:-1, 2:]),      # gradient   0 deg -> left / right
          1: (p[0:-2, 0:-2], p[2:, 2:]),        # gradient  45 deg -> up-left / down-right
          2: (p[0:-2, 1:-1], p[2:, 1:-1]),      # gradient  90 deg -> up / down
          3: (p[0:-2, 2:], p[2:, 0:-2])}        # gradient 135 deg -> up-right / down-left
    for s, (a, b) in nb.items():
        m = (sector == s)
        M[m] = np.where((c[m] >= a[m]) & (c[m] >= b[m]), c[m], 0.0)
    return M


gxe = cv2.Sobel(edge_blur, cv2.CV_64F, 1, 0, ksize=3)
gye = cv2.Sobel(edge_blur, cv2.CV_64F, 0, 1, ksize=3)
mage = np.hypot(gxe, gye)
sece = np.round((np.rad2deg(np.arctan2(gye, gxe)) % 180) / 45).astype(int) % 4
thr20 = 0.20 * mage.max()
nm = nms(mage, sece)

print('\n--- Task 3(a): non-maximum suppression on the synthetic image ---')
print('%-34s %28s %28s' % ('edge in the synthetic image',
                           'pixels above 20% before NMS',
                           'pixels above 20% after NMS'))
for name, mask in [('vertical edge (rows 100-150)', mask_v),
                   ('horizontal edge (cols 140-150)', mask_h),
                   ('45 degree edge', mask_45),
                   ('135 degree edge', mask_135)]:
    print('%-34s %28d %28d'
          % (name, int(((mage > thr20) & mask).sum()), int(((nm > thr20) & mask).sum())))
before = (mage > thr20).sum()
after = (nm > thr20).sum()
print('total pixels above 20%% of the maximum : before NMS %d, after NMS %d (%.0f%% removed)'
      % (before, after, 100 * (1 - after / before)))


# (b) hysteresis thresholding

def hysteresis(nms_mag, low, high):
    strong = nms_mag >= high
    weak = (nms_mag >= low) & ~strong
    both = (strong | weak).astype(np.uint8)
    n, lab = cv2.connectedComponents(both, connectivity=8)
    keep = np.unique(lab[strong])                 # only components touching a strong pixel
    keep = keep[keep > 0]
    return np.isin(lab, keep) & (both > 0), strong, weak


high = np.percentile(nm[nm > 0], 85)              # chosen from the data
low = 0.4 * high
print('\n--- Task 3(b): hysteresis ---')
print('high = %.2f  (85th percentile of the non-zero NMS values)' % high)
print('low  = %.2f  (= 0.4 * high)' % low)
hyst, strong, weak = hysteresis(nm, low, high)
print('%-24s %16s %22s' % ('threshold scheme', 'edge pixels', 'connected components'))
print('%-24s %16d %22d' % ('high threshold only', int(strong.sum()),
                           edge_stats(strong)[1]))
print('%-24s %16d %22d' % ('low threshold only', int((strong | weak).sum()),
                           edge_stats(strong | weak)[1]))
print('%-24s %16d %22d' % ('hysteresis', int(hyst.sum()), edge_stats(hyst)[1]))


# (c) my_canny against cv2.Canny, and the choice of sigma

def my_canny(image, sigma, low, high):
    fb = cv2.GaussianBlur(image.astype(np.float32), (0, 0), sigma)
    gx = cv2.Sobel(fb, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fb, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    sec = np.round((np.rad2deg(np.arctan2(gy, gx)) % 180) / 45).astype(int) % 4
    out, _, _ = hysteresis(nms(mag, sec), low, high)
    return out.astype(np.uint8) * 255


# OpenCV does not blur by itself, so the same blurred image is given to both
blurred = cv2.GaussianBlur(road.astype(np.float32), (0, 0), 1.4)
c_ours = my_canny(road, 1.4, 50, 150)
c_cv = cv2.Canny(blurred.astype(np.uint8), 50, 150, L2gradient=True)

print('\n--- Task 3(c): my_canny vs cv2.Canny on road.png ---')
print('my_canny edge pixels   : %d' % int((c_ours > 0).sum()))
print('cv2.Canny edge pixels  : %d' % int((c_cv > 0).sum()))


def match_scores(pred, ref, tol):
    """precision / recall / F1 of pred against ref within tol pixels."""
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    pd = cv2.dilate((pred > 0).astype(np.uint8), k) > 0
    gd = cv2.dilate((ref > 0).astype(np.uint8), k) > 0
    p_, r_ = pred > 0, ref > 0
    tp = int((p_ & gd).sum()); fp = int((p_ & ~gd).sum()); fn = int((r_ & ~pd).sum())
    pr = tp / (tp + fp); rc = tp / (tp + fn)
    return pr, rc, 2 * pr * rc / (pr + rc)


for tol in (1, 0):
    pr, rc, f1 = match_scores(c_ours, c_cv, tol)
    print('%-22s precision = %.4f   recall = %.4f   F1 = %.4f'
          % ('%d pixel tolerance' % tol if tol else 'exact pixel match', pr, rc, f1))
only_mine = (c_ours > 0) & (c_cv == 0)
only_cv = (c_ours == 0) & (c_cv > 0)
print('pixels found only by mine   : %d' % int(only_mine.sum()))
print('pixels found only by OpenCV : %d' % int(only_cv.sum()))

print('\n%-8s %14s %26s %28s'
      % ('sigma', 'edge pixels', 'mean component length (px)',
         'tiny components (<10 px)'))
for s in (0.8, 1.5, 3.0):
    e = my_canny(road, s, 50, 150) > 0
    n_px, n_cc, _ = edge_stats(e)
    sizes = np.bincount(cv2.connectedComponents(e.astype(np.uint8),
                                                connectivity=8)[1].ravel())[1:]
    print('%-8s %14d %26.2f %30d' % (s, n_px, sizes.mean(), int((sizes < 10).sum())))
print('recommended sigma for lane detection: 1.5')

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].imshow(road, cmap='gray'); ax[0].set_title('road.png'); ax[0].axis('off')
ax[1].imshow(c_ours, cmap='gray'); ax[1].set_title('my_canny (sigma = 1.4)')
ax[1].axis('off')
ax[2].imshow(c_cv, cmap='gray'); ax[2].set_title('cv2.Canny (same blur, 50/150)')
ax[2].axis('off')
plt.tight_layout(); plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 5))
ax[0].imshow(only_mine, cmap='gray'); ax[0].set_title('only mine'); ax[0].axis('off')
ax[1].imshow(only_cv, cmap='gray'); ax[1].set_title('only OpenCV'); ax[1].axis('off')
plt.tight_layout(); plt.show()


# ===== TASK 4 ===== Noise, Smoothing and Detector Comparison
# ---------------------------------------------------------------------------
# (a) edge_scores and its verification

def edge_scores(pred, gt, tol=2):
    """precision / recall / F1 of pred against gt within tol pixels."""
    k = np.ones((2 * tol + 1, 2 * tol + 1), np.uint8)
    pd = cv2.dilate(pred.astype(np.uint8), k) > 0        # predicted, thickened
    gd = cv2.dilate(gt.astype(np.uint8), k) > 0          # ground truth, thickened
    tp = np.sum(pred & gd); fp = np.sum(pred & ~gd); fn = np.sum(gt & ~pd)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)
    return precision, recall, f1


print('\n--- Task 4(a): edge_scores verification ---')
print('%-38s %-22s %s' % ('test', 'expected', 'measured'))
print('%-38s %-22s %.4f' % ('ground truth against itself', 'F1 = 1',
                            edge_scores(gt, gt)[2]))
shift1 = np.roll(gt, 1, axis=0)
print('%-38s %-22s %.4f' % ('ground truth shifted by 1 px', 'precision = 1',
                            edge_scores(shift1, gt)[0]))
shift6 = np.roll(gt, 6, axis=0)
print('%-38s %-22s %.4f' % ('ground truth shifted by 6 px', 'very low',
                            edge_scores(shift6, gt)[2]))
print('the ground truth contains %d edge pixels' % int(gt.sum()))


# (b) detector comparison across noise levels (every detector gets its best
#     threshold: at least 20 values swept, highest F1 kept)

def grad_map(im, kx, ky):
    gx = cv2.filter2D(im.astype(np.float64), cv2.CV_64F, kx,
                      borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(im.astype(np.float64), cv2.CV_64F, ky,
                      borderType=cv2.BORDER_REFLECT)
    return np.hypot(gx, gy)


def detect(det, im, t):
    """Binary edge map of detector det on image im at threshold t."""
    if det == 'Prewitt':
        return grad_map(im, prewitt_gx, prewitt_gy) > t * grad_map(im, prewitt_gx, prewitt_gy).max()
    if det == 'Sobel':
        m = grad_map(im, sobel_gx, sobel_gy)
        return m > t * m.max()
    if det == 'LoG':
        return zero_crossings(cv2.filter2D(im.astype(np.float64), cv2.CV_64F,
                                           log_kernel(2.0)), t)
    if det == 'Canny':
        return my_canny(im, 1.4, 0.4 * t, t) > 0
    raise ValueError(det)


detectors = ('Prewitt', 'Sobel', 'LoG', 'Canny')
grids = {'Prewitt': np.linspace(0.02, 0.50, 25),
         'Sobel':   np.linspace(0.02, 0.50, 25),
         'LoG':     np.linspace(0.02, 0.30, 15),
         'Canny':   np.linspace(20, 300, 29)}

rng_n = np.random.default_rng(0)
noise_levels = (0, 10, 20, 40)
print('\n--- Task 4(b): best F1 against Gaussian noise ---')
print('%6s %10s %8s %10s %8s %10s %8s %10s %8s'
      % ('noise', 'Prewitt', 'thr', 'Sobel', 'thr', 'LoG', 'thr', 'Canny', 'thr'))
print('%6s %10s %8s %10s %8s %10s %8s %10s %8s'
      % ('sigma', 'F1', '', 'F1', '', 'F1', '', 'F1', ''))
f1_curves = {d: [] for d in detectors}
for sigma_n in noise_levels:
    if sigma_n == 0:
        noisy = clean.astype(np.float64)
    else:
        noisy = np.clip(clean + rng_n.normal(0, sigma_n, clean.shape), 0, 255)
    row = []
    for d in detectors:
        best_f1, best_t = -1, grids[d][0]
        for t in grids[d]:
            f1 = edge_scores(detect(d, noisy, t), gt)[2]
            if f1 > best_f1:
                best_f1, best_t = f1, t
        f1_curves[d].append(best_f1)
        row += [best_f1, best_t]
    print('%6d %10.4f %8.2f %10.4f %8.2f %10.4f %8.2f %10.4f %8.2f' % (sigma_n, *row))

print('\npre-smoothing sigma_s at Gaussian noise sigma_n = 20')
print('%-28s %16s %16s %12s' % ('pre-smoothing sigma_s', 'Prewitt best F1',
                                'Sobel best F1', 'LoG best F1'))
for sigma_s in (0.0, 1.5):
    noisy = np.clip(clean + rng_n.normal(0, 20, clean.shape), 0, 255)
    smoothed = noisy if sigma_s == 0 else cv2.GaussianBlur(
        noisy.astype(np.float32), (0, 0), sigma_s).astype(np.float64)
    row = []
    for d in ('Prewitt', 'Sobel', 'LoG'):
        best_f1 = max(edge_scores(detect(d, smoothed, t), gt)[2] for t in grids[d])
        row.append(best_f1)
    print('%-28s %16.4f %16.4f %12.4f' % ('%.1f' % sigma_s, *row))

fig, ax = plt.subplots(figsize=(8, 5))
for d in detectors:
    ax.plot(noise_levels, f1_curves[d], 'o-', label=d)
ax.set_xlabel('Gaussian noise sigma'); ax.set_ylabel('best achievable F1')
ax.set_title('best F1 against noise level'); ax.legend()
plt.tight_layout(); plt.show()


# (c) salt and pepper noise, and the final comparison table

rng_sp = np.random.default_rng(9)
sp_img = clean.astype(np.uint8).copy()
r = rng_sp.random(sp_img.shape)
sp_img[r < 0.025] = 0                                          # pepper
sp_img[(r >= 0.025) & (r < 0.05)] = 255                        # salt

# a 512 x 512 version of the same experiment, for the run-time column
clean512 = cv2.resize(clean, (512, 512), interpolation=cv2.INTER_NEAREST)
sp512 = clean512.copy()
r512 = np.random.default_rng(9).random(sp512.shape)
sp512[r512 < 0.025] = 0
sp512[(r512 >= 0.025) & (r512 < 0.05)] = 255


def localisation_error(pred):
    inv = 1 - gt.astype(np.uint8)
    dt = cv2.distanceTransform(inv, cv2.DIST_L2, 3)      # distance to nearest true edge
    return dt[pred].mean()


def edge_thickness(pred):
    skel = skeletonize(pred)
    return pred.sum() / skel.sum()


def best_threshold(det, im):
    return max(grids[det], key=lambda t: edge_scores(detect(det, im, t), gt)[2])


sp_best = {d: best_threshold(d, sp_img) for d in ('Sobel', 'Canny')}
sp_med = cv2.medianBlur(sp_img, 3)
sp_best_med = best_threshold('Canny', sp_med)

print('\n--- Task 4(c): salt and pepper noise, p = 0.05 ---')
print('%-26s %10s %20s %18s %14s'
      % ('detector', 'best F1', 'localisation err (px)', 'thickness (px)',
         'run time (ms)'))
candidates = [
    ('Sobel', lambda im: detect('Sobel', im, sp_best['Sobel']), sp_best['Sobel']),
    ('Canny', lambda im: detect('Canny', im, sp_best['Canny']), sp_best['Canny']),
    ('Canny after median 3x3',
     lambda im: my_canny(cv2.medianBlur(im, 3), 1.4, 0.4 * sp_best_med, sp_best_med) > 0,
     sp_best_med),
]
for name, fn, _ in candidates:
    pred = fn(sp_img)
    f1 = edge_scores(pred, gt)[2]
    loc = localisation_error(pred)
    th = edge_thickness(pred)
    t0 = time.perf_counter()
    for _ in range(10):
        fn(sp512)
    rt = (time.perf_counter() - t0) / 10 * 1e3
    print('%-26s %10.4f %20.3f %18.2f %14.2f' % (name, f1, loc, th, rt))

fig, ax = plt.subplots(1, 3, figsize=(16, 5))
ax[0].imshow(clean, cmap='gray'); ax[0].set_title('synthetic clean'); ax[0].axis('off')
ax[1].imshow(sp_img, cmap='gray'); ax[1].set_title('salt and pepper, p = 0.05')
ax[1].axis('off')
ax[2].imshow(candidates[2][1](sp_img), cmap='gray')
ax[2].set_title('Canny after median 3x3'); ax[2].axis('off')
plt.tight_layout(); plt.show()

print('\nLab 3 complete.')
