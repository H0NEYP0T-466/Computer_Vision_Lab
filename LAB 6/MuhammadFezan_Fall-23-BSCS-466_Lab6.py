# ============================================================================
# Computer Vision Lab (CSE6508) - Lab Manual 6
# CNN and CNN Architectures (TensorFlow/Keras and PyTorch)
# Name: Muhammad Fezan    Roll No: Fall-23-BSCS-466    Section L
#
# Datasets / weights:
#   CIFAR-10  - keras.datasets.cifar10.load_data() (170 MB on first use)
#   ResNet18 ImageNet weights for Task 4 (~45 MB, torchvision download)
# Data protocol: the last 5,000 training images are the validation set,
# the first 45,000 are the pool for training subsets, the 10,000 test
# images are touched once per final model.
# Every table is printed with pandas; every figure is saved to lab6_figs/.
# ============================================================================
import os, json, time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
from numpy.lib.stride_tricks import sliding_window_view

np.random.seed(42)
torch.manual_seed(42)

os.makedirs('lab6_figs', exist_ok=True)
R = {}                                     # every measured number lands here


def save_fig(fig, name):
    fig.savefig(os.path.join('lab6_figs', name), dpi=110, bbox_inches='tight')
    plt.close(fig)


def show(fig, name):
    save_fig(fig, name)
    plt.show()


# ===== TASK 1 ===== Convolution, Pooling and PyTorch Tensors
# ---------------------------------------------------------------------------
# (a) convolution and max pooling from scratch (no loop over pixels)

def conv2d_np(x, w, b, stride=1, pad=0):
    """x: (N, C, H, W), w: (F, C, kh, kw), b: (F,) -> (N, F, Ho, Wo)."""
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    N, C, H, W = xp.shape
    Fout, C2, kh, kw = w.shape
    win = sliding_window_view(xp, (kh, kw), axis=(2, 3))       # (N,C,H-k+1,W-k+1,kh,kw)
    win = win[:, :, ::stride, ::stride]
    out = np.einsum('nchwij,fcij->nfhw', win, w)
    return out + b[None, :, None, None]


def maxpool2d_np(x, k, s):
    """x: (N, C, H, W) -> (N, C, Ho, Wo)."""
    win = sliding_window_view(x, (k, k), axis=(2, 3))
    win = win[:, :, ::s, ::s]
    return win.max(axis=(-1, -2))


rng = np.random.default_rng(0)
x_np = rng.standard_normal((2, 3, 9, 9))
w_np = rng.standard_normal((4, 3, 3, 3))
b_np = rng.standard_normal((4,))
xt = torch.from_numpy(x_np)
wt = torch.from_numpy(w_np)
bt = torch.from_numpy(b_np)

print('\n--- Task 1(a): from-scratch convolution / pooling ---')
print('%-24s %-10s %s' % ('setting', 'allclose', 'max abs error'))
conv_checks = []
for s, p in [(1, 0), (1, 1), (2, 1), (2, 0)]:
    ref = F.conv2d(xt, wt, bt, stride=s, padding=p).numpy()
    mine = conv2d_np(x_np, w_np, b_np, stride=s, pad=p)
    ok = np.allclose(mine, ref, atol=1e-10)
    conv_checks.append(ok)
    print('%-24s %-10s %.2e   out %s' % ('conv stride=%d pad=%d' % (s, p), ok,
                                         np.abs(mine - ref).max(), mine.shape))
for k, s in [(2, 2), (3, 2)]:
    ref = F.max_pool2d(xt, k, s).numpy()
    mine = maxpool2d_np(x_np, k, s)
    ok = np.allclose(mine, ref, atol=1e-10)
    conv_checks.append(ok)
    print('%-24s %-10s %.2e   out %s' % ('maxpool k=%d s=%d' % (k, s), ok,
                                         np.abs(mine - ref).max(), mine.shape))
print('all from-scratch checks pass :', all(conv_checks))

# the kernel flip: correlation is not convolution
w_asym = rng.standard_normal((4, 3, 3, 3))
a = conv2d_np(x_np, w_asym, b_np, pad=1)
a_flip = conv2d_np(x_np, w_asym[:, :, ::-1, ::-1].copy(), b_np, pad=1)
print('flipping the kernel changes the result : %s  (max abs difference %.4f)'
      % (not np.allclose(a, a_flip), np.abs(a - a_flip).max()))
print('F.conv2d equals conv2d_np with the UNFLIPPED kernel : %s'
      % np.allclose(a, F.conv2d(xt, torch.from_numpy(w_asym), bt, padding=1).numpy(),
                    atol=1e-10))
R['task1a_checks'] = bool(all(conv_checks))


# (b) output shapes, parameters and MACs of a full stack

def conv_out(H, k, s, p):
    return (H + 2 * p - k) // s + 1


def layer_table():
    rows = []
    H, C = 32, 3
    for name, kind, k, cin, cout, s, p in [
            ('conv3x3 3->32', 'conv', 3, 3, 32, 1, 1),
            ('conv3x3 32->32', 'conv', 3, 32, 32, 1, 1),
            ('maxpool 2', 'pool', 2, 32, 32, 2, 0),
            ('conv3x3 32->64', 'conv', 3, 32, 64, 1, 1),
            ('conv3x3 64->64', 'conv', 3, 64, 64, 1, 1),
            ('maxpool 2', 'pool', 2, 64, 64, 2, 0)]:
        Ho = conv_out(H, k, s, p)
        if kind == 'conv':
            params = cout * (cin * k * k + 1)
            macs = cout * cin * k * k * Ho * Ho
            rows.append([name, '%dx%dx%d' % (Ho, Ho, cout), params, macs])
        else:
            rows.append([name, '%dx%dx%d' % (Ho, Ho, cin), 0, 0])
        H, C = Ho, cout
    flat = H * H * C
    rows.append(['flatten', str(flat), 0, 0])
    rows.append(['FC 128', '128', flat * 128 + 128, flat * 128])
    rows.append(['FC 10', '10', 128 * 10 + 10, 128 * 10])
    df = pd.DataFrame(rows, columns=['layer', 'output shape', 'parameters', 'MACs'])
    df['MACs (M)'] = df['MACs'] / 1e6
    return df, flat


tab1, flat_dim = layer_table()
print('\n--- Task 1(b): layer table on a 32x32x3 input ---')
print(tab1.to_string(index=False))
print('total parameters : %d   total MACs : %.2f M'
      % (tab1['parameters'].sum(), tab1['MACs'].sum() / 1e6))
R['task1b_total_params'] = int(tab1['parameters'].sum())
R['task1b_total_macs'] = float(tab1['MACs'].sum())
R['task1b_fc_share'] = float(rows_share := (flat_dim * 128 + 128)
                             / tab1['parameters'].sum())

# verify the same stack with nn.Sequential + forward hooks
seq = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
    nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
    nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(flat_dim, 128), nn.ReLU(), nn.Linear(128, 10))
shapes = []
def hook(module, inp, out):
    shapes.append(tuple(out.shape))
for m in seq:
    if isinstance(m, (nn.Conv2d, nn.MaxPool2d, nn.Linear)):
        m.register_forward_hook(hook)
seq.eval()
with torch.no_grad():
    seq(torch.randn(1, 3, 32, 32))
torch_params = sum(p.numel() for p in seq.parameters())
print('nn.Sequential shapes       :', shapes)
print('nn.Sequential parameters   : %d  (table says %d, match = %s)'
      % (torch_params, tab1['parameters'].sum(),
         torch_params == tab1['parameters'].sum()))
R['task1b_torch_params'] = int(torch_params)


def receptive_field(layers):
    """layers: list of kernel sizes -> receptive field of one output unit."""
    rf = 1
    for k in layers:
        rf += k - 1
    return rf


print('receptive field of three 3x3 layers : %dx%d'
      % (receptive_field([3, 3, 3]), receptive_field([3, 3, 3])))
p3 = 3 * (64 * 9 * 64 + 64)          # three 3x3 layers, 64 channels
p7 = 64 * (64 * 7 * 7 + 1)           # one 7x7 layer, 64 channels
print('parameters, three 3x3 (64ch) : %d    one 7x7 (64ch) : %d   ratio %.2f'
      % (p3, p7, p7 / p3))
bott = 64 * (256 + 1) + 64 * (64 * 9 + 1) + 256 * (64 + 1)
single = 256 * (256 * 9 + 1)
print('ResNet bottleneck (256-64-256) : %d params    one 3x3 256->256 : %d params'
      '   ratio %.2f' % (bott, single, single / bott))
R['task1b_p3'] = p3; R['task1b_p7'] = p7
R['task1b_bottleneck'] = bott; R['task1b_single3x3'] = single


# (c) gradient verification against autograd and three tensor pitfalls

xg = torch.randn(2, 3, 8, 8, dtype=torch.float64, requires_grad=True)
wg = torch.randn(4, 3, 3, 3, dtype=torch.float64, requires_grad=True)
bg = torch.randn(4, dtype=torch.float64, requires_grad=True)
out = F.conv2d(xg, wg, bg, padding=1)
L = 0.5 * (out ** 2).sum()
L.backward()

x64 = xg.detach().numpy(); w64 = wg.detach().numpy(); b64 = bg.detach().numpy()


def loss_np(w_, b_):
    o = conv2d_np(x64, w_, b_, pad=1)
    return 0.5 * (o ** 2).sum()


entries = [(i, j, k, l) for i in range(4) for j in range(3)
           for k in range(3) for l in range(3)]
pick = [entries[i] for i in np.random.default_rng(1).choice(len(entries), 6,
                                                            replace=False)]
errs = []
print('\n--- Task 1(c): gradient check on 6 random weight entries ---')
for e in pick:
    wp, wm = w64.copy(), w64.copy()
    wp[e] += 1e-6; wm[e] -= 1e-6
    num = (loss_np(wp, b64) - loss_np(wm, b64)) / 2e-6
    ana = wg.grad.numpy()[e]
    rel = abs(num - ana) / max(abs(ana), 1e-8)
    errs.append(rel)
    print('w[%s] : analytic %+.8f   numeric %+.8f   rel err %.2e'
          % (str(e), ana, num, rel))
print('maximum relative error %.2e  (requirement 1e-6) : %s'
      % (max(errs), max(errs) < 1e-6))
R['task1c_grad_err'] = float(max(errs))

# analytic dW as a correlation between the padded input and the output error
dout = out.detach().numpy()                                  # dL/dout = out
xp = np.pad(x64, ((0, 0), (0, 0), (1, 1), (1, 1)))
win = sliding_window_view(xp, (3, 3), axis=(2, 3))           # (N,C,H,W,3,3)
dW = np.einsum('nchwij,nfhw->fcij', win, dout)
db = dout.sum(axis=(0, 2, 3))
print('analytic dW vs autograd : allclose = %s  (max abs error %.2e)'
      % (np.allclose(dW, wg.grad.numpy(), rtol=1e-6, atol=1e-9),
         np.abs(dW - wg.grad.numpy()).max()))
R['task1c_dW_err'] = float(np.abs(dW - wg.grad.numpy()).max())

print('\nthree tensor pitfalls, with printed evidence:')
arr = np.ones(3)
t = torch.from_numpy(arr)
t[0] = 5.0
print('(i)   torch.from_numpy shares memory : array[0] = %.1f after t[0] = 5.0' % arr[0])
nhwc = torch.randn(2, 3, 4, 4).permute(0, 2, 3, 1)
try:
    nhwc.view(-1)
except RuntimeError as ex:
    print('(ii)  .view on a permuted tensor raises : RuntimeError: %s' % str(ex)[:70])
print('      .contiguous().view(-1) works    :', nhwc.contiguous().view(-1).shape)
a2 = torch.randn(3, requires_grad=True) * 2
d = a2.detach()
with torch.no_grad():
    n = a2 * 2
print('(iii) detached: requires_grad = %s (original %s), shares storage = %s;'
      ' no_grad result requires_grad = %s'
      % (d.requires_grad, a2.requires_grad,
         d.data_ptr() == a2.data_ptr(), n.requires_grad))


# ===== TASK 2 ===== CNN on CIFAR-10 (Keras)
# ---------------------------------------------------------------------------
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

keras.utils.set_random_seed(42)
tf.config.threading.set_intra_op_parallelism_threads(4)

(x_all, y_all), (x_test, y_test) = keras.datasets.cifar10.load_data()
y_all, y_test = y_all.ravel(), y_test.ravel()
x_all = x_all.astype('float32') / 255.0                    # (50000, 32, 32, 3)
x_test = x_test.astype('float32') / 255.0
names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
         'dog', 'frog', 'horse', 'ship', 'truck']
print('\nCIFAR-10 : train', x_all.shape, ' test', x_test.shape,
      ' classes', len(names))

x_pool, y_pool = x_all[:45000], y_all[:45000]              # pool for subsets
x_val, y_val = x_all[45000:], y_all[45000:]                # last 5,000 = validation
x_sub, y_sub = x_pool[:10000], y_pool[:10000]              # training budget
print('training subset %s   validation %s   test %s'
      % (x_sub.shape, x_val.shape, x_test.shape))

# hand parameter count BEFORE building (pen and paper):
#   conv 3->32   : 32 * (3*3*3 + 1)  =      896
#   conv 32->32  : 32 * (32*3*3 + 1) =    9,248
#   conv 32->64  : 64 * (32*3*3 + 1) =   18,496
#   conv 64->64  : 64 * (64*3*3 + 1) =   36,928
#   flatten      : 64 * 8 * 8 = 4,096
#   FC 128       : 4096 * 128 + 128 = 524,416   <-- dominates, over the 500k budget
#   FC 10        : 128 * 10 + 10 =      1,290
#   total with Flatten + Dense(128) = 591,274  ->  OVER the 500,000 budget
# fix: global average pooling instead of Flatten:
#   GAP -> Dense(128): 64 * 128 + 128 = 8,320 ; total = 75,178 parameters
HAND_FLATTEN = 896 + 9248 + 18496 + 36928 + 4096 * 128 + 128 + 1290
HAND_GAP = 896 + 9248 + 18496 + 36928 + 64 * 128 + 128 + 1290
print('\n--- Task 2(a): parameter budget ---')
print('hand count, Flatten + Dense(128) : %d  (Dense(128) is %.1f%% of it)'
      % (HAND_FLATTEN, 100 * (4096 * 128 + 128) / HAND_FLATTEN))
print('hand count, GAP + Dense(128)     : %d  -> under the 500,000 budget'
      % HAND_GAP)
R['task2a_hand_flatten'] = HAND_FLATTEN
R['task2a_hand_gap'] = HAND_GAP


def build_cnn(conv_block):
    m = keras.Sequential([keras.Input(shape=(32, 32, 3))])
    conv_block(m, 32)
    conv_block(m, 64)
    m.add(layers.GlobalAveragePooling2D())
    m.add(layers.Dense(128, activation='relu'))
    m.add(layers.Dense(10, activation='softmax'))
    m.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
    return m


def conv_block(m, f):
    m.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
    m.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
    m.add(layers.MaxPooling2D(2))


def conv_block_bn(m, f):
    m.add(layers.Conv2D(f, 3, padding='same'))
    m.add(layers.BatchNormalization())
    m.add(layers.Activation('relu'))
    m.add(layers.Conv2D(f, 3, padding='same'))
    m.add(layers.BatchNormalization())
    m.add(layers.Activation('relu'))
    m.add(layers.MaxPooling2D(2))


def conv_block_stride(m, f):
    m.add(layers.Conv2D(f, 3, padding='same', activation='relu'))
    m.add(layers.Conv2D(f, 3, padding='same', activation='relu', strides=2))


EPOCHS, BATCH = 6, 64
histories, trained, fit_times = {}, {}, {}


def fit_variant(name, model):
    t0 = time.perf_counter()
    h = model.fit(x_sub, y_sub, validation_data=(x_val, y_val),
                  epochs=EPOCHS, batch_size=BATCH, verbose=2)
    histories[name] = h.history
    trained[name] = model
    fit_times[name] = time.perf_counter() - t0
    print('%-26s params %7d  train %.4f  val %.4f  (%.0f s)'
          % (name, model.count_params(),
             h.history['accuracy'][-1], h.history['val_accuracy'][-1],
             time.perf_counter() - t0))
    return h


print('\n--- Task 2(a): baseline CNN and MLP baseline ---')
base = build_cnn(conv_block)
print('built CNN parameter count : %d  (hand said %d, match = %s)'
      % (base.count_params(), HAND_GAP, base.count_params() == HAND_GAP))
fit_variant('baseline CNN', base)

# MLP baseline with a similar parameter count (within 10%)
mlp = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.Flatten(),
    layers.Dense(24, activation='relu'),
    layers.Dense(10, activation='softmax')])
mlp.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
            metrics=['accuracy'])
print('MLP parameter count        : %d  (%.1f%% of the CNN budget)'
      % (mlp.count_params(), 100 * mlp.count_params() / HAND_GAP))
fit_variant('MLP baseline', mlp)

print('\n--- Task 2(b): ablation study, identical settings ---')
fit_variant('batch norm', build_cnn(conv_block_bn))
fit_variant('strided convs', build_cnn(conv_block_stride))
# augmentation first, then the CNN body, dropout before the head
aug_drop = keras.Sequential([
    keras.Input(shape=(32, 32, 3)),
    layers.RandomFlip('horizontal'),
    layers.RandomTranslation(0.1, 0.1)])
conv_block(aug_drop, 32)
conv_block(aug_drop, 64)
aug_drop.add(layers.GlobalAveragePooling2D())
aug_drop.add(layers.Dropout(0.3))
aug_drop.add(layers.Dense(128, activation='relu'))
aug_drop.add(layers.Dense(10, activation='softmax'))
aug_drop.compile(optimizer='adam', loss='sparse_categorical_crossentropy',
                 metrics=['accuracy'])
fit_variant('augmentation + dropout', aug_drop)

# parameter counts of the trained variants
param_counts = {nm: trained[nm].count_params() for nm in histories}
abl = pd.DataFrame([{
    'variant': k,
    'parameters': param_counts[k],
    'training accuracy': histories[k]['accuracy'][-1],
    'validation accuracy': histories[k]['val_accuracy'][-1],
    'gap': histories[k]['accuracy'][-1] - histories[k]['val_accuracy'][-1]}
    for k in histories])
print('\nablation table:')
print(abl.to_string(index=False))
R['task2_ablation'] = abl.to_dict('records')

fig, ax = plt.subplots(figsize=(8, 5))
for k in histories:
    ax.plot(histories[k]['val_accuracy'], 'o-', label=k)
ax.set_xlabel('epoch'); ax.set_ylabel('validation accuracy')
ax.set_title('CIFAR-10 ablation: validation accuracy')
ax.legend(fontsize=8)
show(fig, 'task2_ablation.png')

winner_name = abl.loc[abl['validation accuracy'].idxmax(), 'variant']
winner = trained[winner_name]
print('winner on validation accuracy : %s' % winner_name)
test_loss, test_acc = winner.evaluate(x_test, y_test, verbose=0)
print('TEST accuracy (evaluated once) : %.4f   loss %.4f' % (test_acc, test_loss))
R['task2_winner'] = winner_name
R['task2_test_acc'] = float(test_acc)
R['task2_test_loss'] = float(test_loss)

P_test = winner.predict(x_test, batch_size=256, verbose=0)
pred = P_test.argmax(1)
conf = P_test.max(1)
cmat = tf.math.confusion_matrix(y_test, pred).numpy()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmat, cmap='Greens')
for i in range(10):
    for j in range(10):
        ax.text(j, i, cmat[i, j], ha='center', va='center', fontsize=6)
ax.set_xticks(range(10), names, rotation=45, ha='right', fontsize=7)
ax.set_yticks(range(10), names, fontsize=7)
ax.set_title('confusion matrix, %s on CIFAR-10 test' % winner_name)
fig.colorbar(im)
show(fig, 'task2_confusion.png')

per_class = cmat.diagonal() / cmat.sum(1)
off = cmat.copy(); np.fill_diagonal(off, 0)
pairs = []
for _ in range(3):
    i, j = np.unravel_index(np.argmax(off), off.shape)
    pairs.append((names[i], names[j], int(off[i, j])))
    off[i, j] = 0
print('per-class accuracy :', np.round(per_class, 3))
print('three most confused pairs :', pairs)
R['task2_per_class'] = [float(v) for v in per_class]
R['task2_pairs'] = pairs

wrong = np.nonzero(pred != y_test)[0]
sel = wrong[:12]
fig, ax = plt.subplots(2, 6, figsize=(13, 5))
for k, idx in enumerate(sel):
    a = ax[k // 6, k % 6]
    a.imshow(x_test[idx])
    a.set_title('T:%s\nP:%s %.2f' % (names[y_test[idx]], names[pred[idx]],
                                      conf[idx]), fontsize=7)
    a.axis('off')
fig.suptitle('12 misclassified test images (true / predicted / confidence)')
show(fig, 'task2_errors.png')
R['task2_errors'] = [[names[y_test[i]], names[pred[i]], float(conf[i])]
                     for i in sel]


# (c) what the filters and feature maps learn, and the NumPy conv check

print('\n--- Task 2(c): filters, feature maps, dead filters ---')
conv1 = base.layers[0]                                     # Conv2D(3 -> 32)
conv3 = base.layers[3]                                     # Conv2D(32 -> 64)
W1, b1 = conv1.get_weights()                               # (3,3,3,32)

fig, axes = plt.subplots(4, 8, figsize=(12, 7))
for i in range(32):
    fimg = W1[:, :, :, i]
    fimg = (fimg - fimg.min()) / (np.ptp(fimg) + 1e-8)       # normalise to [0,1]
    axes[i // 8, i % 8].imshow(fimg)
    axes[i // 8, i % 8].axis('off')
    axes[i // 8, i % 8].set_title(str(i), fontsize=7)
fig.suptitle('the 32 first-layer filters as RGB images (normalised to [0, 1])')
show(fig, 'task2_filters.png')

one = x_test[7:8]                                          # one test image
feat1 = keras.Model(base.inputs, conv1.output).predict(one, verbose=0)
feat3 = keras.Model(base.inputs, conv3.output).predict(one, verbose=0)
fig, axes = plt.subplots(2, 16, figsize=(16, 3))
for i in range(16):
    axes[0, i].imshow(feat1[0, :, :, i], cmap='viridis')
    axes[0, i].axis('off'); axes[0, i].set_title(str(i), fontsize=6)
    axes[1, i].imshow(feat3[0, :, :, i], cmap='viridis')
    axes[1, i].axis('off')
axes[0, 0].set_ylabel('after conv 1', fontsize=8)
axes[1, 0].set_ylabel('after conv 3', fontsize=8)
fig.suptitle('first 16 feature maps of one test image')
show(fig, 'task2_featuremaps.png')

# dead filters: zero activation for every validation image (batched scan)
act_max = np.zeros(32)
for s in range(0, len(x_val), 500):
    act = keras.Model(base.inputs, conv1.output).predict(x_val[s:s + 500],
                                                         verbose=0)
    act_max = np.maximum(act_max, act.max(axis=(0, 1, 2)))
dead = int((act_max == 0).sum())
print('dead first-layer filters (zero for all %d validation images) : %d of 32'
      % (len(x_val), dead))
R['task2_dead_filters'] = dead

# re-implement the first convolution with Task 1 conv2d_np
W1_t = np.transpose(W1, (3, 2, 0, 1))                      # (kh,kw,Cin,Cout)->(F,C,kh,kw)
xb = np.transpose(one, (0, 3, 1, 2))                       # NHWC -> NCHW
mine = np.maximum(conv2d_np(xb, W1_t, b1, pad=1), 0)       # the layer applies ReLU
mine = np.transpose(mine, (0, 2, 3, 1))                    # NCHW back to NHWC
ref = np.asarray(conv1(one))
print('NumPy conv2d_np vs the Keras Conv2D layer : max abs difference %.2e '
      '(requirement 1e-4) : %s'
      % (np.abs(mine - ref).max(), np.abs(mine - ref).max() < 1e-4))
R['task2_conv_check'] = float(np.abs(mine - ref).max())


# ===== TASK 3 ===== CNN Architectures and nn.Module
# ---------------------------------------------------------------------------
zoo = {
    'alexnet':     tvm.alexnet(weights=None),
    'vgg16':       tvm.vgg16(weights=None),
    'googlenet':   tvm.googlenet(weights=None, aux_logits=False,
                                 init_weights=True),
    'resnet18':    tvm.resnet18(weights=None),
    'resnet50':    tvm.resnet50(weights=None),
    'densenet121': tvm.densenet121(weights=None),
}
torch.manual_seed(42)


def count_macs(model, size=224):
    """MACs of conv and linear layers, counted by forward hooks."""
    stats = {'macs': 0, 'conv': 0, 'linear': 0}

    def hook(module, inp, out):
        if isinstance(module, nn.Conv2d):
            stats['conv'] += 1
            kh, kw = module.kernel_size
            cin = module.in_channels
            stats['macs'] += out.numel() * cin * kh * kw
        elif isinstance(module, nn.Linear):
            stats['linear'] += 1
            stats['macs'] += out.numel() * module.in_features

    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, size, size))
    for h in hooks:
        h.remove()
    return stats


rows = []
print('\n--- Task 3(a): architecture audit (224 x 224 input, CPU) ---')
for name, m in zoo.items():
    st = count_macs(m)
    params = sum(p.numel() for p in m.parameters())
    lin_params = sum(p.numel() for n_, p in m.named_parameters()
                     if isinstance(dict(m.named_modules()).get(n_.rsplit('.', 1)[0]),
                                  nn.Linear))
    m.eval()
    with torch.no_grad():                                  # 2 warm-up + 10 timed
        for _ in range(2):
            m(torch.randn(1, 3, 224, 224))
        t0 = time.perf_counter()
        for _ in range(10):
            m(torch.randn(1, 3, 224, 224))
        lat = (time.perf_counter() - t0) / 10 * 1e3
    rows.append([name, params / 1e6, params * 4 / 1e6, st['conv'], st['linear'],
                 st['macs'] / 1e9, 100 * lin_params / params, lat])
audit = pd.DataFrame(rows, columns=['model', 'params (M)', 'size (MB)', 'conv layers',
                                    'linear layers', 'MACs (G)', 'linear params %',
                                    'latency (ms)'])
print(audit.round(3).to_string(index=False))
audit['meets 30M'] = audit['params (M)'] <= 30
audit['meets 3G'] = audit['MACs (G)'] <= 3
print(audit[['model', 'params (M)', 'MACs (G)', 'meets 30M', 'meets 3G']]
      .to_string(index=False))
R['task3_audit'] = audit.round(4).to_dict('records')

# AlexNet first convolution, MACs by hand: 64 filters, 11x11, stride 4, pad 2
h_out = (224 + 2 * 2 - 11) // 4 + 1
hand_macs = 64 * 3 * 11 * 11 * h_out * h_out
print('AlexNet first conv by hand : out %dx%dx%d, MACs = 64 * 3 * 11 * 11 * %d * %d '
      '= %d (%.4f G)' % (h_out, h_out, 64, h_out, h_out, hand_macs, hand_macs / 1e9))
R['task3_alexnet_hand_macs'] = int(hand_macs)

fig, ax = plt.subplots(figsize=(8, 5))
for _, r in audit.iterrows():
    ok = r['params (M)'] <= 30 and r['MACs (G)'] <= 3
    ax.scatter(r['MACs (G)'], r['params (M)'], s=90,
               c='#006400' if ok else '#b71c1c')
    ax.annotate(r['model'], (r['MACs (G)'], r['params (M)']),
                textcoords='offset points', xytext=(6, 4), fontsize=8)
ax.axvline(3, ls='--', c='gray'); ax.axhline(30, ls='--', c='gray')
ax.set_xlabel('MACs (G)'); ax.set_ylabel('parameters (M)')
ax.set_title('architecture audit: green meets both limits (30 M, 3 GMACs)')
show(fig, 'task3_audit.png')


# (b) residual block and the paper Inception module

class BasicBlock(nn.Module):
    def __init__(self, in_c, out_c, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.downsample = None
        if stride != 1 or in_c != out_c:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_c, out_c, 1, stride, bias=False),
                nn.BatchNorm2d(out_c))

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


print('\n--- Task 3(b): BasicBlock against torchvision resnet18 ---')
r18 = tvm.resnet18(weights=None)
block_errs = []
for tv_name, in_c, out_c, stride in [('layer1.0', 64, 64, 1),
                                     ('layer2.0', 64, 128, 2)]:
    mine = BasicBlock(in_c, out_c, stride)
    tv = dict(r18.named_modules())[tv_name]
    mine.load_state_dict(tv.state_dict())                  # same attribute names
    mine.eval(); tv.eval()
    xx = torch.randn(2, in_c, 32 // stride, 32 // stride)
    with torch.no_grad():
        d = (mine(xx) - tv(xx)).abs().max().item()
    block_errs.append(d)
    print('%-10s (%d->%d, stride %d) : max abs difference %.2e'
          % (tv_name, in_c, out_c, stride, d))
R['task3_block_err'] = float(max(block_errs))


class Inception(nn.Module):
    """the paper version: four branches, convolutions with bias, no batch norm"""
    def __init__(self, in_c, p1, p2, p3, p4, p5, p6):
        super().__init__()
        self.b1 = nn.Conv2d(in_c, p1, 1)
        self.b2 = nn.Sequential(nn.Conv2d(in_c, p2, 1), nn.Conv2d(p2, p3, 3, padding=1))
        self.b3 = nn.Sequential(nn.Conv2d(in_c, p4, 1), nn.Conv2d(p4, p5, 5, padding=2))
        self.b4 = nn.Sequential(nn.MaxPool2d(3, 1, 1), nn.Conv2d(in_c, p6, 1))

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


# inception3a configuration: 192 in, 64, 96, 128, 16, 32, 32
inc = Inception(192, 64, 96, 128, 16, 32, 32)
with torch.no_grad():
    out_shape = tuple(inc(torch.randn(1, 192, 28, 28)).shape)
hand_params = (64 * (192 + 1) + 96 * (192 + 1) + 128 * (96 * 9 + 1)
               + 16 * (192 + 1) + 32 * (16 * 25 + 1) + 32 * (192 + 1))
print('inception3a (192 -> 64, 96, 128, 16, 32, 32) : output %s '
      '(%d channels)' % (str(out_shape), out_shape[1]))
print('parameters by hand : %d    by code : %d    match = %s'
      % (hand_params, sum(p.numel() for p in inc.parameters()),
         hand_params == sum(p.numel() for p in inc.parameters())))
R['task3_inception_channels'] = int(out_shape[1])
R['task3_inception_hand_params'] = int(hand_params)
R['task3_inception_code_params'] = int(sum(p.numel() for p in inc.parameters()))

goog = tvm.googlenet(weights=None, aux_logits=False, init_weights=True)
_mods = dict(goog.named_modules())
tv_inc3a = _mods.get('inception3a') or _mods.get('b1') or \
    [m for n_, m in _mods.items() if type(m).__name__ == 'Inception'][0]
tv_params = sum(p.numel() for p in tv_inc3a.parameters())
print('torchvision inception3a : parameters %d (difference %+d)'
      % (tv_params, tv_params - hand_params))
print('torchvision inception3a branches:')
for n_, mod in tv_inc3a.named_children():
    print('   %-8s %s' % (n_, mod))
R['task3_tv_inception_params'] = int(tv_params)


# (c) DenseBlock against torchvision, and plain vs residual gradient flow

class DenseLayer(nn.Module):
    def __init__(self, c_in, growth):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(c_in)
        self.conv1 = nn.Conv2d(c_in, 4 * growth, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth)
        self.conv2 = nn.Conv2d(4 * growth, growth, 3, padding=1, bias=False)

    def forward(self, x):
        out = torch.relu(self.bn1(x))
        out = self.conv1(out)
        out = self.conv2(torch.relu(self.bn2(out)))
        return torch.cat([x, out], 1)


class DenseBlock(nn.Module):
    def __init__(self, n_layers, c0, growth):
        super().__init__()
        self.layers = nn.ModuleList(
            [DenseLayer(c0 + i * growth, growth) for i in range(n_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


print('\n--- Task 3(c): DenseBlock and plain vs residual ---')
db = DenseBlock(6, 64, 32)
with torch.no_grad():
    db_out = tuple(db(torch.randn(2, 64, 16, 16)).shape)
tv_db = tvm.densenet121(weights=None).features.denseblock1
print('DenseBlock(6, 64, 32) output : %s  (%d channels, predicted %d)'
      % (str(db_out), db_out[1], 64 + 6 * 32))
print('my parameters %d    densenet121 denseblock1 parameters %d    match = %s'
      % (sum(p.numel() for p in db.parameters()),
         sum(p.numel() for p in tv_db.parameters()),
         sum(p.numel() for p in db.parameters())
         == sum(p.numel() for p in tv_db.parameters())))
R['task3_dense_channels'] = int(db_out[1])
R['task3_dense_params'] = int(sum(p.numel() for p in db.parameters()))
R['task3_dense_tv_params'] = int(sum(p.numel() for p in tv_db.parameters()))


def conv_stack(residual, n=32, c=16):
    """n convolutions of c channels, ReLU, He init, no batch norm."""
    mods = []
    for i in range(n):
        conv = nn.Conv2d(3 if i == 0 else c, c, 3, padding=1)
        nn.init.kaiming_normal_(conv.weight, mode='fan_out',
                                nonlinearity='relu')
        mods.append(conv)
    return mods, residual


class PlainNet(nn.Module):
    def __init__(self, n=32, c=16):
        super().__init__()
        self.convs = nn.ModuleList(conv_stack(False, n, c)[0])
        self.relu = nn.ReLU()

    def forward(self, x):
        for i, conv in enumerate(self.convs):
            x = self.relu(conv(x))
        return x


class ResNet32(nn.Module):
    def __init__(self, n=32, c=16):
        super().__init__()
        self.convs = nn.ModuleList(conv_stack(True, n, c)[0])
        self.relu = nn.ReLU()
        self.proj = nn.Conv2d(3, c, 1, bias=False)     # first block only

    def forward(self, x):
        for i in range(0, len(self.convs), 2):
            identity = x if i > 0 else self.proj(x)
            out = self.relu(self.convs[i](x))
            out = self.convs[i + 1](out)
            x = out + identity                         # y = F(x) + x
        return x


torch.manual_seed(42)
xb = torch.from_numpy(x_sub[:32]).permute(0, 3, 1, 2)      # one CIFAR-10 batch
grad_ratio = {}
for name, net in [('plain', PlainNet()), ('residual', ResNet32())]:
    net.train()
    out = net(xb)
    loss = out.pow(2).mean()
    loss.backward()
    g_first = net.convs[0].weight.grad.norm().item()
    g_last = net.convs[-1].weight.grad.norm().item()
    grad_ratio[name] = g_first / g_last
    R.setdefault('task3_out_rms', {})[name] = float(out.detach().pow(2).mean().sqrt())
    print('%-9s network : grad norm first conv %.4f   last conv %.4f   '
          'first/last ratio %.4f   output rms %.3f'
          % (name, g_first, g_last, g_first / g_last,
             out.pow(2).mean().sqrt()))
R['task3_grad_ratio'] = grad_ratio


# ===== TASK 4 ===== Transfer Learning and Fine-Tuning
# ---------------------------------------------------------------------------
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def prep(x_uint8_nhwc, size=64, normalise=True):
    x = torch.from_numpy(x_uint8_nhwc).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=size, mode='bilinear', align_corners=False)
    if normalise:
        x = (x - mean) / std
    return x


# 2,500 balanced training images (250 per class) + first 2,000 validation images
sel = np.concatenate([np.nonzero(y_pool == c)[0][:250] for c in range(10)])
x_tl, y_tl = x_pool[sel] * 255.0, y_pool[sel]              # back to uint8 range
x_vl, y_vl = x_all[45000:47000] * 255.0, y_all[45000:47000]
print('\n--- Task 4: transfer learning setup ---')
print('balanced training images %s   validation images %s'
      % (x_tl.shape, x_vl.shape))

weights = tvm.ResNet18_Weights.IMAGENET1K_V1


def extract_features(model, x_uint8, batch=250, normalise=True):
    """512-d features with the backbone frozen in eval mode."""
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(x_uint8), batch):
            outs.append(model(prep(x_uint8[s:s + batch], normalise=normalise))
                        .numpy())
    return np.concatenate(outs)


feat_model = tvm.resnet18(weights=weights)
for p in feat_model.parameters():
    p.requires_grad = False
feat_model.fc = nn.Identity()
feat_model.eval()
F_tr = extract_features(feat_model, x_tl)
F_va = extract_features(feat_model, x_vl)
print('cached features : train %s   validation %s' % (F_tr.shape, F_va.shape))

# linear head on the cached features
head = nn.Linear(512, 10)
opt_h = torch.optim.Adam(head.parameters(), lr=1e-3)
Ftr_t, Fva_t = torch.from_numpy(F_tr), torch.from_numpy(F_va)
ytr_t, yva_t = torch.from_numpy(y_tl), torch.from_numpy(y_vl)
head_hist = []
for ep in range(15):
    perm = torch.randperm(len(Ftr_t))
    for s in range(0, len(Ftr_t), 128):
        idx = perm[s:s + 128]
        opt_h.zero_grad()
        F.cross_entropy(head(Ftr_t[idx]), ytr_t[idx]).backward()
        opt_h.step()
    with torch.no_grad():
        va = (head(Fva_t).argmax(1) == yva_t).float().mean().item()
    head_hist.append(va)
print('linear head on cached features : validation accuracy %.4f '
      '(last epoch of 15)' % head_hist[-1])
R['task4_feat_val'] = float(head_hist[-1])

# pitfall (i): extract with model.train() - the BN running statistics move
fm = tvm.resnet18(weights=weights)
for p in fm.parameters():
    p.requires_grad = False
fm.fc = nn.Identity()
bn_before = fm.bn1.running_mean.clone()
fm.train()                                                # WRONG for extraction
with torch.no_grad():
    for s in range(0, 500, 250):
        fm(prep(x_tl[s:s + 250]))
bn_after = fm.bn1.running_mean.clone()
F_bad = []
with torch.no_grad():
    fm.eval()
    for s in range(0, len(x_tl), 250):
        F_bad.append(fm(prep(x_tl[s:s + 250])).numpy())
F_bad = np.concatenate(F_bad)
head_bad = nn.Linear(512, 10)
opt_b = torch.optim.Adam(head_bad.parameters(), lr=1e-3)
Fb_t = torch.from_numpy(F_bad)
for ep in range(15):
    perm = torch.randperm(len(Fb_t))
    for s in range(0, len(Fb_t), 128):
        idx = perm[s:s + 128]
        opt_b.zero_grad()
        F.cross_entropy(head_bad(Fb_t[idx]), ytr_t[idx]).backward()
        opt_b.step()
with torch.no_grad():
    va_bad = (head_bad(Fva_t).argmax(1) == yva_t).float().mean().item()
print('pitfall (i) train-mode extraction : bn1.running_mean moved by %.4f '
      '(norm) -> validation accuracy %.4f'
      % ((bn_after - bn_before).norm().item(), va_bad))
R['task4_bn_shift'] = float((bn_after - bn_before).norm().item())
R['task4_bn_val'] = float(va_bad)

# pitfall (ii): skip the ImageNet normalisation
F_raw = extract_features(feat_model, x_tl, normalise=False)
head_raw = nn.Linear(512, 10)
opt_r = torch.optim.Adam(head_raw.parameters(), lr=1e-3)
Fr_t = torch.from_numpy(F_raw)
for ep in range(15):
    perm = torch.randperm(len(Fr_t))
    for s in range(0, len(Fr_t), 128):
        idx = perm[s:s + 128]
        opt_r.zero_grad()
        F.cross_entropy(head_raw(Fr_t[idx]), ytr_t[idx]).backward()
        opt_r.step()
with torch.no_grad():
    va_raw = (head_raw(Fva_t).argmax(1) == yva_t).float().mean().item()
print('pitfall (ii) no ImageNet normalisation : validation accuracy %.4f '
      '(drop %.4f)' % (va_raw, head_hist[-1] - va_raw))
R['task4_nonorm_val'] = float(va_raw)
R['task4_nonorm_drop'] = float(head_hist[-1] - va_raw)

pitfalls = pd.DataFrame([
    ['eval mode + ImageNet normalisation (correct)', head_hist[-1]],
    ['train mode extraction (BN statistics move)', va_bad],
    ['no ImageNet normalisation', va_raw]],
    columns=['feature extraction', 'validation accuracy'])
print(pitfalls.to_string(index=False))
R['task4_pitfalls'] = pitfalls.to_dict('records')


# (b) four training strategies under the same budget (3 epochs each)

def eval_acc(model, X_u8, y_np, batch=250):
    model.eval()
    correct, tot = 0, 0
    with torch.no_grad():
        for s in range(0, len(X_u8), batch):
            out = model(prep(X_u8[s:s + batch]))
            correct += (out.argmax(1).numpy() == y_np[s:s + batch]).sum()
            tot += len(y_np) - s if s + batch > len(X_u8) else batch
    return correct / tot


def train_images(model, epochs, groups, frozen, X_u8, y_np, lr_note):
    model.train()
    for m in frozen:
        m.eval()                                            # frozen BN stays in eval
    opt = torch.optim.Adam(groups)
    hist = []
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
        for m in frozen:
            m.eval()
        perm = np.random.permutation(len(X_u8))
        for s in range(0, len(X_u8), 64):
            idx = perm[s:s + 64]
            opt.zero_grad()
            F.cross_entropy(model(prep(X_u8[idx])),
                            torch.from_numpy(y_np[idx])).backward()
            opt.step()
        dt = time.perf_counter() - t0
        va = eval_acc(model, x_vl, y_vl)
        hist.append((va, dt))
        print('   %-26s epoch %d : val %.4f  (%.0f s)' % (lr_note, ep + 1, va, dt))
    return hist


x_va_u8 = x_vl
strategies = {}

print('\n--- Task 4(b): four strategies, 3 epochs each ---')


def resnet18_cifar(pretrained):
    """ResNet18 with a fresh 10-class head (the ImageNet head has 1000)."""
    m = tvm.resnet18(weights=weights if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, 10)
    return m


# (1) from scratch
m_scratch = resnet18_cifar(pretrained=False)
strategies['(1) from scratch'] = dict(
    model=m_scratch,
    hist=train_images(m_scratch, 3, m_scratch.parameters(), (), x_tl, y_tl,
                      'from scratch, Adam 1e-3'))

# (2) head only, on the cached features from (a)
head2 = nn.Linear(512, 10)
opt2 = torch.optim.Adam(head2.parameters(), lr=1e-3)
hist2 = []
for ep in range(3):
    t0 = time.perf_counter()
    perm = torch.randperm(len(Ftr_t))
    for s in range(0, len(Ftr_t), 128):
        idx = perm[s:s + 128]
        opt2.zero_grad()
        F.cross_entropy(head2(Ftr_t[idx]), ytr_t[idx]).backward()
        opt2.step()
    with torch.no_grad():
        va = (head2(Fva_t).argmax(1) == yva_t).float().mean().item()
    dt = time.perf_counter() - t0
    hist2.append((va, dt))
    print('   %-26s epoch %d : val %.4f  (%.1f s)' % ('head only (cached)', ep + 1,
                                                      va, dt))
strategies['(2) head only'] = dict(model=None, hist=hist2, head=head2)

# (3) layer4 + head, discriminative learning rates, frozen BN in eval
m_l4 = resnet18_cifar(pretrained=True)
for n_, p in m_l4.named_parameters():
    p.requires_grad = n_.startswith('layer4') or n_.startswith('fc')
frozen_l4 = [m for n_, m in m_l4.named_modules()
             if n_ and not (n_.startswith('layer4') or n_.startswith('fc'))]
groups_l4 = [{'params': m_l4.layer4.parameters(), 'lr': 1e-4},
             {'params': m_l4.fc.parameters(), 'lr': 1e-3}]
strategies['(3) layer4 + head'] = dict(
    model=m_l4,
    hist=train_images(m_l4, 3, groups_l4, frozen_l4, x_tl, y_tl,
                      'layer4 1e-4 / head 1e-3'))

# (4) all layers, small learning rate
m_all = resnet18_cifar(pretrained=True)
strategies['(4) all layers, lr 1e-4'] = dict(
    model=m_all,
    hist=train_images(m_all, 3, m_all.parameters(), (), x_tl, y_tl,
                      'all layers, Adam 1e-4'))

rows = []
for name, d in strategies.items():
    model = d['model']
    trainable = (sum(p.numel() for p in model.parameters() if p.requires_grad)
                 if model is not None else 512 * 10 + 10)
    rows.append([name, trainable,
                 [round(h[0], 4) for h in d['hist']],
                 round(np.mean([h[1] for h in d['hist']]), 1)])
strat_tab = pd.DataFrame(rows, columns=['strategy', 'trainable parameters',
                                        'validation accuracy per epoch',
                                        'mean time per epoch (s)'])
print('\nfour strategies:')
print(strat_tab.to_string(index=False))
R['task4_strategies'] = strat_tab.to_dict('records')

fig, ax = plt.subplots(figsize=(8, 5))
for name, d in strategies.items():
    ax.plot([h[0] for h in d['hist']], 'o-', label=name)
ax.set_xlabel('epoch'); ax.set_ylabel('validation accuracy')
ax.set_title('transfer learning: four strategies, 3 epochs')
ax.legend(fontsize=8)
show(fig, 'task4_strategies.png')

best_strat = max(strategies, key=lambda n: strategies[n]['hist'][-1][0])
print('best strategy on validation accuracy : %s' % best_strat)
R['task4_best_strategy'] = best_strat


# (c) evaluate the winner once on the 10,000 test images

best_model = strategies[best_strat]['model']
if best_model is None:
    # head-only winner: score the cached test features with the linear head
    F_te = []
    with torch.no_grad():
        for s in range(0, 10000, 250):
            F_te.append(feat_model(prep(x_test[s:s + 250] * 255.0)).numpy())
    F_te = np.concatenate(F_te)
    preds = []
    with torch.no_grad():
        for s in range(0, 10000, 250):
            preds.append(strategies[best_strat]['head'](
                torch.from_numpy(F_te[s:s + 250])).argmax(1).numpy())
else:
    preds = []
    with torch.no_grad():
        for s in range(0, 10000, 250):
            out = best_model(prep(x_test[s:s + 250] * 255.0))
            preds.append(out.argmax(1).numpy())
pred_tl = np.concatenate(preds)
tl_acc = float((pred_tl == y_test).mean())
print('TEST accuracy of %s on 10,000 images : %.4f' % (best_strat, tl_acc))
R['task4_test_acc'] = tl_acc

cmat_tl = tf.math.confusion_matrix(y_test, pred_tl).numpy()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cmat_tl, cmap='Greens')
for i in range(10):
    for j in range(10):
        ax.text(j, i, cmat_tl[i, j], ha='center', va='center', fontsize=6)
ax.set_xticks(range(10), names, rotation=45, ha='right', fontsize=7)
ax.set_yticks(range(10), names, fontsize=7)
ax.set_title('confusion matrix, %s on CIFAR-10 test' % best_strat)
fig.colorbar(im)
show(fig, 'task4_confusion.png')

off = cmat_tl.copy(); np.fill_diagonal(off, 0)
tl_pairs = []
for _ in range(3):
    i, j = np.unravel_index(np.argmax(off), off.shape)
    tl_pairs.append([names[i], names[j], int(off[i, j])])
    off[i, j] = 0
print('three most confused pairs (transfer learning) :', tl_pairs)
print('three most confused pairs (Task 2 Keras CNN)  :', R['task2_pairs'])
R['task4_pairs'] = tl_pairs

final = pd.DataFrame([
    ['Task 2 Keras CNN (%s)' % winner_name, 10000,
     int(winner.count_params()), round(fit_times[winner_name], 1),
     R['task2_test_acc']],
    ['Task 4 transfer learning (%s)' % best_strat, 2500,
     int(sum(p.numel() for p in best_model.parameters() if p.requires_grad))
     if best_model is not None else 512 * 10 + 10,
     round(np.mean([h[1] for h in strategies[best_strat]['hist']]) * 3, 1),
     tl_acc]],
    columns=['model', 'labelled images used', 'trainable parameters',
             'training time (s)', 'test accuracy'])
print('\nfinal comparison:')
print(final.to_string(index=False))
R['task4_final'] = final.to_dict('records')

with open('lab6_results.json', 'w') as fh:
    json.dump(R, fh, indent=1, default=str)
print('\nall measured numbers written to lab6_results.json')
print('Lab 6 complete.')
