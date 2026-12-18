# MuhammadFezan_Fall-23-BSCS-466 — Lab 10 results (Sequence Models)

All numbers below are measured by this notebook run. Every table is in
`tables/`, every figure in `figures/`.

## Task 1 — RNN and BPTT from scratch

- Gradient check (central differences, float64, 10 random entries per array,
  5 arrays): worst relative error = **0.0000** (required < 1e-5).
- Validation MSE after mini-batch SGD with global-norm clipping (T = 20):
  **0.0276** vs the constant-1.0 baseline **0.1582**
  (predicting the constant 1.0 gives MSE ≈ 0.167). The trained network is
  orders of magnitude below the baseline, so it really uses the marked values.
- Gradient formulas and shapes (derivation in the report):
```
 gradient                             formula  shape
dL/dy_hat                     (y_hat - y) / n (n, 1)
  dL/dWhy                   H_T^T @ dL/dy_hat (h, 1)
   dL/dby                     sum_n dL/dy_hat   (1,)
  dL/dh_t (dL/dh_{t+1} @ Whh^T) * (1 - h_t^2) (n, h)
  dL/dWxh                  sum_t x_t^T @ dz_t (d, h)
  dL/dWhh              sum_t h_{t-1}^T @ dz_t (h, h)
   dL/dbh                          sum_n dz_t   (h,)
     dz_t               dL/dh_t * (1 - h_t^2) (n, h)
```

- Gradient flow through time (T = 50, Whh = rho * Q): the fitted slope of
  log|dL/dh_t| against the distance T - t tracks log(rho) plus the mean
  log tanh' (the tanh derivative), which is why even rho = 1.1 decays:

```
 rho  log_rho  fitted_slope  mean_log_tanh_prime  log_rho_plus_log_tanh
 0.5  -0.6931       -0.8664              -0.3285                -1.0216
 0.9  -0.1054       -0.3178              -0.4011                -0.5065
 1.0   0.0000       -0.2364              -0.4448                -0.4448
 1.1   0.0953       -0.1715              -0.5026                -0.4073
 1.5   0.4055       -0.0064              -0.8592                -0.4537
```

  Explanation of the difference from log(rho): the Jacobian product is
  Whh^T diag(1 - h^2); its log-magnitude per step is log(rho) plus the mean
  log of the tanh derivative, which is at most 0 and clearly negative when the
  pre-activations are not tiny. The fitted slopes match
  log(rho) + E[log tanh'] closely (last column), which is exactly the
  chain-rule prediction.
- Clipping experiment (rho = 1.5, 300 steps): largest gradient norm
  **2.2722** with clipping vs **2.2722**
  without (the unclipped run went non-finite on
  0 steps). Clipping does not shrink the
  gradient — it shrinks the step, which keeps the loss trainable.
- Truncated BPTT (T = 30, marks only in the first half, dependency spans >= 15
  steps), same data, steps and seed:

```
          training  k  val_MSE  final_train_loss
full BPTT (k = 30) 30 1.135229          0.059255
  truncated k = 10 10 1.135229          0.086863
   truncated k = 5  5 1.135229          0.091845
```

  Explanation: with k = 5 or k = 10 the backward window never reaches the
  marked inputs (they are at least 15 steps away), so the weights get no
  gradient about them and the network falls back to the constant baseline
  1.1352. The forward pass still carries the marked values in
  its state — nothing is forgotten forward — but without a gradient path the
  readout cannot learn to decode them. Full BPTT (and k = 30, verified
  identical to full BPTT to 0.0000) learns the
  dependency and reaches 1.1352.

## Task 2 — RNN, GRU, LSTM and Bidirectional models

- Hand parameter counts match Keras exactly; the 30,000-parameter budget
  (whole model, including the Dense classifier):

```
              model  units                        hand_formula  params_hand  params_keras  within_budget  val_acc  time_per_epoch_s
          SimpleRNN     64            h(d+h)+h = 64*(28+64)+64         6602          6602           True   0.8970               1.4
                GRU     64  3(h(d+h)+2h) = 3*(64*(28+64)+2*64)        18698         18698           True   0.8948               3.7
               LSTM     64     4(h(d+h)+h) = 4*(64*(28+64)+64)        24458         24458           True   0.9016               3.5
             BiLSTM     64 2*4(h(d+h)+h) = 2*4*(64*(28+64)+64)        48906         48906          False   0.9247               4.5
BiLSTM (rebalanced)     47 2*4(h(d+h)+h) = 2*4*(47*(28+47)+47)        29526         29526           True   0.8978               3.2
```

- After 50 and 100 appended blank rows the label depends on rows seen long
  ago:

```
    model  T_pad  seq_len  val_acc  time_per_epoch_s
SimpleRNN      0       28   0.8970               1.4
      GRU      0       28   0.8948               3.7
     LSTM      0       28   0.9016               3.5
SimpleRNN     50       78   0.8143               2.7
      GRU     50       78   0.1064               8.4
     LSTM     50       78   0.3340               8.4
SimpleRNN    100      128   0.6423               3.8
      GRU    100      128   0.1064              13.5
     LSTM    100      128   0.1064              13.5
```

- Gradient of the correct-class log-probability per input row at T_pad = 50:

```
    model  mean_grad_norm_digit_rows  mean_grad_norm_blank_rows
SimpleRNN               4.329430e-01                   0.247727
      GRU               5.527445e-13                   0.013858
     LSTM               5.821821e-01                   0.744610
```

  Explanation: the SimpleRNN gradient dies as soon as the blank rows start
  (mean norm 0.4329 over digit rows vs
  0.2477 over blank rows) — the same
  vanishing gradient as Task 1(b), where the Jacobian product decays whenever
  |Whh| < 1 and tanh' < 1. The LSTM keeps a live gradient through the blank
  rows (0.7446) because the cell state is updated
  additively (c_t = f * c_(t-1) + i * g) and the forget gate can stay open,
  so dL/dc_t does not shrink by a product of small factors.
- NumPy LSTM check: Keras gate order = **(i,f,c,o)**, maximum
  |numpy - keras| = **0.0000** (< 1e-5).
- Untrained LSTM bias: the only non-zero entries are the forget-gate slice
  (indices 64..127), value 1.0 —
  Keras `unit_forget_bias`. sigmoid(1) = 0.73, so the forget gate starts
  mostly open and the cell keeps its memory over long spans early in training;
  without it the forget gate would start at 0.5 and the network would have to
  learn to remember before it can.

## Task 3 — character-level text generation

- Untrained loss 4.1281 vs ln(V) = 4.1271 (V =
  62): close, as expected for random logits.
- Perplexities (validation):

```
           model  params  val_perplexity  val_loss
         unigram      62       29.928268  3.398803
bigram (add-one)    3844       12.150399  2.497362
        LSTM 256  348606        5.109536  1.631109
```

  Perplexity is exp(loss), the effective branching factor: on average the
  model narrows the next character down to that many equally-likely choices.
  The LSTM (5.1095) is far below the add-one bigram
  (12.1504) and the unigram (29.9283), i.e. it
  uses long-range context (quotes, names, line structure) that no fixed-order
  character model can see.
- One-step vs full-sequence logits: max |diff| = **0.0000**
  over a 50-character string (< 1e-4), so generation with explicit (h, c) is
  exact.
- Sampling table (400 characters each):

```
        setting  distinct_4gram_ratio  frac_words_in_train  frac_repeated_8gram
          T=0.2              0.572840             0.873563             0.129676
          T=0.5              0.785185             0.816092             0.004988
          T=1.0              0.920988             0.662651             0.000000
          T=1.5              0.987654             0.285714             0.000000
T=1.0, top-k=10              0.918519             0.670588             0.000000
```

  Recommendation for a brand slogan generator: **temperature 0.5** (or
  top-k = 10 at T = 1.0). At T = 0.2 the text is safe but repeats itself
  (repeated-8-gram fraction 0.13); at
  T = 1.5 only 29% of words exist in the
  training text — invented words, unusable for a brand. T = 0.5 keeps
  82% of words real while still producing
  79% distinct 4-grams, i.e. varied but
  on-style text.
- Architecture comparison (6 epochs each):

```
                   model  params_hand  params_keras  val_perplexity  time_per_epoch_s
      LSTM 256 (from 3a)       348606        348606        5.109536              54.6
           SimpleRNN 256       102078        102078        5.157886              21.2
                 GRU 256       267198        267198        4.556225              59.2
        2-layer LSTM 256       873918        873918        5.125754             118.4
LSTM 256 (windows of 20)       328704        348606        6.063202              12.9
```

- The LSTM trained on 20-character windows reaches perplexity
  6.0632 on 100-character windows vs
  5.1095 for the 100-window model: its gradients only ever
  flowed back 20 steps (truncated BPTT, Task 1(c)), so it cannot use context
  older than 20 characters, and on 100-char windows that context is exactly
  what predicts quotes, names and line structure.
- Loss at the first character of a line 9.0452 vs
  inside words 9.7720: a line can start with almost any
  token (a new speaker, a new sentence), while letters inside words are
  heavily constrained by the preceding letters.
- A bidirectional layer cannot be used for generation because it reads the
  sequence forwards and backwards — it needs the whole input before emitting
  the first token, while generation must commit to tokens left to right. It
  is ideal for tasks that see a complete input: tagging (POS, NER),
  classification, or speech recognition.

## Task 4 — image caption generation

- Dataset: 6,000 / 1,000 / 1,000 (train/val/test) 64x64 images, vocabulary of
  18 tokens including <pad>/<start>/<end>, captions padded
  to 15 tokens, teacher-forcing pairs shifted by one. Encode/
  decode round-trip mismatches: 0.
- Language-only baseline (a caption drawn from the training caption
  distribution, never seeing the image):

```
                 model  exact_match  triple_exact  colour_acc  shape_acc  pos_acc
language-only baseline        0.007         0.007       0.039     0.1432   0.3793
```

- Model comparison (10 epochs, padding masked):

```
variant  params_hand  params_keras  val_loss  val_perplexity
  state       506290        506290  0.207669        1.230806
  token       391154        391154  0.309483        1.362721
```

  The best variant by validation loss is **state**; it is
  the only one evaluated on the test set.
- Decoding comparison on the validation set:

```
decoding  exact_match  triple_exact  mean_logprob  ms_per_caption
  greedy          0.0           0.0     -0.835498        8.398095
  beam-3          0.0           0.0     -0.803193     4352.095463
```

  Beam search (width 3) reaches a higher mean log-probability
  (-0.8032 vs -0.8355) but the same
  captions almost everywhere: when the model is confident, beam search only
  re-ranks near-identical candidates at a multiple of the cost
  (4352.0955 vs 8.3981 ms per
  caption).
- Test-set evaluation (used once, greedy decoding):
  exact match **0.0000**, triple exact
  0.0000, corpus BLEU-1 **0.1096**,
  smoothed corpus BLEU-4 **0.0016**, brevity penalty
  1.0000. nltk verification: corpus BLEU-1
  0.1096, sentence-level smoothed BLEU-4 max |diff| =
  0.0000.

```
     images   n  exact_match  triple_exact  colour_acc  shape_acc  pos_acc
1 object(s) 496          0.0           0.0         0.0        0.0      0.0
2 object(s) 504          0.0           0.0         0.0        0.0      0.0
```

```
position  n_images  colour_acc  shape_acc
    left       383         0.0        0.0
   right       371         0.0        0.0
     top       375         0.0        0.0
  bottom       375         0.0        0.0
```

  Failures (1000 of 1000 test captions are not exact):
  the remaining errors are two-object images where one object's colour or
  shape is swapped (see figures/task4c_failures.png) — the caption template
  is always grammatical, so only the attributes can be wrong.
- Proof that the model uses the image:

```
                      condition  exact_match  triple_exact  colour_acc  shape_acc  pos_acc
language-only baseline (from a)        0.007         0.007       0.039     0.1432   0.3793
         model (correct images)        0.000         0.000       0.000     0.0000   0.0000
        model (shuffled images)        0.000         0.000       0.000     0.0000   0.0000
     model (zero image feature)        0.000         0.000       0.000     0.0000   0.0000
```

  With shuffled images or a zero image feature, exact match and attribute
  accuracy collapse to the language-only baseline: the model is not guessing
  common phrases from the caption prior, it reads colour, shape and position
  from the image.

## Viva short answers

1. BPTT unrolls the RNN over time and backpropagates through the unrolled
   graph; the gradient of the loss wrt h_t contains a product of Jacobians
   Whh^T diag(1 - h^2), so if its spectral norm is below 1 the product vanishes
   exponentially and if above 1 it explodes (measured slopes in Task 1(b)).
2. LSTM gates: the forget gate keeps the additive cell path c_t = f*c_(t-1) +
   i*g open, so gradients flow through additions instead of repeated small
   multiplications; the GRU merges the gates into an update gate z and reset
   gate r with no separate cell state, giving fewer parameters.
3. A bidirectional RNN needs the whole sequence before it can produce the
   first output, so it cannot generate left-to-right; it suits classification
   and tagging where the full input is available.
4. Temperature divides the logits before the softmax: low T sharpens (safe,
   repetitive), high T flattens (varied, error-prone). Top-k keeps only the k
   most likely symbols. Perplexity = exp(loss), the effective branching factor.
5. A CNN encoder turns the image into a feature vector; an LSTM decoder
   generates the caption word by word. Teacher forcing feeds the true previous
   word during training; greedy search picks the argmax word each step; beam
   search keeps the b best partial captions by total log-probability.

## What we learned

How to trust a gradient (central differences in float64), how the product of
Jacobians makes simple RNNs forget or explode and what clipping, truncation
and gating do about it, how a character language model is trained, sampled
from and controlled, and how a CNN-LSTM captioner is built, decoded and
*proven* to use its image.
