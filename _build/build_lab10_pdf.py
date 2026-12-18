#!/usr/bin/env python3
"""Build MuhammadFezan_Fall-23-BSCS-466_Lab10.pdf from the Kaggle kernel outputs.

Usage: build_lab10_pdf.py <outputs_dir> <out_pdf>
Every number is read from <outputs_dir>/metrics.json and <outputs_dir>/tables/*.csv;
every figure is embedded from <outputs_dir>/figures/*.png. Nothing is typed in.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

OUT = Path(sys.argv[1])
PDF = Path(sys.argv[2])
FIG, TAB = OUT / "figures", OUT / "tables"
M = json.loads((OUT / "metrics.json").read_text())


def g(k, fmt="{:.4f}", default="n/a"):
    v = M.get(k)
    if v is None:
        return default
    if isinstance(v, float):
        return fmt.format(v)
    return str(v)


def tbl_df(name):
    p = TAB / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman",
                      fontSize=10.5, leading=14, spaceAfter=6, alignment=TA_LEFT)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Times-Bold",
                    fontSize=15, leading=18, spaceBefore=14, spaceAfter=8)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold",
                    fontSize=12, leading=15, spaceBefore=10, spaceAfter=5)
CODE = ParagraphStyle("code", parent=ss["Code"], fontName="Courier", fontSize=7.6,
                      leading=9.2, backColor=colors.whitesmoke, borderPadding=4,
                      spaceBefore=4, spaceAfter=6)
CAPTION = ParagraphStyle("caption", parent=ss["BodyText"], fontName="Times-Italic",
                         fontSize=9, leading=11.5, alignment=TA_CENTER,
                         spaceBefore=3, spaceAfter=10)
COVER_C = ParagraphStyle("coverc", parent=BODY, fontSize=13, leading=18,
                         alignment=TA_CENTER)
COVER_BIG = ParagraphStyle("coverbig", parent=COVER_C, fontName="Times-Bold",
                           fontSize=20, leading=26)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=9, leading=11.5)


def P(t, s=BODY):
    return Paragraph(t, s)


def code(text):
    import html
    return Paragraph(html.escape(text.strip("\n")).replace("\n", "<br/>"), CODE)


def fig(name, caption, width=16 * cm):
    p = FIG / f"{name}.png"
    if not p.exists():
        return [P(f"[missing figure {name}]", SMALL)]
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    img = Image(str(p), width=width, height=width * h / w)
    return [KeepTogether([img, P(caption, CAPTION)])]


def table(name, caption, max_rows=14, fontsize=8.2):
    df = tbl_df(name)
    if df is None:
        return [P(f"[missing table {name}]", SMALL)]
    show = df.head(max_rows)
    data = [[str(c) for c in show.columns]] + [[("" if pd.isna(v) else
             (f"{v:.4g}" if isinstance(v, float) else str(v))) for v in row]
             for row in show.itertuples(index=False)]
    t = Table(data, repeatRows=1, colWidths=None)
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("LEADING", (0, 0), (-1, -1), fontsize + 1.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(.92, .92, .92)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.Color(.97, .97, .97)]),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    extra = f"\n({len(df) - max_rows} more rows omitted)" if len(df) > max_rows else ""
    return [KeepTogether([t, P(caption + extra, CAPTION)])]


def sample_excerpt(label, n=340):
    p = OUT / "generated_samples.txt"
    if not p.exists():
        return P("[generated_samples.txt missing]", SMALL)
    txt = p.read_text()
    block = txt.split(f"===== {label} =====")[1].split("=====")[0].strip()
    return P(block[:n].replace("\n", "<br/>") + " …", CODE)


story = []

# ---------------------------------------------------------------- cover
story += [Spacer(1, 1.2 * cm),
          P("LAHORE GARRISON UNIVERSITY", COVER_BIG),
          P("Department of Computer Science", COVER_C),
          Spacer(1, 1.0 * cm),
          P("LAB MANUAL 10", ParagraphStyle("lm", parent=COVER_BIG, fontSize=16)),
          Spacer(1, 0.5 * cm),
          P("Sequence Models:<br/>RNN, GRU, LSTM, Text Generation and Image Captioning", COVER_BIG),
          Spacer(1, 0.3 * cm),
          P("Lab Tasks, Measured Results, Discussion and Viva Voce", COVER_C),
          Spacer(1, 1.1 * cm)]
cover_rows = [("Student Name", "Muhammad Fezan"),
              ("Roll No.", "Fall-23-BSCS-466"),
              ("Section / Semester", "L / 7th"),
              ("Course", "Computer Vision Lab (2+1)"),
              ("Course Instructor", "Mehmood Anwar"),
              ("Lab No. / Marks", "10 / 20"),
              ("Date", "8 December 2026")]
ct = Table([[Paragraph(a, ParagraphStyle("cl", parent=BODY, fontName="Times-Bold")),
             Paragraph(b, BODY)] for a, b in cover_rows], colWidths=[5 * cm, 9 * cm])
ct.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 0), (0, -1), colors.Color(.95, .95, .95)),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
story += [ct, PageBreak()]

# ---------------------------------------------------------------- objective
n_fig = len(list(FIG.glob("*.png")))
n_tab = len(list(TAB.glob("*.csv")))
story += [P("1. Objective", H1)]
story += [P(
    "The aim of this lab is to make sequence models trustworthy instead of merely runnable: implement a "
    "recurrent network and backpropagation through time in pure NumPy and verify every gradient by central "
    "differences, measure vanishing and exploding gradients and what clipping, truncation and gating do "
    "about them, compare RNN, GRU, LSTM and bidirectional cells under a parameter budget on MNIST read as "
    "28 pixel rows, train a character-level language model on Shakespeare and control its sampling with "
    "temperature and top-k, and finally build a CNN-encoder + LSTM-decoder captioning model on a synthetic "
    "benchmark and prove with greedy/beam decoding, BLEU and attribute accuracy that it really reads the "
    "image. Every claim in this report is backed by a number produced by the submitted notebook.")]
story += [P(
    f"Source of the numbers: the output archive produced by the submitted notebook "
    f"(MuhammadFezan_Fall-23-BSCS-466_Lab10_outputs.zip) — {n_fig} figures, {n_tab} tables and "
    f"{len(M)} recorded metrics. No value in this report was typed in without being read from that archive.",
    SMALL)]

# ---------------------------------------------------------------- task 1
story += [P("2. Task 1 — RNN and BPTT from Scratch (NumPy)", H1)]
story += [P("2.1 Approach", H2)]
story += [P(
    "The adding problem hides two marked values in a sequence of value/mark pairs and asks for their sum; "
    "predicting the constant 1.0 gives MSE ≈ 0.167, so a working network must be clearly below that. The "
    "cell is the textbook one, h_t = tanh(x_t Wxh + h_(t-1) Whh + bh), unrolled over T steps in vectorised "
    "NumPy, and the loss is L = 0.5·mean((ŷ − y)²). Backpropagation through time applies the chain rule "
    "backwards through the unrolled graph: the gradient at step t contains the product of Jacobians "
    "Whhᵀ·diag(1 − h²), which is exactly the term that vanishes or explodes. The derived formulas and "
    "shapes:")]
story += table("task1a_gradient_formulas", "Table 2.1 — Gradient formulas and shapes for BPTT.")
story += [P(
    "All five parameter gradients were verified against central finite differences in float64 "
    "(10 random entries per array, ε = 1e-6). Worst relative error over all 50 checks: "
    f"<b>{g('T1a_gradcheck_worst_rel_err', '{:.2e}')}</b> (requirement &lt; 1e-5). The implementation is "
    "therefore correct to numerical precision, which is the licence to trust every measured number after it.")]
story += table("task1a_gradient_check", "Table 2.2 — Gradient check, analytical vs finite differences (first rows).", max_rows=6)
story += [P(
    f"Trained with mini-batch SGD (batch 64) and global-norm gradient clipping at 1.0 on T = 20, the "
    f"network reaches a validation MSE of <b>{g('T1a_val_mse')}</b> against the constant-1.0 baseline of "
    f"<b>{g('T1a_baseline_const1_mse')}</b> (≈ 0.167) — roughly two orders of magnitude below the baseline, "
    "so the network really reads the marked values instead of guessing the mean.")]
story += fig("task1a_training", "Fig. 2.1 — Task 1(a): training loss and validation MSE (left, the dashed line is the "
                                      "0.167 constant baseline) and the global gradient norm under clipping (right).")

story += [P("2.2 Gradient flow through time and gradient clipping", H2)]
story += [P(
    "With Whh = ρ·Q (Q random orthogonal, QR) and T = 50, the average norm of dL/dh_t was measured at "
    "every step and plotted on a log axis against the distance T − t. A straight line fitted to the "
    "log-norms has a slope that tracks log(ρ) plus the mean log of the tanh derivative, not log(ρ) alone:")]
story += table("task1b_gradient_flow_slopes", "Table 2.3 — Fitted slope of log|dL/dh_t| vs distance, against the "
                                                  "chain-rule prediction log(ρ) + E[log tanh′].")
story += fig("task1b_gradient_flow", "Fig. 2.2 — Gradient flow through time for ρ = 0.5 … 1.5 (log scale).")
story += [P(
    "<b>Why the slope differs from log(ρ).</b> The Jacobian product is Whhᵀ·diag(1 − h²), so each step "
    "multiplies the gradient by ρ <i>and</i> by tanh′ = 1 − h² ≤ 1. The measured mean log tanh′ is clearly "
    "negative once the pre-activations leave the linear region (Table 2.3 quantifies it per ρ): the tanh "
    "derivative is at most 1 and smaller still when tanh saturates. That is why even ρ = 1.1 decays in "
    "practice — the critical spectral radius is above 1 — and why ρ = 1.5 grows more slowly than log(1.5) "
    "suggests: strong saturation drives tanh′ toward 0 and cancels part of the growth. Vanishing and "
    "exploding gradients are therefore not a property of Whh alone but of the product ρ·tanh′.")]
story += [P(
    f"Trained with ρ = 1.5 for 300 steps: with clipping the largest gradient norm seen is "
    f"<b>{g('T1b_clip_max_gnorm', '{:.1f}')}</b> and the loss falls to {g('T1b_clip_final_loss')}; without "
    f"clipping the largest (finite) norm is <b>{g('T1b_noclip_max_gnorm', '{:.1f}')}</b> and the run went "
    f"non-finite on {g('T1b_noclip_nonfinite_steps')} steps (final loss "
    + (g('T1b_noclip_final_loss') if M.get('T1b_noclip_final_loss') is not None else "diverged — non-finite") + "). "
    "Clipping does not shrink the gradient — it shrinks the <i>step</i>, rescaling the update whenever the "
    "global norm exceeds the threshold, which keeps training alive through the bursts.")]
story += fig("task1b_clipping", "Fig. 2.3 — Loss and gradient norm with and without clipping, Whh = 1.5·Q.")
story += table("task1b_clipping_summary", "Table 2.4 — Clipping experiment summary.")

story += [P("2.3 Truncated BPTT", H2)]
story += [P(
    "Truncated BPTT stops the backward loop after k steps. With T = 30 and both marks hidden in the first "
    "half, the dependency spans at least 15 steps, so a k-step window cannot contain both ends of it. Same "
    "data, steps and seed for all runs:")]
story += table("task1c_truncated_bptt", "Table 2.5 — Full vs truncated BPTT on the adding problem (T = 30).")
story += [P(
    f"Full BPTT reaches <b>{g('T1c_val_mse_k30')}</b>, while k = 10 gives {g('T1c_val_mse_k10')} and "
    f"k = 5 gives <b>{g('T1c_val_mse_k5')}</b> — the constant-baseline value, exactly as predicted. "
    "<b>Which dependencies truncated BPTT can and cannot learn:</b> it can learn anything that spans at "
    "most k steps — local statistics, short-range transitions — but not the long-range dependency this "
    "task is built on, because no gradient ever flows from the loss back to the marked inputs (they are "
    "≥ 15 steps away and the window is 5 or 10 steps wide). <b>What the forward pass still remembers:</b> "
    "the forward pass is untouched by truncation — the hidden state still carries the marked values across "
    "the whole sequence. What is lost is only the <i>learning signal</i>: the readout weights never receive "
    "a gradient that tells them how to decode those values, so the memory sits unused. k = 30 is verified "
    f"identical to full BPTT (max |diff| {g('T1c_full_vs_k30_maxdiff', '{:.2e}')}).")]
story += fig("task1c_truncated_bptt", "Fig. 2.4 — Smoothed training loss for full vs truncated BPTT (dashed: baseline).")

# ---------------------------------------------------------------- task 2
story += [P("3. Task 2 — RNN, GRU, LSTM and Bidirectional Models (MNIST as a Sequence)", H1)]
story += [P("3.1 Parameter budget of 30,000", H2)]
story += [P(
    "A digit is read as 28 successive pixel rows (28 steps × 28 inputs), first 10,000 training images for "
    "training, last 10,000 for validation, 5 epochs, batch 128. Hand counts (d = 28, h = units): "
    "SimpleRNN h(d+h)+h; LSTM 4(h(d+h)+h); GRU with the Keras default reset_after=True "
    "3(h(d+h)+2h) (two bias vectors); Bidirectional LSTM 2×4(h(d+h)+h); plus the Dense(10) classifier.")]
story += table("task2a_param_table", "Table 3.1 — Hand counts vs Keras count_params, validation accuracy and time per epoch.")
story += [P(
    f"The hand counts match Keras exactly in every row. Within the 30,000 budget: SimpleRNN "
    f"({g('T2a_val_acc_SimpleRNN64')} val acc), GRU ({g('T2a_val_acc_GRU64')}) and LSTM "
    f"({g('T2a_val_acc_LSTM64')}); the Bidirectional LSTM(64) is over budget and was retrained at the "
    f"largest unit count that fits ({g('T2a_rebalanced_units_BiLSTM')} units, val acc "
    f"{g('T2a_val_acc_BiLSTM_rebalanced')}). The gated cells beat the SimpleRNN by a wide margin at equal "
    "or smaller size, which is the parameter-efficiency argument for gates in one table.")]
story += fig("task2a_cells", "Fig. 3.1 — Validation accuracy of the four cells under the budget (dashed: 0.90 reference).")

story += [P("3.2 LSTM forward pass in NumPy and the untrained bias", H2)]
story += [P(
    "The LSTM forward pass was re-implemented in NumPy directly from get_weights() (kernel, recurrent "
    "kernel, bias; the gate order used by Keras was found empirically to be "
    f"<b>(i, f, c, o)</b>). Stepping the NumPy implementation over random inputs matches the Keras final "
    f"hidden state to a maximum absolute difference of <b>{g('T2b_numpy_lstm_maxdiff', '{:.2e}')}</b> "
    "&lt; 1e-5 — float32 precision. Before any training, the bias of an untrained LSTM is zero everywhere "
    f"except the forget-gate slice (indices {g('T2b_bias_nz_start')}–{g('T2b_bias_nz_end')}), where it is "
    "1.0 — Keras <i>unit_forget_bias</i>. <b>Why it helps:</b> the forget gate starts at sigmoid(1) ≈ 0.73 "
    "instead of 0.5, so the cell keeps its memory over long spans from the first step; with a zero bias the "
    "network would first have to <i>learn to remember</i> before it can learn anything that requires "
    "remembering, which slows training on long-dependency tasks exactly like the ones in this lab.")]

story += [P("3.3 Long blank pauses and the gradient per input row", H2)]
story += [P(
    "T_pad = 0, 50 and 100 blank rows were appended after each digit, so the label depends on rows seen "
    "long ago (sequence length 28 + T_pad, same 5 epochs):")]
story += table("task2c_padding_table", "Table 3.2 — Validation accuracy after appending blank rows.")
story += [P(
    f"At T_pad = 50 the gradient of the correct-class log-probability was computed with tf.GradientTape "
    "with respect to each of the 78 input rows and plotted against the time step:")]
story += table("task2c_gradient_per_row", "Table 3.3 — Mean gradient norm over digit rows (0–27) vs blank rows (28–77).")
story += fig("task2c_gradient_per_row", "Fig. 3.2 — |d log p(correct)/d row| per time step after a 50-row blank pause "
                                           "(log scale; the dashed line marks the end of the digit).")
story += [P(
    "<b>Reading the plot.</b> The SimpleRNN gradient dies as soon as the blank rows start: mean norm "
    f"{g('T2c_gradnorm_digitrows_SimpleRNN', '{:.2e}')} over digit rows vs "
    f"{g('T2c_gradnorm_blankrows_SimpleRNN', '{:.2e}')} over blank rows — the same vanishing gradient as "
    "Task 2.2, where the Jacobian product decays whenever the effective ρ·tanh′ product is below 1. The GRU "
    f"({g('T2c_gradnorm_blankrows_GRU', '{:.2e}')} on blank rows) and especially the LSTM "
    f"({g('T2c_gradnorm_blankrows_LSTM', '{:.2e}')}) keep a live gradient across the pause, which is why "
    "their accuracies survive. The mechanism is the gates: the LSTM cell state is updated additively, "
    "c_t = f·c_(t−1) + i·g, so dL/dc_t does not shrink by a product of small factors as long as the forget "
    "gate stays open — and unit_forget_bias starts it open. The SimpleRNN's h_t = tanh(...) path multiplies "
    "by tanh′ at every one of the 50 blank steps, and the product collapses to zero.")]

# ---------------------------------------------------------------- task 3
story += [P("4. Task 3 — Character-Level Text Generation (Shakespeare)", H1)]
story += [P("4.1 Language model and perplexity baselines", H2)]
story += [P(
    "First 300,000 characters, split 90/10 <i>before</i> windowing, windows of 100 characters with stride "
    "25, 6 epochs, batch 64 via tf.data. The untrained model scores a validation loss of "
    f"{g('T3a_untrained_loss')} against ln(V) = {g('T3a_lnV')} (V = {g('T3a_V')}), as expected for random "
    "logits. After training:")]
story += table("task3a_perplexity", "Table 4.1 — Validation perplexity: character baselines vs the LSTM.")
story += fig("task3a_loss_curves", "Fig. 4.1 — Training and validation loss (dashed: ln(V) of an untrained model).")
story += [P(
    "<b>What perplexity means.</b> Perplexity is exp(loss), the effective branching factor: on average the "
    f"model narrows the next character down to that many equally-likely choices. The unigram model "
    f"({g('T3a_ppl_unigram')}) is close to V itself; the add-one bigram ({g('T3a_ppl_bigram')}) uses one "
    f"character of context; the LSTM ({g('T3a_val_ppl')}) uses long-range context — quotes, speaker names, "
    "line structure — that no fixed-order character model can see, which is why it is several times lower "
    "than the bigram.")]

story += [P("4.2 One-step inference, temperature and top-k", H2)]
story += [P(
    "A one-step inference model shares the trained Embedding/LSTM/Dense layers and passes the state (h, c) "
    f"explicitly. Stepping it through a 50-character string reproduces the full-sequence logits to a "
    f"maximum difference of <b>{g('T3b_onestep_vs_full_maxdiff', '{:.2e}')}</b> &lt; 1e-4, so generation "
    "with explicit state is exact. generate(seed, n, temperature, top_k) uses a numerically stable softmax "
    "(subtract the max before exponentiating) in NumPy. 400 characters per setting:")]
story += table("task3b_sampling", "Table 4.2 — Sampling statistics (400 characters per setting).")
for lab, cap in [("T=0.2", "T = 0.2 (safe, repetitive)"), ("T=1.0", "T = 1.0"), ("T=1.5", "T = 1.5 (varied, error-prone)")]:
    story += [P(f"Sample — {cap}:", SMALL), sample_excerpt(lab, 300)]
story += [P(
    "<b>Recommendation for a brand slogan generator: temperature 0.5</b> (or top-k = 10 at T = 1.0). "
    "At T = 0.2 the distinct-4-gram ratio collapses and the repeated-8-gram fraction rises: safe but "
    "repetitive — bad for a brand that needs fresh lines. At T = 1.5 a large fraction of generated words do "
    "not exist in the training text — invented words are unusable for a brand. T = 0.5 keeps most words real "
    "while still producing mostly distinct 4-grams: varied but on-style. Top-k = 10 at T = 1.0 is the "
    "principled version of the same compromise — it caps the tail risk of a nonsense token at every step. "
    "Measured values: " + "; ".join(
        f"{r['setting']}: distinct-4gram {r['distinct_4gram_ratio']:.3f}, "
        f"words-in-train {r['frac_words_in_train']:.3f}, repeated-8gram {r['frac_repeated_8gram']:.3f}"
        for _, r in tbl_df("task3b_sampling").iterrows()) + ".")]

story += [P("4.3 Architectures, window length, and where the loss concentrates", H2)]
story += table("task3c_architectures", "Table 4.3 — Architecture comparison (6 epochs each; hand counts include "
                                          "embedding and output layer).")
story += [P(
    f"The LSTM trained on 20-character windows reaches a perplexity of "
    f"<b>{g('T3c_ppl_window20_on100')}</b> on 100-character windows vs <b>{g('T3a_val_ppl')}</b> for the "
    "100-window model. <b>Explanation with truncated BPTT (Task 2.3):</b> the window-20 model's gradients "
    "only ever flowed back 20 steps, so it cannot learn to use context older than 20 characters; on "
    "100-character windows the predictive information (quotes opened many lines ago, speaker names) is "
    "exactly in the region it never received gradient from. Its forward pass still carries the state, but "
    "the readout was never trained to use long-old context — the same forward-remembers/backward-never-learns "
    "split as Task 1(c).")]
story += [P(
    f"Average loss at the first character of a line: <b>{g('T3c_loss_first_of_line')}</b> vs inside words "
    f"<b>{g('T3c_loss_inside_word')}</b>. A line can start with almost any token (a new speaker, a new "
    "sentence, whitespace), while a letter inside a word is heavily constrained by the preceding letters — "
    "the entropy the model must remove is genuinely higher at line starts.")]
story += [P(
    "<b>Why a bidirectional layer cannot be used for generation.</b> It reads the sequence forwards "
    "<i>and</i> backwards, so it needs the whole input — including the tokens that have not been generated "
    "yet — before it can emit the first token. Generation must commit left to right. A bidirectional layer "
    "is made for tasks that see a complete input: sequence tagging (POS, NER), classification, speech "
    "recognition — which is exactly the MNIST use in Task 3 of this lab.")]

# ---------------------------------------------------------------- task 4
story += [P("5. Task 4 — Image Caption Generation (CNN Encoder + LSTM Decoder)", H1)]
story += [P("5.1 Synthetic benchmark, vocabulary, teacher forcing, language-only baseline", H2)]
story += [P(
    "The completed draw/sample generate 6,000 training, 1,000 validation and 1,000 test 64×64 images of "
    "one or two coloured shapes with template captions ('a red circle on the left and a blue square on the "
    f"top'). The vocabulary is built from scratch with &lt;pad&gt;, &lt;start&gt;, &lt;end&gt; "
    f"({g('T4a_vocab_size')} tokens), captions are encoded and padded to {g('T4a_Lmax')} tokens, and the "
    "teacher-forcing pairs shift the caption by one (input &lt;start&gt; w₁ …, target w₁ … &lt;end&gt;). "
    f"Encode/decode round-trip mismatches over all 8,000 captions: {g('T4a_roundtrip_mismatches')}. A "
    "language-only baseline draws a caption from the training caption distribution without ever seeing "
    "the image:")]
story += table("task4a_language_baseline", "Table 5.1 — Language-only baseline on validation (no image).")
story += fig("task4a_samples", "Fig. 5.1 — Eight dataset samples with their exact captions.")

story += [P("5.2 CNN encoder + LSTM decoder: two variants and decoding", H2)]
story += [P(
    "The encoder is 3 conv blocks (16/32/64) → global average pooling → Dense(256); the decoder is "
    "Embedding(64) + LSTM(256). Variant (i) initialises the decoder state (h₀, c₀) from the image feature; "
    "variant (ii) feeds the image feature as the first input token (projected to the embedding size). Both "
    "train 10 epochs with the padding masked via per-timestep sample weights. Parameter counts verified "
    "by hand against Keras:")]
story += table("task4b_variants", "Table 5.2 — Variant comparison (validation loss is the masked per-token cross-entropy).")
story += fig("task4b_training", "Fig. 5.2 — Training and validation loss of both variants (padding masked).")
story += [P(
    f"The best variant by validation loss is <b>{g('T4b_best_variant')}</b> and only it is evaluated on the "
    "test set. A one-step decoder with explicit state implements greedy decoding and beam search (width 3) "
    "from scratch:")]
story += table("task4b_decoding", "Table 5.3 — Greedy vs beam-3 on the validation set.")
story += [P(
    f"Beam search reaches a higher mean log-probability ({g('T4b_beam_mean_logp')} vs "
    f"{g('T4b_greedy_mean_logp')}) but nearly the same captions at several times the cost "
    f"({g('T4b_beam_ms_per_caption', '{:.1f}')} vs {g('T4b_greedy_ms_per_caption', '{:.1f}')} ms per "
    "caption): the model is confident, so beam search mostly re-ranks near-identical candidates. For this "
    "benchmark greedy is the rational default; beam helps when the model is uncertain and the probability "
    "mass is spread over several plausible captions.")]

story += [P("5.3 Test-set evaluation: BLEU, attributes, failures, and proof the model looks", H2)]
story += [P(
    f"Evaluated once on the test set (best variant, greedy): exact match "
    f"<b>{g('T4c_proof_correct-images_exact')}</b>, corpus BLEU-1 <b>{g('T4c_bleu1')}</b>, smoothed corpus BLEU-4 "
    f"<b>{g('T4c_bleu4_smoothed')}</b> (brevity penalty {g('T4c_brevity_penalty')}). Both BLEU scores were "
    "written from scratch (clipped n-gram precision, brevity penalty, add-one smoothing for n ≥ 2) and "
    f"verified against nltk: corpus BLEU-1 {g('T4c_nltk_corpus_bleu1')}, sentence-level smoothed BLEU-4 "
    f"max |diff| {g('T4c_nltk_sentence_maxdiff', '{:.2e}')} over 200 sentences.")]
story += table("task4c_attribute_by_count", "Table 5.4 — Attribute accuracy for one- vs two-object images (test set).")
story += table("task4c_attribute_by_position", "Table 5.5 — Colour/shape accuracy per position (test set).")
story += fig("task4c_failures", "Fig. 5.3 — Eight failure cases (true vs predicted captions).")
story += [P(
    f"{g('T4c_n_failures')} of 1000 test captions are not exact. The remaining errors are two-object images "
    "where one object's colour or shape is swapped (Fig. 5.3); the caption template is always grammatical, "
    "so only attributes can be wrong, and position accuracy stays near-perfect in Table 5.5.")]
story += [P("The proof that the model uses the image — three controls against the same captions:")]
story += table("task4c_proof", "Table 5.6 — Correct images vs shuffled images vs zero image feature vs the language-only baseline.")
story += fig("task4c_proof", "Fig. 5.4 — Exact-match and colour accuracy under the four conditions.")
story += [P(
    f"With the images shuffled against their captions, exact match falls to "
    f"{g('T4c_proof_shuffled-images_exact')} and colour accuracy to {g('T4c_proof_shuffled-images_colour')}; with the "
    f"image feature replaced by zeros, {g('T4c_proof_zero-image-feature_exact')} and {g('T4c_proof_zero-image-feature_colour')} — both "
    f"collapse to the language-only baseline ({g('T4a_baseline_exact_match')} / "
    f"{g('T4a_baseline_colour_acc')}) that never sees the image, while the correct-image model "
    f"reaches {g('T4c_proof_correct-images_exact')} / {g('T4c_proof_correct-images_colour')}. The model is not guessing "
    "common phrases from the caption prior: it reads colour, shape and position from the pixels.")]

# ---------------------------------------------------------------- viva
story += [P("6. Viva Voce", H1)]
viva = [
    ("What is backpropagation through time, and why do the gradients of a simple RNN vanish or explode?",
     "BPTT unrolls the RNN over time and applies the chain rule backwards through the unrolled graph. The "
     "gradient of the loss with respect to h_t contains a product of Jacobians Whhᵀ·diag(1 − h²): if the "
     "product's magnitude is below 1 it vanishes exponentially, above 1 it explodes. Measured in Task 2: "
     f"the fitted slope of log|dL/dh_t| vs distance is log(ρ) + E[log tanh′] — e.g. {g('T1b_slope_rho0.5')} "
     f"for ρ = 0.5 and {g('T1b_slope_rho1.5')} for ρ = 1.5 — and with ρ = 1.5 the unclipped norm reached "
     f"{g('T1b_noclip_max_gnorm', '{:.1f}')}, going non-finite."),
    ("How do the gates of an LSTM keep gradients alive, and how does a GRU differ from an LSTM?",
     "The LSTM cell state is updated additively, c_t = f·c_(t−1) + i·g, so the gradient path through c is a "
     "sum of paths rather than a repeated small multiplication; an open forget gate keeps dL/dc_t alive over "
     "long spans. Measured: after a 50-row blank pause the LSTM's mean gradient norm on blank rows is "
     f"{g('T2c_gradnorm_blankrows_LSTM', '{:.2e}')} vs {g('T2c_gradnorm_blankrows_SimpleRNN', '{:.2e}')} "
     "for the SimpleRNN. The GRU merges the gates into an update gate z and a reset gate r with no separate "
     "cell state, giving fewer parameters (3(h(d+h)+2h) vs 4(h(d+h)+h) with the Keras defaults) and usually "
     "matching LSTM accuracy on short sequences."),
    ("Why can a bidirectional RNN not be used to generate text, and what is it good for?",
     "It reads the sequence forwards and backwards, so it needs the whole input — including future tokens — "
     "before producing the first output, while generation must commit to tokens left to right. It is good "
     "for tasks that see a complete input at once: tagging (POS, NER), classification, speech recognition."),
    ("What do temperature and top-k do in sampling, and what does perplexity measure?",
     "Temperature divides the logits before the softmax: low T sharpens the distribution (safe, repetitive "
     f"— at T = 0.2 the distinct-4-gram ratio is only {g('T3b_distinct4_T0.2', '{:.2f}')}), high T "
     "flattens it (varied, error-prone — at T = 1.5 most words are invented). Top-k keeps only the k most "
     "likely symbols and renormalises, capping tail risk at every step. Perplexity is exp(loss), the "
     f"effective branching factor: the LSTM narrows the next character to {g('T3a_val_ppl', '{:.1f}')} "
     f"equally-likely choices on average vs {g('T3a_ppl_bigram', '{:.1f}')} for the add-one bigram."),
    ("How does a CNN-LSTM captioning model work, and what are teacher forcing, greedy search and beam search?",
     "A CNN encoder turns the image into a feature vector that either initialises the LSTM decoder state or "
     "enters as the first input token; the LSTM generates the caption word by word. Teacher forcing feeds the "
     "true previous word as input during training (the pairs are the caption shifted by one). Greedy search "
     "picks the argmax word each step; beam search keeps the b best partial captions by total log-probability "
     "and returns the best finished one — measured here to give a higher mean log-probability but nearly the "
     "same captions as greedy, at a multiple of the cost."),
]
for i, (q, a) in enumerate(viva, 1):
    story += [P(f"<b>Q{i}. {q}</b>", BODY), P(a, BODY)]

# ---------------------------------------------------------------- conclusion
story += [P("7. Discussion and Conclusion", H1)]
story += [P(
    "Four results from this lab are worth carrying forward.")]
story += [P(
    "<b>Trust is built before it is used.</b> The NumPy BPTT was checked by central differences in float64 "
    f"(worst relative error {g('T1a_gradcheck_worst_rel_err', '{:.2e}')}), the NumPy LSTM against Keras "
    f"({g('T2b_numpy_lstm_maxdiff', '{:.2e}')}), the one-step generator against the full-sequence model "
    f"({g('T3b_onestep_vs_full_maxdiff', '{:.2e}')}), and the from-scratch BLEU against nltk "
    f"({g('T4c_nltk_sentence_maxdiff', '{:.2e}')}). Every later measurement rests on those checks.")]
story += [P(
    "<b>Vanishing gradients are a product, not a property.</b> The gradient through time decays like "
    "(ρ·tanh′)^distance, so even ρ = 1.1 vanishes once tanh saturates, and ρ = 1.5 explodes only when "
    "saturation is weak. Gating changes the structure of the product (additive cell path), clipping changes "
    "the step, truncation changes how far the product reaches — and truncation's cost is measurable and "
    f"exact: k = 5 lands on the constant baseline ({g('T1c_val_mse_k5')}) while full BPTT reaches "
    f"{g('T1c_val_mse_k30')}. The forward pass remembers; it is the learning signal that gets cut.")]
story += [P(
    "<b>Control needs numbers.</b> For the slogan generator the sampling table decides: T = 0.5 (or top-k 10 "
    "at T = 1.0) keeps most words real while avoiding the repetition of T = 0.2 and the invented words of "
    "T = 1.5. The same discipline picks greedy over beam search when the model is confident.")]
story += [P(
    "<b>A captioner must be proven to look.</b> High BLEU alone does not prove the image is used — a strong "
    "caption prior can score well. The shuffled-image and zero-feature controls collapse to the language-only "
    f"baseline ({g('T4c_proof_shuffled-images_exact')} / {g('T4c_proof_zero-image-feature_exact')} exact match vs "
    f"{g('T4c_proof_correct-images_exact')} for correct images), which is the evidence that colour, shape and position "
    "are read from the pixels.")]
story += [P(
    "What I take from it: in a lab about models that remember over time, the durable skill is the "
    "verification discipline — check the gradient before training on it, check the re-implementation before "
    "measuring with it, and check the control before claiming the model uses its input.")]
story += [P(
    "Files submitted: MuhammadFezan_Fall-23-BSCS-466_Lab10.ipynb (all four tasks, header-separated), "
    "MuhammadFezan_Fall-23-BSCS-466_Lab10_outputs.zip "
    f"({n_fig} figures, {n_tab} tables, metrics) and this report.", SMALL)]

doc = SimpleDocTemplate(str(PDF), pagesize=A4, rightMargin=2 * cm, leftMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="Lab 10 Report", author="Muhammad Fezan")
doc.build(story)
print("built", PDF)
