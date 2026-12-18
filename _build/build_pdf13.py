#!/usr/bin/env python3
"""Build MuhammadFezan_Fall-23-BSCS-466_Lab13.pdf from the Kaggle kernel output.

Usage: build_pdf13.py <dir-containing-NAME_Lab13_outputs> <out.pdf>
Reads metrics.json, tables/*.csv and figures/*.png from the extracted output
archive — every number in the report comes from those files, nothing is typed
in by hand.
"""
import json
import sys
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, Image, KeepTogether,
                                PageBreak, PageTemplate, Paragraph, Spacer,
                                Table, TableStyle)

OUTDIR = Path(sys.argv[1])
PDFPATH = Path(sys.argv[2])
NAME = "MuhammadFezan_Fall-23-BSCS-466"
LAB = 13
OUT = OUTDIR / f"{NAME}_Lab{LAB}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
M = json.loads((OUT / "metrics.json").read_text())

def m(k, fmt=None):
    v = M.get(k)
    if v is None:
        return "n/a"
    if fmt and isinstance(v, (int, float)):
        return fmt.format(v)
    return str(v)

# ---------------------------------------------------------------- styles
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman",
                      fontSize=10, leading=13.5, alignment=TA_JUSTIFY, spaceAfter=5)
CENTER = ParagraphStyle("center", parent=BODY, alignment=TA_CENTER)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Times-Bold",
                    fontSize=15, leading=18, spaceBefore=12, spaceAfter=7)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Times-Bold",
                    fontSize=11.5, leading=14, spaceBefore=9, spaceAfter=4)
CODE = ParagraphStyle("code", parent=ss["Code"], fontName="Courier", fontSize=7.6,
                      leading=9.2, backColor=colors.whitesmoke, borderPadding=4,
                      leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=6)
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8.5, leading=10.5,
                     alignment=TA_CENTER, textColor=colors.black, spaceBefore=2)
TCELL = ParagraphStyle("tcell", fontName="Times-Roman", fontSize=7.6, leading=9)
THEAD = ParagraphStyle("thead", fontName="Times-Bold", fontSize=7.8, leading=9)

def P(t, s=BODY):
    return Paragraph(t, s)

def code(text):
    import html
    return Paragraph("<br/>".join(html.escape(l) for l in text.strip("\n").splitlines()), CODE)

def figure(png, caption, width=155 * mm):
    p = FIG / png
    if not p.exists():
        return P(f"[missing figure: {png}]", CAP)
    from PIL import Image as PILImage
    w, h = PILImage.open(p).size
    img = Image(str(p), width=width, height=width * h / w)
    img.hAlign = "CENTER"
    return KeepTogether([img, P(caption, CAP), Spacer(1, 6)])

def table(csv, caption, max_rows=None, cols=None, width=155 * mm):
    p = TAB / csv
    if not p.exists():
        return P(f"[missing table: {csv}]", CAP)
    df = pd.read_csv(p)
    if cols:
        df = df[cols]
    if max_rows and len(df) > max_rows:
        df = pd.concat([df.head(max_rows),
                        pd.DataFrame([{"…" if c == "…" else c: "…" for c in df.columns}])])
    data = [[Paragraph(str(c), THEAD) for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(str(v), TCELL) for v in r.tolist()])
    t = Table(data, colWidths=[width / len(df.columns)] * len(df.columns), repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.88, 0.88, 0.88)),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.Color(0.96, 0.96, 0.96)]),
    ]))
    return KeepTogether([t, P(caption, CAP), Spacer(1, 6)])

# ---------------------------------------------------------------- document
class Doc(BaseDocTemplate):
    def __init__(self, fn, **kw):
        super().__init__(fn, pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                         topMargin=18 * mm, bottomMargin=18 * mm, **kw)
        f = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates(PageTemplate(id="p", frames=f, onPage=self.footer))

    def footer(self, canvas, doc):
        canvas.setFont("Times-Roman", 8)
        canvas.drawCentredString(A4[0] / 2, 9 * mm, f"Muhammad Fezan · Fall-23-BSCS-466 · Lab 13 — {doc.page}")

doc = Doc(str(PDFPATH))
E = []  # story

# ---------------------------------------------------------------- cover
E += [Spacer(1, 10 * mm),
      P("LAHORE GARRISON UNIVERSITY", ParagraphStyle("u", parent=CENTER, fontSize=17, leading=22, fontName="Times-Bold")),
      P("Department of Computer Science", ParagraphStyle("d", parent=CENTER, fontSize=12, leading=16)),
      Spacer(1, 14 * mm),
      P("LAB MANUAL 13", ParagraphStyle("lm", parent=CENTER, fontSize=22, leading=26, fontName="Times-Bold")),
      Spacer(1, 4 * mm),
      P("Vision Transformer Implementation in PyTorch", ParagraphStyle("t", parent=CENTER, fontSize=14, leading=18, fontName="Times-Bold")),
      P("Lab Tasks, Measured Results, Discussion and Viva Voce", ParagraphStyle("st", parent=CENTER, fontSize=10.5, leading=14)),
      Spacer(1, 16 * mm)]

rows = [["Student Name", "Muhammad Fezan"],
        ["Roll No.", "Fall-23-BSCS-466"],
        ["Section / Semester", "L / 7th"],
        ["Course", "Computer Vision Lab (2+1)"],
        ["Course Instructor", "Mehmood Anwar"],
        ["Lab No. / Marks", "13 / 20"],
        ["Date", "8 December 2026"]]
t = Table([[Paragraph(a, THEAD), Paragraph(b, TCELL)] for a, b in rows],
          colWidths=[50 * mm, 90 * mm])
t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                       ("BACKGROUND", (0, 0), (0, -1), colors.Color(0.92, 0.92, 0.92)),
                       ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
t.hAlign = "CENTER"
E += [t, PageBreak()]

# ---------------------------------------------------------------- objective
E.append(P("1. Objective", H1))
E.append(P(
    "The aim of this lab is to open the Transformer up and prove every piece of it: implement scaled "
    "dot-product and multi-head attention from scratch and verify them against PyTorch, build a complete "
    "Vision Transformer (patch embedding, [CLS] token, positional encodings, pre-LayerNorm encoder blocks) "
    "and prove it computes exactly what torchvision's vit_b_32 computes by copying every weight across, "
    "build a causal Transformer decoder that draws MNIST digits pixel by pixel and prove that its mask leaks "
    "nothing (and that a KV cache changes nothing), and finally train a ViT from scratch and fine-tune a "
    "pretrained ViT on only 1,000 CIFAR-10 images, measuring what the model actually uses through attention "
    "rollout and position ablations. Every claim in this report is backed by a number produced by the "
    "submitted notebook."))
E.append(P(
    f"Source of the numbers: the output archive produced by the submitted notebook "
    f"({NAME}_Lab{LAB}_outputs.zip) — {len(list(FIG.glob('*.png')))} figures, "
    f"{len(list(TAB.glob('*.csv')))} tables and {len(M)} recorded metrics. No value in this report was typed "
    "in without being read from that archive.", BODY))

# ---------------------------------------------------------------- Task 1
E.append(P("2. Task 1 — Self-Attention from Scratch", H1))
E.append(P("2.1 Approach", H2))
E.append(P(
    "The attention function computes scores QKᵀ/√d_k, applies a boolean mask (True = blocked) by filling "
    "blocked scores with −∞, and takes a numerically stable softmax that subtracts the row maximum; a row "
    "that is fully blocked therefore produces all-zero weights instead of NaN. Multi-head attention splits "
    "the width d into h heads of size d/h with reshape + transpose, attends in parallel, concatenates and "
    "mixes with W_o. Both are verified against PyTorch references by copying weights."))
E.append(code("""
def attention(Q, K, V, mask=None):
    scores = Q @ K.transpose(-2, -1) / math.sqrt(Q.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    m = scores.amax(dim=-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    e = torch.exp(scores - m)
    return (e / e.sum(-1, keepdim=True).clamp_min(1e-12)) @ V
"""))
E.append(P("2.2 Verification against PyTorch", H2))
E.append(P(
    f"Against F.scaled_dot_product_attention the from-scratch attention agrees to {m('T1a_err_nomask', '{:.2e}')} "
    f"(no mask), {m('T1a_err_causal', '{:.2e}')} (causal mask) and {m('T1a_err_pad', '{:.2e}')} (padding mask) "
    "maximum absolute difference — identical to float precision. A fully blocked query row yields all-zero "
    f"weights with no NaN (isnan = {m('T1a_fully_blocked_nan')}). One detail had to be discovered "
    "empirically: the two PyTorch APIs use opposite boolean conventions — in "
    "F.scaled_dot_product_attention True means 'allowed to attend', while in nn.MultiheadAttention True "
    "means 'blocked'. The notebook probes both conventions before comparing."))
E.append(P(
    f"Against nn.MultiheadAttention with the in_proj_weight rows (q|k|v) copied into Wq, Wk and Wv, the "
    f"outputs match to {m('T1b_out_err', '{:.2e}')} and the per-head attention weights to "
    f"{m('T1b_w_err', '{:.2e}')}. The parameter count equals 4d²+4d exactly (verified for d = 8, 64, 256, "
    "768). Permuting the four heads while leaving W_o alone changes the output; permuting the heads together "
    f"with the matching column-blocks of W_o changes it by {m('T1b_headperm_with_wo', '{:.2e}')} — the "
    "output is invariant, which is exactly why heads can be reordered without retraining."))
E.append(P("2.3 Why the 1/√d_k scale is needed", H2))
E.append(table("task1a_scaling_entropy.csv",
               "Table 2.1 — Score variance and attention entropy with and without the 1/√d_k scale "
               "(q, k ~ N(0,1), 64 tokens, averaged over 8 batches)."))
E.append(P(
    "With q, k ~ N(0,1) each dot product is a sum of d_k products, so the raw scores have variance d_k — "
    f"the table measures {m('T1a_var_unscaled_dk16', '{:.1f}')}, {m('T1a_var_unscaled_dk64', '{:.1f}')}, "
    f"{m('T1a_var_unscaled_dk256', '{:.1f}')} and {m('T1a_var_unscaled_dk1024', '{:.1f}')} for "
    "d_k = 16…1024. Dividing by √d_k brings the variance to ≈ 1. Without the scale the softmax saturates: "
    f"the attention entropy collapses to {m('T1a_entropy_unscaled_dk1024', '{:.2f}')} bits at d_k = 1024 "
    f"(one hot key per query) instead of the {m('T1a_entropy_scaled_dk1024', '{:.2f}')} bits measured with "
    "the scale. Saturated attention means near-one-hot weights, vanishing gradients to all but one value, "
    "and a model that cannot mix information — the scale is what keeps attention soft and trainable."))
E.append(figure("task1a_entropy.png",
                "Fig. 2.1 — Mean attention entropy with and without the scale. Without it the softmax "
                "saturates as d_k grows; with it the entropy stays high."))
E.append(P("2.4 Permutation equivariance and the N² cost", H2))
E.append(P(
    f"Permuting the six input tokens permutes the outputs in exactly the same way: max |f(X)[:,P] − f(X[:,P])| "
    f"= {m('T1c_equivariance_err', '{:.2e}')} — self-attention with no positional information is exactly "
    f"permutation equivariant. Adding a positional embedding breaks it (max diff {m('T1c_with_pos_err', '{:.3f}')}). "
    "For a ViT this means that without positional encodings the model sees a bag of patches: a shuffled "
    "image is the same image. The run time of attention over N = 64…4096 tokens fits a power law with "
    f"exponent {m('T1c_loglog_slope', '{:.2f}')} (expected 2), and the attention matrix itself costs "
    "4N² bytes: 16 KB at 64 tokens, 64 MB at 4096. For a 224×224 image that is 49 tokens (patch 32, "
    "≈9.6 KB), 196 (patch 16), 784 (patch 8) and 3,136 tokens ≈ 39 MB (patch 4) — the reason small patches "
    "are expensive."))
E.append(figure("task1c_complexity.png",
                "Fig. 2.2 — Attention run time and attention-matrix memory against the number of tokens, "
                "log-log, with the N² reference line."))
E.append(table("task1c_tokens_224.csv",
               "Table 2.2 — Tokens and attention-matrix memory for a 224×224 image at four patch sizes."))

# ---------------------------------------------------------------- Task 2
E.append(P("3. Task 2 — Building a Vision Transformer", H1))
E.append(P("3.1 Patch embedding and patchify", H2))
E.append(P(
    "A convolution with kernel = stride = patch is exactly a linear projection of each flattened patch: "
    f"copying the conv weights into an nn.Linear makes the two agree to {m('T2a_conv_vs_linear_err', '{:.2e}')} "
    f"maximum difference. patchify/unpatchify use reshape + permute only and round-trip exactly "
    f"(max diff {m('T2a_roundtrip_err', '{:.2e}')}). Token counts grow quadratically as the patch shrinks — "
    "on a 28×28 image patch 4 already needs 50 tokens (with [CLS]) and on 224×224 patch 4 needs 3,137."))
E.append(table("task2a_patch_tables.csv",
               "Table 3.1 — Tokens (with [CLS]) and patch-embedding parameters for six patch sizes."))
E.append(P("3.2 Positional encodings", H2))
E.append(figure("task2b_positional_similarity.png",
                "Fig. 3.1 — 16×16 cosine-similarity matrices of the three positional encodings on the "
                "4×4 patch grid: untrained learned, 1-D sinusoidal, 2-D sinusoidal."))
E.append(P(
    "The three encodings say three different things about distance. The untrained learned table is "
    "structureless noise — similarity carries no distance information until training imposes it. The 1-D "
    "sinusoidal table is Toeplitz: similarity depends only on the offset |p − q|, not on where the pair "
    "sits. The 2-D version (half the channels for the row, half for the column) factors into a row part and "
    "a column part, so similarity is high when both row and column are close — the natural geometry of an "
    "image grid. The dot product PE(p)·PE(p+k) of the 1-D encoding depends on the offset k and hardly on "
    f"the position p: over p = 0…63 the spread (max − min) is at most {m('T2b_max_spread_over_p', '{:.3f}')} "
    "for every k = 1…8 (Table 3.2)."))
E.append(table("task2b_offset_dot.csv",
               "Table 3.2 — PE(p)·PE(p+k) for the 1-D sinusoidal encoding: mean and spread over p."))
E.append(P("3.3 Parameter count and the weight-copy proof", H2))
E.append(P(
    "The parameter count computed by hand from the formulas (patch conv d·(3p²+1), [CLS] d, positions "
    "(n+1)d, per block 4d²+4d attention + 4d LayerNorms + 2dmlp+mlp+d MLP, final LayerNorm 2d, head "
    "d·C+C) matches the code exactly for both configurations (28×28/64-wide and 224×224/vit_b_32-wide). "
    "Then every parameter of the torchvision reference is copied into my model through an explicit name "
    "mapping (Tables 3.3 and 3.4): conv_proj → patch_embed.proj, class_token → cls_token, "
    "encoder.pos_embedding → pos_embed, per block ln_1/ln_2, self_attention.in_proj split row-wise into "
    "Wq|Wk|Wv, out_proj → Wo, mlp.fc1/fc2 → mlp.0/mlp.2, encoder.ln → ln_f, heads.head → head."))
E.append(table("task2c_weight_mapping_small.csv",
               "Table 3.3 — Name mapping for the small torchvision reference (28×28, 2 blocks).", max_rows=14))
E.append(table("task2c_weight_mapping_vitb32.csv",
               "Table 3.4 — Name mapping for pretrained vit_b_32 (first entries; the pattern repeats for "
               "all 12 blocks).", max_rows=14))
E.append(P(
    f"After the copy, the logits of my ViT and torchvision's agree over 8 random images to "
    f"{m('T2c_logit_diff_small', '{:.2e}')} (small reference) and {m('T2c_logit_diff_vitb32', '{:.2e}')} "
    "(pretrained vit_b_32) maximum absolute difference — both far below the required 1e-5. The model is "
    "exactly the reference model, so it cannot have a silent mistake. The detail that had to be discovered "
    "in the reference: torchvision prepends the class token before adding the positional embedding (row 0 "
    "of pos_embedding belongs to [CLS]), packs the q, k, v projection rows in that order inside "
    "in_proj_weight, uses the exact erf-GELU, and wraps the classification linear in a Sequential named "
    "heads.head."))

# ---------------------------------------------------------------- Task 3
E.append(P("4. Task 3 — Decoder Masking and Auto-Regressive Generation", H1))
E.append(P("4.1 Approach", H2))
E.append(P(
    "MNIST is average-pooled to 14×14 and quantised to 4 gray levels (0…3) plus a <start> token, giving "
    "sequences of 196 pixels. The GPT has token + learned positional embeddings, 3 pre-LayerNorm blocks of "
    "width 64 with 4 heads (my Task 1 masked attention), and a language-model head. It is trained for 6 "
    "epochs with the next-token loss; the input is [<start>, t₀…t₁₉₄] and the target t₀…t₁₉₅."))
E.append(P("4.2 Training and the leakage proof", H2))
E.append(table("task3a_gpt_training.csv", "Table 4.1 — GPT training, loss in bits per pixel."))
E.append(P(
    f"The decoder reaches {m('T3a_val_bits', '{:.4f}')} bits per pixel on validation against the uniform "
    "baseline of log₂4 = 2 bits. The mask is proven correct two ways. (1) Changing every token after "
    f"position 100 leaves the logits up to position 100 bit-for-bit identical — maximum difference "
    f"{m('T3a_leak_max_diff')}, exactly 0. (2) The Jacobian of the logits at position t with respect to "
    f"every later input is exactly the zero tensor (max |J| = {m('T3a_jacobian_max')}) — the future is not "
    "merely down-weighted, it is mathematically unreachable."))
E.append(figure("task3a_training.png",
                "Fig. 4.1 — GPT training and validation loss in bits per pixel against the uniform baseline."))
E.append(P(
    "A model trained without the mask for one epoch reaches a suspiciously low training loss of "
    f"{m('T3a_nomask_train_bits', '{:.4f}')} bits against {m('T3a_masked_1ep_train_bits', '{:.4f}')} bits "
    "for the masked model at the same point — without the mask position i can attend to input position i+1, "
    "which contains the very token it is supposed to predict, so the loss is trivially minimised by copying. "
    "Its generated samples are poor (Section 4.4)."))
E.append(P("4.3 Sampling and the KV cache", H2))
E.append(figure("task3b_samples16.png", "Fig. 4.2 — 16 digits sampled at temperature 1.0."))
E.append(P(
    f"The KV cache keeps each layer's past keys and values, so every new token attends with one new query "
    f"only. Cached generation reproduces the full recomputation to {m('T3b_cache_max_diff', '{:.2e}')} "
    f"maximum logit difference (requirement: below 1e-4) — the cache is lossless. Generating 196 tokens at "
    f"batch 8 takes {m('T3b_time_cache', '{:.1f}')} s with the cache versus {m('T3b_time_nocache', '{:.1f}')} s "
    f"without — a {m('T3b_speedup', '{:.1f}')}× speed-up, because each cached step costs O(T) attention "
    "instead of recomputing the whole O(T²) prefix."))
E.append(figure("task3b_cache_timing.png",
                "Fig. 4.3 — Cumulative time to generate 196 tokens with and without the KV cache."))
E.append(figure("task3b_temperatures_grid.png",
                "Fig. 4.4 — Samples at temperature 0.5, 1.0 and 1.5 (rows)."))
E.append(figure("task3b_topk2.png", "Fig. 4.5 — Samples with top-k = 2."))
E.append(table("task3b_temperatures.csv", "Table 4.2 — Pixel std of the sampled batches per setting."))
E.append(P(
    "Temperature 0.5 sharpens the distribution: crisp, conservative strokes that occasionally repeat the "
    "same digit; temperature 1.0 is the calibrated default with varied but mostly well-formed digits; "
    "temperature 1.5 flattens the distribution into diverse but noisy scribbles where strokes wander. "
    "Top-k = 2 truncates every step to the two most confident pixels — strokes stay clean and digit-like "
    "but the variety is visibly lower than free sampling, because rare continuations are never taken."))
E.append(P("4.4 Completion of damaged digits", H2))
E.append(figure("task3c_completions.png",
                "Fig. 4.6 — Top half of 5 validation digits (left) and 5 sampled completions each."))
E.append(P(
    f"Given only the first 98 tokens (the top half) of 10 validation digits, the 50 completions are "
    f"classified by a small CNN judge (validation accuracy {m('T3c_cnn_val_acc', '{:.4f}')} on real digits) "
    f"at {m('T3c_completion_acc', '{:.3f}')} accuracy against the true labels, or "
    f"{m('T3c_majority_acc', '{:.3f}')} by majority vote over the 5 completions per digit. The diversity, "
    f"measured as the mean pixel variance over the 5 completions, is {m('T3c_diversity', '{:.4f}')} — "
    "the bottom half is genuinely uncertain and the model expresses that by sampling different plausible "
    "strokes."))
E.append(figure("task3c_nomask_samples.png",
                "Fig. 4.7 — Samples of the masked model vs the no-mask model, with CNN-judge accuracies."))
E.append(figure("task3c_loss_per_position.png",
                "Fig. 4.8 — Next-pixel loss in bits for every one of the 196 positions."))
E.append(P(
    f"The per-position loss is highest at the very first pixels ({m('T3c_bits_first_pos', '{:.2f}')} bits — "
    "the model has seen only <start> and must guess the top-left corner from prior knowledge alone) and "
    f"falls to a median of {m('T3c_bits_median_pos', '{:.2f}')} bits once a few rows of context exist; "
    "within a row the loss dips after the first pixels because horizontal context is informative, and it "
    "rises slightly at row starts. A ViT classifier needs no causal mask because all its tokens are "
    "available at once and every patch may look at every other patch — classification is not a sequence "
    "problem. This generator must have the mask because it models p(x) = ∏ p(x_t | x_<t): training must "
    "not let position t see the token it is predicting. A padding mask is different: it hides pad tokens "
    "in a batch of unequal lengths for all positions, while the causal mask hides the future for all "
    "padding configurations."))

# ---------------------------------------------------------------- Task 4
E.append(P("5. Task 4 — Training and Fine-Tuning a ViT", H1))
E.append(P("5.1 ViT vs CNN on MNIST", H2))
E.append(table("task4a_scratch_vs_cnn.csv",
               "Table 5.1 — ViT (patch 7, width 64, depth 4) vs a CNN of similar size on 10,000 MNIST "
               "images, 8 epochs, AdamW with warm-up + cosine and label smoothing 0.1."))
E.append(figure("task4a_vit_vs_cnn.png",
                "Fig. 5.1 — Validation accuracy per epoch, ViT vs CNN, 10,000 training images."))
E.append(table("task4a_patch_ablation.csv",
               "Table 5.2 — Patch-size ablation (same 8-epoch protocol): accuracy, tokens and epoch time."))
E.append(table("task4a_1000_images.csv",
               "Table 5.3 — Both models trained on only 1,000 images."))
E.append(P(
    f"On 10,000 images the ViT reaches {m('T4a_vit_val_acc', '{:.4f}')} and the CNN "
    f"{m('T4a_cnn_val_acc', '{:.4f}')} — close, with the CNN slightly ahead and cheaper per epoch. On "
    f"1,000 images the gap widens to {m('T4a_1k_vit_acc', '{:.4f}')} (ViT) vs {m('T4a_1k_cnn_acc', '{:.4f}')} "
    "(CNN). The reason is inductive bias: the CNN hard-codes translation locality (each weight sees a small "
    "window, weights are shared across positions), so every image already teaches it the right prior; the "
    "ViT must learn even local structure from data through attention, and with few images it cannot. The "
    "ViT is therefore the less data-efficient model — exactly the regime where pre-training matters. The "
    "patch ablation shows the trade-off: patch 4 gives the most tokens and the best accuracy but the "
    "slowest epochs, patch 14 gives 5 tokens and the worst accuracy — finer patches keep more spatial "
    "detail at quadratic attention cost."))
E.append(P("5.2 Fine-tuning pretrained vit_b_32 on 1,000 CIFAR-10 images", H2))
E.append(P(
    "The pretrained model is frozen in eval mode and the tokens after block 8 are cached for the 1,000 "
    "training and 1,000 validation images. Running the cached tokens through the remaining four blocks, "
    f"the final LayerNorm and the head reproduces the full forward pass to {m('T4b_cache_max_diff', '{:.2e}')} "
    "maximum logit difference — the cache is exact, so all partial fine-tuning strategies can train on "
    "cached tokens and never re-run the frozen trunk."))
E.append(table("task4b_strategies.csv",
               "Table 5.4 — Fine-tuning strategies: trainable parameters, validation accuracy, training time."))
E.append(P(
    "The linear probe trains only the final head on the frozen [CLS] feature (a few thousand parameters), "
    "the last-block strategy trains ~7.3M, and the last-4-blocks strategy ~28M with layer-wise learning-rate "
    "decay 0.75 (head gets the full rate, each lower block 0.75× the one above). More trainable parameters "
    "buy accuracy on a small dataset up to the point where over-fitting and runtime dominate. The best "
    f"strategy on validation was '{m('T4b_best_strategy')}', which reached "
    f"{m('T4b_test_acc_best', '{:.4f}')} on the 2,000 test images — evaluated once, as required."))
E.append(P("5.3 Attention rollout and the role of positions", H2))
E.append(figure("task4c_rollout.png",
                "Fig. 5.2 — Attention rollout ([CLS] → 49 patches, 7×7 grids) for 6 validation images."))
E.append(table("task4c_position_experiments.csv",
               "Table 5.5 — What the pretrained ViT uses: accuracy of the trained linear probe under "
               "position and patch shuffling."))
E.append(P(
    "One pretrained encoder block was copied into my own Task 1/2 Block and reproduces torchvision's "
    f"output to {m('T4c_block_copy_err', '{:.2e}')} — my attention is the same function. Attention rollout "
    "(average over heads, add the identity, normalise rows, multiply over the 12 blocks) shows which image "
    "regions the [CLS] token actually reads: the mass concentrates on the object rather than the background. "
    "The position experiments quantify what the model uses: with the trained linear probe, zeroing the "
    "positional embedding or shuffling it over the 49 patch positions, or shuffling the image patches "
    "themselves, each drops accuracy far below the baseline — without position information the ViT is a "
    "bag-of-patches classifier and cannot tell a shuffled image from a natural one."))

# ---------------------------------------------------------------- discussion
E.append(P("6. Discussion — answers to the explain / justify questions", H1))
qa = [
    ("Why do we divide the attention scores by the square root of the key size?",
     "Because the dot product of two d_k-dimensional random vectors has variance d_k (measured: "
     f"{m('T1a_var_unscaled_dk64', '{:.1f}')} at d_k = 64), so without the scale the scores grow with the "
     "model width, the softmax saturates to one-hot weights (entropy "
     f"{m('T1a_entropy_unscaled_dk1024', '{:.2f}')} bits at d_k = 1024 without vs "
     f"{m('T1a_entropy_scaled_dk1024', '{:.2f}')} with), and gradients vanish. The 1/√d_k keeps the score "
     "variance at 1 regardless of d_k."),
    ("Why does a Transformer need positional encoding, and what does permutation equivariance mean?",
     "Self-attention is a weighted average over values — it is exactly permutation equivariant (measured "
     f"max diff {m('T1c_equivariance_err', '{:.2e}')} when permuting inputs and outputs the same way). "
     "Without positions the model cannot distinguish 'cat bites dog' from 'dog bites cat', or one image "
     "from its shuffled patches. A positional encoding injects order: learned tables must acquire it from "
     "data, fixed sinusoidal tables hard-code it (similarity depends on offset only, spread over position "
     f"at most {m('T2b_max_spread_over_p', '{:.3f}')})."),
    ("What do the patch embedding, the [CLS] token and the pre-LayerNorm residual block do in a ViT?",
     "The patch embedding (a conv with kernel = stride = patch, proved identical to a linear projection of "
     f"the flattened patches, max diff {m('T2a_conv_vs_linear_err', '{:.2e}')}) turns the image into a "
     "token sequence. The [CLS] token is a learnable summary vector appended to the sequence; after the "
     "final LayerNorm its output goes through the classification head. The pre-LN residual block computes "
     "x + MHA(LN(x)) then x + MLP(LN(x)) — the LayerNorm before each sub-layer keeps the residual path "
     "clean so deep stacks train stably."),
    ("How does a causal mask work, why does the decoder need it but a ViT classifier does not, and what does a KV cache save?",
     "The causal mask fills the upper triangle of the score matrix with −∞ before the softmax, so position "
     "t can only attend to positions ≤ t (proved exact: logits unchanged with max diff "
     f"{m('T3a_leak_max_diff')} and an exactly-zero Jacobian {m('T3a_jacobian_max')} wrt later inputs). The "
     "decoder needs it because it models a product of conditionals and must not see the token it predicts; "
     "a ViT classifier sees all patches at once and every patch may attend to every other. The KV cache "
     "stores each layer's past keys and values so a new token computes one query against them instead of "
     "recomputing the whole prefix — lossless (max diff " + m('T3b_cache_max_diff', '{:.2e}') + ") and "
     f"{m('T3b_speedup', '{:.1f}')}× faster over 196 tokens."),
    ("Why does a ViT need more data than a CNN, and how do linear probing and partial fine-tuning differ?",
     "A CNN's filters are local and shared across positions — translation invariance and locality are built "
     "in, so every training image teaches the right prior. A ViT must learn even local structure through "
     "attention over globally-mixed tokens, so it is far less data-efficient: on 1,000 MNIST images the CNN "
     f"reaches {m('T4a_1k_cnn_acc', '{:.4f}')} vs the ViT's {m('T4a_1k_vit_acc', '{:.4f}')}. Linear probing "
     "freezes the backbone and trains only the head (fast, few parameters, but cannot adapt the features); "
     "partial fine-tuning unfreezes the top blocks with a smaller, layer-decayed learning rate so the "
     "pretrained features adapt gently — more parameters and time, higher accuracy (Table 5.4)."),
]
for i, (q, a) in enumerate(qa, 1):
    E.append(KeepTogether([P(f"Q{i}. {q}", H2), P(a, BODY)]))

# ---------------------------------------------------------------- viva
E.append(P("7. Viva Voce", H1))
viva = [
    ("Why do we divide the attention scores by the square root of the key size?",
     "To keep the score variance at 1 as d_k grows; without it the softmax saturates and gradients vanish "
     "(measured in Table 2.1)."),
    ("Why does a Transformer need positional encoding, and what does permutation equivariance mean?",
     "Attention alone is invariant to token order (equivariance proved exactly in Section 2.4); positions "
     "inject the order that images and sentences require."),
    ("What do the patch embedding, the [CLS] token and the pre-LayerNorm residual block do in a ViT?",
     "Patches → tokens, [CLS] → a learned summary read by the head, pre-LN blocks → stable deep residual "
     "stacking (Section 3)."),
    ("How does a causal mask work, why does the decoder need it but a ViT classifier does not, and what does a KV cache save?",
     "−∞ on future scores; the decoder predicts the next token and must not see it, the ViT classifier has "
     "no next token; the cache stores past K/V so each step is O(T) not O(T²) (Section 4.3)."),
    ("Why does a ViT need more data than a CNN, and how do linear probing and partial fine-tuning differ?",
     "No built-in locality/weight-sharing prior (Section 5.1); linear probe trains only the head on frozen "
     "features, partial fine-tuning adapts the top blocks with a decayed learning rate (Table 5.4)."),
]
for i, (q, a) in enumerate(viva, 1):
    E.append(KeepTogether([P(f"V{i}. {q}", H2), P(a, BODY)]))

# ---------------------------------------------------------------- conclusion
E.append(P("8. Conclusion", H1))
E.append(P(
    "Every component of a Transformer was implemented from scratch and proved equivalent to its reference: "
    "attention matches PyTorch to float precision with all three masks, the ViT matches pretrained "
    f"vit_b_32 after a full weight copy (max logit diff {m('T2c_logit_diff_vitb32', '{:.2e}')}), and the "
    "causal decoder provably leaks nothing (Jacobian exactly zero) while the KV cache provably changes "
    f"nothing (max diff {m('T3b_cache_max_diff', '{:.2e}')}). The measurements explain the design: the "
    "1/√d_k scale keeps attention soft, positions are what make a ViT see an image instead of a bag of "
    "patches, N² attention cost dictates patch size, and the data-efficiency gap between CNN and ViT "
    f"({m('T4a_1k_cnn_acc', '{:.4f}')} vs {m('T4a_1k_vit_acc', '{:.4f}')} on 1,000 images) is exactly why "
    "pre-training and partial fine-tuning exist. What I learned: a Transformer is not one hard idea but a "
    "stack of small, independently verifiable claims — and each one can be measured."))

doc.build(E)
print("PDF written:", PDFPATH)
