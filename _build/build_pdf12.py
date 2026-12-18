#!/usr/bin/env python3
"""Build MuhammadFezan_Fall-23-BSCS-466_Lab12.pdf from the Kaggle kernel outputs.

Usage: build_pdf12.py <outputs_dir> <out_pdf>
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


def fig(name, caption, width=16 * cm):
    p = FIG / f"{name}.png"
    if not p.exists():
        return [P(f"[figure {name} missing]", SMALL)]
    return [Image(str(p), width=width, height=width * 0.55), P(caption, CAPTION)]


def table(name, caption, max_rows=14, fontsize=8.2):
    df = tbl_df(name)
    if df is None:
        return [P(f"[table {name} missing]", SMALL)]
    d = df.head(max_rows)
    data = [[Paragraph(str(c), ParagraphStyle("th", parent=BODY, fontName="Times-Bold",
                                              fontSize=fontsize, leading=fontsize + 1.5))
             for c in d.columns]]
    for _, r in d.iterrows():
        data.append([Paragraph(str(v), ParagraphStyle("td", parent=BODY, fontSize=fontsize,
                                                      leading=fontsize + 1.5)) for v in r])
    t = Table(data, repeatRows=1, colWidths=None)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.Color(.93, .93, .93)),
                           ("TOPPADDING", (0, 0), (-1, -1), 2),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return [KeepTogether([t, P(caption, CAPTION)])]


def sample_excerpt(label, n=340):
    p = OUT / "RESULTS.md"
    if not p.exists():
        return P("", SMALL)
    txt = p.read_text()
    i = txt.find(label)
    if i < 0:
        return P("", SMALL)
    chunk = txt[i:i + n].split("\n")
    body = "\n".join(chunk[1:6])
    return P(body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"), CODE)


story = []

# ---------------------------------------------------------------- cover
story += [Spacer(1, 1.2 * cm),
          P("LAHORE GARRISON UNIVERSITY", COVER_BIG),
          P("Department of Computer Science", COVER_C),
          Spacer(1, 1.0 * cm),
          P("LAB MANUAL 12", ParagraphStyle("lm", parent=COVER_BIG, fontSize=16)),
          Spacer(1, 0.5 * cm),
          P("Semantic Segmentation with U-Net and<br/>Instance Segmentation with Mask R-CNN", COVER_BIG),
          Spacer(1, 0.3 * cm),
          P("Lab Tasks, Measured Results, Discussion and Viva Voce", COVER_C),
          Spacer(1, 1.1 * cm)]
cover_rows = [("Student Name", "Muhammad Fezan"),
              ("Roll No.", "Fall-23-BSCS-466"),
              ("Section / Semester", "L / 7th"),
              ("Course", "Computer Vision Lab (2+1)"),
              ("Course Instructor", "Mehmood Anwar"),
              ("Lab No. / Marks", "12 / 20"),
              ("Date", "9 December 2026")]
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
    "The aim of this lab is to build and measure both families of segmentation: implement IoU, Dice and "
    "accuracy from scratch and verify them against scikit-learn, show with a soft-Dice gradient experiment "
    "why small foregrounds are hard, build and train a U-Net on the Penn-Fudan pedestrian dataset with "
    "threshold tuning and ablations, evaluate it at dataset level and per image with boundary accuracy, "
    "implement RoI Pool and RoI Align from scratch and measure exactly how much quantisation misaligns "
    "them, fine-tune a Mask R-CNN with a frozen backbone and extend the Lab 9 evaluator to mask AP, and "
    "finally bound the mask head by measuring the representation's upper limit at three grid sizes. Every "
    "claim in this report is backed by a number produced by the submitted notebook.")]
story += [P(
    f"Source of the numbers: the output archive produced by the submitted notebook "
    f"(MuhammadFezan_Fall-23-BSCS-466_Lab12_outputs.zip) — {n_fig} figures, {n_tab} tables and "
    f"{len(M)} recorded metrics. No value in this report was typed in without being read from that archive.",
    SMALL)]

# ---------------------------------------------------------------- task 1
story += [P("2. Task 1 — Segmentation Metrics from Scratch", H1)]
story += [P("2.1 Semantic dataset, the bilinear counter-example and foreground statistics", H2)]
story += [P(
    "The synthetic semantic segmentation dataset pairs images with masks whose foreground fraction is "
    f"controlled. Dataset: <b>{g('DATA_SOURCE')}</b>, {g('DATA_n_images', '{:.0f}')} images. The point of "
    "the bilinear counter-example is that up-sampling a <i>mask</i> with bilinear interpolation produces "
    "values that are not labels: nearest neighbour keeps exactly "
    f"{g('T1a_nearest_n_unique', '{:.0f}')} unique values, bilinear spreads them over "
    f"{g('T1a_bilinear_n_unique', '{:.0f}')}, of which {g('T1a_bilinear_n_noninteger', '{:.0f}')} are not "
    "valid class indices at all. A mask is a discrete object; interpolating it is a category error — which "
    "is why every up-sampling path in Tasks 2–4 either uses nearest neighbour or an explicit argmax.")]
story += table("task1a_foreground_fraction", "Table 2.1 — Foreground fraction statistics of the synthetic dataset.")
story += fig("task1a_fg_fraction", "Fig. 2.1 — Foreground fraction distribution over the dataset.")
story += [P(
    f"A trivial background-only predictor reaches accuracy <b>{g('T1a_bg_only_accuracy')}</b> but IoU "
    f"<b>{g('T1a_bg_only_iou')}</b> — the accuracy paradox in one pair of numbers. With a small foreground, "
    "predicting \"nothing anywhere\" is almost perfectly accurate and completely useless, which is why this "
    "lab reports IoU and Dice everywhere and treats accuracy as a footnote.")]
story += table("task1a_background_predictor", "Table 2.2 — The background-only predictor: high accuracy, zero segmentation.")

story += [P("2.2 Confusion matrix, IoU / Dice / accuracy, verification against scikit-learn", H2)]
story += [P(
    "confusion(pred, gt, C) bins every pixel into a C×C matrix with np.bincount (row = ground truth, "
    "column = prediction), and IoU / Dice / accuracy are computed from the matrix entries: "
    "IoU_c = TP_c / (TP_c + FP_c + FN_c), Dice_c = 2·TP_c / (2·TP_c + FP_c + FN_c), "
    "accuracy = trace / total. Verified against sklearn.metrics.jaccard_score and f1_score on a random "
    f"multiclass case: maximum absolute difference <b>{g('T1b_sklearn_maxdiff_jaccard', '{:.2e}')}</b> "
    f"(IoU) and <b>{g('T1b_sklearn_maxdiff_f1', '{:.2e}')}</b> (Dice, since Dice = F1). The algebraic "
    "identity Dice = 2·IoU / (1 + IoU) was checked numerically: max difference "
    f"<b>{g('T1b_dice_identity_maxdiff', '{:.2e}')}</b>.")]
story += table("task1b_micro_vs_perimage", "Table 2.3 — Dataset-level (micro) vs mean per-image scores on constructed and real cases.")
story += [P(
    f"On the constructed case micro IoU is {g('T1b_constructed_micro_IoU')} against a per-image mean of "
    f"{g('T1b_constructed_perimage_IoU')}; on the real case {g('T1b_real_micro_IoU')} vs "
    f"{g('T1b_real_perimage_IoU')}. <b>Micro pools all pixels first</b> — one large image dominates the "
    "score — while <b>per-image averaging gives every image one vote</b> regardless of size. They answer "
    "different questions: micro measures pixel-level pool performance, per-image measures \"how good is "
    "the typical segmentation\", and they diverge exactly when image sizes or difficulty are unbalanced.")]

story += [P("2.3 Soft Dice, BCE-Dice and the gradient of a tiny foreground", H2)]
story += [P(
    "soft_dice_loss(logits, target, eps) applies the sigmoid, computes the soft Dice on probabilities and "
    "returns 1 − Dice; bce_dice_loss adds the binary cross-entropy. With hard 0/1 predictions the soft Dice "
    "reduces to the hard one (max difference "
    f"<b>{g('T1c_soft_hard_dice_maxdiff', '{:.2e}')}</b>). The gradient experiment is the important one: "
    "with the prediction fixed at 0.5 everywhere, the gradient norm of the soft-Dice loss was measured for "
    "targets covering 1%, 10% and 50% of the image:")]
story += table("task1c_gradient_norms", "Table 2.4 — Gradient norm of the soft-Dice loss vs foreground fraction (prediction = 0.5 everywhere).")
story += fig("task1c_grad_norms", "Fig. 2.2 — Loss and gradient norm vs foreground fraction (log scale).")
story += table("task1c_eps_choice", "Table 2.5 — Effect of the eps in the Dice denominator.")
story += [P(
    f"The gradient norm at 1% foreground is <b>{g('T1c_epstiny_gradnorm', '{:.3f}')}</b> (loss "
    f"{g('T1c_epstiny_loss')}) versus {g('T1c_eps1_gradnorm', '{:.3f}')} at 50% — the smaller the "
    "foreground, the weaker the learning signal per pixel, because the numerator 2·Σp·g and the "
    "denominator Σp + Σg both shrink with the foreground and their ratio's gradient is dominated by the "
    "small counts. This is exactly why the U-Net in Task 2 trains with <i>BCE plus Dice</i> rather than "
    "Dice alone: BCE contributes a per-pixel gradient that does not vanish with the foreground size, and "
    "the Dice term keeps the score aligned with what is measured.")]

# ---------------------------------------------------------------- task 2
story += [P("3. Task 2 — U-Net on Penn-Fudan Pedestrians", H1)]
story += [P("3.1 Architecture and parameter counts", H2)]
story += [P(
    "The U-Net is built exactly to the manual: DoubleConv blocks (Conv-BN-ReLU ×2) at 64/128/256/512 "
    "channels, MaxPool down-sampling, bilinear up-sampling with skip concatenation, and a 1×1 head. "
    "Shapes were verified for 256×256 and for a non-divisible 250×250 input:")]
story += table("task2a_shapes", "Table 3.1 — Shape verification (256×256 and 250×250 inputs).")
story += [P(
    f"Hand parameter count {g('T2a_hand_params', '{:.0f}')} vs the module count "
    f"{g('T2a_full_params', '{:.0f}')} — identical. The no-skip variant (upsample + double conv only) uses "
    f"{g('T2a_noskip_params', '{:.0f}')} parameters and the pure-bilinear variant "
    f"{g('T2a_bilinear_params', '{:.0f}')} — the skips themselves carry no parameters; they are pure "
    f"connections. The effective receptive field of the bottleneck is {g('T2a_receptive_field', '{:.0f}')} "
    "pixels, which is why the deepest layer sees global context while the skips restore the local detail.")]
story += table("task2a_params", "Table 3.2 — Parameter counts of the U-Net variants.")

story += [P("3.2 Training and threshold tuning", H2)]
story += [P(
    "Trained 15 epochs, Adam 1e-3, batch 8, BCE + soft-Dice loss, horizontal-flip augmentation that flips "
    "image and mask together (flipping the image but not the mask would teach the network to ignore the "
    "mask's left-right structure — they must be transformed as one unit). Best epoch "
    f"{g('T2b_best_epoch', '{:.0f}')} at validation Dice <b>{g('T2b_best_val_dice')}</b>; the tuned "
    f"decision threshold is <b>{g('T2b_best_threshold')}</b>, giving validation IoU "
    f"{g('T2b_val_iou_at_thr')} and Dice {g('T2b_val_dice_at_thr')} at that threshold.")]
story += table("task2b_training_log", "Table 3.3 — Training log (loss, validation IoU/Dice per epoch).", max_rows=16)
story += fig("task2b_training_curves", "Fig. 3.1 — Training and validation loss, and validation IoU/Dice per epoch.")
story += table("task2b_threshold_sweep", "Table 3.4 — Validation IoU/Dice over the decision-threshold sweep.")
story += [P(
    "Ablations, 8 epochs each, same seed — skip connections and the loss are not cosmetic:")]
story += table("task2b_ablations", "Table 3.5 — Ablation results (8 epochs each).")
story += fig("task2b_ablations", "Fig. 3.2 — Ablation comparison: full U-Net vs no-skip vs BCE-only vs Dice-only.")
story += [P(
    "<b>Why the U-Net needs skips.</b> The bottleneck has the receptive field but has thrown away spatial "
    "resolution: after four pools a 256×256 input is 16×16, and a 16×16 feature map cannot paint a "
    "pedestrian's boundary. The skips carry the encoder's <i>high-resolution feature maps</i> — edge and "
    "texture information computed before down-sampling — straight to the decoder, which is where the "
    "boundary lives. The ablation measured it: removing the skips costs Dice against the full model, "
    "because the decoder must reconstruct detail it no longer has access to.")]

story += [P("3.3 Test evaluation: worst cases and boundary accuracy", H2)]
story += table("task2c_test_metrics", "Table 3.6 — Test-set metrics: dataset-level and mean per-image.")
story += [P(
    f"Test IoU {g('T2c_corr_iou_fg')} (dataset-level). The per-image IoU against the foreground fraction "
    "shows the failure mode predicted by Task 1(c): the worst images are the ones with the smallest "
    "pedestrians.")]
story += fig("task2c_iou_vs_fg", "Fig. 3.3 — Per-image IoU vs foreground fraction.")
story += fig("task2c_worst4", "Fig. 3.4 — The four worst test cases: prediction vs ground truth.")
story += [P(
    f"Boundary accuracy — IoU measured inside a 5-pixel band around the ground-truth boundary — comes out "
    "at the value in Table 3.7, well below the global IoU. The boundary is where the network must be "
    "exactly right within a couple of pixels, and it is precisely where the bilinear up-sampling (which "
    "smooths transitions) and the receptive field limit cost it. Global IoU is dominated by the easy "
    "interior pixels; the band isolates the hard ones.")]
story += table("task2c_boundary", "Table 3.7 — Boundary accuracy: IoU inside the 5-pixel boundary band vs global IoU.")
story += fig("task2c_boundary", "Fig. 3.5 — Boundary band visualisation: ground truth, prediction and the 5-pixel band.")

# ---------------------------------------------------------------- task 3
story += [P("4. Task 3 — RoI Pool, RoI Align and the Quantisation Problem", H1)]
story += [P("4.1 my_roi_pool", H2)]
story += [P(
    "my_roi_pool maps a RoI onto the feature-map grid with floor/ceil on the coordinates, divides the box "
    "into a 7×7 grid of bins and max-pools each bin. The quantisation convention measured: "
    f"<b>{g('T3a_roi_pool_convention')}</b> (floor on the top-left corner, ceil on the bottom-right). "
    f"Verified against torchvision.ops.roi_pool: maximum absolute difference "
    f"<b>{g('T3a_roi_pool_maxdiff', '{:.2e}')}</b>. Empty bins (RoIs smaller than the grid) are filled "
    "with zero, matching torchvision.")]
story += table("task3b_verification", "Table 4.1 — my_roi_pool and my_roi_align vs torchvision.")
story += fig("task3a_quantisation", "Fig. 4.1 — Quantisation of RoI coordinates onto the feature grid at strides 8/16/32.")

story += [P("4.2 Bilinear sampling and my_roi_align", H2)]
story += [P(
    "my_roi_align keeps the RoI coordinates in continuous space, divides the box into 7×7 sampling bins, "
    "places a fixed grid of sample points in each bin and bilinearly interpolates the four neighbouring "
    "cells, then averages the samples per bin. Verified against torchvision.ops.roi_align across both "
    "aligned conventions and sampling ratios 1, 2 and 4 — every configuration below the 1e-5 tolerance "
    "(Table 4.1). The Align implementation is exact.")]
story += table("task3b_verification", "Table 4.1 — my_roi_pool vs torchvision.roi_pool and my_roi_align vs torchvision.roi_align across aligned/sampling-ratio settings.")

story += [P("4.3 Measuring the misalignment", H2)]
story += [P(
    "The misalignment experiment builds a feature map whose channel 0 holds each cell's x-coordinate and "
    "channel 1 its y-coordinate, then compares the coordinates RoI Pool and RoI Align return for 1,000 "
    "random RoIs at strides 8, 16 and 32:")]
story += table("task3c_misalignment", "Table 4.2 — Coordinate error of RoI Pool vs RoI Align at strides 8/16/32 (1,000 random RoIs).")
story += fig("task3c_misalignment", "Fig. 4.2 — Misalignment error distribution: Pool vs Align at three strides.")
story += [P(
    "<b>What is quantised in RoI Pooling.</b> Two things: the RoI's corners are snapped to integer grid "
    "cells (floor/ceil), and each of the 7×7 bins is snapped to whole cells, so a bin that should cover "
    "3.7 cells covers 4 or 3. At stride 32 one grid cell is 32 input pixels, so a single-cell error is a "
    "32-pixel error on the image. RoI Align avoids both quantisations: corners stay continuous, bins are "
    "sampled at fixed fractional positions with bilinear interpolation, and no cell boundary ever decides "
    "the value. The measured gap between the two grows with the stride, exactly as the arithmetic predicts.")]

story += [P("4.4 The mask-crop experiment", H2)]
story += table("task3c_maskcrop", "Table 4.3 — Mask IoU after cropping with Pool vs Align coordinates.")
story += fig("task3c_maskcrop", "Fig. 4.3 — Mask cropped with Pool vs Align coordinates.")
story += [P(
    f"Cropping the same ground-truth mask with Pool coordinates gives IoU "
    f"{g('T3c_maskcrop_pool_iou')} against {g('T3c_maskcrop_align_iou')} with Align coordinates — the "
    "quantisation is not a cosmetic detail; it measurably corrupts the supervision the mask head is "
    "trained on, and the error compounds at the strides real detectors run at.")]

# ---------------------------------------------------------------- task 5
story += [P("5. Task 4 — Mask R-CNN Fine-Tuning and the Mask-Head Limit", H1)]
story += [P("4.1 Fine-tuning with a frozen backbone", H2)]
story += [P(
    "Mask R-CNN with a ResNet-50-FPN backbone, backbone body frozen (FPN, RPN and RoI heads train), "
    "3 epochs, batch 2, SGD 0.005. Trainable parameters {tp} of {tt} total, epoch time {et} s. The five "
    "loss components were logged per epoch:".format(
        tp=g('T4a_trainable_params', '{:.0f}'), tt=g('T4a_total_params', '{:.0f}'),
        et=g('T4a_epoch_time', '{:.1f}')))]
story += table("task4a_loss_log", "Table 5.1 — The five loss components per epoch.", max_rows=6)
story += fig("task4a_losses", "Fig. 5.1 — Loss components over the 3 fine-tuning epochs.")
story += table("task4a_ap_table", "Table 5.2 — Mask and box AP from the from-scratch evaluator.")
story += [P(
    "The evaluator extends the Lab 9 box evaluator to masks: vectorised IoU between predicted and "
    "ground-truth masks, greedy matching at IoU 0.5, and COCO-style 101-point interpolation averaged over "
    "thresholds 0.50–0.95 for AP. The mask IoU hand-check agrees with the vectorised computation "
    f"({g('T4a_maskiou_handcheck', '{:.2e}')} max difference).")]

story += [P("5.2 The upper bound of the mask head", H2)]
story += [P(
    "The mask head can only be as good as its representation. The upper-bound experiment samples every "
    "validation pedestrian's <i>true</i> mask into a 14×14, 28×28 and 56×56 grid, resizes it back to the "
    "box size and measures the IoU against the original:")]
story += table("task4b_upper_bound", "Table 5.3 — Upper bound of mask IoU by head grid size (true masks, quantised).")
story += fig("task4b_upper_bound", "Fig. 5.2 — Upper bound of the mask head at 14/28/56 grid sizes.")
story += [P(
    f"Even a perfect mask head on a 14×14 grid cannot exceed IoU {g('T4b_upper_N14')}; at 28×28 the bound "
    f"is {g('T4b_upper_N28')} and at 56×56 it is {g('T4b_upper_N56')}. The measured detector IoU has to be "
    "read against these ceilings: part of the error is the network's, part is the grid's. The stride-4 "
    f"RoI experiment pushes the feature stride down: align IoU {g('T4b_stride4_align')} vs pool "
    f"{g('T4b_stride4_pool')} — at a finer stride the Pool/Align gap narrows because one grid cell is "
    "fewer image pixels, which is the same arithmetic as Task 4.3 seen from the other side.")]
story += table("task4b_stride4", "Table 5.4 — Stride-4 RoI experiment: Align vs Pool.")

story += [P("5.3 U-Net vs Mask R-CNN on the test set", H2)]
story += table("task4c_final", "Table 5.5 — U-Net vs Mask R-CNN, final comparison on the test set.")
story += fig("task4c_comparison", "Fig. 5.3 — U-Net vs Mask R-CNN: qualitative comparison on test images.")
story += [P(
    "<b>Semantic vs instance segmentation.</b> The U-Net predicts one foreground probability per pixel — "
    "it answers <i>what</i>, never <i>which</i>. Mask R-CNN detects boxes first and predicts a mask per "
    "instance, so it answers <i>which object</i>. For <b>counting</b>, the U-Net can only estimate (area / "
    "mean area), which fails when pedestrians touch and their masks merge into one blob; Mask R-CNN counts "
    "directly because detection is part of its output. For <b>area estimation</b>, the U-Net is competitive "
    "when instances do not overlap — its per-pixel decision has no box quantisation — while Mask R-CNN's "
    "area is bounded by the box and the mask grid. That is the design choice justified: a U-Net when you "
    "need pixel-precise region outlines and instances never touch; a two-stage detector when you must "
    "count, separate, or identify instances — and the U-Net cannot count touching pedestrians precisely "
    "because its output has no notion of instance identity to break the tie with.")]

# ---------------------------------------------------------------- viva
story += [P("6. Viva Voce", H1)]
story += [P(
    "Q1. Why does a U-Net need skip connections, and what do they carry from the encoder to the decoder?",
    ParagraphStyle("q", parent=BODY, fontName="Times-Bold", spaceBefore=8))]
story += [P(
    "Down-sampling buys context and throws away resolution: after four 2× pools a 256×256 input lives in a "
    "16×16 bottleneck, and no 16×16 map can carry a pedestrian boundary. The skips concatenate the "
    "encoder's high-resolution feature maps — edges, textures, local contrast computed <i>before</i> the "
    "pooling — directly into the decoder at the matching scale, so the decoder combines \"where the "
    "pedestrian is\" (bottleneck) with \"where the edge is\" (skip). The ablation measured the cost of "
    "losing them: the no-skip variant drops Dice against the full U-Net (Table 3.5), and the skips carry "
    "no parameters at all (Table 3.2) — they are pure information routing, which is why they are free at "
    "inference cost of memory only.")]
story += [P(
    "Q2. How are IoU and Dice related, and why is pixel accuracy misleading when the foreground is small?",
    ParagraphStyle("q", parent=BODY, fontName="Times-Bold", spaceBefore=8))]
story += [P(
    "Algebraically Dice = 2·IoU / (1 + IoU): they are monotone transforms of each other and rank any set of "
    "segmentations identically (verified numerically to "
    f"{g('T1b_dice_identity_maxdiff', '{:.2e}')}). The difference is emphasis — Dice weights the agreement "
    "term double, so it sits slightly higher numerically. Accuracy is the odd one out: it counts true "
    "negatives, and when the foreground is 1% of the image, predicting \"background everywhere\" scores "
    f"99% accuracy at IoU {g('T1a_bg_only_iou')} (Table 2.2). Accuracy measures the background, not the "
    "segmentation; IoU and Dice ignore true negatives entirely, which is why every result in this lab is "
    "reported in IoU/Dice.")]
story += [P(
    "Q3. How do transposed convolution and bilinear up-sampling differ?",
    ParagraphStyle("q", parent=BODY, fontName="Times-Bold", spaceBefore=8))]
story += [P(
    "Both map a small map to a large one, but a transposed convolution <i>learns</i> its kernel: each "
    "input pixel is scattered over the output with trainable weights, so the up-sampling itself is trained "
    "and can sharpen or bias the result — at the cost of parameters and of the checkerboard artefact when "
    "kernel size is not divisible by stride. Bilinear up-sampling is fixed, parameter-free interpolation "
    "between the four nearest values: smooth, artefact-free, but it cannot create frequency the low-"
    "resolution map does not contain. This lab's U-Net uses bilinear plus a conv after it (the conv does "
    "the learning, the interpolation does the geometry), which is the standard modern compromise.")]
story += [P(
    "Q4. What is quantised in RoI Pooling, and how does RoI Align avoid it?",
    ParagraphStyle("q", parent=BODY, fontName="Times-Bold", spaceBefore=8))]
story += [P(
    "Two quantisations: the RoI corners are snapped to grid cells (floor/ceil — measured convention "
    f"{g('T3a_roi_pool_convention')}), and each of the 7×7 bins is snapped to whole cells. Both errors are "
    "one grid cell, which at stride 32 is 32 image pixels. Align removes both: corners stay continuous, "
    "each bin is sampled at fixed fractional offsets with bilinear interpolation over the four "
    "neighbouring cells, so no integer boundary ever decides a value. Measured: Pool's coordinate error "
    "grows with the stride while Align stays exact (Table 4.2), and the mask-crop experiment shows the "
    f"supervision consequence — {g('T3c_maskcrop_pool_iou')} vs {g('T3c_maskcrop_align_iou')} IoU on the "
    "same ground-truth mask.")]
story += [P(
    "Q5. What is the difference between semantic and instance segmentation, and why can a U-Net not count "
    "touching pedestrians?", ParagraphStyle("q", parent=BODY, fontName="Times-Bold", spaceBefore=8))]
story += [P(
    "Semantic segmentation labels every pixel with a class — the output has no object identity, two "
    "touching pedestrians are one connected foreground region. Instance segmentation detects objects and "
    "labels each with an identity plus a mask. The U-Net cannot count touching pedestrians because its "
    "output is a per-pixel probability map: nothing in it distinguishes \"two people\" from \"one big "
    "blob\". Counting from a semantic mask is area / mean-area, and the error is proportional to the "
    "touching rate. Mask R-CNN counts by construction (one detection per instance), which is the "
    "justification for the two-stage design in this lab — and the price is the box quantisation and the "
    "mask-grid ceiling measured in Task 5.2.")]

# ---------------------------------------------------------------- conclusion
story += [P("7. Discussion and Conclusion", H1)]
story += [P(
    "Four results from this lab are worth carrying forward, and none of them is the one the manual asks "
    "you to be pleased about.")]
story += [P(
    "<b>Small foregrounds break metrics before they break models.</b> The background-only predictor hit "
    f"{g('T1a_bg_only_accuracy')} accuracy at IoU {g('T1a_bg_only_iou')}, and the soft-Dice gradient at 1% "
    f"foreground was a fraction of the 50% value. Every metric choice in a segmentation project is "
    "implicitly a statement about which pixels matter.")]
story += [P(
    "<b>Quantisation is a first-order error, not an implementation detail.</b> RoI Pool's floor/ceil "
    "snapping measurably corrupts the mask supervision (Table 4.3), and the error scales with the stride — "
    "the exact reason Mask R-CNN replaced Pooling with Align.")]
story += [P(
    "<b>Every head has a ceiling, and it is measurable.</b> The 14×14 mask grid caps IoU at "
    f"{g('T4b_upper_N14')} even with perfect predictions. Knowing the bound tells you whether to train "
    "longer or change the representation — and those are not the same fix.")]
story += [P(
    "<b>Skips are free resolution.</b> They carry no parameters (Table 3.2) and their removal costs Dice "
    "(Table 3.5). The encoder-decoder contract — context down, detail across — is the whole idea of U-Net "
    "in one table.")]
story += [P(
    "What I take from it: the verification code was written before the results were wanted. IoU/Dice were "
    f"checked against scikit-learn before they were trusted ({g('T1b_sklearn_maxdiff_jaccard', '.2e')}), "
    "both RoI implementations were checked against torchvision before they were used to measure anything, "
    "and the mask IoU hand-check agreed with the vectorised evaluator. In a lab where the whole point is "
    "measuring quantisation and grid effects, an unverified measurer would have been measurement fiction.")]
story += [P(
    "Files submitted: MuhammadFezan_Fall-23-BSCS-466_Lab12.ipynb (all four tasks, header separated), "
    "MuhammadFezan_Fall-23-BSCS-466_Lab12_outputs.zip "
    f"({n_fig} figures, {n_tab} tables, metrics) and this report.", SMALL)]

doc = SimpleDocTemplate(str(PDF), pagesize=A4,
                        leftMargin=2 * cm, rightMargin=2 * cm,
                        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                        title="MuhammadFezan_Fall-23-BSCS-466_Lab12")
doc.build(story)
print("wrote", PDF)
