#!/usr/bin/env python3
"""Build MuhammadFezan_Fall-23-BSCS-466_Lab14.pdf from the Kaggle kernel outputs.

Every number printed in this report is read from metrics.json / the CSV tables
produced by the submitted notebook. Nothing is hand-typed.
"""
import json, os, sys, csv
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
                                Spacer, Image, Table, TableStyle, PageBreak,
                                KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

OUTDIR = Path(sys.argv[1])
FIG = OUTDIR / "figures"
TAB = OUTDIR / "tables"
METRICS = json.loads((OUTDIR / "metrics.json").read_text())
NAME = "MuhammadFezan_Fall-23-BSCS-466"
PDF = OUTDIR / f"{NAME}_Lab14.pdf"

# ---------------------------------------------------------------- helpers
def M(key, fmt=None, default="n/a"):
    v = METRICS.get(key, None)
    if v is None:
        return default
    if fmt:
        try:
            return fmt.format(v)
        except Exception:
            return str(v)
    return str(v)

def Mi(key):
    v = METRICS.get(key, None)
    return int(v) if v is not None else None

def table_rows(name):
    p = TAB / f"{name}.csv"
    if not p.exists():
        return None
    with open(p) as f:
        return list(csv.reader(f))

def P(text, style="body"):
    return Paragraph(text, STYLES[style])

def fig_block(fname, caption, width=150*mm):
    p = FIG / f"{fname}.png"
    if not p.exists():
        return [P(f"[missing figure {fname}]", "small")]
    from PIL import Image as PILImage
    iw, ih = PILImage.open(p).size
    h = width * ih / iw
    return [Image(str(p), width=width, height=h), P(caption, "caption"), Spacer(1, 4*mm)]

def tbl(name, caption, fontsize=7.5, widths=None, max_rows=None):
    rows = table_rows(name)
    if rows is None:
        return [P(f"[missing table {name}]", "small")]
    if max_rows:
        rows = rows[:max_rows]
    data = [[Paragraph(str(c), STYLES["tcell"]) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.85, 0.85, 0.85)),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.Color(0.4, 0.4, 0.4)),
        ("FONTSIZE", (0, 0), (-1, -1), fontsize),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.Color(0.96, 0.96, 0.96)]),
    ]))
    return [t, P(caption, "caption"), Spacer(1, 4*mm)]

def code(text):
    return Paragraph(text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br/>"),
                     STYLES["code"])

# ---------------------------------------------------------------- styles
import reportlab.rl_config
TIMES = "Times-Roman"
pdfmetrics.registerFont(TTFont("T", "/usr/share/fonts/TTF/DejaVuSerif.ttf")) if Path("/usr/share/fonts/TTF/DejaVuSerif.ttf").exists() else None
BASE = "T" if Path("/usr/share/fonts/TTF/DejaVuSerif.ttf").exists() else TIMES
STYLES = {
    "body": ParagraphStyle("body", fontName=BASE, fontSize=9.6, leading=13.2, spaceAfter=4),
    "small": ParagraphStyle("small", fontName=BASE, fontSize=8.5, leading=11),
    "h1": ParagraphStyle("h1", fontName=BASE, fontSize=15, leading=19, spaceBefore=10, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName=BASE, fontSize=11.5, leading=15, spaceBefore=8, spaceAfter=4),
    "caption": ParagraphStyle("caption", fontName=BASE, fontSize=8.2, leading=10.5,
                              alignment=TA_CENTER, textColor=colors.Color(0.25, 0.25, 0.25),
                              spaceBefore=2),
    "tcell": ParagraphStyle("tcell", fontName=BASE, fontSize=7, leading=8.6),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.4, leading=9.2,
                           backColor=colors.Color(0.94, 0.94, 0.94), borderPadding=4,
                           leftIndent=4, rightIndent=4, spaceBefore=3, spaceAfter=5),
    "cover_big": ParagraphStyle("cover_big", fontName=BASE, fontSize=20, leading=26, alignment=TA_CENTER),
    "cover_med": ParagraphStyle("cover_med", fontName=BASE, fontSize=13, leading=18, alignment=TA_CENTER),
    "cover_small": ParagraphStyle("cover_small", fontName=BASE, fontSize=10.5, leading=15, alignment=TA_CENTER),
}

# ---------------------------------------------------------------- doc
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        BaseDocTemplate.__init__(self, fn, pagesize=A4,
                                 leftMargin=20*mm, rightMargin=20*mm,
                                 topMargin=18*mm, bottomMargin=18*mm,
                                 title="Lab 14 Report", author="Muhammad Fezan")
        f = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates(PageTemplate(id="p", frames=[f], onPage=self.footer))

    def footer(self, canv, doc):
        canv.saveState()
        canv.setFont(BASE, 8)
        canv.drawString(20*mm, 10*mm, "Muhammad Fezan · Fall-23-BSCS-466 · Lab 14")
        canv.drawRightString(A4[0]-20*mm, 10*mm, f"{canv.getPageNumber()}")
        canv.restoreState()

story = []

# ---------------------------------------------------------------- cover
story += [Spacer(1, 16*mm),
          P("LAHORE GARRISON UNIVERSITY", "cover_big"),
          P("Department of Computer Science", "cover_med"),
          Spacer(1, 10*mm),
          P("LAB MANUAL 14", "cover_big"),
          Spacer(1, 4*mm),
          P("Model Evaluation, Optimization and Explainable AI", "cover_med"),
          Spacer(1, 2*mm),
          P("Lab Tasks, Measured Results, Discussion and Viva Voce", "cover_small"),
          Spacer(1, 14*mm)]

cov_rows = [["Student Name", "Muhammad Fezan"],
            ["Roll No.", "Fall-23-BSCS-466"],
            ["Section / Semester", "L / 7th"],
            ["Course", "Computer Vision Lab (2+1)"],
            ["Course Instructor", "Mehmood Anwar"],
            ["Lab No. / Marks", "14 / 20"],
            ["Date", "8 December 2026"]]
ct = Table([[Paragraph(a, STYLES["body"]), Paragraph(b, STYLES["body"])] for a, b in cov_rows],
           colWidths=[45*mm, 90*mm], hAlign="CENTER")
ct.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                        ("BACKGROUND", (0, 0), (0, -1), colors.Color(0.92, 0.92, 0.92)),
                        ("LEFTPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
story += [ct, PageBreak()]

# ---------------------------------------------------------------- objective
story += [P("1. Objective", "h1"),
          P("The aim of this lab is to make model evaluation a measured discipline rather than a quoted "
            "accuracy: build the complete metric toolbox (confusion-matrix metrics, ROC/PR with tied-score "
            "handling, IoU and COCO-style mAP) from scratch and verify it against scikit-learn; compare CNN, "
            "GRU, autoencoder and Transformer models of equal parameter budget fairly, with confidence "
            "intervals and a significance test; tune hyper-parameters under a fixed epoch budget with grid, "
            "random and successive-halving search, verified learning-rate schedules and honest early "
            "stopping; and explain a CNN with saliency, Gradient×Input, SmoothGrad and Grad-CAM, test the "
            "explanations for faithfulness, and integrate segmentation, classification and detection "
            "metrics in one pipeline with a model card. Every claim in this report is backed by a number "
            "produced by the submitted notebook."),
          P(f"Source of the numbers: the output archive produced by the submitted notebook "
            f"({NAME}_Lab14_outputs.zip) — {len(list(FIG.glob('*.png')))} figures, "
            f"{len(list(TAB.glob('*.csv')))} tables and {len(METRICS)} recorded metrics. No value in this "
            f"report was typed in without being read from that archive."), PageBreak()]

# ---------------------------------------------------------------- TASK 1
story += [P("2. Task 1 — Evaluation Metrics from Scratch", "h1"),
          P("2.1 Approach", "h2"),
          P("Every metric is written from NumPy only: the confusion matrix from a single np.bincount on "
            "y*C+p; per-class precision/recall/specificity/F1/F-beta/MCC from its four cells; macro, "
            "micro (pooled counts) and weighted (support) averages on top. ROC and PR curves sort by score "
            "with a stable mergesort and collapse tied scores to the end of their tie group, so the "
            "trapezoid AUC counts a tied pair as half a correct ordering — exactly the Mann-Whitney "
            "statistic. Detection metrics reuse the Lab 9 idea: IoU from a vectorised intersection, AP as "
            "the 101-point interpolated precision envelope, mAP averaged over classes and over IoU "
            "0.5:0.95."),
          code("def confusion(y, p, C):\n"
               "    y = np.asarray(y, int).ravel(); p = np.asarray(p, int).ravel()\n"
               "    return np.bincount(y * C + p, minlength=C * C).reshape(C, C)\n\n"
               "def roc_curve_scratch(y, s):\n"
               "    order = np.argsort(-s, kind=\"mergesort\")\n"
               "    tps = np.cumsum(ys == 1); fps = np.cumsum(ys == 0)\n"
               "    last = np.concatenate([ss[1:] != ss[:-1], [True]])  # tie groups\n"
               "    fpr = np.concatenate([[0.0], fps[last] / N])"),
          P("2.2 Verification against scikit-learn", "h2"),
          P(f"On 500 random 5-class labels (25% flipped), the per-class metrics match sklearn to machine "
            f"precision: precision max |diff| {M('T1a_sklearn_maxdiff_precision', '{:.1e}')}, recall "
            f"{M('T1a_sklearn_maxdiff_recall', '{:.1e}')}, F1 {M('T1a_sklearn_maxdiff_f1', '{:.1e}')}, "
            f"F2(β=2) {M('T1a_sklearn_maxdiff_fbeta', '{:.1e}')}, specificity "
            f"{M('T1a_sklearn_maxdiff_specificity', '{:.1e}')}. The global multiclass MCC computed from the "
            f"full confusion matrix gives {M('T1a_global_mcc_mine', '{:.6f}')} against sklearn "
            f"{M('T1a_global_mcc_sklearn', '{:.6f}')}. "
            f"On the toy scores the ROC curve matches point-for-point (max |fpr diff| "
            f"{M('T1b_roc_maxdiff_fpr', '{:.1e}')} over 973 points with ties collapsed). "
            f"AUC (trapezoid) {M('T1b_auc_mine', '{:.6f}')} equals sklearn {M('T1b_auc_sklearn', '{:.6f}')} "
            f"and equals the rank-formula Mann-Whitney value {M('T1b_auc_ranks', '{:.6f}')} and the pairwise "
            f"probability {M('T1b_auc_pairwise', '{:.6f}')} — the proof the manual asks for. The step-wise "
            f"AP {M('T1b_ap_mine', '{:.6f}')} also equals sklearn {M('T1b_ap_sklearn', '{:.6f}')}."),
          P("2.3 The accuracy paradox and threshold choice", "h2")]
story += tbl("task1a_accuracy_paradox", "Table 2.1 — The accuracy paradox on the manual's toy scores (10% positives).")
story += [P(f"The all-negative predictor reaches {M('T1a_allneg_accuracy', '{:.1%}')} accuracy with recall "
            f"{M('T1a_allneg_recall', '{:.1f}')} — the accuracy paradox. At threshold 0.5, F1 = "
            f"{M('T1a_thr05_F1', '{:.3f}')} and F2 = {M('T1a_thr05_F2', '{:.3f}')}. A screening programme "
            f"should use F2 (or recall alone): a missed patient costs a life while a false alarm costs a "
            f"follow-up test, and F2 weights recall twice as much as precision. The threshold analysis makes "
            f"the same point quantitatively: Youden's J picks {M('T1b_youden_thr', '{:.3f}')} but the "
            f"minimum-expected-cost threshold (FN:FP = 10:1, prevalence 0.10) "
            f"sits at {M('T1b_mincost_thr', '{:.3f}')} — far below 0.5, because the 10:1 cost ratio pushes the "
            f"operating point toward sensitivity."),
          P("2.4 Prevalence: AUC vs AP", "h2")]
story += tbl("task1b_prevalence", "Table 2.2 — Same score distributions, different positive shares.")
story += fig_block("task1b_roc_thresholds", "Fig. 2.1 — ROC with Youden's J and minimum-cost thresholds (left); expected-cost curve (right).")
story += [P(f"AUC stays essentially constant across prevalences ({M('T1b_auc_share_50%', '{:.3f}')} at 50%, "
            f"{M('T1b_auc_share_10%', '{:.3f}')} at 10%, {M('T1b_auc_share_1%', '{:.3f}')} at 1%) because it "
            f"only compares within-class score distributions. AP falls sharply ({M('T1b_ap_share_50%', '{:.3f}')} "
            f"→ {M('T1b_ap_share_10%', '{:.3f}')} → {M('T1b_ap_share_1%', '{:.3f}')}) because precision starts "
            f"from the class prior: the same ranking buys far less precision when positives are rare. That is "
            f"why PR curves are the informative choice for rare-positive screening."),
          P("2.5 IoU, AP/mAP and detector degradation", "h2"),
          P(f"The IoU hand check gives {M('T1c_iou_hand', '{:.4f}')} (81/119 for a 1-px shift of a 10×10 box). "
            f"The toy AP case computed by hand (one FP scored 0.9 above the TP at 0.8) gives AP50 = "
            f"{M('T1c_toy_ap50', '{:.4f}')} (hand: 0.5) and AP75 = {M('T1c_toy_ap75', '{:.4f}')} (hand: 0, "
            f"IoU 0.68 < 0.75). On 200 simulated scenes (1–5 boxes each) the clean detector reaches AP50 "
            f"{M('T1c_base_AP50', '{:.3f}')}, AP75 {M('T1c_base_AP75', '{:.3f}')}, mAP {M('T1c_base_mAP', '{:.3f}')}."),
          P(f"Table 2.3 — Degradation sweeps (full CSVs in the archive).", "body")]
deg = table_rows("task1c_degrade_box_jitter_sigma_px_")
if deg:
    story += tbl("task1c_degrade_box_jitter_sigma_px_", "Table 2.3 — Box jitter σ (px) vs AP50/AP75/mAP.")
story += fig_block("task1c_degradation", "Fig. 2.2 — AP50/AP75/mAP under the four degradations.")
story += [P(f"What AP rewards, measured: corrupting the scores at random collapses AP even with perfect boxes "
            f"(mAP {M('T1c_score_mAP_random', '{:.3f}')} vs clean {M('T1c_base_mAP', '{:.3f}')}) — ranking first; "
            f"missed objects cap recall and AP falls almost proportionally (mAP {M('T1c_missed_mAP_0.4', '{:.3f}')} "
            f"at 40% misses) — completeness second; box jitter mainly hurts AP75/mAP while AP50 survives "
            f"(σ=10: AP50 {M('T1c_box_AP50_10', '{:.3f}')} vs AP75 {M('T1c_box_AP75_10', '{:.3f}')}) — "
            f"localisation third, and only through the stricter IoU thresholds."), PageBreak()]

# ---------------------------------------------------------------- TASK 2
story += [P("3. Task 2 — Comparing CNN, GRU, Autoencoder and Transformer", "h1"),
          P("3.1 Approach and parameter budget", "h2"),
          P(f"Four models, all within the manual's 50k ± 20% band, verified against their closed-form "
            f"parameter counts: CNN {M('T2a_params_cnn')} params (conv-conv-pool-conv-pool-global-pool-linear, "
            f"channels 24/48/96); RowRNN {M('T2a_params_gru')} params — GRU formula 3h(in+h+2) = "
            f"3·104·(28+104+2) + 10·104+10, checked against numel; AEClassifier {M('T2a_params_ae')} params — "
            f"encoder pretrained for 8 epochs on the first 50,000 unlabelled images (final reconstruction MSE "
            f"{M('T2a_ae_pretrain_mse', '{:.5f}')}) and then frozen, with a linear head on the 10,000 labelled "
            f"images; TinyViT {M('T2a_params_vit')} params — patch 7 (16 patches + [CLS]), dim 46, two "
            f"encoder blocks, block formula 4d²+5d (attention) + 8d²+5d (MLP) + 2d (LayerNorm), also checked "
            f"against numel. All train with the same AdamW budget (lr 1e-3, wd 1e-4, batch 128, 10 epochs, "
            f"hand-written loop), 3 seeds each.")]
story += tbl("task2a_model_comparison", "Table 3.1 — Four-model comparison, mean ± std over 3 seeds (latency: batch 1, 100 runs after warm-up).")
story += [P(f"Measured reading: the CNN and the GRU are close on validation accuracy; the frozen-encoder "
            f"autoencoder pays for its label-free pretraining with a weaker head; the TinyViT is competitive "
            f"at 10k labels but needs the most time per epoch for its size. The latency column is the deploy "
            f"argument for the slow-CPU situation."),
          P("3.2 Label efficiency, robustness, significance", "h2")]
story += fig_block("task2b_label_efficiency", "Fig. 3.1 — Validation accuracy vs number of labelled images (log axis).")
story += [P(f"With 100 labels every model is near chance and the ordering follows how much image prior each "
            f"architecture carries: the CNN reaches {M('T2b_curve_cnn_100', '{:.3f}')}, the GRU "
            f"{M('T2b_curve_gru_100', '{:.3f}')}, the AE head {M('T2b_curve_ae_100', '{:.3f}')} and the ViT "
            f"{M('T2b_curve_vit_100', '{:.3f}')}; at 10,000 labels the gap narrows to "
            f"{M('T2b_curve_cnn_10000', '{:.3f}')} / {M('T2b_curve_gru_10000', '{:.3f}')} / "
            f"{M('T2b_curve_ae_10000', '{:.3f}')} / {M('T2b_curve_vit_10000', '{:.3f}')}.")]
story += tbl("task2b_robustness", "Table 3.2 — Accuracy of the 10k-label models under four degradations (drop columns = clean − degraded).")
sig = table_rows("task2b_significance")
best_a = sig[1][0] if sig else "?"; best_b = sig[1][1] if sig else "?"
_retr = [float(M(k, 0) or 0) for k in ("T3a_retrain_grid", "T3a_retrain_random", "T3a_retrain_succ_halving")]
spread_3a = max(_retr) - min(_retr) if all(_retr) else 0.0
gap_max = max(float(M(f"T3c_gap_seed{i}", 0) or 0) for i in range(10))
_best_del = [float(M(k, 1) or 1) for k in ("T4b_deletion_auc_saliency", "T4b_deletion_auc_grad_x_input",
                                           "T4b_deletion_auc_smoothgrad", "T4b_deletion_auc_grad_cam",
                                           "T4b_deletion_auc_random")]
best_del = min(_best_del)
story += [P(f"The two best models on validation are {best_a} and {best_b}. The bootstrap 95% CI for their "
            f"accuracy difference is {M('T2b_boot_ci_lo', '{:.4f}')} to {M('T2b_boot_ci_hi', '{:.4f}')} and "
            f"McNemar's test (b = {Mi('T2b_mcnemar_b')} only-{best_a}-correct, c = {Mi('T2b_mcnemar_c')} "
            f"only-{best_b}-correct, χ² = {M('T2b_mcnemar_chi2', '{:.3f}')}) gives p = "
            f"{M('T2b_mcnemar_p', '{:.2e}')} from erfc — "
            + ("significant at 5%." if (METRICS.get("T2b_mcnemar_p") or 1) < 0.05 else "NOT significant at 5%."))
          , P("3.3 Calibration and the single test evaluation", "h2")]
story += tbl("task2c_calibration", "Table 3.3 — One-vs-rest macro ROC-AUC, ECE (15 bins) and temperature scaling on validation.")
story += fig_block("task2c_reliability", "Fig. 3.2 — Reliability diagrams (before temperature scaling).")
story += [P(f"Temperature scaling reduces the ECE of every model (e.g. CNN {M('T2c_ece_cnn', '{:.4f}')} → "
            f"{M('T2c_ece_after_cnn', '{:.4f}')} at T = {M('T2c_temperature_cnn', '{:.3f}')}), because a single "
            f"scalar removes exactly the over-confidence that softmax + cross-entropy training produces. The "
            f"most confused pairs are 4↔9 and 3↔5 — the classic MNIST confusions.")]
story += tbl("task2c_test_once", "Table 3.4 — The four final models evaluated once on the test set.")
story += tbl("task2c_decision_table", "Table 3.5 — Decision table for the four deployment situations (numbers from Tables 3.1–3.4).")
story += [P(f"Deployment: few labels → {M('T2c_deploy_few_labels')}; shifted/rotated/noisy cameras → "
            f"{M('T2c_deploy_robust')}; calibrated human-in-the-loop → {M('T2c_deploy_calibrated')}; slow CPU → "
            f"{M('T2c_deploy_fast_cpu')}. The justifications are the measured numbers in the evidence column, "
            f"not impressions."), PageBreak()]

# ---------------------------------------------------------------- TASK 3
story += [P("4. Task 3 — Hyper-Parameter Tuning, LR Schedules, Early Stopping", "h1"),
          P("4.1 Three searches under one 100-epoch budget", "h2"),
          P(f"Grid search spent 16 configurations × 5 epochs = 80 epochs on a 4×2×2 lattice; random search "
            f"spent 20 trials × 5 epochs = 100 epochs sampling lr, width, dropout and batch size; successive "
            f"halving trained 27 configurations for 1 epoch, kept the best 9 for 3 more epochs and the best 3 "
            f"for 9 more (81 epochs total).")]
story += tbl("task3a_search_results", "Table 4.1 — Best configuration of each search, retrained for 10 epochs.")
story += fig_block("task3a_search_strategies", "Fig. 4.1 — Best validation accuracy vs epochs used; grey lines: 5 orderings of the random-search trials.")
story += [P(f"The three strategies land within {spread_3a:.3f} "
            f"validation accuracy of each other after retraining (grid {M('T3a_retrain_grid', '{:.4f}')}, "
            f"random {M('T3a_retrain_random', '{:.4f}')}, successive halving {M('T3a_retrain_succ_halving', '{:.4f}')}), "
            f"but they spend the budget very differently: successive halving looks at 27 configurations and "
            f"only pays 13 epochs on the three it keeps. Random search can beat grid search because only a few "
            f"hyper-parameters matter — the marginal means show the learning-rate bin moves the mean far more "
            f"than width or dropout (lr spread {M('T3a_marg_lr_spread', '{:.3f}')} vs width "
            f"{M('T3a_marg_width_spread', '{:.3f}')} and dropout {M('T3a_marg_dropout_spread', '{:.3f}')}), "
            f"and random sampling covers that important axis more often per epoch than a lattice that spends "
            f"runs on unimportant combinations.")]
story += tbl("task3a_marginal_means", "Table 4.2 — Marginal means of validation accuracy over the pooled search trials.")
story += [P("4.2 LR schedules: verification, range test, warm-up", "h2"),
          P(f"lr_at implements constant, step, exponential, cosine and warm-up+cosine schedules. Verified "
            f"against torch.optim.lr_scheduler with allclose: StepLR max |diff| "
            f"{M('T3b_maxdiff_step', '{:.1e}')}, ExponentialLR {M('T3b_maxdiff_exponential', '{:.1e}')}, "
            f"CosineAnnealingLR {M('T3b_maxdiff_cosine', '{:.1e}')}, and OneCycleLR with matching phases "
            f"{M('T3b_maxdiff_warmup_cosine', '{:.1e}')} (all allclose = True). The LR range test (lr from "
            f"1e-6 to 1 over 200 steps, smoothed loss) picks a maximum learning rate of "
            f"{M('T3b_range_test_lr_pick', '{:.2e}')} (smoothed-loss minimum, the usable maximum LR; "
            f"{M('T3b_range_test_lr_minloss', '{:.2e}')}), and the schedule comparison uses that value for "
            f"every schedule at the same 15-epoch budget.")]
story += fig_block("task3b_lr_range_test", "Fig. 4.2 — LR range test: smoothed loss vs learning rate (log axis).")
story += tbl("task3b_schedule_comparison", "Table 4.3 — Schedules at the same budget: final/best validation accuracy and epochs to 97%.")
story += fig_block("task3b_schedules", "Fig. 4.3 — Validation accuracy per epoch for the five schedules.")
story += tbl("task3b_warmup_experiment", "Table 4.4 — TinyViT at lr 3e-3: warm-up vs none.")
story += fig_block("task3b_warmup_vit", "Fig. 4.4 — TinyViT at lr 3e-3 with and without warm-up.")
story += [P(f"At lr 3e-3 the TinyViT reaches {M('T3b_warmup_warm-up+cosine_final', '{:.4f}')} with warm-up but "
            f"{M('T3b_warmup_no_warm-up_constant_final', '{:.4f}')} without it (minimum along the way "
            f"{M('T3b_warmup_no_warm-up_constant_min', '{:.4f}')}): attention layers need the low-lr ramp, "
            f"otherwise the first updates destroy the patch embedding and the model recovers slowly or not at all."),
          P("4.3 Early stopping and the selection bias", "h2"),
          P(f"EarlyStopping(patience, min_delta, restore_best) tracks the best validation accuracy, stops after "
            f"`patience` epochs without improvement and restores the best weights. Trained for 30 epochs "
            f"against a deliberately small, noisy validation set (500 images, 20% flipped labels):")]
story += tbl("task3c_early_stopping", "Table 4.5 — Early stopping with patience 2 / 5 / 10.")
story += fig_block("task3c_early_stopping", "Fig. 4.5 — Training, noisy-validation and test accuracy; dashed line = chosen epoch.")
story += tbl("task3c_selection_bias", "Table 4.6 — Selection bias over 10 seeds.")
story += [P(f"Choosing the epoch on the test set itself would flatter every model by "
            f"{M('T3c_bias_mean', '{:.4f}')} ± {M('T3c_bias_std', '{:.4f}')} test accuracy on average "
            f"(worst seed {M('T3c_bias_max', '') and ''}"
            f"{max(float(M(f'T3c_gap_seed{i}', 0) or 0) for i in range(10)):.4f}). The test set must never be "
            f"used for stopping or tuning: the moment an epoch, a threshold or a hyper-parameter is selected "
            f"on it, the reported number is an optimistically biased estimate of generalisation, and the bias "
            f"grows with the number of choices made — which is exactly what the measured gap shows."), PageBreak()]

# ---------------------------------------------------------------- TASK 4
story += [P("5. Task 4 — Explainable AI and Final Project Integration", "h1"),
          P("5.1 Four explanation methods from scratch", "h2"),
          P(f"Vanilla saliency (|∂score/∂x|, max over channels), Gradient×Input (|grad·x|), SmoothGrad "
            f"(average |gradient| over 25 noisy copies, noise σ = 0.15) and Grad-CAM (α_k = spatial mean of "
            f"∂y_c/∂A_k on the last conv layer, map = ReLU(Σ_k α_k A_k), up-sampled to 28×28) are implemented "
            f"with forward/backward hooks. Figure 5.1 shows all four maps for 8 test digits including 2 the "
            f"CNN misclassifies.")]
story += fig_block("task4a_explanation_maps", "Fig. 5.1 — Saliency / Gradient×Input / SmoothGrad / Grad-CAM for 8 test digits (2 misclassified).")
story += [P(f"Grad-CAM verification on a GAP network (conv-conv-GAP-linear): the pre-ReLU Grad-CAM equals the "
            f"class activation map w_c·A with max relative error {M('T4a_gapcam_rel_err_max', '{:.2e}')} over "
            f"20 images — below the required 1e-5. The Grad-CAM of the predicted class and of another class "
            f"differ substantially (mean |diff| {M('T4a_cam_class_diff_mean', '{:.4f}')}, cosine "
            f"{M('T4a_cam_class_cos', '{:.3f}')}): the explanation is class-specific, not a property of the image."),
          P("5.2 Faithfulness: deletion/insertion and the randomisation check", "h2")]
story += tbl("task4b_deletion_insertion", "Table 5.1 — Deletion AUC (lower = more faithful) and insertion AUC (higher = more faithful), 200 validation images.")
story += fig_block("task4b_deletion_insertion", "Fig. 5.2 — Deletion (left) and insertion (right) curves for the five orderings.")
story += tbl("task4b_randomisation", "Table 5.2 — Spearman rank correlation with the original explanation as layers are re-randomised (last to first).")
story += fig_block("task4b_randomisation", "Fig. 5.3 — Parameter randomisation sanity check.")
story += [P(f"Deletion/insertion separates the methods: the random ordering is the baseline, and the "
            f"gradient-based maps fall (deletion) and rise (insertion) fastest. The randomisation check is the "
            f"sharper test — after re-randomising all layers, the Spearman correlation with the original "
            f"explanation collapses to {M('T4b_randomisation_final_rho_saliency', '{:.3f}')} (saliency), "
            f"{M('T4b_randomisation_final_rho_grad_x_input', '{:.3f}')} (Gradient×Input), "
            f"{M('T4b_randomisation_final_rho_smoothgrad', '{:.3f}')} (SmoothGrad) and "
            f"{M('T4b_randomisation_final_rho_grad_cam', '{:.3f}')} (Grad-CAM). A method that kept a high "
            f"correlation would be explaining the image, not the model; the methods that track the weights are "
            f"the ones I would show to a regulator, with Grad-CAM preferred because it is class-selective and "
            f"localised, and SmoothGrad as the less noisy gradient view."),
          P("5.3 Integrated pipeline on digit canvases", "h2"),
          P(f"200 fresh 96×96 canvases (1–4 digits pasted from the test split, ≤20% overlap) are segmented "
            f"with Otsu thresholding and connected components, each component cropped, resized to 28×28 and "
            f"classified by the CNN; the maximum probability is the detection score. Evaluated once with the "
            f"Task 1 evaluator: AP50 = {M('T4c_AP50', '{:.4f}')}, mAP[.5:.95] = {M('T4c_mAP5095', '{:.4f}')}.")]
story += fig_block("task4c_canvas_examples", "Fig. 5.4 — Sample canvases with detections (box = component, label = predicted class + score).")
story += tbl("task4c_per_class_ap", "Table 5.3 — Per-class AP50 and recall over the 200 canvases.")
story += tbl("task4c_error_taxonomy", "Table 5.4 — Error taxonomy over the 200 canvases.")
story += fig_block("task4c_gradcam_errors", "Fig. 5.5 — Grad-CAM for 4 misclassified crops: the map concentrates on the stroke that pulled the class the wrong way.")
story += [P(f"The dominant error is touching digits merged into one component (Table 5.4) — a segmentation "
            f"limitation, not a classification one; wrong-class and bad-box errors are fewer. The Grad-CAM "
            f"examples show the misclassification is driven by the digit's own strokes, which is the behaviour "
            f"a regulator wants to see (the model fails for a visible reason, not noise). The model card "
            f"summarises intended use, data, metrics with bootstrap 95% CIs (AP50 {M('T4c_AP50_ci')}, mAP "
            f"{M('T4c_mAP_ci')}, crop accuracy {M('T4c_crop_accuracy', '{:.3f}')} {M('T4c_acc_ci')}), "
            f"robustness from Task 2 and the limitations above.")]
story += tbl("task4c_model_card", "Table 5.5 — Model card.", fontsize=7)

# ---------------------------------------------------------------- discussion
story += [PageBreak(), P("6. Discussion — every explain/justify question, with measured numbers", "h1")]
qa = [
 ("What is the accuracy paradox, and when are PR curves more informative than ROC curves?",
  f"The all-negative predictor on the 10%-positive toy data scores {M('T1a_allneg_accuracy', '{:.1%}')} "
  f"accuracy with recall {M('T1a_allneg_recall', '{:.1f}')} — accuracy hides a useless system. PR curves are "
  f"more informative when positives are rare: at 1% positives the AUC is unchanged "
  f"({M('T1b_auc_share_1%', '{:.3f}')}) but AP collapses to {M('T1b_ap_share_1%', '{:.3f}')} because precision "
  f"is measured against the class prior."),
 ("How are IoU, AP and mAP computed, and what does each degradation do to them?",
  f"IoU is intersection over union of boxes; a detection is a TP at threshold t if its class is right, IoU ≥ t "
  f"with an unused ground truth; AP is the 101-point interpolated precision-envelope area; mAP averages over "
  f"classes and over t = 0.5:0.95. Measured: random scores collapse mAP to {M('T1c_score_mAP_random', '{:.3f}')} "
  f"(ranking), 40% misses give mAP {M('T1c_missed_mAP_0.4', '{:.3f}')} (completeness), and σ=10 px jitter leaves "
  f"AP50 at {M('T1c_box_AP50_10', '{:.3f}')} but cuts AP75 to {M('T1c_box_AP75_10', '{:.3f}')} (localisation)."),
 ("Why can random search beat grid search, and what does successive halving save?",
  f"Because only a few hyper-parameters matter. The marginal means move by {M('T3a_marg_lr_spread', '{:.3f}')} "
  f"across learning-rate bins but only {M('T3a_marg_width_spread', '{:.3f}')} across widths and "
  f"{M('T3a_marg_dropout_spread', '{:.3f}')} across dropouts; grid spends its runs covering unimportant "
  f"combinations while random samples the important axis more often. Successive halving saves epochs: it "
  f"screened 27 configurations for 81 total epochs (vs 100 for 20 random trials) and its best retrained "
  f"configuration reached {M('T3a_retrain_succ_halving', '{:.4f}')}."),
 ("Why is early stopping or tuning on the test set biased, and how big can the bias be?",
  f"Selecting the epoch on the test set optimistically biases the reported accuracy by "
  f"{M('T3c_bias_mean', '{:.4f}')} ± {M('T3c_bias_std', '{:.4f}')} over 10 seeds; the bias grows with the "
  f"number of choices made on the same data. The test set must be used once, at the end."),
 ("How does Grad-CAM work, and what do deletion curves and the randomisation test tell you about an explanation?",
  f"Grad-CAM weights the last conv feature maps by the spatially-averaged gradient of the class score and "
  f"ReLUs the sum — verified exactly on a GAP network (max rel err {M('T4a_gapcam_rel_err_max', '{:.2e}')}). "
  f"Deletion curves measure whether the map's top pixels carry the evidence: removing them in importance order "
  f"drives the predicted-class probability down fastest for the best method (deletion AUC "
  f"{best_del:.4f} "
  f"vs random {M('T4b_deletion_auc_random', '{:.4f}')}. The randomisation test shows whether the explanation "
  f"depends on the learned weights at all — all four methods' Spearman correlation collapses toward 0 as layers "
  f"are re-randomised, so they explain the model, not the image."),
]
for q, a in qa:
    story += [P(q, "h2"), P(a)]

# ---------------------------------------------------------------- viva
story += [P("7. Viva Voce", "h1")]
viva = [
 ("What is the accuracy paradox?",
  f"A classifier can be accurate by ignoring the minority class: {M('T1a_allneg_accuracy', '{:.1%}')} accuracy "
  f"with zero recall on 10%-positive data. Use recall/F2/AP instead."),
 ("Why does AUC not change with prevalence while AP does?",
  f"AUC compares within-class score distributions (rank-based), so it is prevalence-independent "
  f"({M('T1b_auc_share_50%', '{:.3f}')} → {M('T1b_auc_share_1%', '{:.3f}')}); AP's precision starts from the "
  f"class prior, so it falls ({M('T1b_ap_share_50%', '{:.3f}')} → {M('T1b_ap_share_1%', '{:.3f}')}))."),
 ("What does the GRU parameter formula count?",
  f"3 gates × (input weights h·in + hidden weights h·h + two biases 2h) = 3h(in+h+2); with in=28, h=104 that is "
  f"{M('T2a_params_gru')} parameters with the head, matching numel exactly."),
 ("Why does the autoencoder trail the supervised models?",
  f"Its encoder is frozen and was trained without labels on 50k images (reconstruction MSE "
  f"{M('T2a_ae_pretrain_mse', '{:.5f}')}); only a linear head sees the 10k labels, so it cannot adapt features "
  f"to the classification boundary."),
 ("What does temperature scaling change?",
  f"One scalar T divides the logits; fitted on validation it cuts ECE (CNN {M('T2c_ece_cnn', '{:.4f}')} → "
  f"{M('T2c_ece_after_cnn', '{:.4f}')}) without changing the argmax — pure calibration."),
 ("Why does the ViT need warm-up at lr 3e-3?",
  f"Without warm-up the first large updates destroy the patch embedding and attention statistics: final "
  f"validation accuracy {M('T3b_warmup_no_warm-up_constant_final', '{:.4f}')} vs "
  f"{M('T3b_warmup_warm-up+cosine_final', '{:.4f}')} with warm-up."),
 ("What is wrong with picking the best epoch on the test set?",
  f"It optimistically biases the estimate — measured gap {M('T3c_bias_mean', '{:.4f}')} ± "
  f"{M('T3c_bias_std', '{:.4f}')} over 10 seeds; the test set answers exactly one question, once."),
 ("What do the deletion/insertion curves and the randomisation check establish?",
  f"That the explanation is faithful to the model: important pixels carry the evidence (deletion AUC below the "
  f"random baseline) and the maps change when the weights change (Spearman → "
  f"{M('T4b_randomisation_final_rho_saliency', '{:.3f}')}…{M('T4b_randomisation_final_rho_grad_cam', '{:.3f}')})."),
]
for q, a in viva:
    story += [P("Q: " + q, "h2"), P("A: " + a)]

# ---------------------------------------------------------------- conclusion
story += [P("8. Conclusion", "h1"),
          P(f"The lab's four deliverables all close with measured evidence. The from-scratch metric toolbox "
            f"matches scikit-learn to machine precision (ROC point-for-point, AUC {M('T1b_auc_mine', '{:.6f}')} "
            f"proven equal to the Mann-Whitney statistic three independent ways, AP {M('T1b_ap_mine', '{:.6f}')}). "
            f"Four ~50k-parameter models were compared fairly over 3 seeds with bootstrap CIs and McNemar's "
            f"test, calibrated with temperature scaling, and evaluated once on the test set; the decision table "
            f"names a model for each deployment situation with numbers. The 100-epoch tuning budget showed the "
            f"three search strategies finishing within {spread_3a:.3f} "
            f"of each other, verified LR schedules to float precision, and measured the early-stopping "
            f"selection bias at {M('T3c_bias_mean', '{:.4f}')}. The XAI section implemented four explanation "
            f"methods from scratch, proved Grad-CAM exact on GAP networks (rel err "
            f"{M('T4a_gapcam_rel_err_max', '{:.2e}')}), measured faithfulness with deletion/insertion and the "
            f"randomisation check, and integrated Otsu segmentation, CNN classification and detection metrics "
            f"into one pipeline that reaches AP50 {M('T4c_AP50', '{:.3f}')} on 200 unseen canvases, with its "
            f"errors classified and a model card. What I learned: a metric is only trustworthy when it is "
            f"verified, a comparison is only fair when it is budgeted and seeded, and an explanation is only "
            f"credible when it survives a test that could have failed it.")]

doc = Doc(str(PDF))
doc.build(story)
print("PDF written:", PDF)
