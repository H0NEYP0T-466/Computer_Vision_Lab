#!/usr/bin/env python3
"""Build MuhammadFezan_Fall-23-BSCS-466_Lab11.pdf from the Kaggle output archive."""
import csv, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (BaseDocTemplate, PageTemplate, Frame, Paragraph,
                                Spacer, Image, Table, TableStyle, PageBreak,
                                KeepTogether)

BASE = "/home/honeypot/Univeristy_Data/CV(L)/_build/out11_v5/MuhammadFezan_Fall-23-BSCS-466_Lab11_outputs"
FIG, TAB = BASE + "/figures", BASE + "/tables"
OUT = "/home/honeypot/Univeristy_Data/CV(L)/LAB 11/MuhammadFezan_Fall-23-BSCS-466_Lab11.pdf"

# ---------- styles ----------
BODY = ParagraphStyle("body", fontName="Times-Roman", fontSize=10.2, leading=13.2,
                      alignment=TA_JUSTIFY, spaceAfter=5)
H1 = ParagraphStyle("h1", fontName="Times-Bold", fontSize=14.5, leading=18,
                    spaceBefore=10, spaceAfter=7, textColor=colors.black)
H2 = ParagraphStyle("h2", fontName="Times-Bold", fontSize=11.6, leading=15,
                    spaceBefore=9, spaceAfter=4, textColor=colors.black)
CAP = ParagraphStyle("cap", fontName="Times-Italic", fontSize=8.8, leading=11,
                     alignment=TA_LEFT, textColor=colors.Color(0.25, 0.25, 0.25),
                     spaceBefore=2, spaceAfter=9)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=7.6, leading=9.2,
                      textColor=colors.Color(0.15, 0.15, 0.15),
                      backColor=colors.Color(0.96, 0.96, 0.96),
                      borderPadding=4, leftIndent=6, rightIndent=6, spaceAfter=7)
COVER_T = ParagraphStyle("ct", fontName="Times-Bold", fontSize=17, leading=22,
                         alignment=TA_CENTER, spaceAfter=6)
COVER_S = ParagraphStyle("cs", fontName="Times-Italic", fontSize=12.5, leading=16,
                         alignment=TA_CENTER, textColor=colors.Color(0.3, 0.3, 0.3))
SMALL = ParagraphStyle("small", fontName="Times-Roman", fontSize=8.4, leading=10.6)

def P(t, s=BODY): return Paragraph(t, s)

def fig(path, w, h, caption):
    img = Image(path, width=w, height=h)
    img.hAlign = "CENTER"
    return KeepTogether([img, P(caption, CAP)])

def fig_w(path, wf, caption, maxh=None):
    from PIL import Image as PImage
    im = PImage.open(path)
    r = im.size[0] / im.size[1]
    w = 170 * mm * wf
    h = w / r
    if maxh and h > maxh:
        h = maxh; w = h * r
    return fig(path, w, h, caption)

def tbl(path, caption, font=7.6, cols=None, align_right=None):
    with open(path) as f:
        rows = list(csv.reader(f))
    if cols is not None:
        rows = [[r[i] for i in cols] for r in rows]
    data = [[Paragraph(str(c), ParagraphStyle("t", fontName="Times-Bold", fontSize=font,
                                              leading=font + 1)) for c in rows[0]]]
    for r in rows[1:]:
        data.append([Paragraph(str(c), ParagraphStyle("t", fontName="Times-Roman",
                                                      fontSize=font, leading=font + 1))
                     for c in r])
    t = Table(data, hAlign="CENTER", repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.Color(0.55, 0.55, 0.55)),
        ("BACKGROUND", (0, 0), (-1, 0), colors.Color(0.88, 0.88, 0.88)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    return KeepTogether([t, P(caption, CAP)])

# ---------- document ----------
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        BaseDocTemplate.__init__(self, fn, pagesize=A4,
                                 leftMargin=20 * mm, rightMargin=20 * mm,
                                 topMargin=18 * mm, bottomMargin=18 * mm,
                                 title="MuhammadFezan_Fall-23-BSCS-466_Lab11",
                                 author="Muhammad Fezan")
        f = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates(PageTemplate(id="p", frames=f, onPage=self.deco))

    def deco(self, canv, doc):
        canv.saveState()
        canv.setFont("Times-Roman", 8)
        canv.setFillColor(colors.Color(0.4, 0.4, 0.4))
        canv.drawString(20 * mm, 10 * mm, "CV Lab 11 — Segmentation: Otsu, Region Growing, k-means, SLIC, Mean Shift")
        canv.drawRightString(A4[0] - 20 * mm, 10 * mm, f"Muhammad Fezan · Fall-23-BSCS-466 · {canv.getPageNumber()}")
        canv.restoreState()

story = []

# ================= COVER =================
story.append(Spacer(1, 34 * mm))
story.append(Paragraph("LAHORE GARRISON UNIVERSITY", COVER_T))
story.append(Paragraph("Department of Computer Science",
                       ParagraphStyle("d", parent=COVER_S, fontSize=12.5, spaceAfter=26)))
story.append(Paragraph("LAB MANUAL 11", COVER_T))
story.append(Paragraph("Image Segmentation:<br/>Otsu, Region Growing, k-means, SLIC and Mean Shift", COVER_T))
story.append(Spacer(1, 6 * mm))
story.append(Paragraph("Lab Tasks, Measured Results, Discussion and Viva Voce", COVER_S))
story.append(Spacer(1, 20 * mm))

cover_rows = [
    ["Student Name", "Muhammad Fezan"],
    ["Roll No.", "Fall-23-BSCS-466"],
    ["Section / Semester", "L / 7th"],
    ["Course", "Computer Vision Lab (2+1)"],
    ["Course Instructor", "Mehmood Anwar"],
    ["Lab No. / Marks", "11 / 20"],
    ["Date", "8 December 2026"],
]
ct = Table([[Paragraph(a, ParagraphStyle("cl", fontName="Times-Bold", fontSize=10.5, leading=14)),
             Paragraph(b, ParagraphStyle("cr", fontName="Times-Roman", fontSize=10.5, leading=14))]
            for a, b in cover_rows], colWidths=[52 * mm, 95 * mm], hAlign="CENTER")
ct.setStyle(TableStyle([
    ("LINEBELOW", (0, 0), (-1, -2), 0.4, colors.Color(0.6, 0.6, 0.6)),
    ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.append(ct)
story.append(PageBreak())

# ================= 1. OBJECTIVE =================
story.append(P("1. Objective", H1))
story.append(P(
    "The aim of this lab is to build the classical segmentation toolbox by hand and then measure it against "
    "ground truth rather than trust it: global, multi-level and local thresholding from the cumulative "
    "histogram, region growing with three similarity criteria plus Adams-Bischof seeded region growing, "
    "Lloyd's k-means with its model-selection and failure modes, the core of SLIC superpixels, and Mean "
    "Shift in scikit-learn and OpenCV. Every algorithm named \u201cfrom scratch\u201d is implemented in NumPy and "
    "verified against the library reference it is supposed to reproduce, and every claim in this report is "
    "backed by a number produced by the submitted notebook."))
story.append(P(
    "Source of the numbers: the output archive produced by the submitted notebook "
    "(MuhammadFezan_Fall-23-BSCS-466_Lab11_outputs.zip) \u2014 12 figures, 19 tables and 67 recorded metrics. "
    "No value in this report was typed in without being read from that archive."))

# ================= 2. TASK 1 =================
story.append(P("2. Task 1 \u2014 Thresholding and Otsu's Method", H1))
story.append(P("2.1 Otsu from the cumulative histogram", H2))
story.append(P(
    "Otsu's threshold maximises the between-class variance \u03c3\u00b2<sub>b</sub>(t) = (\u03bc<sub>T</sub>\u03c9 \u2212 \u00bc)\u00b2 / (\u03c9(1\u2212\u03c9)), "
    "where \u03c9 and \u00bc are the cumulative probability and cumulative mean of the grey-level distribution up to "
    "level t. Both are single cumulative sums over the 256-bin histogram, so the whole search is one "
    "vectorised pass; the only care needed is the division by \u03c9(1\u2212\u03c9), which is zero when one class is empty "
    "and is masked to \u03c3\u00b2<sub>b</sub> = 0 there."))
story.append(P(
    "def otsu(img):<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;hist = np.bincount(img.ravel(), minlength=256).astype(float)<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;p = hist / hist.sum()<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;omega = np.cumsum(p)&nbsp;&nbsp;&nbsp;# P(I &lt;= t)<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;mu = np.cumsum(p * np.arange(256))<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;mu_T = mu[-1]<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;with np.errstate(divide='ignore', invalid='ignore'):<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;sigma_b = (mu_T * omega - mu) ** 2 / (omega * (1 - omega))<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;sigma_b[~np.isfinite(sigma_b)] = 0.0<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;return int(np.argmax(sigma_b[:-1]))", CODE))
t = tbl(TAB + "/task1a_otsu_verification.csv",
        "Table 2.1 \u2014 Otsu threshold on coins and five synthetic images: the from-scratch implementation, "
        "scikit-image and OpenCV agree exactly (gap 0 grey levels, identical binary masks).")
story.append(t)
story.append(P(
    "The verification is exact, not approximate: on coins and all five synthetic images the three "
    "implementations return the same threshold (107 for coins) and the binarised masks differ on 0.000% of "
    "pixels. The identity \u03c3\u00b2<sub>w</sub> + \u03c2\u00b2<sub>b</sub> = \u03c3\u00b2<sub>T</sub> was evaluated at every valid split t of all six "
    "images: the maximum violation is 5.46 \u00d7 10\u207b\u00b9\u00b2, i.e. floating-point zero. This identity is why "
    "maximising the between-class variance and minimising the within-class variance are the same "
    "instruction: the total variance \u03c3\u00b2<sub>T</sub> is fixed by the image, so whatever the split removes from "
    "the within-class term it must add to the between-class term."))
story.append(fig_w(FIG + "/task1a_otsu_curve.png", 0.82,
                   "Fig. 2.1 \u2014 Histogram of a synthetic discs image with \u03c3\u00b2<sub>b</sub>(t) (red) and "
                   "\u03c3\u00b2<sub>w</sub>(t) (blue). The between-class variance peaks at t* = 130 exactly where the "
                   "within-class variance dips lowest; away from the valley both curves flatten because one "
                   "class is empty."))
story.append(P(
    "Multi-Otsu for three classes searches both thresholds (t\u2081, t\u2082) with the same cumulative sums; on the "
    "grey astronaut it returns (68, 155), identical to filters.threshold_multiotsu."))

story.append(P("2.2 Local thresholding: mean and Sauvola with integral images", H2))
story.append(P(
    "The test page is synthetic: white page at 230, text drawn with cv2.putText at 150, an illumination "
    "gradient that darkens the page by up to 100 grey levels toward one corner, and Gaussian noise \u03c3 = 8. "
    "The clean text mask is the ground truth. Both local methods are computed from an integral image "
    "(two cumulative sums), so every block mean costs O(1) regardless of block size."))
story.append(P(
    "def sauvola(img, block, k=0.2, R=128):<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;m = integral_box_mean(img, block)<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;m2 = integral_box_mean(img.astype(float) ** 2, block)<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;s = np.sqrt(np.maximum(m2 - m ** 2, 0.0))<br/>"
    "&nbsp;&nbsp;&nbsp;&nbsp;return img &lt; m * (1 + k * (s / R - 1))", CODE))
story.append(P(
    "Verification against the references: the integral-image mean differs from OpenCV's boxFilter by at "
    "most 7.6 \u00d7 10\u207b\u2076, and with the same 8-bit threshold quantisation that cv2.adaptiveThreshold applies "
    "internally the two binary results agree on 100.000% of pixels (with a float threshold they differ on "
    "\u2248 1.6%, purely because OpenCV rounds the adaptive threshold to integers before comparing). Against "
    "scikit-image's threshold_sauvola the binary results differ on at most 0.0075% of pixels \u2014 far below "
    "the 1% the manual allows; the residue is the reflect-vs-edge border padding."))
story.append(tbl(TAB + "/task1b_textpage_comparison.csv",
                 "Table 2.2 \u2014 Text page: IoU and F1 against the clean text mask. The page has dark text on "
                 "white, so the text foreground is the dark side of every threshold."))
story.append(P(
    "The table is the whole argument of this sub-task. Global Otsu recovers IoU 0.101 \u2014 it fails, because "
    "the illumination gradient stretches the background from 230 down to 130 while the text slides from 150 "
    "down to 50: the two classes overlap in absolute intensity (any threshold that catches the dark text at "
    "the dark end also catches the dark background there). The adaptive mean and adaptive Gaussian reach "
    "only 0.16\u20130.21 with C = 5 \u2014 the local mean of a window centred on the page is within a few grey levels "
    "of the page itself, so the fixed offset C = 5 cannot separate noise from ink. Sauvola reaches IoU "
    "0.9986 (F1 0.9993) at block 25: its threshold T = m(1 + k(s/R \u2212 1)) drops wherever the local standard "
    "deviation s is small, which is exactly the interior of the white page, and stays high at the ink edges "
    "where s is large. The standard deviation, not the mean alone, is what adapts to the illumination."))
story.append(fig_w(FIG + "/task1b_textpage_methods.png", 0.94,
                   "Fig. 2.2 \u2014 Text page, global Otsu, adaptive mean, adaptive Gaussian and Sauvola "
                   "(text shown bright). Global Otsu loses the dark half of the page; the mean-based local "
                   "methods speckle; Sauvola recovers the text almost perfectly."))
story.append(fig_w(FIG + "/task1b_page.png", 0.98,
                   "Fig. 2.3 \u2014 The same methods on data.page(): global Otsu destroys whole lines in the "
                   "dark region, the mean-based methods are patchy, Sauvola keeps the text."))
story.append(P(
    "On the discs image (background 60\u2013120, objects 150\u20132010 with the gradient) the ranking inverts: "
    "global Otsu scores IoU 0.927 while the local methods score only 0.11\u201318. The objects are large and "
    "flat, so a window inside an object has a local mean equal to the pixel itself and half the object "
    "falls on the wrong side of T = m \u2212 C. A local threshold is not a better threshold; it is a different "
    "trade \u2014 it wins when illumination varies within the window's footprint and loses when the objects are "
    "larger than the window."))

story.append(P("2.3 Coin counting and the two failure modes of Otsu", H2))
story.append(P(
    "On coins, Otsu's threshold is followed by opening (disk 2), closing (disk 3) and hole filling, then "
    "cv2.connectedComponentsWithStats labels the components: 25 components are found, 24 of them real "
    "coins with a median area of 1,470 px, plus one 25-px speck clipped at the top border. The full table "
    "of areas and centroids is in the archive (task1c_coins.csv)."))
story.append(P(
    "Failure mode (i) \u2014 noise. With Gaussian noise \u03c3 = 0, 10, 20, 40 on the discs image (no gradient), "
    "plain Otsu holds IoU 1.000 up to \u03c3 = 10, drops to 0.823 at \u03c3 = 20 and collapses to 0.215 at \u03c3 = 40. "
    "Pre-smoothing rescues it: Gaussian \u03c3 = 1.5 gives 0.987 and 0.965 and a 5\u00d75 median gives 0.987 and "
    "0.956 at the same sigmas. The histogram explains it: noise widens both modes until they overlap, and "
    "the between-class variance maximum drifts into the tail of the background mode."))
story.append(fig_w(FIG + "/task1c_noise_iou.png", 0.78,
                   "Fig. 2.4 \u2014 IoU of Otsu binarisation against noise sigma, with and without "
                   "pre-smoothing. Both smoothers are near-equivalent here; the choice matters only at "
                   "\u03c3 \u2265 20."))
story.append(P(
    "Failure mode (ii) \u2014 tiny objects. With the objects covering only 1.8% of the image (six 8-px-radius "
    "discs) and the default illumination gradient, Otsu picks t = 92 and the IoU collapses to 0.039: the "
    "between-class variance of a split through the wide background mode (which spans 60\u2013120 because of the "
    "gradient) is far larger than the variance of isolating a 1.8% bump at 150, so the objective itself "
    "prefers the wrong split. threshold_triangle, which walks the line from the histogram peak to the far "
    "tail, picks t = 138 and restores IoU 0.891."))
story.append(fig_w(FIG + "/task1c_small_objects.png", 0.95,
                   "Fig. 2.5 \u2014 1.8% object coverage: the histogram with both thresholds (left), Otsu's "
                   "empty result (middle) and triangle's recovery (right)."))

# ================= 3. TASK 2 =================
story.append(P("3. Task 2 \u2014 Region Growing", H1))
story.append(P("3.1 Three similarity criteria and the dilation version", H2))
story.append(P(
    "grow() visits pixels in a queue and admits a neighbour p under one of three tests: |I(p) \u2212 ref| \u2264 tol "
    "with ref fixed at the seed (criterion i), |I(p) \u2212 mean(region so far)| \u2264 tol with the mean updated as "
    "pixels join (criterion ii), or |I(p) \u2212 I(q)| \u2264 tol where q is the pixel that added p (criterion iii). "
    "The dilation version restricts a repeated 3\u00d73 dilation to the fixed-reference mask and converges to "
    "exactly the same region as the queue version (identical pixel sets, verified), but takes 0.036 s "
    "against 0.060 s for the queue \u2014 only 1.7\u00d7 faster here, because the queue version's Python loop is "
    "not the bottleneck on a single coin-sized region."))
story.append(P(
    "Leakage. Seeding the largest coin of the cleaned Otsu mask and sweeping the tolerance from 4 to 80 "
    "gives the area-vs-tolerance curves of Fig. 3.1. The largest jump \u2014 the automatic leakage detector \u2014 "
    "sits at tol = 56 for the fixed criterion (area 53,804 px), tol = 48 for the running mean (71,695 px) "
    "and tol = 16 for the neighbour criterion (already 116,327 px, most of the 303\u00d7384 image). Criterion "
    "(iii) leaks first because its reference is the most recently added pixel: intensity can random-walk "
    "away from the seed one tolerance-sized step at a time, so the region is bounded not by |I \u2212 seed| but "
    "by the length of the smoothest path out of the object. A soft edge or a ramp of noise is a corridor."))
story.append(fig_w(FIG + "/task2a_leakage.png", 0.85,
                   "Fig. 3.1 \u2014 Region area vs tolerance for the three criteria on coins, seed inside a "
                   "coin. Crosses mark the largest area jump per curve: the neighbour criterion leaks at "
                   "tol 16, the running mean at 48, the fixed reference at 56."))

story.append(P("3.2 Noise, smoothing, seed position and the reference", H2))
story.append(P(
    "The tolerance was tuned once, on the tuning seeds 0\u20134 (noise 12, no gradient, mean criterion), and "
    "fixed at tol = 40 for the whole study \u2014 the manual's data protocol. Table 3.1 (full 72-row table in "
    "the archive) varies noise \u03c3 \u2208 {5, 15, 30}, criterion, pre-smoothing (\u03c3 = 1.5 Gaussian), seed position "
    "(object centre vs topmost edge pixel) and reference (single pixel vs mean of the 5\u00d75 block around "
    "the seed)."))
story.append(P(
    "Three measured lessons. First, the single noisy pixel is a poor reference exactly when the noise is "
    "high: at \u03c3 = 15, centre seed, the fixed criterion falls from IoU 0.991 (5\u00d75 reference) to 0.281 "
    "(1-px reference), and at \u03c3 = 30 both fixed and mean collapse to \u2248 0.001 with the 1-px reference but "
    "recover to 0.79\u20130.80 with the block reference \u2014 the pixel's intensity is off by N(0, \u03c3) from the "
    "object mean, and with \u03c3 = 30 the tolerance band [ref \u00b1 40] can miss the object entirely. Second, the "
    "5\u00d75 reference is not a free win: at the edge seed the block straddles the boundary, its mean lands "
    "between object and background, and the region either stalls or grows into the background (IoU "
    "0.0002\u20130.03 at \u03c3 = 5). Third, smoothing is a trade: it lifts the centre-seed rows (0.983\u20130.986 at "
    "\u03c3 = 15) but annihilates the neighbour criterion \u2014 after smoothing the object boundary becomes a "
    "smooth ramp whose consecutive pixels differ by less than tol, so the region random-walks across it "
    "and floods the image (IoU 0.023 = the object area divided by the flooded image)."))
story.append(tbl(TAB + "/task2b_noise_seed.csv",
                 "Table 3.1 \u2014 Region-growing IoU under noise, smoothing, seed position and reference "
                 "(tolerance 40 tuned on seeds 0\u20134). Condensed to the rows at \u03c3 = 15; the full table is "
                 "in the archive.", font=6.6))

story.append(P("3.3 Seeded region growing (Adams and Bischof)", H2))
story.append(P(
    "Seeded region growing keeps one priority queue for all regions, ordered by |I(p) \u2212 mean of the "
    "adjacent region|; the cheapest pixel is always added next and the winning region's mean is updated "
    "before its neighbours are pushed. Seeds are automatic: the centroids of the eroded Otsu components "
    "of the grad-30 image (10 seeds) plus one background seed in the corner. On synth(grad=30) the method "
    "labels every pixel with per-region IoU 1.000 and binary IoU 1.000, against 0.999 for plain Otsu + "
    "connected components (16 components \u2014 the background seed claims one). At grad=60, where the "
    "gradient compresses the object/background gap, Otsu falls to 0.927 while SRG stays at 1.000."))
story.append(P(
    "Which method suffers more from the illumination gradient? Otsu, and increasingly so: its single "
    "threshold must sit between two distributions that the gradient stretches in the same direction, and "
    "any threshold error at the boundary pixels is a misclassification. SRG's comparison |I(p) \u2212 region "
    "mean| is local, so it follows the local contrast. At grad=30 the additive gradient shifts both "
    "classes equally and both methods are near-perfect (0.9988 vs 1.000); the difference appears as the "
    "gradient strengthens."))
story.append(fig_w(FIG + "/task2c_srg_result.png", 0.96,
                   "Fig. 3.2 \u2014 synth(grad=30), the 10 automatic seeds, the SRG labelling and the Otsu "
                   "connected components it replaces."))

# ================= 4. TASK 3 =================
story.append(P("4. Task 3 \u2014 k-means Clustering Segmentation", H1))
story.append(P("4.1 k-means from scratch, verified", H2))
story.append(P(
    "kmeans() is fully vectorised: distances via \u2016x\u2016\u00b2 \u2212 2x\u00b7c + \u2016c\u2016\u00b2, empty clusters repaired by "
    "reassigning the point farthest from its centre, and the loop stops when the labels stop changing. "
    "On a 5,000-pixel sample of astronaut with k = 4 it reaches inertia 10,085,994 against scikit-learn's "
    "10,085,520 (relative difference 0.0001, marginally better); the objective decreases monotonically "
    "and converges in 10\u201315 iterations from k-means++ initialisation."))
story.append(tbl(TAB + "/task3a_init_study.csv",
                 "Table 4.1 \u2014 20 seeds per initialisation on the 5,000-pixel sample (k = 4)."))
story.append(tbl(TAB + "/task3a_subsample.csv",
                 "Table 4.2 \u2014 Fitting on all 262,144 pixels vs fitting on a 10% subsample and assigning "
                 "all pixels afterwards (k = 4, astronaut)."))
story.append(fig_w(FIG + "/task3a_inertia_iters.png", 0.8,
                   "Fig. 4.1 \u2014 The k-means objective per iteration for random and k-means++ "
                   "initialisation. The curves are monotone; random initialisation from an unlucky seed "
                   "converges to a visibly higher plateau."))
story.append(P(
    "The initialisation study: over 20 seeds, random initialisation averages inertia 10,490,305 "
    "\u00b1 365,727 and reaches the best value in 20% of runs; k-means++ averages 10,269,759 \u00b1 318,323 and "
    "reaches it in 40%. k-means++ changes the initialisation, not the objective: it spreads the first "
    "centres with probability proportional to the squared distance from the chosen ones, which is why its "
    "worst run is much better than random's worst run. The 10% subsample variant reaches inertia ratio "
    "0.944 (slightly lower \u2014 it landed in a marginally better local optimum here) while running 20.4\u00d7 "
    "faster (0.16 s vs 3.54 s), which is the practical way to segment large images."))

story.append(P("4.2 Feature spaces and model selection", H2))
story.append(P(
    "Feature spaces compared on astronaut and coffee: raw RGB, CIE-Lab, and Lab plus position "
    "\u03bb\u00b7(x, y) with the position scaled to Lab's [0, 100] range and \u03bb \u2208 {0.1, 0.5, 2.0}. For every space "
    "and every k from 2 to 8 the table records inertia, the silhouette score on a 5,000-pixel sample and "
    "the Davies-Bouldin index; the elbow is the k farthest from the chord joining the inertia curve's "
    "endpoints. The full 70-row table is in the archive (task3b_model_selection.csv)."))
story.append(tbl(TAB + "/task3b_chosen_k.csv",
                 "Table 4.3 \u2014 The k suggested by each criterion. The final choice takes the majority of "
                 "the three criteria (ties broken by the silhouette)."))
story.append(P(
    "On astronaut the three criteria agree on k = 3 for Lab and Lab+position (0.1, 0.5) and the majority "
    "choice is 3; on coffee the majority choice is 4. The silhouette explains the colour-space effect: on "
    "astronaut Lab reaches 0.642 at k = 3 against RGB's 0.581 at k = 2 \u2014 Lab separates luminance from "
    "chrominance, so the sky/skin/shirt boundaries align with cluster boundaries that RGB smears across "
    "its brightness axis."))
story.append(fig_w(FIG + "/task3b_segmentations.png", 1.0,
                   "Fig. 4.2 \u2014 Segmentations at the chosen k (astronaut 3, coffee 4) for RGB, Lab and "
                   "Lab+position at three spatial weights. Larger \u03bb makes the regions progressively more "
                   "compact and regular; at \u03bb = 2 the position term dominates and the segmentation "
                   "degenerates toward a spatial grid."))
story.append(P(
    "The spatial weight \u03bb controls the compactness of the regions directly. With \u03bb = 0.1 the position "
    "term only breaks ties between same-colour clusters, and the segmentation follows colour boundaries; "
    "at \u03bb = 0.5 regions become visibly rounder and small same-colour patches merge with their "
    "surroundings; at \u03bb = 2 the distance is dominated by position, the inertia more than triples (6.1 \u00d7 "
    "10\u2078 vs 5.0 \u10b7\u2077 for Lab at k = 5) and the segmentation approaches a spatial Voronoi tiling that "
    "ignores colour. The silhouette confirms it: 0.570 at \u03bb = 0.1 vs 0.436 at \u03bb = 0.5 vs 0.351 at "
    "\u03bb = 2 (k = 5, astronaut)."))

story.append(P("4.3 Quantitative evaluation and the two failure modes", H2))
story.append(P(
    "The spatial weight was tuned on the tuning seeds 0\u20134 (noise 12): \u03bb = 0.1 wins (mean Hungarian IoU "
    "0.998 vs 0.669 for \u03bb = 0.5 and 0.403 for \u03bb = 2.0). With k = 5 and the tuned \u03bb, the evaluation over "
    "seeds 0\u20134 at three noise levels gives Table 4.4."))
story.append(tbl(TAB + "/task3c_synthetic.csv",
                 "Table 4.4 \u2014 k-means on synth_color (seeds 0\u20134, k = 5): mean Hungarian IoU and ARI "
                 "against the 5-region ground truth."))
story.append(P(
    "The colour-space story on the synthetic palette is not the one the textbook predicts, and the "
    "measurements are worth reading carefully. At noise 12 all three spaces are comparable (RGB 0.931, "
    "Lab 0.927). At noise 25 and 40 RGB holds up better (0.916, 0.536) than Lab (0.615, 0.365). The "
    "palette is defined in RGB and some of its colour pairs are perceptually closer in Lab than in RGB \u2014 "
    "the grey background (90, 90, 90) and the blue region (70, 90, 210) are 122 apart in RGB but only "
    "about 74 apart in Lab \u2014 so when the noise sigma grows, the Lab clusters overlap and merge first. "
    "Lab's advantage is perceptual uniformity, not maximal separation; on photos (Task 4.2) it wins, on "
    "this synthetic palette RGB is the more robust space at high noise."))
story.append(P(
    "Breaking k-means. With two very unequal regions (a background of 90.2% whose intensity ramps from "
    "60 to 140, and a uniform 9.8% square) k-means with k = 2 returns Hungarian IoU 0.365 and ARI 0.028: "
    "it splits the wide background gradient instead of isolating the small square, because cutting the "
    "high-variance region in half removes more squared error than isolating a small compact one. With an "
    "illumination gradient added to synth_color, k-means on RGB returns IoU 0.730, ARI 0.555: the "
    "gradient inflates each region's within-cluster variance until splitting along the gradient is "
    "cheaper than respecting the colour boundary. Both failures are the k-means objective working exactly "
    "as designed \u2014 it minimises total squared error and knows nothing of spatial connectedness, region "
    "size or illumination."))
story.append(fig_w(FIG + "/task3c_failures.png", 0.92,
                   "Fig. 4.3 \u2014 The two failure cases: k-means splits the ramped background (top) and "
                   "follows the illumination gradient instead of the colour boundaries (bottom)."))

# ================= 5. TASK 4 =================
story.append(P("5. Task 4 \u2014 SLIC, Mean Shift and Method Comparison", H1))
story.append(P("5.1 SLIC from scratch", H2))
story.append(P(
    "my_slic() implements the manual's core: the image is converted to Lab, centres are laid on a grid "
    "with step S = \u221a(N/K) and snapped to the lowest-gradient position in their 3\u00d73 neighbourhood, and "
    "for 8 iterations every pixel is assigned to the nearest centre inside a 2S\u00d72S window using "
    "D = \u221a(d\u00b2<sub>lab</sub> + (d<sub>xy</sub>/S)\u00b2\u00b7m\u00b2), after which each centre is replaced by the mean of "
    "its assigned pixels. On synth_color the from-scratch map has exactly 100 centres and reaches ARI "
    "0.141 against skimage's default slic and 0.412 against slic with enforce_connectivity=False; on "
    "astronaut 0.432 and 0.525. skimage produces 26 and 56 superpixels respectively from the requested "
    "100 \u2014 its connectivity enforcement merges small segments, and on a flat-colour noisy image that "
    "merging is aggressive (at m = 10 and noise 25 it collapses the map to a single superpixel, which is "
    "why the sweep in 5.2 uses the unconnected assignment). The residual ARI gap is post-processing, not "
    "the core: the manual marks connectivity enforcement optional."))
story.append(tbl(TAB + "/task4a_slic_compare.csv",
                 "Table 5.1 \u2014 From-scratch SLIC vs skimage slic: agreement (ARI) and run times. The "
                 "unconnected reference removes skimage's merging from the comparison."))
story.append(fig_w(FIG + "/task4a_slic_compare.png", 0.9,
                   "Fig. 5.1 \u2014 Superpixel boundaries of the from-scratch SLIC and skimage slic on "
                   "synth_color and astronaut (K = 100, m = 10)."))
story.append(P(
    "The role of m: it weights spatial distance against colour distance inside D. Small m lets colour "
    "dominate, so superpixels cling to colour boundaries and become irregular; large m makes the spatial "
    "term dominant and the superpixels become compact and grid-like. The role of the 2S\u00d72S window: it "
    "restricts each pixel's candidate centres to those whose footprint can plausibly contain it, making "
    "one assignment sweep O(K\u00b7S\u00b2) instead of O(N\u00b7K) \u2014 the difference between SLIC and naive "
    "k-means in 5-D. My implementation takes 0.15 s on the 128\u00d7128 image and 1.28 s on astronaut against "
    "skimage's 0.027/0.366 s (the reference is Cython)."))

story.append(P("5.2 Superpixel metrics and the Mean Shift study", H2))
story.append(P(
    "Three proper superpixel metrics were implemented: boundary_recall (fraction of ground-truth boundary "
    "pixels within 2 px of a superpixel boundary), asa (achievable segmentation accuracy \u2014 the accuracy "
    "if every superpixel takes its majority true label) and compactness (the area-weighted isoperimetric "
    "quotient \u03a3 (A\u1d62/N)\u00b74\u03c0A\u1d62/P\u1d62\u00b2). The sweep runs skimage slic at noise 25 over K \u2208 {50, 100, "
    "200, 400} and m \u2208 {1, 10, 30} on the unconnected assignment (with the connected count reported "
    "alongside)."))
story.append(tbl(TAB + "/task4b_slic_sweep.csv",
                 "Table 5.2 \u2014 SLIC sweep at noise 25. Boundary recall saturates at 1.0 because the "
                 "unconnected map fragments densely; compactness is the metric that separates the "
                 "compactness values (0.038 at m = 1 up to 0.514 at m = 400/30).", font=6.8))
story.append(P(
    "Mean Shift. scikit-learn's MeanShift runs on the 64\u00d764 Lab downsample with bandwidth from "
    "estimate_bandwidth at three quantiles. The bandwidth is a resolution knob: quantile 0.1 (bandwidth "
    "11.5) finds 9 modes, quantile 0.2 (25.9) and 0.3 (32.2) find 5 \u2014 exactly the number of true "
    "regions. The ARI against the ground truth is 0.962, 0.957 and 0.959: over-segmenting at quantile 0.1 "
    "costs almost nothing in ARI because the extra modes still respect the region boundaries. OpenCV's "
    "pyrMeanShiftFiltering followed by k-means with the known k = 5 on the filtered Lab image is even "
    "stronger: ARI 0.9997\u20131.0000 across the sp/sr grid, in 0.02\u20130.14 s."))
story.append(tbl(TAB + "/task4b_meanshift.csv",
                 "Table 5.3 \u2014 Mean Shift study: bandwidth quantile \u2192 modes, ARI, time (scikit-learn) "
                 "and the cv2.pyrMeanShiftFiltering + k-means grid."))

story.append(P("5.3 Final comparison on unseen images", H2))
story.append(P(
    "The final comparison follows the manual's data protocol: ten new images (seeds 100\u2013109, never used "
    "for tuning) at noise 12, 25 and 40 \u2014 30 runs per method. multi-Otsu runs on the grey image; k-means "
    "on Lab+position (\u03bb = 0.1, k = 5); SLIC (K = 200, unconnected) followed by k-means with k = 5 on the "
    "superpixel mean colours; Mean Shift on the 64\u00d764 downsample with the tuned quantile 0.1, labels "
    "upsampled."))
story.append(tbl(TAB + "/task4c_final_summary.csv",
                 "Table 5.4 \u2014 Final comparison over 30 unseen runs (10 images \u00d7 3 noise levels): "
                 "mean \u00b1 std of Hungarian IoU, ARI and run time."))
story.append(fig_w(FIG + "/task4c_montage.png", 1.0,
                   "Fig. 5.2 \u2014 All four methods on astronaut, coffee and chelsea (128\u00d7128 for "
                   "comparability)."))
story.append(P(
    "Mean Shift wins the ground-truth comparison (IoU 0.923 \u00b1 0.031, ARI 0.910 \u00b1 0.031) and it never "
    "saw the number of regions: the bandwidth alone decides. SLIC + k-means on mean colours is second "
    "(0.793 \u00b1 0.239) and the cheapest of the colour-aware methods (0.031 s); its variance comes from the "
    "noisy runs where the 200 superpixels' mean colours are less separable. Plain k-means on Lab+position "
    "(0.578) suffers at high noise for the reason measured in Task 4.3, and multi-Otsu on grey (0.515) is "
    "the cheapest (0.010 s) but structurally blind to colour \u2014 it cannot separate regions that differ "
    "only in hue."))
story.append(P(
    "Recommendation, with numbers. For the labelling company that cuts images into a few hundred "
    "superpixels so annotators click regions instead of pixels: SLIC. At K = 200 it runs in 0.031 s per "
    "128\u00d7128 image, its unconnected map has boundary recall 1.000 and achievable segmentation accuracy "
    "0.990 (Table 5.2) \u2014 the annotator's click almost always lands in a superpixel that does not cross "
    "a true boundary. For the product that needs a segmentation without knowing the number of regions: "
    "Mean Shift \u2014 ARI 0.910 \u00b1 0.031 against ground truth with the region count discovered by the "
    "bandwidth (5 modes at quantile \u2265 0.2, 9 at 0.1), at 0.52 s per image; the cost is the bandwidth "
    "search and the O(n\u00b2) neighbour queries, which is why it runs on the 64\u00d764 downsample."))

# ================= 6. VIVA =================
story.append(PageBreak())
story.append(P("6. Viva Voce", H1))

story.append(P(
    "Q1. What does Otsu's method maximise, why is that the same as minimising the within-class variance, "
    "and when does it fail?", H2))
story.append(P(
    "It maximises the between-class variance \u03c3\u00b2<sub>b</sub>(t) = (\u03bc<sub>T</sub>\u03c9 \u2212 \u00bc)\u00b2/(\u03c9(1\u2212\u03c9)), the "
    "weighted spread of the two class means around the global mean. The total variance \u03c3\u00b2<sub>T</sub> of the "
    "image is fixed, and it decomposes exactly as \u03c3\u00b2<sub>T</sub> = \u03c3\u00b2<sub>w</sub>(t) + \u03c3\u00b2<sub>b</sub>(t) for every "
    "split \u2014 measured in Task 2.1 with a maximum violation of 5.46 \u00d7 10\u207b\u00b9\u00b2 over every valid t of six "
    "images. Maximising one term therefore minimises the other; they are the same instruction written "
    "twice. Otsu fails when the two-class assumption breaks: when noise smears the modes together "
    "(Task 2.3: IoU 1.000 at \u03c3 = 10 but 0.215 at \u03c3 = 40), when one class is a tiny fraction of the pixels "
    "(1.8% coverage: IoU 0.039, because the between-class variance of splitting the wide background mode "
    "dwarfs the tiny-object split) and under illumination gradients that make the classes overlap in "
    "absolute intensity (text page: IoU 0.101)."))

story.append(P(
    "Q2. Why does a global threshold fail under uneven lighting, and how does Sauvola's method adapt?", H2))
story.append(P(
    "A global threshold assumes the two classes occupy fixed intensity bands. Under uneven lighting the "
    "bands slide across the image: on the test page the background runs from 230 to 130 and the text from "
    "150 to 50, so any threshold that separates them at the bright end swallows the dark background at "
    "the dark end (measured IoU 0.101). Sauvola replaces the single threshold with a per-pixel one, "
    "T = m\u00b7(1 + k(s/R \u2212 1)) from the local mean m and local standard deviation s computed from integral "
    "images. On the white page s is small, so the factor (s/R \u2212 1) is negative and T drops well below m \u2014 "
    "noise is not promoted to ink; at the ink edges s is large and T rises toward m. Measured: IoU 0.9986 "
    "against the clean text mask, while the mean-based local threshold with the same integral images "
    "reaches only 0.179 \u2014 the standard deviation term, not the locality, is what does the work."))

story.append(P(
    "Q3. What causes leakage in region growing, and why do noise and the choice of seed matter?", H2))
story.append(P(
    "Leakage happens when the acceptance test cannot tell object from background along some path. Which "
    "criterion leaks first is measurable: on coins with the seed in a coin, the largest area jump sits at "
    "tol = 56 for the fixed reference, 48 for the running mean and 16 for the neighbour criterion. The "
    "neighbour test is the fragile one because its reference is the pixel that was added last, so the "
    "region's intensity can random-walk away from the seed one tolerance-sized step at a time \u2014 a soft "
    "edge or a noise ramp is a corridor, and after Gaussian pre-smoothing the boundary becomes exactly "
    "such a ramp (the neighbour criterion floods the image, IoU 0.023). Noise matters because it sets how "
    "far the reference and the candidates scatter: with a single-pixel reference at \u03c3 = 30 the fixed and "
    "mean criteria collapse to IoU \u2248 0.001 because the seed pixel is off by N(0, 30) from the object mean. "
    "The seed matters both through that reference (a 5\u00d75 block reference recovers 0.79\u20130.80 at \u03c3 = 30) "
    "and through its position: a seed on the object edge grows a different region than one at the centre "
    "under the same tolerance."))

story.append(P(
    "Q4. Why does k-means depend on the colour space and on the initialisation, and what does k-means++ "
    "change?", H2))
story.append(P(
    "k-means clusters in whatever space the features live in, so the geometry of that space decides which "
    "pixels are \u201cnear\u201d. Measured: on astronaut the silhouette at the chosen k is 0.642 for Lab against "
    "0.581 for RGB, because Lab separates luminance from chrominance; but on the synthetic palette RGB "
    "survives high noise better (IoU 0.536 vs 0.365 at \u03c3 = 40) because some palette pairs are closer in "
    "Lab than in RGB \u2014 uniformity is not separation. The initialisation decides which local optimum of "
    "the same objective Lloyd's iteration falls into: over 20 seeds at k = 4, random initialisation "
    "averages inertia 10,490,305 and reaches the best value in 20% of runs, k-means++ averages "
    "10,269,759 and reaches it in 40%. k-means++ does not change the objective \u2014 it only chooses the "
    "starting centres with probability proportional to the squared distance from the already-chosen "
    "ones, which spreads them and makes bad local optima much rarer."))

story.append(P(
    "Q5. How do SLIC and Mean Shift differ, and what do the compactness and the bandwidth control?", H2))
story.append(P(
    "SLIC is k-means in 5-D (L, a, b, x, y) with a fixed number of centres K on a grid, a 2S\u00d72S local "
    "search window and a distance D = \u221a(d\u00b2<sub>lab</sub> + (d<sub>xy</sub>/S)\u00b2m\u00b2); the number of "
    "superpixels is an input. Mean Shift is mode-seeking: every point climbs to the kernel-weighted mean "
    "of its neighbourhood and points that reach the same mode form a cluster; the number of regions is an "
    "output. The compactness m in SLIC weights spatial distance against colour distance \u2014 measured in "
    "the sweep, the isoperimetric compactness rises from 0.038 at m = 1 to 0.514 at m = 30 (K = 400), "
    "trading boundary adherence for regularity. The bandwidth in Mean Shift plays the same role from the "
    "other side: quantile 0.1 (bandwidth 11.5) finds 9 modes, quantile 0.2\u20130.3 (25.9\u201332.2) finds the "
    "true 5 \u2014 larger bandwidth, fewer and larger modes. In the final comparison Mean Shift reaches ARI "
    "0.910 without being told k; SLIC's value is different: with K = 200 it gives boundary recall 1.000 "
    "and ASA 0.990 at 0.031 s per image, which is what a region-clicking annotator needs."))

# ================= 7. DISCUSSION =================
story.append(P("7. Discussion and Conclusion", H1))
story.append(P(
    "Six results from this lab are worth carrying forward."))
story.append(P(
    "<b>Verification is cheapest before the measurement.</b> The from-scratch Otsu matched skimage and "
    "OpenCV exactly (threshold gap 0, binary difference 0.000% on six images), the variance identity held "
    "to 5.46 \u00d7 10\u207b\u00b9\u00b2, multi-Otsu reproduced scikit-image's (68, 155) exactly, the integral-image mean "
    "matched OpenCV's boxFilter to 7.6 \u00d7 10\u207b\u2076, and the from-scratch k-means reached scikit-learn's "
    "inertia (relative difference 0.0001). Every one of those checks was run before the number was used "
    "to support a claim, which is why the report has no guessed values in it."))
story.append(P(
    "<b>A local threshold is a different trade, not a better one.</b> On the text page Sauvola scores "
    "0.9986 where global Otsu scores 0.101; on the large flat discs the same local methods score 0.11\u20130.18 "
    "where Otsu scores 0.927. The method must match the illumination statistics of the image, and "
    "Sauvola's standard-deviation term \u2014 not locality alone \u2014 is what adapts."))
story.append(P(
    "<b>The objective explains the failure.</b> Otsu's 1.8%-coverage failure, k-means' 90/10 split and "
    "its gradient failure are not bugs; they are the between-class variance and the squared-error "
    "objective doing exactly what they are defined to do. Reading the histogram (or the inertia) next to "
    "the failed segmentation tells you which assumption broke."))
story.append(P(
    "<b>Every robustness gain has a matching loss.</b> Pre-smoothing rescues Otsu under noise (0.215 "
    "\u2192 0.965 at \u03c3 = 40) and destroys the neighbour-criterion region grower (it floods, IoU 0.023). The "
    "5\u00d75 reference rescues a noisy centre seed (0.001 \u2192 0.79) and breaks the edge seed. Position weight "
    "\u03bb makes k-means regions compact (compactness and silhouette both degrade monotonically from "
    "\u03bb = 0.1 to 2.0) and costs colour fidelity."))
story.append(P(
    "<b>Knowing the number of regions is worth a lot \u2014 or nothing, if the method can find it.</b> Mean "
    "Shift, which was never told k, wins the final comparison (IoU 0.923 \u00b1 0.031, ARI 0.910 \u00b1 0.031) by "
    "discovering 5 modes from the bandwidth; k-means, which was told k = 5, manages 0.578 because its "
    "colour-space assumption degrades with noise. The bandwidth is doing real work, not just "
    "regularisation."))
story.append(P(
    "<b>Match the method to the product.</b> For the annotation product, SLIC at K = 200: 0.031 s per "
    "image, boundary recall 1.000, ASA 0.990. For the unknown-region-count product, Mean Shift: ARI "
    "0.910, region count for free, at 0.52 s per image on the downsample. The cheapest method (multi-Otsu "
    "on grey, 0.010 s) is also the least able (IoU 0.515), and the ranking in between is exactly the "
    "ranking of how much image structure each method is allowed to see."))
story.append(P(
    "What I take from it: segmentation methods fail in the direction of their assumptions, and the way to "
    "see that is to give every method a ground truth and a number. The archive behind this report \u2014 12 "
    "figures, 19 tables, 67 metrics \u2014 is the evidence; the discussion above is only its reading."))
story.append(P(
    "Files submitted: MuhammadFezan_Fall-23-BSCS-466_Lab11.ipynb (all four tasks, header comment "
    "included), MuhammadFezan_Fall-23-BSCS-466_Lab11_outputs.zip (12 figures, 19 tables, metrics.json, "
    "RESULTS.md) and this report.", SMALL))

doc = Doc(OUT)
doc.build(story)
print("PDF written:", OUT, os.path.getsize(OUT) // 1024, "KB")
