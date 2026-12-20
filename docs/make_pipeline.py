"""
Draw the pipeline figure: docs/pipeline.svg (and .png).

    python docs/make_pipeline.py

A methods-paper figure rather than a mind map: five numbered stages stacked top
to bottom, three cohorts kept in their own columns, everything on one grid so
boxes line up and arrows run straight. Edit the CARDS below, not the SVG.

PNG is written too if rsvg-convert is on the PATH (brew install librsvg).
"""
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent

W, H = 1680, 1065
INK, MUTED, HAIR = "#1f2933", "#52606d", "#cbd2d9"
FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"

# One accent per cohort, plus one for models and one for the no-ML yardstick.
BLUE = ("#2f6fb3", "#eff5fb")      # Phase 1, and SNP evidence everywhere
GREEN = ("#2f8f63", "#eef8f2")     # Phase 2, gene content
AMBER = ("#b7791f", "#fdf6e7")     # Phase 3, expression
PURPLE = ("#6b4fa0", "#f4f1fa")    # models
RED = ("#b4544f", "#fdf0ef")       # the rule-based yardstick
GREY = ("#8c98a4", "#f5f7f9")      # plumbing and pending work

COL = {"a": (196, 618), "b": (646, 1146), "c": (1174, 1644)}   # x start, x end
GUTTER = 40                                                     # stage labels live left of this

parts = []
def add(s): parts.append(s)


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=11, fill=INK, weight="normal", anchor="start", style="", spacing=""):
    extra = f' letter-spacing="{spacing}"' if spacing else ""
    style = f' font-style="{style}"' if style else ""
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" fill="{fill}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{extra}{style}>{esc(s)}</text>')


def card(x, y, w, h, title, sub=None, accent=GREY, dashed=False, mono=False, align="center"):
    """One box. Returns its connection points so arrows never need magic numbers."""
    stroke, fill = accent
    dash = ' stroke-dasharray="5 4"' if dashed else ""
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="7" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.2"{dash}/>')
    cx = x + w / 2 if align == "center" else x + 14
    anchor = "middle" if align == "center" else "start"
    ty = y + 22 if align == "left" else y + (h / 2 + 4 if sub is None else h / 2 - 5)
    family = "SFMono-Regular, Menlo, monospace" if mono else FONT
    add(f'<text x="{cx}" y="{ty}" font-family="{family}" font-size="12.5" fill="{INK}" '
        f'font-weight="600" text-anchor="{anchor}">{esc(title)}</text>')
    if sub:
        for i, line in enumerate(sub if isinstance(sub, list) else [sub]):
            add(f'<text x="{cx}" y="{ty + 15 + i * 13}" font-family="{FONT}" font-size="10.5" '
                f'fill="{MUTED}" text-anchor="{anchor}">{esc(line)}</text>')
    return {"cx": x + w / 2, "top": y, "bottom": y + h, "left": x, "right": x + w, "cy": y + h / 2}


def arrow(x1, y1, x2, y2, dashed=False, color="#8c98a4"):
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    add(f'<path d="M {x1} {y1} L {x2} {y2}" stroke="{color}" stroke-width="1.3" '
        f'fill="none" marker-end="url(#arrow)"{dash}/>')


def elbow(x1, y1, x2, y2, dashed=False, color="#8c98a4"):
    """Down, across, down again: keeps every connector on the grid."""
    mid = (y1 + y2) / 2
    dash = ' stroke-dasharray="4 4"' if dashed else ""
    add(f'<path d="M {x1} {y1} V {mid} H {x2} V {y2}" stroke="{color}" stroke-width="1.3" '
        f'fill="none" marker-end="url(#arrow)" stroke-linejoin="round"{dash}/>')


def band(y, h, label, number, tint=None):
    if tint:
        add(f'<rect x="{GUTTER + 18}" y="{y}" width="{W - GUTTER - 58}" height="{h}" rx="10" '
            f'fill="{tint}" stroke="none"/>')
    text(GUTTER + 2, y + 20, number, size=20, fill="#b8c1cb", weight="700")
    for i, word in enumerate(label.split()):
        text(GUTTER + 2, y + 42 + i * 13, word.upper(), size=9.5, fill=MUTED, weight="700", spacing="1.1")


# ---------------------------------------------------------------- canvas
add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
    f'font-family="{FONT}">')
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
add('<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
    'orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#8c98a4"/></marker></defs>')

text(GUTTER, 46, "Predicting antimicrobial resistance from multi-omics evidence", size=21, weight="700")
text(GUTTER, 68, "Three cohorts, one pipeline: raw data at the top, scored models at the bottom.",
     size=12, fill=MUTED)

# Column headers: one per cohort.
heads = [
    ("a", "PHASE 1", "Giessen", "809 E. coli isolates", BLUE, "done"),
    ("b", "PHASE 2", "Moradigaravand", "1,936 E. coli isolates", GREEN, "done"),
    ("c", "PHASE 3", "Khaledi", "414 P. aeruginosa isolates", AMBER, "expression done, genomes running"),
]
for key, phase, name, size, accent, state in heads:
    x0, x1 = COL[key]
    add(f'<rect x="{x0}" y="92" width="{x1 - x0}" height="3" rx="1.5" fill="{accent[0]}"/>')
    text(x0, 116, phase, size=9.5, fill=accent[0], weight="700", spacing="1.2")
    text(x0 + 62, 116, f"{name} · {size}", size=11.5, fill=INK, weight="600")
    text(x0, 132, state, size=10, fill=MUTED, style="italic")

# ---------------------------------------------------------------- 01 data
band(148, 92, "Data in", "01")
d_a = card(COL["a"][0], 160, 422, 62, "Published SNP matrix",
           ["809 x 61k positions, R/S for CIP CTX CTZ GEN", "Ren et al. 2022"], BLUE)
d_b = card(COL["b"][0], 160, 500, 62, "Sequencing reads (ENA)",
           ["paired FASTQ per isolate", "S/I/R phenotypes, 12 antibiotics"], GREEN)
d_c = card(COL["c"][0], 160, 470, 62, "Expression + genomes",
           ["GEO GSE123544 · SRA PRJNA526797", "CLSI S/R for CIP CTZ TOB MEM"], AMBER)

# ---------------------------------------------------------------- 02 processing
band(262, 212, "Processing", "02", tint="#fbfcfd")
p_a = card(COL["a"][0], 300, 422, 56, "src.prepare",
           "cache the matrix, group isolates into clonal families", BLUE, mono=True)

bx = COL["b"][0]
s1 = card(bx, 286, 150, 46, "fastp", "trim reads", GREEN, mono=True)
s2 = card(bx + 172, 286, 150, 46, "Shovill", "assemble", GREEN)
s3 = card(bx + 344, 286, 156, 46, "src.assembly_qc", "1,921 of 1,936 pass", GREEN, mono=True)
arrow(s1["right"], s1["cy"], s2["left"] - 4, s2["cy"])
arrow(s2["right"], s2["cy"], s3["left"] - 4, s3["cy"])
g1 = card(bx, 364, 236, 46, "Bakta → Panaroo", "gene presence / absence", GREEN)
g2 = card(bx + 258, 364, 242, 46, "Snippy", "variants vs K-12 MG1655", BLUE)
elbow(s3["cx"], s3["bottom"], g1["cx"], g1["top"] - 4)
elbow(s3["cx"], s3["bottom"], g2["cx"], g2["top"] - 4)
p_b = card(bx, 428, 500, 40, "src.prepare_pangenome  ·  src.prepare_snps", None, GREY, mono=True)
arrow(g1["cx"], g1["bottom"], g1["cx"], p_b["top"] - 4)
arrow(g2["cx"], g2["bottom"], g2["cx"], p_b["top"] - 4)

cx0 = COL["c"][0]
r1 = card(cx0, 286, 470, 56, "src.prepare_rna", "log2 CPM, drop loci that barely move", AMBER, mono=True)
r2 = card(cx0, 364, 470, 56, "same assembly pipeline, COHORT=khaledi",
          "PA14 reference, 6.3 Mb genome · running now", AMBER, dashed=True)

# ---------------------------------------------------------------- 03 feature tables
band(500, 104, "Feature tables", "03")
f_a = card(COL["a"][0], 512, 422, 58, "dataset.npz", "809 isolates · 61k SNPs", BLUE, mono=True)
f_b1 = card(COL["b"][0], 512, 158, 58, "pangenome.npz", "7,700 genes", GREEN, mono=True)
f_b2 = card(COL["b"][0] + 172, 512, 158, 58, "snps.npz", "322k positions", BLUE, mono=True)
f_b3 = card(COL["b"][0] + 344, 512, 156, 58, "combined.npz", "genes + SNPs", GREY, mono=True)
f_c1 = card(COL["c"][0], 512, 230, 58, "rna.npz", "5,228 loci", AMBER, mono=True)
f_c2 = card(COL["c"][0] + 246, 512, 224, 58, "genes + SNPs", "+ lineage families", GREY,
            dashed=True, mono=True)

arrow(p_a["cx"], p_a["bottom"], f_a["cx"], f_a["top"] - 4)
for chip in (f_b1, f_b2, f_b3):
    arrow(chip["cx"], p_b["bottom"], chip["cx"], chip["top"] - 4)
arrow(f_c1["cx"], r1["bottom"], f_c1["cx"], f_c1["top"] - 4)
arrow(f_c2["cx"], r2["bottom"], f_c2["cx"], f_c2["top"] - 4, dashed=True)

# ---------------------------------------------------------------- the shared splits bar
bar_y = 616
add(f'<rect x="{GUTTER + 18}" y="{bar_y}" width="{W - GUTTER - 58}" height="46" rx="8" '
    f'fill="#eef1f4" stroke="#9aa5b1" stroke-width="1.3"/>')
text(W / 2, bar_y + 20, "Shared 5-fold cross-validation", size=12.5, weight="600", anchor="middle")
text(W / 2, bar_y + 36, "every model, every cohort: a random split and a lineage-aware one, "
     "where clonal families never straddle train and test", size=10.5, fill=MUTED, anchor="middle")
for chip in (f_a, f_b1, f_b2, f_b3, f_c1):
    arrow(chip["cx"], chip["bottom"], chip["cx"], bar_y - 4)
arrow(f_c2["cx"], f_c2["bottom"], f_c2["cx"], bar_y - 4, dashed=True)

# ---------------------------------------------------------------- 04 models
band(690, 132, "Models", "04", tint="#fbfbfd")
m_w, m_gap = 274, 18
m_x = GUTTER + 156
models = [
    ("src.baselines", ["LR · SVM · RF", "in-fold top-K selection"], PURPLE, True),
    ("CNNs", ["1D on SNP profiles", "2D on FCGR images"], PURPLE, False),
    ("src.fusion", ["one encoder per source,", "attention learns whom to trust"], PURPLE, True),
    ("src.ablation", ["every subset of sources:", "3 now, 7 with expression"], PURPLE, True),
    ("AMRFinderPlus", ["on the Phase 2 assemblies: look the", "genes up in the book, no training"], RED, False),
]
boxes = []
for i, (title, sub, accent, mono) in enumerate(models):
    b = card(m_x + i * (m_w + m_gap), 712, m_w, 64, title, sub, accent, mono=mono)
    boxes.append(b)
    if title != "AMRFinderPlus":        # no training, so nothing to cross-validate
        arrow(b["cx"], bar_y + 46, b["cx"], b["top"] - 4)

# ---------------------------------------------------------------- 05 evaluation
band(820, 150, "Readout", "05")
ev = card(GUTTER + 156, 836, 560, 104, "Scores, per drug and per fold", None, GREY, align="left")
for i, line in enumerate([
        "AUROC · AUPRC · MCC · F1",
        "VME  truly resistant, called susceptible  —  the dangerous mistake",
        "ME   truly susceptible, called resistant  —  the costly one",
        "the random-vs-lineage gap: how much was family resemblance"]):
    text(GUTTER + 170, 890 + i * 16, line, size=10.5, fill=MUTED)

iv = card(GUTTER + 740, 836, 420, 104, "Interpretation", None, PURPLE, align="left")
for i, line in enumerate([
        "src.explain  interventional TreeSHAP:",
        "which gene or mutation drove each call,",
        "and which way it pushed",
        "attention weights: how much each source counted"]):
    text(GUTTER + 754, 890 + i * 16, line, size=10.5, fill=MUTED)

out = card(GUTTER + 1180, 836, 404, 104, "results/summary.csv", None, GREY, align="left", mono=True)
for i, line in enumerate([
        "one row per dataset x drug x split x model,",
        "mean ± std across folds.",
        "Written by src.summarize; the README",
        "reads the story off this table."]):
    text(GUTTER + 1194, 890 + i * 16, line, size=10.5, fill=MUTED)

collect_y = 806
for b in boxes:
    add(f'<path d="M {b["cx"]} {b["bottom"]} V {collect_y}" stroke="#8c98a4" stroke-width="1.3" fill="none"/>')
add(f'<line x1="{boxes[0]["cx"]}" y1="{collect_y}" x2="{boxes[-1]["cx"]}" y2="{collect_y}" '
    f'stroke="#8c98a4" stroke-width="1.3"/>')
for destination in (ev, iv, out):
    arrow(destination["cx"], collect_y, destination["cx"], destination["top"] - 4)

# ---------------------------------------------------------------- footer
add(f'<line x1="{GUTTER}" y1="{H - 52}" x2="{W - GUTTER}" y2="{H - 52}" stroke="{HAIR}" stroke-width="1"/>')
text(GUTTER, H - 32, "Runs on Northeastern Explorer (SLURM): one Apptainer image for the Python stack, "
     "BioContainers per tool, data on /scratch, one array task per isolate.", size=10.5, fill=MUTED)
text(GUTTER, H - 16, "Dashed outline = not built yet.  Figure generated by docs/make_pipeline.py.",
     size=10.5, fill=MUTED)
add("</svg>")

svg = HERE / "pipeline.svg"
svg.write_text("\n".join(parts))
print(f"Wrote {svg}")

if shutil.which("rsvg-convert"):
    png = HERE / "pipeline.png"
    subprocess.run(["rsvg-convert", "-w", str(W * 2), "-o", str(png), str(svg)], check=True)
    print(f"Wrote {png}")
else:
    print("rsvg-convert not found: SVG only (brew install librsvg)")
