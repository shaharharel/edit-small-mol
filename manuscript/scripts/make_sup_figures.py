#!/usr/bin/env python3
"""Build the Supplementary Information figures.

All chemical structures are drawn from the SMILES stored in the released corpus;
no structure in any figure is redrawn by hand.
"""
import csv, io, json, os, textwrap
from collections import Counter, defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.transforms import Bbox
from PIL import Image

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFMCS, rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(10 ** 9)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
EXP = os.path.join(ROOT, "data", "v9_3_run_export")
FIG = os.path.join(ROOT, "manuscript", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
})

INK = "#1a1a1a"
GREY = "#8a8a8a"
LIGHT = "#d9d9d9"
BLUE = "#3b6ea5"
TEAL = "#2d7f7a"
AMBER = "#c08a2e"
RED = "#a8423f"

LEVELS = ("objective", "hypothesis", "strategy", "constraints")
REASONING = ("objective", "hypothesis", "strategy")


def load():
    pairs = list(csv.DictReader(open(os.path.join(EXP, "v9_2_all_pairs.csv"))))
    eps = list(csv.DictReader(open(os.path.join(EXP, "v9_2_all_episodes.csv"))))
    return pairs, eps


def ne(v):
    return v not in ("", None)


# --------------------------------------------------------------- molecules
def draw(mol, highlight=(), size=(760, 470), legend=""):
    if not mol.GetNumConformers():
        rdDepictor.Compute2DCoords(mol)
    d = rdMolDraw2D.MolDraw2DCairo(size[0], size[1])
    o = d.drawOptions()
    o.bondLineWidth = 2
    o.multipleBondOffset = 0.14
    o.additionalAtomLabelPadding = 0.06
    o.minFontSize = 17
    o.maxFontSize = 21
    o.padding = 0.06
    o.clearBackground = True
    o.highlightRadius = 0.32
    o.setHighlightColour((0.97, 0.63, 0.58))
    cols = {i: (0.97, 0.63, 0.58) for i in highlight}
    bonds = [b.GetIdx() for b in mol.GetBonds()
             if b.GetBeginAtomIdx() in highlight and b.GetEndAtomIdx() in highlight]
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(highlight),
                                       highlightAtomColors=cols,
                                       highlightBonds=bonds,
                                       highlightBondColors={i: (0.97, 0.63, 0.58) for i in bonds},
                                       legend=legend)
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText()))


def aligned(parent_smiles, product_smiles):
    """Return (parent, product, changed_atoms_parent, changed_atoms_product)."""
    a = Chem.MolFromSmiles(parent_smiles)
    b = Chem.MolFromSmiles(product_smiles)
    res = rdFMCS.FindMCS([a, b], timeout=20, matchValences=False,
                         ringMatchesRingOnly=True, completeRingsOnly=False,
                         )
    core = Chem.MolFromSmarts(res.smartsString) if res.smartsString else None
    ma = a.GetSubstructMatch(core) if core is not None else ()
    mb = b.GetSubstructMatch(core) if core is not None else ()
    rdDepictor.Compute2DCoords(a)
    if core is not None and ma and mb:
        rdDepictor.GenerateDepictionMatching2DStructure(b, a, -1, core, acceptFailure=True)
    else:
        rdDepictor.Compute2DCoords(b)
    ca = tuple(i for i in range(a.GetNumAtoms()) if i not in ma)
    cb = tuple(i for i in range(b.GetNumAtoms()) if i not in mb)
    return a, b, ca, cb


def place(ax, img):
    ax.imshow(np.asarray(img), interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def wrap(ax, text, y, width=96, size=7.0, style="normal", color=INK, weight="normal", x=0.0):
    ax.text(x, y, "\n".join(textwrap.wrap(text, width)), ha="left", va="top",
            fontsize=size, style=style, color=color, weight=weight,
            transform=ax.transAxes, linespacing=1.35)


# ============================================================ Figure S1
def fig_schematic():
    """Layout is computed top-down; box heights follow the number of body lines."""
    FH = 8.9                      # figure height, inches
    YMAX = 100.0                  # data units on the y axis
    PT_PER_UNIT = FH * 72.0 / YMAX
    BS, TS = 6.3, 7.5             # body / title point size
    LINE = BS * 1.42 / PT_PER_UNIT        # one body line, in data units
    PAD_TOP = (TS * 2.0 + 2.0) / PT_PER_UNIT      # title band
    PAD_BOT = 5.0 / PT_PER_UNIT

    fig, ax = plt.subplots(figsize=(7.1, FH))
    ax.set_position([0.0, 0.0, 1.0, 1.0])          # axes fills the figure exactly, so that
    ax.set_xlim(0, 100); ax.set_ylim(0, YMAX)      # PT_PER_UNIT above is the true scale
    ax.axis("off")
    cursor = [YMAX]

    def h_for(body):
        return PAD_TOP + PAD_BOT + LINE * (body.count("\n") + 1 if body else 0)

    def box(x, w, title, body, top=None, fc="#ffffff", lw=0.8, gap=10.0 / PT_PER_UNIT):
        h = h_for(body)
        y = (top if top is not None else cursor[0] - gap) - h
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.5,rounding_size=1.1",
                                    linewidth=lw, edgecolor=INK, facecolor=fc, zorder=2))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=TS,
                weight="bold", color=INK, zorder=3)
        if body:
            ax.text(x + w / 2, y + h - PAD_TOP, body, ha="center", va="top", fontsize=BS,
                    color="#333333", zorder=3, linespacing=1.42)
        return y, y + h

    def arrow(x1, y1, x2, y2, ls="-", color=INK, lw=0.9):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", linestyle=ls,
                                     mutation_scale=8, linewidth=lw, color=color, zorder=1))

    ax.text(0, YMAX, "a   Corpus construction", fontsize=8.8, weight="bold", color=INK, va="top")
    cursor[0] = YMAX - 13.0 / PT_PER_UNIT

    b1 = box(1, 45, "Candidate publication pool",
             "medicinal-chemistry papers with curated compound\nrecords in a public bioactivity database")
    b2 = box(54, 45, "Paper selection",
             "sampled for density of curated compounds;\n100 papers published 1981\u20132024", top=b1[1])
    arrow(46.5, (b1[0] + b1[1]) / 2, 53.5, (b1[0] + b1[1]) / 2)
    cursor[0] = b1[0]

    b3 = box(1, 98, "Source-document reconstruction",
             "full text and tables recovered from the publication; tables rebuilt as page-located cell grids;\n"
             "the compound labels under which the paper's compounds are held in the database are attached,\n"
             "and labels that the database reuses for more than one compound are marked")
    arrow(76.5, b2[0], 76.5, b3[1]); cursor[0] = b3[0]

    b4 = box(1, 98, "Protocol-governed extraction (one reader per paper)",
             "decisions are located first, implementing compounds second, parent and direction last\n"
             "\n"
             "episode   stated objective, mechanistic hypothesis, strategy and constraints, each recorded\n"
             "only where the authors state it; an unstated component is recorded as absent\n"
             "modification   parent and product named from the supplied labels, each with its own evidence\n"
             "quotation and an evidence-typed link back to the reasoning\n"
             "outcome   endpoint, values, units, observed direction, desired direction, and whether the\n"
             "objective was met, attributed either to the authors or to the reader\n"
             "\n"
             "readers are shown no chemical structures at any point")
    arrow(50, b3[0], 50, b4[1]); cursor[0] = b4[0]

    b5 = box(1, 46, "Automated protocol validation",
             "quotation presence, controlled vocabularies,\nlabel admissibility, conditional field requirements")
    b6 = box(53, 46, "Structure resolution",
             "compound label to database structure; case-sensitive;\ncolliding labels resolved to no structure, never a guess",
             top=b5[1])
    arrow(24, b4[0], 24, b5[1]); arrow(76, b4[0], 76, b6[1])
    cursor[0] = min(b5[0], b6[0])

    b7 = box(1, 98, "Molecular identity verification and correction layer",
             "each endpoint is checked against the publication's own systematic names, elemental analyses and\n"
             "substituent tables; contradicted or internally conflicting endpoints are quarantined under a versioned,\n"
             "inspectable record and are never silently rewritten")
    arrow(24, b5[0], 24, b7[1]); arrow(76, b6[0], 76, b7[1]); cursor[0] = b7[0]

    b8 = box(1, 98, "Released corpus",
             "100 papers \u00b7 625 design episodes \u00b7 3,021 modification records \u00b7 2,969 with both endpoint structures\n"
             "reasoning components, verbatim evidence, attribution, inferred-step flags and outcomes on every record",
             fc="#eef2f6", lw=1.1)
    arrow(50, b7[0], 50, b8[1]); cursor[0] = b8[0]

    ax.text(0, cursor[0] - 21.0 / PT_PER_UNIT, "b   Independent validation", fontsize=8.8,
            weight="bold", color=INK, va="top")
    cursor[0] -= 36.0 / PT_PER_UNIT
    top = cursor[0]
    c1 = box(1, 31, "Reproducibility",
             "20 papers extracted twice by readers\nworking independently from the same\nsource material; modification identity,\ndirection and yield compared",
             top=top, fc="#fbfbfb")
    c2 = box(34.5, 31, "Record-quality instruments",
             "stratified record samples scored against\nthe source publications on faithfulness,\napplicability, molecular identity, structural\nconsistency and disclosure",
             top=top, fc="#fbfbfb")
    c3 = box(68, 31, "Blinded record audit",
             "200 records, 10 auditors, 40 records\ndouble-scored; automated quarantine\npredictions frozen and withheld before\nany adjudication existed",
             top=top, fc="#fbfbfb")
    arrow(20, b8[0], 16, c1[1], ls=(0, (3, 2)), color=GREY)
    arrow(50, b8[0], 50, c2[1], ls=(0, (3, 2)), color=GREY)
    arrow(80, b8[0], 84, c3[1], ls=(0, (3, 2)), color=GREY)
    bottom = min(c1[0], c3[0]) - 1.0
    crop = Bbox([[-0.08, bottom / YMAX * FH], [7.18, FH]])
    fig.savefig(os.path.join(FIG, "fig_s1_schematic.pdf"), bbox_inches=crop, dpi=600)
    plt.close(fig)


# ============================================================ Figure S2
EP_FIG = "doc_15285__ep3"


def fig_episode(pairs):
    recs = [p for p in pairs if p["episode_id"] == EP_FIG]
    recs.sort(key=lambda p: p["product_label"])
    p0 = recs[0]
    fig = plt.figure(figsize=(7.1, 7.0))
    gs = fig.add_gridspec(4, 3, height_ratios=[0.80, 1.0, 1.0, 0.22], hspace=0.06, wspace=0.02)

    hdr = fig.add_subplot(gs[0, :]); hdr.axis("off")
    y = 1.0
    wrap(hdr, "Objective  —  " + p0["objective_text"], y, 118, 7.6, weight="bold"); y -= 0.17
    wrap(hdr, "“" + p0["objective_quote"] + "”", y, 132, 6.7, style="italic", color="#555555"); y -= 0.17
    wrap(hdr, "Mechanistic hypothesis  —  " + p0["hypothesis_text"], y, 118, 7.6, weight="bold"); y -= 0.16
    wrap(hdr, "“" + p0["hypothesis_quote"] + "”", y, 132, 6.7, style="italic", color="#555555"); y -= 0.17
    wrap(hdr, "One episode; five modifications of a single parent; the reasoning is attached to each by a sentence that "
              "names both compounds. Neither the objective nor the hypothesis names a group to install.",
         y, 128, 6.9, color="#333333")

    # parent
    a = Chem.MolFromSmiles(p0["parent_smiles"])
    rdDepictor.Compute2DCoords(a)
    axp = fig.add_subplot(gs[1, 0])
    place(axp, draw(a, size=(760, 470)))
    axp.set_title("parent  %s   (FXa $K_i$ 0.66 nM)" % p0["parent_label"], fontsize=7.4, color=INK, pad=2)

    cells = [(1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
    for (r, c), p in zip(cells, recs):
        _, b, _, cb = aligned(p0["parent_smiles"], p["product_smiles"])
        ax = fig.add_subplot(gs[r, c])
        place(ax, draw(b, highlight=cb, size=(760, 470)))
        vb = p["values_before"].split("||")[0].strip()
        va = p["values_after"].split("||")[0].strip()
        un = p["units"].split("||")[0].strip()
        ax.set_title("%s  $\\rightarrow$  %s   (FXa $K_i$ %s %s)" % (p0["parent_label"], p["product_label"], va, un),
                     fontsize=7.4, color=INK, pad=2)

    cap = fig.add_subplot(gs[3, :]); cap.axis("off")
    wrap(cap, "Each product is drawn in the parent's orientation; atoms absent from the maximum common substructure are "
              "marked. Every modification lowers affinity for the stated target (0.66 nM $\\rightarrow$ 12, 18, 50, 1600 and >5000 nM) "
              "while the calculated distribution coefficient moves as predicted (−2.93 $\\rightarrow$ 0.45 for the mono-amide). "
              "The record retains the reasoning, the modifications and the adverse outcomes together.", 1.0, 150, 6.9,
         color="#333333")
    fig.savefig(os.path.join(FIG, "fig_s2_episode.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ============================================================ Figure S3
SUCCESS = "doc_105774/e8/p9"
FAILURE = "doc_110994/e0/p1"


def flow(ax, blocks, width=116, size=6.9, lead=1.30):
    """Lay out (text, kwargs) blocks top-down in axes coordinates, respecting wrapping."""
    renderer_lines = []
    for txt, kw in blocks:
        if txt is None:
            renderer_lines.append((None, kw))
            continue
        renderer_lines.append(("\n".join(textwrap.wrap(txt, kw.get("width", width))), kw))
    total = sum(1 if t is None else t.count("\n") + 1 for t, _ in renderer_lines)
    total += 0.45 * sum(1 for t, _ in renderer_lines if t is not None) - 0.45
    y = 1.0
    unit = 1.0 / max(total, 1)
    for t, kw in renderer_lines:
        if t is None:
            y -= 0.5 * unit
            continue
        ax.text(0.0, y, t, ha="left", va="top", transform=ax.transAxes,
                fontsize=kw.get("size", size), color=kw.get("color", INK),
                weight=kw.get("weight", "normal"), style=kw.get("style", "normal"),
                linespacing=lead)
        y -= unit * ((t.count("\n") + 1) + 0.45)


def fig_outcomes(pairs):
    idx = {p["pair_uid"]: p for p in pairs}
    fig = plt.figure(figsize=(7.1, 6.6))
    gs = fig.add_gridspec(4, 2, height_ratios=[0.60, 1.0, 0.60, 1.0], hspace=0.16, wspace=0.03)

    def panel(row, uid, tag, colour, blocks):
        p = idx[uid]
        a_, b_, ca, cb = aligned(p["parent_smiles"], p["product_smiles"])
        t = fig.add_subplot(gs[row, :]); t.axis("off")
        flow(t, [(tag, {"size": 8.0, "weight": "bold", "color": colour})] + blocks)
        ax1 = fig.add_subplot(gs[row + 1, 0]); place(ax1, draw(a_, highlight=ca))
        ax1.set_title("parent  %s" % p["parent_label"], fontsize=7.3, pad=2)
        ax2 = fig.add_subplot(gs[row + 1, 1]); place(ax2, draw(b_, highlight=cb))
        ax2.set_title("product  %s" % p["product_label"], fontsize=7.3, pad=2)

    p = idx[SUCCESS]
    panel(0, SUCCESS, "a   Objective met, on the authors' own statement", TEAL, [
        ("Hypothesis.  " + p["hypothesis_text"], {}),
        ("Stated constraint retained in the record: a compound must be polar enough to cross the "
         "Gram-negative outer membrane.", {"color": "#444444"}),
        ("Recorded outcomes: enzyme IC$_{50}$ 0.25 to 0.037 \u00b5M; aqueous solubility 68 to "
         ">300 \u00b5g mL$^{-1}$; whole-cell MIC 16 \u00b5g mL$^{-1}$; counter-screen against the "
         "Gram-positive orthologue >500 \u00b5M. All four are recorded as meeting the objective on the "
         "authors' own statement.", {"color": "#444444"}),
    ])

    q = idx[FAILURE]
    panel(2, FAILURE, "b   Objective not met, on the authors' own statement", RED, [
        ("Hypothesis.  " + q["hypothesis_text"], {}),
        ("Strategy.  " + q["strategy_text"], {}),
        ("Recorded outcome: target engagement moved from 13% to 2% of control, the opposite of the "
         "direction the objective required. The hypothesis, the modification it motivated and the "
         "result that refutes it are retained as one record.", {"color": "#444444"}),
    ])

    fig.savefig(os.path.join(FIG, "fig_s3_outcomes.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ============================================================ Figure S4
def fig_components(pairs, eps):
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5), gridspec_kw={"wspace": 0.42,
                                                                    "width_ratios": [1.05, 1.05, 1.0]})
    labels = ["objective", "hypothesis", "strategy", "constraints"]
    ev = [100 * sum(1 for e in eps if ne(e[l + "_text"])) / len(eps) for l in labels]
    pv = [100 * sum(1 for p in pairs if ne(p[l + "_text"])) / len(pairs) for l in labels]

    ax = axes[0]
    y = np.arange(4)[::-1]
    ax.barh(y + 0.19, ev, height=0.36, color=BLUE, label="per episode (n=%d)" % len(eps))
    ax.barh(y - 0.19, pv, height=0.36, color=LIGHT, edgecolor=GREY, linewidth=0.5,
            label="per modification (n=%d)" % len(pairs))
    for yy, v in zip(y + 0.19, ev):
        ax.text(v + 1.2, yy, "%.0f%%" % v, va="center", fontsize=6.4, color=BLUE)
    for yy, v in zip(y - 0.19, pv):
        ax.text(v + 1.2, yy, "%.0f%%" % v, va="center", fontsize=6.4, color=GREY)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlim(0, 100); ax.set_xlabel("records carrying the component (%)", fontsize=7)
    ax.legend(frameon=False, fontsize=6.2, loc="lower right", handlelength=1.1)
    ax.set_title("a  Component availability", fontsize=7.8, loc="left", weight="bold")

    ax = axes[1]
    c = Counter(e["n_levels_populated"] for e in eps)
    ks = ["0", "1", "2", "3", "4"]
    vs = [c.get(k, 0) for k in ks]
    ax.bar(range(5), vs, color=[GREY] + [BLUE] * 4, width=0.68)
    for i, v in enumerate(vs):
        ax.text(i, v + 6, str(v), ha="center", fontsize=6.4, color=INK)
    ax.set_xticks(range(5)); ax.set_xticklabels(ks, fontsize=7)
    ax.set_xlabel("components stated, per episode", fontsize=7)
    ax.set_ylabel("episodes", fontsize=7)
    ax.set_title("b  Depth of stated reasoning", fontsize=7.8, loc="left", weight="bold")

    ax = axes[2]
    order = ["explicit", "paragraph_context", "series_context", "inferred", "unsupported"]
    cc = Counter(p["intent_pair_link"] for p in pairs)
    vals = [100 * cc.get(k, 0) / len(pairs) for k in order]
    cols = [TEAL, BLUE, LIGHT, AMBER, RED]
    yy = np.arange(len(order))[::-1]
    ax.barh(yy, vals, color=cols, height=0.62, edgecolor=GREY, linewidth=0.4)
    for y0, v, k in zip(yy, vals, order):
        ax.text(v + 1.0, y0, "%.0f%%" % v, va="center", fontsize=6.4, color=INK)
    ax.set_yticks(yy)
    ax.set_yticklabels([k.replace("_", " ") for k in order], fontsize=7)
    ax.set_xlim(0, 52); ax.set_xlabel("modification records (%)", fontsize=7)
    ax.set_title("c  Evidence tying reasoning to the edit", fontsize=7.8, loc="left", weight="bold")

    fig.savefig(os.path.join(FIG, "fig_s4_components.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ============================================================ Figure S5
def fig_yield(pairs, eps):
    papers = sorted({e["paper_id"] for e in eps})
    per = Counter(p["paper_id"] for p in pairs)
    counts = np.array(sorted(per.get(d, 0) for d in papers))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.35), gridspec_kw={"wspace": 0.40})

    ax = axes[0]
    ax.hist(counts, bins=np.arange(0, counts.max() + 11, 10), color=LIGHT, edgecolor=GREY,
            linewidth=0.5)
    ax.axvline(np.median(counts), color=BLUE, lw=1.0)
    ax.text(np.median(counts) + 4, ax.get_ylim()[1] * 0.86, "median %.1f" % np.median(counts),
            fontsize=6.6, color=BLUE)
    ax.axvline(counts.mean(), color=AMBER, lw=1.0, ls=(0, (3, 2)))
    ax.text(counts.mean() + 4, ax.get_ylim()[1] * 0.70, "mean %.1f" % counts.mean(),
            fontsize=6.6, color=AMBER)
    ax.set_xlabel("modification records per paper", fontsize=7)
    ax.set_ylabel("papers", fontsize=7)
    ax.set_title("a  Yield per paper", fontsize=7.8, loc="left", weight="bold")

    ax = axes[1]
    sizes = np.array(sorted(Counter(p["episode_id"] for p in pairs).values()))
    bins = [1, 2, 3, 6, 11, 31, 10 ** 6]
    lab = ["1", "2", "3-5", "6-10", "11-30", "31+"]
    h = [100 * float(((sizes >= bins[i]) & (sizes < bins[i + 1])).mean()) for i in range(6)]
    sh = [100 * sizes[(sizes >= bins[i]) & (sizes < bins[i + 1])].sum() / len(pairs)
          for i in range(6)]
    x = np.arange(6)
    ax.bar(x - 0.19, h, width=0.36, color=BLUE, label="% of episodes with a record")
    ax.bar(x + 0.19, sh, width=0.36, color=LIGHT, edgecolor=GREY, linewidth=0.5,
           label="% of all modification records")
    ax.set_ylim(0, 46)
    ax.set_xticks(x); ax.set_xticklabels(lab, fontsize=6.6)
    ax.set_xlabel("modification records per episode", fontsize=7)
    ax.set_ylabel("per cent", fontsize=7)
    ax.legend(frameon=False, fontsize=5.9, handlelength=1.0, loc="upper right")
    ax.set_title("b  Episode size", fontsize=7.8, loc="left", weight="bold")

    ax = axes[2]
    pp = np.array(sorted(per.values()))[::-1]
    cum = 100 * np.cumsum(pp) / len(pairs)
    ax.plot(np.arange(1, len(pp) + 1), cum, color=BLUE, lw=1.2)
    ax.plot([0, len(pp)], [0, 100], color=GREY, lw=0.7, ls=(0, (3, 2)))
    ax.set_xlabel("papers, ranked by yield", fontsize=7)
    ax.set_ylabel("cumulative share of records (%)", fontsize=7)
    ax.set_xlim(0, len(pp)); ax.set_ylim(0, 102)
    ax.annotate("top 10 papers:\n%.0f%% of records" % cum[9], xy=(10, cum[9]),
                xytext=(32, 26), fontsize=6.6, color=BLUE,
                arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.6))
    ax.set_title("c  Concentration of yield", fontsize=7.8, loc="left", weight="bold")

    fig.savefig(os.path.join(FIG, "fig_s5_yield.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ============================================================ Figure S6
def fig_waterfall():
    nums = json.load(open(os.path.join(ROOT, "manuscript", "tables", "sup_numbers.json")))
    steps = nums["waterfall"]["value"]
    names = [s[0] for s in steps]
    vals = [s[1] for s in steps]
    fig, ax = plt.subplots(figsize=(7.1, 2.9))
    y = np.arange(len(vals))[::-1]
    cols = [LIGHT] * (len(vals) - 1) + [TEAL]
    ax.barh(y, vals, color=cols, edgecolor=GREY, linewidth=0.5, height=0.62)
    for i, (y0, v) in enumerate(zip(y, vals)):
        lab = "%d" % v
        if i:
            lab += "   (−%d)" % (vals[i - 1] - v)
        ax.text(v + 28, y0, lab, va="center", fontsize=6.8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s" % n for n in names], fontsize=7)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("modification records surviving the criterion", fontsize=7)
    fig.savefig(os.path.join(FIG, "fig_s6_waterfall.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


# ============================================================ Figure S7
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fig_validation():
    # Instrument marginals measured on a single 100-record reference sample,
    # plus the 125-record applicability audit. Counts are the audited raw counts.
    rows = [
        ("Reasoning faithful to the source (level)", 147, 159),
        ("Records with no defective level", 89, 100),
        ("Rationale applies to the edit, nominal", 119, 125),
        ("Rationale applies to the edit, high confidence", 101, 125),
        ("Structural change matches the description", 86, 100),
        ("Endpoint identity verified, of checkable", 156, 169),
        ("Endpoints checkable against the paper", 169, 200),
        ("Both endpoints verified (pair level)", 72, 100),
        ("Rationale not product-revealing", 70, 82),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.6),
                             gridspec_kw={"wspace": 0.34, "width_ratios": [1.55, 1.0]})
    ax = axes[0]
    y = np.arange(len(rows))[::-1]
    for y0, (lab, k, n) in zip(y, rows):
        p = 100 * k / n
        lo, hi = wilson(k, n)
        ax.plot([100 * lo, 100 * hi], [y0, y0], color=GREY, lw=1.0, solid_capstyle="butt")
        ax.plot([p], [y0], "o", ms=4.0, color=BLUE, zorder=3)
        ax.text(101.5, y0, "%d/%d" % (k, n), va="center", fontsize=6.3, color="#555555")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.9)
    ax.set_xlim(40, 112); ax.set_xticks([50, 60, 70, 80, 90, 100])
    ax.set_xlabel("per cent of the stated denominator (95% Wilson interval)", fontsize=7)
    ax.set_title("a  Record-quality instruments, reference sample", fontsize=7.8, loc="left",
                 weight="bold")

    ax = axes[1]
    rep = json.load(open(os.path.join(ROOT, "manuscript", "tables", "reproducibility.json")))
    defined = [r for r in rep if r["ju"] is not None]
    j = np.array(sorted(r["ju"] for r in defined))
    big = np.array([max(r["nA"], r["nB"]) for r in sorted(defined, key=lambda r: r["ju"])])
    x = np.arange(1, len(j) + 1)
    sc = ax.scatter(x, j, c=big, cmap="cividis_r", s=16, zorder=3, linewidths=0)
    ax.plot(x, j, color=LIGHT, lw=0.8, zorder=1)
    ax.axhline(float(np.median(j)), color=AMBER, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.8, float(np.median(j)) + 0.028, "median %.2f" % np.median(j), fontsize=6.6,
            color=AMBER)
    pooled = sum(r["inter"] for r in defined) / sum(r["uni"] for r in defined)
    ax.axhline(pooled, color=BLUE, lw=0.9)
    ax.text(0.8, pooled - 0.065, "pooled %.2f" % pooled, fontsize=6.6, color=BLUE)
    cb = plt.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("records recorded by the\nmore exhaustive reader", fontsize=6.2)
    cb.ax.tick_params(labelsize=6)
    cb.outline.set_linewidth(0.4)
    ax.set_ylim(0.35, 1.06); ax.set_xlim(0.3, len(j) + 0.7)
    ax.set_xlabel("papers extracted twice, ranked by agreement", fontsize=7)
    ax.set_ylabel("agreement on pair identity (Jaccard)", fontsize=7)
    ax.set_title("b  Reproducibility", fontsize=7.8, loc="left", weight="bold")
    fig.savefig(os.path.join(FIG, "fig_s7_validation.pdf"), bbox_inches="tight", dpi=600)
    plt.close(fig)


def main():
    pairs, eps = load()
    fig_schematic(); print("S1")
    fig_episode(pairs); print("S2")
    fig_outcomes(pairs); print("S3")
    fig_components(pairs, eps); print("S4")
    fig_yield(pairs, eps); print("S5")
    fig_waterfall(); print("S6")
    fig_validation(); print("S7")


if __name__ == "__main__":
    main()
