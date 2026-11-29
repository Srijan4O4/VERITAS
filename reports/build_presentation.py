"""Generate VERITAS Phase 1 + Phase 2 Defense PowerPoint (20 slides + rich Speaker Dialogue).

Visual design: 13.333 x 7.50 in 16:9 widescreen, Midnight Navy (#121C2B / #1C2B3E),
Teal (#0F6E7A), Royal (#2B4C7E), Terracotta (#C85A32), Emerald (#2E7D5B), Light Canvas (#F8FAFC).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parent.parent
EXHIBITS = ROOT / "reports" / "exhibits"
EQ_DIR = EXHIBITS / "equations"
OUT_PPTX = ROOT / "reports" / "VERITAS_Phase1_Phase2_Defense.pptx"
OUT_SCRIPT = ROOT / "reports" / "VERITAS_Presentation_Dialogue_Script.md"

# Theme palette (matching inspired executive styling)
NAVY = RGBColor(0x12, 0x1C, 0x2B)
NAVY_2 = RGBColor(0x1C, 0x2B, 0x3E)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CANVAS = RGBColor(0xF8, 0xFA, 0xFC)
TINT = RGBColor(0xF3, 0xF6, 0xF9)
TEAL = RGBColor(0x0F, 0x6E, 0x7A)
CYAN = RGBColor(0x5E, 0xC2, 0xCC)
SKY = RGBColor(0x7D, 0xD3, 0xFC)
MINT = RGBColor(0x6E, 0xE7, 0xB7)
ROYAL = RGBColor(0x2B, 0x4C, 0x7E)
PURPLE = RGBColor(0x5A, 0x32, 0xA3)
TERRACOTTA = RGBColor(0xC8, 0x5A, 0x32)
EMERALD = RGBColor(0x2E, 0x7D, 0x5B)
AMBER = RGBColor(0xD4, 0x92, 0x2A)
SLATE = RGBColor(0x5E, 0x71, 0x85)
MUTED = RGBColor(0x47, 0x55, 0x69)
BORDER = RGBColor(0xCB, 0xD5, 0xE1)

FONT_HEAD = "Cambria"
FONT_BODY = "Calibri"
TOTAL_SLIDES = 20


def _set_bg(slide: Any, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    fill_color: Optional[RGBColor] = None,
    line_color: Optional[RGBColor] = None,
    line_pt: float = 1.0,
    rounded: bool = False,
) -> Any:
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded and hasattr(shp, "adjustments") and len(shp.adjustments) > 0:
        shp.adjustments[0] = 0.04
    if fill_color is not None:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill_color
    else:
        shp.fill.background()
    if line_color is not None:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(line_pt)
    else:
        shp.line.fill.background()
    return shp


def _add_textbox(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str = "",
    font_name: str = FONT_BODY,
    size_pt: float = 12.0,
    color: RGBColor = NAVY,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    valign: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin_lr: float = 0.08,
    margin_tb: float = 0.04,
) -> Any:
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(margin_lr)
    tf.margin_right = Inches(margin_lr)
    tf.margin_top = Inches(margin_tb)
    tf.margin_bottom = Inches(margin_tb)
    if text:
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(size_pt)
        r.font.color.rgb = color
        r.font.bold = bold
        r.font.italic = italic
    return tb


def _add_bullets(
    tb: Any,
    items: Sequence[Tuple[str, str]],
    size_pt: float = 11.5,
    lead_color: RGBColor = NAVY,
    body_color: RGBColor = MUTED,
    space_after_pt: float = 5.0,
    first_para_used: bool = False,
) -> None:
    tf = tb.text_frame
    for idx, (lead, rest) in enumerate(items):
        p = tf.paragraphs[0] if (idx == 0 and not first_para_used) else tf.add_paragraph()
        p.space_after = Pt(space_after_pt)
        p.line_spacing = 1.15
        if lead:
            r1 = p.add_run()
            r1.text = lead
            r1.font.name = FONT_BODY
            r1.font.size = Pt(size_pt)
            r1.font.bold = True
            r1.font.color.rgb = lead_color
        if rest:
            r2 = p.add_run()
            r2.text = rest
            r2.font.name = FONT_BODY
            r2.font.size = Pt(size_pt)
            r2.font.bold = False
            r2.font.color.rgb = body_color


def _add_fitted_picture(slide: Any, img_path: Path, x: float, y: float, max_w: float, max_h: float) -> Any:
    with Image.open(img_path) as im:
        pw, ph = im.size
    ratio = pw / max(1, ph)
    target_w = max_w
    target_h = target_w / ratio
    if target_h > max_h:
        target_h = max_h
        target_w = target_h * ratio
    dx = x + (max_w - target_w) / 2.0
    dy = y + (max_h - target_h) / 2.0
    return slide.shapes.add_picture(str(img_path), Inches(dx), Inches(dy), Inches(target_w), Inches(target_h))


def _add_header_footer(slide: Any, slide_no: int, kicker: str, title: str, subtitle: str, kicker_color: RGBColor = TEAL) -> None:
    _set_bg(slide, CANVAS)
    # Top slim accent bar
    _add_rect(slide, 0.0, 0.0, 13.333, 0.08, fill_color=NAVY)
    _add_rect(slide, 0.0, 0.0, 3.6, 0.08, fill_color=kicker_color)

    # Kicker pill
    pill = _add_rect(slide, 0.55, 0.19, max(1.5, len(kicker) * 0.095 + 0.3), 0.25, fill_color=kicker_color, rounded=True)
    ptf = pill.text_frame
    ptf.margin_left = Inches(0.08)
    ptf.margin_right = Inches(0.08)
    ptf.margin_top = Inches(0.01)
    ptf.margin_bottom = Inches(0.01)
    ptf.vertical_anchor = MSO_ANCHOR.MIDDLE
    pr = ptf.paragraphs[0].add_run()
    pr.text = kicker.upper()
    pr.font.name = FONT_BODY
    pr.font.size = Pt(9.0)
    pr.font.bold = True
    pr.font.color.rgb = WHITE

    # Slide title + subtitle
    _add_textbox(slide, 0.55, 0.45, 12.23, 0.42, title, font_name=FONT_HEAD, size_pt=22.0, color=NAVY, bold=True, margin_lr=0.0, margin_tb=0.0)
    _add_textbox(slide, 0.55, 0.87, 12.23, 0.28, subtitle, font_name=FONT_BODY, size_pt=11.5, color=SLATE, italic=True, margin_lr=0.0, margin_tb=0.0)
    _add_rect(slide, 0.55, 1.18, 12.23, 0.015, fill_color=BORDER)

    # Bottom hairline + footer
    _add_rect(slide, 0.55, 7.06, 12.23, 0.012, fill_color=BORDER)
    _add_textbox(
        slide,
        0.55,
        7.10,
        10.2,
        0.28,
        "NIT Raipur  •  Minor Project Defense (Srijan Agrawal, 23115095)  •  Phase 1 Benchmarking → Phase 2 VERITAS",
        font_name=FONT_BODY,
        size_pt=9.0,
        color=SLATE,
        margin_lr=0.0,
        margin_tb=0.0,
    )
    _add_textbox(
        slide,
        11.2,
        7.10,
        1.58,
        0.28,
        f"Slide {slide_no} / {TOTAL_SLIDES}",
        font_name=FONT_BODY,
        size_pt=9.5,
        color=NAVY_2,
        bold=True,
        align=PP_ALIGN.RIGHT,
        margin_lr=0.0,
        margin_tb=0.0,
    )


def _add_section_divider(slide: Any, slide_no: int, section_tag: str, title: str, subtitle: str, accent: RGBColor = CYAN) -> None:
    _set_bg(slide, NAVY)
    _add_rect(slide, 0.0, 0.0, 0.22, 7.50, fill_color=accent)
    _add_rect(slide, 0.95, 2.15, 2.2, 0.34, fill_color=NAVY_2, line_color=accent, line_pt=1.5, rounded=True)
    _add_textbox(slide, 0.95, 2.15, 2.2, 0.34, section_tag.upper(), font_name=FONT_BODY, size_pt=11.0, color=accent, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
    _add_textbox(slide, 0.95, 2.72, 11.4, 1.35, title, font_name=FONT_HEAD, size_pt=36.0, color=WHITE, bold=True, margin_lr=0.0)
    _add_rect(slide, 0.95, 4.18, 2.4, 0.05, fill_color=accent)
    _add_textbox(slide, 0.95, 4.42, 10.8, 1.10, subtitle, font_name=FONT_BODY, size_pt=15.0, color=RGBColor(0xCB, 0xD5, 0xE1), margin_lr=0.0)
    _add_textbox(slide, 11.2, 7.05, 1.58, 0.28, f"Slide {slide_no} / {TOTAL_SLIDES}", font_name=FONT_BODY, size_pt=9.5, color=SLATE, bold=True, align=PP_ALIGN.RIGHT, margin_lr=0.0)


def _add_card(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    accent: RGBColor = TEAL,
    fill_color: RGBColor = WHITE,
    title_size: float = 13.0,
) -> Any:
    _add_rect(slide, x, y, w, h, fill_color=fill_color, line_color=BORDER, line_pt=0.9, rounded=True)
    _add_rect(slide, x + 0.02, y + 0.02, w - 0.04, 0.07, fill_color=accent)
    _add_textbox(slide, x + 0.14, y + 0.14, w - 0.28, 0.34, title, font_name=FONT_HEAD, size_pt=title_size, color=NAVY, bold=True, margin_lr=0.0, margin_tb=0.0)
    body_tb = _add_textbox(slide, x + 0.14, y + 0.48, w - 0.28, h - 0.56, "", margin_lr=0.0, margin_tb=0.0)
    return body_tb


def _add_table(
    slide: Any,
    x: float,
    y: float,
    w: float,
    h: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    font_pt: float = 10.5,
    header_fill: RGBColor = NAVY_2,
    highlight_rows: Optional[Dict[int, RGBColor]] = None,
) -> Any:
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(x), Inches(y), Inches(w), Inches(h))
    tbl = tbl_shape.table
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)

    # Header
    for ci, htext in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.08)
        cell.margin_right = Inches(0.08)
        cell.margin_top = Inches(0.04)
        cell.margin_bottom = Inches(0.04)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = htext
        r.font.name = FONT_BODY
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = WHITE

    for ri, row in enumerate(rows, start=1):
        bg = highlight_rows.get(ri - 1) if highlight_rows else None
        if bg is None:
            bg = WHITE if ri % 2 == 1 else TINT
        is_hl = bool(highlight_rows and (ri - 1) in highlight_rows)
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = val
            r.font.name = FONT_BODY
            r.font.size = Pt(font_pt)
            r.font.bold = (ci == 0 or is_hl)
            r.font.color.rgb = NAVY if (ci == 0 or is_hl) else MUTED
    return tbl_shape


def _set_notes(slide: Any, dialogue_blocks: List[Dict[str, str]], title: str, slide_no: int) -> None:
    text = (
        f"[SLIDE {slide_no}: {title}]\n\n"
        f"SPOKEN DIALOGUE:\n{dialogue_blocks[slide_no - 1]['spoken']}\n\n"
        f"ANTICIPATED PROFESSOR Q&A:\n{dialogue_blocks[slide_no - 1]['qa']}"
    )
    notes_slide = slide.notes_slide
    notes_slide.notes_text_frame.text = text


def build_deck() -> Tuple[Path, List[Dict[str, str]]]:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.50)
    blank = prs.slide_layouts[6]

    dialogue: List[Dict[str, str]] = []

    def reg(title: str, spoken: str, qa: str) -> None:
        dialogue.append({"title": title, "spoken": spoken, "qa": qa})

    # =========================================================================
    # SLIDE 1: HERO COVER
    # =========================================================================
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1, NAVY)
    _add_rect(s1, 0.0, 0.0, 0.25, 7.50, fill_color=TEAL)
    _add_rect(s1, 0.90, 0.85, 5.2, 0.36, fill_color=NAVY_2, line_color=CYAN, line_pt=1.2, rounded=True)
    _add_textbox(s1, 0.90, 0.85, 5.2, 0.36, "NATIONAL INSTITUTE OF TECHNOLOGY RAIPUR  •  DEPT. OF CSE", font_name=FONT_BODY, size_pt=10.5, color=CYAN, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_textbox(
        s1, 0.90, 1.50, 11.4, 1.65,
        "Empirical LLM vs. CLM Benchmarking &\nVERITAS: Dual-Route Hallucination Mitigation",
        font_name=FONT_HEAD, size_pt=34.0, color=WHITE, bold=True, margin_lr=0.0,
    )
    _add_rect(s1, 0.90, 3.30, 2.8, 0.06, fill_color=CYAN)
    _add_textbox(
        s1, 0.90, 3.55, 11.2, 0.95,
        "A Two-Phase Investigation: Multi-Task Scale Trade-Offs (Phase 1: Qwen2.5-72B vs. 1.5B, N = 100/task) "
        "Leading to Dual-Route Relevance Gating, Contrastive Decoding, Reference-Free FEWL & Claim NLI Verification on Qwen2.5-3B (Phase 2)",
        font_name=FONT_BODY, size_pt=15.0, color=RGBColor(0xCB, 0xD5, 0xE1), margin_lr=0.0,
    )

    # Bottom metadata card
    _add_rect(s1, 0.90, 5.25, 11.50, 1.35, fill_color=NAVY_2, line_color=TEAL, line_pt=1.4, rounded=True)
    _add_textbox(s1, 1.15, 5.42, 5.4, 0.40, "Presented by:  Srijan Agrawal  (Roll No. 23115095)", font_name=FONT_BODY, size_pt=14.0, color=WHITE, bold=True, margin_lr=0.0)
    _add_textbox(s1, 1.15, 5.88, 5.4, 0.40, "Project Supervisor:  Prof. Naresh K. Nagwani", font_name=FONT_BODY, size_pt=14.0, color=CYAN, bold=True, margin_lr=0.0)
    _add_rect(s1, 6.75, 5.45, 0.02, 0.92, fill_color=SLATE)
    _add_textbox(s1, 7.00, 5.42, 5.2, 0.40, "7th Semester Minor Project Defense", font_name=FONT_BODY, size_pt=13.5, color=WHITE, bold=True, margin_lr=0.0)
    _add_textbox(s1, 7.00, 5.88, 5.2, 0.40, "Zero LLM-as-a-Judge Bias  •  Paired Bootstrap Verified  •  Live UI Ready", font_name=FONT_BODY, size_pt=11.5, color=RGBColor(0x94, 0xA3, 0xB8), margin_lr=0.0)

    reg(
        "Title Cover",
        "Good morning Prof. Nagwani and respected committee members. I am Srijan Agrawal (Roll No. 23115095), presenting my two-phase Minor Project. In Phase 1, we conducted a strictly controlled empirical comparison of Large versus Compact Language Models across four NLP tasks. Observing exactly where compact models break down and why multi-sample verification helps motivated Phase 2: VERITAS, a modular dual-route hallucination mitigation and attribution pipeline running on Qwen2.5-3B-Instruct.",
        "Q: What connects Phase 1 and Phase 2? -> A: Phase 1 isolated where a 1.5B compact model loses to a 72B frontier model—47% relative BLEU drop and weak single-shot accuracy—while showing on HumanEval that generating multiple candidates and verifying them closes two-thirds of that scale gap (16.0 pp -> 6.0 pp). Phase 2 VERITAS scales that verification principle to general QA and grounded RAG.",
    )

    # =========================================================================
    # SLIDE 2: EXECUTIVE SUMMARY (HERO KPI CARDS)
    # =========================================================================
    s2 = prs.slides.add_slide(blank)
    _add_header_footer(s2, 2, "Executive Summary", "End-to-End Empirical Outcomes Across Both Project Phases", "Compact models match or approach frontier LLMs when paired with inference-time routing, contrastive decoding, and verification")

    kpis = [
        ("6.0 pp Gap", "Phase 1 Verification Win", "On HumanEval (N=100), 1.5B trails 72B by 16.0 pp at Pass@1 (53.8% vs 69.8%), shrinking to 6.0 pp at Pass@5 (64.0% vs 70.0%).", ROYAL),
        ("-68.6% RRR", "Macro Hallucination Drop", "Across 180 quartet QA items (TruthfulQA + NQ-Swap + CHALE), VERITAS L3 cuts hallucinations from 67.2% (L0) to 21.1% (-46.1 pp).", TEAL),
        ("-79.6% RRR", "TruthfulQA Safety Surge", "Hallucinations fall 81.7% -> 16.7% (L3, p=0.0) while L2 peaks correctness at 38.3% (2.55x over L0 15.0%; L1 ΔS₃=+1.23*).", EMERALD),
        ("-83.3% Leak", "Counterfactual Grounding", "On NQ-Swap, CAD + HHEM/NLI cuts parametric leakage 10.0% -> 1.7%, reaches 78.3% attempted accuracy, and turns S₃ positive (+0.050).", TERRACOTTA),
    ]
    for i, (num, hdr, desc, col) in enumerate(kpis):
        x = 0.55 + i * 3.12
        _add_rect(s2, x, 1.38, 2.90, 2.55, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
        _add_rect(s2, x + 0.02, 1.40, 2.86, 0.09, fill_color=col)
        _add_textbox(s2, x + 0.16, 1.58, 2.58, 0.56, num, font_name=FONT_HEAD, size_pt=27.0, color=col, bold=True, margin_lr=0.0, margin_tb=0.0)
        _add_textbox(s2, x + 0.16, 2.15, 2.58, 0.34, hdr, font_name=FONT_BODY, size_pt=13.0, color=NAVY, bold=True, margin_lr=0.0, margin_tb=0.0)
        _add_rect(s2, x + 0.16, 2.52, 2.58, 0.015, fill_color=BORDER)
        _add_textbox(s2, x + 0.16, 2.62, 2.58, 1.20, desc, font_name=FONT_BODY, size_pt=11.0, color=MUTED, margin_lr=0.0, margin_tb=0.0)

    # Bottom 2 summary cards
    b_left = _add_card(s2, 0.55, 4.18, 5.95, 2.65, "Phase 1 Summary: Scale Sensitivity Boundary", accent=ROYAL, fill_color=WHITE)
    _add_bullets(b_left, [
        ("Fixed Protocol: ", "N = 100 identical test samples/task across CNN/DailyMail, WMT14, SST-2, and HumanEval (Qwen2.5-72B vs. Qwen2.5-1.5B)."),
        ("Bounded Tasks Narrow Gap: ", "Summarization ROUGE-1 differs by only 0.021 (0.289 vs. 0.268); SST-2 accuracy differs by 1.54 pp (53.5% vs. 52.0%)."),
        ("Open Generative Knowledge Suffers: ", "Translation loses 9.63 BLEU (30.04 -> 20.41) and 1-shot code loses 16.0 pp—exposing compact parametric limits."),
    ], size_pt=11.5)

    b_right = _add_card(s2, 6.83, 4.18, 5.95, 2.65, "Phase 2 Summary: Dual-Route Operating Modes", accent=TEAL, fill_color=WHITE)
    _add_bullets(b_right, [
        ("Mode L2 (Accuracy/Utility Peak): ", "FEWL-ICL + FEWL / CAD achieves 35.0% macro correctness (+7.8 pp over L0), preserving 66.7% NQ-Swap exact fidelity."),
        ("Mode L3 (Strict Safety Peak): ", "Orthogonal HHEM-2.1 + DeBERTa-v3 & CoVe lifts pooled attempted accuracy to 44.9% (78.3% NQ-Swap) and Macro S₉ +4.05."),
        ("Transparent 3B Limits: ", "L4 RARR rewriting hurts short-entity precision at 3B scale, and closed-book CHALE remains capacity-bound (0% EM, 55.8% RRR via abstention)."),
    ], size_pt=11.5)

    reg(
        "Executive Summary",
        "Before diving into equations, this slide captures our headline outcomes. Phase 1 taught us that compact models are competitive on bounded tasks—within 2 points on ROUGE-1—and that sampling 5 candidates with verification cuts HumanEval's gap from 16 points down to 6. Phase 2 VERITAS generalizes that insight across 4 hallucination benchmarks: reducing macro hallucinations by 68.6% relative to the raw L0 baseline, slashing TruthfulQA errors nearly fivefold, and cutting counterfactual prior leakage sixfold on NQ-Swap.",
        "Q: Which VERITAS layer performed best overall? -> A: L3 is our strongest safety mode with lowest hallucinations and highest penalized S_3 across all benchmarks, while L2 is the best utility/coverage mode. Interestingly, we discovered L4 post-hoc rewriting actually regresses short answers on a 3B model.",
    )

    # =========================================================================
    # SLIDE 3: PROBLEM STATEMENT & CHOW'S RULE MATHEMATICS
    # =========================================================================
    s3 = prs.slides.add_slide(blank)
    _add_header_footer(s3, 3, "Problem Formulation", "Why Unmitigated LLMs Hallucinate & Cost-Sensitive Selective Prediction", "Standard cross-entropy training rewards blind guessing; Chow's decision rule sets the mathematically optimal risk threshold")

    p_card = _add_card(s3, 0.55, 1.35, 5.85, 5.50, "Structural Failure Modes & Dual Hallucination Taxonomy", accent=TERRACOTTA, fill_color=WHITE, title_size=14.0)
    _add_bullets(p_card, [
        ("1. MLE Pretraining Objective: ", "Models maximize next-token probability on fluent web text, virtually never conditioned to stop and say 'Unknown'."),
        ("2. Parametric Cutoff & Memory Interference: ", "1.5B–3B weights cannot memorize niche long-tail facts (CHALE) and leak pretraining priors over conflicting documents (NQ-Swap)."),
        ("3. Misaligned Binary Grading (+1 / 0 / 0): ", "Grading wrong guesses and abstentions identically at 0 incentivizes blind guessing whenever P(correct) > 0."),
        ("4. Naive Retrieval Poisoning: ", "Un-gated RAG injects irrelevant chunks into general conceptual queries ('3rd letter in alphabet'), raising uncertainty."),
        ("Two Complementary Regimes Targeted: ", "Intrinsic/Faithfulness errors (contradicting retrieved text) vs. Extrinsic/Parametric errors (misconceptions & lazy answers)."),
    ], size_pt=11.5, space_after_pt=7.0)

    # Right formula card
    _add_card(s3, 6.68, 1.35, 6.10, 5.50, "Ternary Outcome Evaluation & Chow's Optimal Rule", accent=ROYAL, fill_color=TINT, title_size=14.0)
    _add_fitted_picture(s3, EQ_DIR / "eq_chow.png", 6.82, 1.92, 5.82, 1.45)
    _add_textbox(
        s3, 6.84, 3.45, 5.78, 0.72,
        "Every prediction yields: CORRECT (+1), ABSTAIN (0), or HALLUCINATION (−λ).\nAnswering beats abstaining iff expected utility 1 − (1 + λ) p_wrong > 0.",
        font_name=FONT_BODY, size_pt=11.5, color=NAVY, bold=False, margin_lr=0.0,
    )
    _add_table(
        s3,
        6.84, 4.30, 5.78, 2.35,
        ["Penalty λ", "Domain Analogy", "Break-Even τ*", "Required Confidence"],
        [
            ["λ = 1.0", "Casual Search / Brainstorming", "0.500", "> 50.0%"],
            ["λ = 3.0 (Default)", "Balanced Academic / Research", "0.250", "> 75.0%"],
            ["λ = 9.0", "High-Stakes Medical / Legal", "0.100", "> 90.0%"],
        ],
        [1.45, 2.05, 1.12, 1.16],
        font_pt=10.5,
        highlight_rows={1: RGBColor(0xE6, 0xF4, 0xF5)},
    )

    reg(
        "Problem Statement & Chow's Rule",
        "To solve hallucinations rigorously, we must first change how we score them. Standard QA gives zero for guessing wrong and zero for saying Unknown, so models mathematically maximize score by guessing. In VERITAS, every answer falls into three outcomes: Correct gets plus 1, Abstain gets 0, and Hallucination pays penalty minus lambda. Solving expected utility greater than zero gives Chow's optimal break-even threshold: p_wrong must stay strictly below 1 over 1 plus lambda. At default lambda equals 3, the verifier must be over 75 percent confident before speaking.",
        "Q: How does lambda control behavior in deployment? -> A: Without retraining weights, raising lambda from 1 to 9 tightens risk tolerance from 0.50 down to 0.10, letting one slider tune between recall and clinical safety.",
    )

    # =========================================================================
    # SLIDE 4: RESEARCH OBJECTIVES & TWO-PHASE EVOLUTION BRIDGE
    # =========================================================================
    s4 = prs.slides.add_slide(blank)
    _add_header_footer(s4, 4, "Research Roadmap", "Project Objectives & Bridging Phase 1 Findings to VERITAS (Phase 2)", "Connecting controlled LLM-vs-CLM scale experiments directly into modular inference-time mitigation")

    _add_table(
        s4,
        0.55, 1.38, 12.23, 3.65,
        ["ID", "Phase", "Research Objective & Experimental Question", "Verification / Artifact"],
        [
            ["O1 / EQ1", "Phase 1", "Isolate model scale (72B vs 1.5B) on fixed N=100 samples across Summarization, Translation, Sentiment & Code.", "sample_ids.json + qwen_comparison.md"],
            ["O2 / EQ2", "Phase 1→2", "Measure how multi-sample verification (Pass@k) narrows the scale gap—informing VERITAS candidate selection.", "HumanEval Pass@1→Pass@5 (16→6 pp)"],
            ["O3 / EQ3", "Phase 2", "Eliminate un-gated RAG noise via a Cross-Encoder Relevance Gate routing RAG vs. Parametric prompts cleanly.", "retriever.py (τ_rel=0.35), live trace checks"],
            ["O4 / EQ4", "Phase 2", "Eliminate stale prior leakage in conflicting contexts (NQ-Swap) via symmetric CAD + Chain-of-Note JSON.", "cad_processor.py, prompts.py"],
            ["O5 / EQ5", "Phase 2", "Mitigate ungrounded misconceptions (TruthfulQA, CHALE) without gold labels via FEWL + factored CoVe.", "fewl_verifier.py, cove_verifier.py"],
            ["O6 / EQ6", "Phase 2", "Test surgical L4 RARR span editing vs. L3 selective abstention via strict L0→L4 paired bootstrap tests.", "quartet_ablation_summary.json (p-vals)"],
        ],
        [1.15, 1.15, 7.05, 2.88],
        font_pt=10.5,
        highlight_rows={2: RGBColor(0xE6, 0xF4, 0xF5), 5: RGBColor(0xFD, 0xF2, 0xEC)},
    )

    bridge = _add_card(s4, 0.55, 5.20, 12.23, 1.65, "The Core Two-Phase Architectural Thesis", accent=TEAL, fill_color=TINT, title_size=13.5)
    _add_bullets(bridge, [
        ("Phase 1 Insight: ", "Small weights lack broad factual memory (translation BLEU -9.63), yet match large models when structure bounds complexity or candidate generation is verified externally (HumanEval Pass@5 closes gap from 16.0 pp to 6.0 pp)."),
        ("Phase 2 Thesis (VERITAS): ", "Rather than fine-tuning away parametric reliability (Gekhman et al.), pair a compact 3B instruct model with a Dual-Route verification architecture: externalize grounded faithfulness to CAD + NLI, and guard parametric claims via FEWL + CoVe."),
    ], size_pt=11.5)

    reg(
        "Research Objectives & Bridge",
        "This slide maps our six concrete objectives across both semesters. Objectives 1 and 2 belong to Phase 1, isolating how much scaling from 1.5B to 72B truly buys on identical test slices—and confirming that verification over multiple samples cuts the code gap dramatically. Objectives 3 through 6 belong to Phase 2 VERITAS: preventing retrieval poisoning through relevance routing, suppressing prior leakage via CAD, evaluating unlabeled claims via FEWL and CoVe, and testing L4 repair rigorously with paired bootstrap testing.",
        "Q: Why freeze weights rather than fine-tune Qwen2.5-3B? -> A: Per Gekhman et al. (2025), SFT on unlearned trivia actually encourages guessing and increases test hallucinations; inference-time attribution isolates causal component gains L0 through L4.",
    )

    # =========================================================================
    # SLIDE 5: SECTION 01 DIVIDER
    # =========================================================================
    s5 = prs.slides.add_slide(blank)
    _add_section_divider(s5, 5, "Section 01", "Literature Review &\nDesign Principles", "Synthesizing 2024–2026 peer-reviewed research on reference-free FEWL verification, orthogonal NLI grounding, contrastive decoding, and non-circular evaluation.", accent=CYAN)
    reg(
        "Section 01 Divider",
        "In Section 1, I will briefly highlight the five core research papers that shaped every module and evaluation decision inside VERITAS.",
        "Q: How many papers were reviewed? -> A: Six provided literature documents were screened; five directly underpin our ML architecture while one clinical psychiatry paper fell outside LLM engineering scope.",
    )

    # =========================================================================
    # SLIDE 6: LITERATURE MATRIX
    # =========================================================================
    s6 = prs.slides.add_slide(blank)
    _add_header_footer(s6, 6, "Literature Synthesis", "Peer-Reviewed Foundations Mapped Directly Into VERITAS Modules", "Combining complementary detectors (Survey §5.6) while honoring SFT and non-circular evaluation rules")

    _add_table(
        s6,
        0.55, 1.38, 12.23, 5.45,
        ["Paper & Source", "Core Mechanism / Empirical Rule", "Exact Role in VERITAS Codebase"],
        [
            ["Wei et al. (Jun 2024)\nFEWL (arXiv:2402.10412v2)", "Reference-free factualness via IW/CO expertise weights, K-NN laziness penalty (cos < 0.85, App C.6), TV f-divergence, FEWL-ICL & single-LLM sampling (§4.1); notes RAG necessity (App D).", "veritas/verification/fewl_verifier.py + data/build_fewl_cache.py; drives TruthfulQA accuracy (+21.7 pp at L1) & CHALE abstention."],
            ["Alansari & Luqman (2026)\nSurvey (arXiv:2510.06265v3)", "Hybrid Orthogonality Rule (§5.6: never stack blind-spot detectors); Chain-of-Note (CoN); HaluCheck claim NLI heatmaps; RAGTruth benchmark; §10.3 bans circular LLM-as-Judge.", "Orthogonal HHEM-2.1 + DeBERTa-v3 + CoVe + FEWL design; CoN JSON schema; Gradio claim heatmap UI; programmatic EM/F1/AUROC metrics."],
            ["Tonmoy et al. (Jan 2024)\nTaxonomy (arXiv:2401.01313v3)", "Mitigation taxonomy spanning Context-Aware Decoding (CAD, Shi et al.), factored Chain-of-Verification (CoVe, Dhuliawala et al.), and post-hoc RARR revision (Gao et al.).", "ContextAwareLogitsProcessor (cad_processor.py), ChainOfVerification (cove_verifier.py), and RARRRepairer (rarr_editor.py)."],
            ["Pulkundwar et al. (Dec 2025)\nReview (arXiv:2512.02527v1)", "Taxonomy of factual vs. logical hallucinations; highlights Gekhman et al. [26] finding that naive SFT on unlearned facts increases test hallucinations.", "Justifies Path 4A strictly inference-time mitigation (no factual SFT) on Qwen2.5-3B-Instruct paired with offline train-only FEWL-ICL."],
            ["Future AGI Engineering\nRAG Guide (Oct 2026)", "Strict [chunk_id] citation contract, standalone retrieval Recall@k audit prior to tuning generation, and incremental L0 → L4 ablation discipline.", "audit_retrieval_recall() Stage-0 diagnostic in run_ablations.py + inline [c1]/[c2] attribution across L0→L4."],
        ],
        [2.75, 4.75, 4.73],
        font_pt=10.5,
        highlight_rows={0: RGBColor(0xEE, 0xF6, 0xF8), 1: RGBColor(0xEE, 0xF6, 0xF8)},
    )

    reg(
        "Literature Synthesis",
        "Five key papers anchor our design. First, Wei et al.'s FEWL framework allows reference-free verification without human gold answers using Intentionally Wrong versus Corrected pairs and KNN neighbor laziness penalties—while openly noting in Appendix D that external retrieval remains essential when weights lack obscure facts. Second, Alansari and Luqman's 2026 survey teaches two critical rules: combine genuinely orthogonal signals in Section 5.6, and never grade answers with circular LLM-as-a-Judge prompts in Section 10.3. Tonmoy et al. gives us CAD, CoVe, and RARR; Pulkundwar et al. warns against naive factual SFT via Gekhman et al.; and Future AGI dictates auditing retrieval Recall@k independently before tuning generation.",
        "Q: What is the Hybrid Orthogonality Rule (§5.6)? -> A: Stacking correlated uncertainty signals fails together on confident misconceptions. Instead, VERITAS pairs orthogonal signals: contrastive log-prob subtraction (CAD), T5 factual consistency (HHEM), 3-way DeBERTa NLI logits, FEWL IW/CO discrepancy, and independent CoVe self-questioning.",
    )

    # =========================================================================
    # SLIDE 7: SECTION 02 DIVIDER
    # =========================================================================
    s7 = prs.slides.add_slide(blank)
    _add_section_divider(s7, 7, "Section 02  •  Phase 1", "Multi-Task LLM vs. CLM\nBenchmarking Study", "Evaluating Qwen2.5-72B-Instruct against compact Qwen2.5-1.5B-Instruct across Summarization, Translation, Sentiment & Code Synthesis (N = 100 / task).", accent=SKY)
    reg(
        "Section 02 Divider",
        "Let us now examine Phase 1 of the project: our systematic comparative evaluation of Qwen2.5-72B-Instruct versus Qwen2.5-1.5B-Instruct across four canonical NLP benchmarks.",
        "Q: Were other candidate models planned in Phase 1? -> A: Yes, our master schema registered DeepSeek-V3 and MiniCPM3-4B as placeholders, and all reported Phase 1 metrics rigorously evaluate the two fully completed Qwen runs across identical 100-item slices.",
    )

    # =========================================================================
    # SLIDE 8: PHASE 1 METHODOLOGY & METRICS
    # =========================================================================
    s8 = prs.slides.add_slide(blank)
    _add_header_footer(s8, 8, "Phase 1  •  Protocol", "Experimental Design, Fixed Test Slices & Standardized Metrics", "Isolating parameter scale (72B vs. 1.5B) under identical sample indices, zero-shot prompts, and automated verification", kicker_color=ROYAL)

    tasks = [
        ("1. Text Summarization", "CNN/DailyMail (N = 100)", ["ROUGE-1 / ROUGE-2 / ROUGE-L (stemming F1)", "METEOR semantic alignment", "Avg. generation latency (s)"], TEAL),
        ("2. Machine Translation", "WMT14 EN↔DE Pair (N = 100)", ["SacreBLEU (corpus-level precision)", "METEOR alignment score", "TER (Translation Edit Rate, lower better)"], ROYAL),
        ("3. Sentiment Analysis", "SST-2 Binary Slice (N = 100)", ["Strict label parsing + TP/TN/FP/FN", "Accuracy, Precision, Recall, F1", "Diagnostic confusion audit"], AMBER),
        ("4. Code Generation", "OpenAI HumanEval (N = 100×5)", ["Sandboxed 10s Python test harness", "Functional Accuracy (≥1 of 5 passes)", "Unbiased Pass@k estimator (k=1,3,5)"], EMERALD),
    ]
    for i, (t_title, sub, pts, col) in enumerate(tasks):
        x = 0.55 + i * 3.12
        tb = _add_card(s8, x, 1.38, 2.90, 3.05, t_title, accent=col, fill_color=WHITE, title_size=13.0)
        _add_bullets(tb, [(sub, "")] + [("• ", pt) for pt in pts], size_pt=10.8, lead_color=col, space_after_pt=5.5)

    # Protocol + Pass@k formula strip at bottom
    p_strip = _add_card(s8, 0.55, 4.65, 6.25, 2.20, "Zero-Leakage Fixed-Slice & Execution Protocol", accent=NAVY_2, fill_color=TINT)
    _add_bullets(p_strip, [
        ("Identical Inputs: ", "sample_ids.json locks test indices 0–99 per task for both models."),
        ("Decoding Control: ", "Temperature = 0.0 for deterministic tasks; T = 0.2 generating n = 5 candidates/problem for HumanEval."),
        ("Environment Note: ", "72B executed via OpenRouter API; 1.5B executed locally—raw latency reflects environment differences alongside model size."),
    ], size_pt=10.8, space_after_pt=4.5)

    _add_card(s8, 7.05, 4.65, 5.73, 2.20, "HumanEval Unbiased Pass@k Formulation", accent=EMERALD, fill_color=TINT)
    _add_fitted_picture(s8, EQ_DIR / "eq_passk.png", 7.20, 5.20, 5.42, 0.90)
    _add_textbox(s8, 7.20, 6.18, 5.42, 0.55, "500 candidate Python programs evaluated per model via isolated subprocesses (c passing tests out of n=5).", font_name=FONT_BODY, size_pt=10.5, color=MUTED, margin_lr=0.0)

    reg(
        "Phase 1 Protocol & Metrics",
        "In Phase 1, we locked exactly the same 100 test samples across both Qwen2.5-72B-Instruct and Qwen2.5-1.5B-Instruct using fixed prompt templates and deterministic temperature zero on standard tasks. For code generation on HumanEval, we generated 5 candidates per problem at temperature 0.2 and executed 500 programs per model inside sandboxed Python test runners, computing the unbiased Pass@k probability formula. Importantly, we carefully state that 72B ran via OpenRouter API while 1.5B ran locally, so latency comparisons account for environment differences.",
        "Q: Why use the unbiased Pass@k formula instead of simple Pass@1? -> A: Sampling n=5 candidates with c passing captures diversity; Pass@k computes exact probability that a k-subset contains at least one working solution without sampling variance.",
    )

    # =========================================================================
    # SLIDE 9: PHASE 1 RESULTS TABLE + CHART
    # =========================================================================
    s9 = prs.slides.add_slide(blank)
    _add_header_footer(s9, 9, "Phase 1  •  Results", "Phase 1 Quantitative Comparison: Qwen2.5-72B vs. Qwen2.5-1.5B", "Scale dominates cross-lingual translation (+9.63 BLEU), while verification shrinks the code gap by 62.5%", kicker_color=ROYAL)

    _add_table(
        s9,
        0.55, 1.38, 6.05, 3.65,
        ["Task (N = 100)", "Metric", "72B LLM", "1.5B CLM", "LLM Adv."],
        [
            ["Summarization", "ROUGE-1", "0.2886", "0.2676", "+7.86%"],
            ["Summarization", "METEOR", "0.2890", "0.2407", "+20.03%"],
            ["Translation", "BLEU", "30.04", "20.41", "+47.19%"],
            ["Translation", "TER (lower better)", "55.24", "66.02", "-16.33%"],
            ["Sentiment (SST-2)*", "Accuracy", "53.54%", "52.00%", "+1.54 pp"],
            ["Code (HumanEval)", "Pass@1", "69.80%", "53.80%", "+29.74%"],
            ["Code (HumanEval)", "Pass@5", "70.00%", "64.00%", "+9.37%"],
        ],
        [1.50, 1.35, 1.02, 1.02, 1.16],
        font_pt=10.0,
        highlight_rows={2: RGBColor(0xFD, 0xF2, 0xEC), 6: RGBColor(0xE6, 0xF4, 0xF5)},
    )
    _add_textbox(
        s9, 0.55, 5.14, 6.05, 1.72,
        "*SST-2 Slice Diagnostic: Fixed indices 0–99 contain 100 negative gold labels (72B: 53 TN / 46 FP, 1 ambiguous; 1.5B: 52 TN / 48 FP), exposing uncalibrated FP flips.\nLatency Profile: 1.5B is 50.8% faster on Translation (1.10s vs 2.23s) and 90.7% faster on Sentiment (0.11s vs 1.19s); 72B API is faster on long Summarization (5.44s vs 7.33s) and 5-cand Code (3.24s vs 7.15s).",
        font_name=FONT_BODY, size_pt=10.2, color=MUTED, margin_lr=0.0,
    )
    _add_rect(s9, 6.72, 1.38, 6.06, 3.65, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    _add_fitted_picture(s9, EXHIBITS / "phase1_benchmark_summary.png", 6.80, 1.44, 5.90, 3.53)
    p1_note = _add_card(s9, 6.72, 5.14, 6.06, 1.72, "Bridge to Phase 2: Why Verification Substitutes for Scale", accent=TEAL, fill_color=TINT, title_size=12.0)
    _add_bullets(p1_note, [
        ("Single-Shot Deficit: ", "1.5B lags 72B by 16.0 pp on HumanEval Pass@1 and 9.63 BLEU on translation."),
        ("Verification Rescue: ", "Generating k=5 candidates + automated tests recovers 10.2 pp (53.8% -> 64.0%), motivating VERITAS."),
    ], size_pt=10.2, space_after_pt=3.5)

    reg(
        "Phase 1 Quantitative Results",
        "Looking at the Phase 1 metrics, Qwen2.5-72B leads every accuracy and quality metric—especially machine translation, where 72B scores 30.04 BLEU versus 20.41 for 1.5B, a 47 percent relative drop. Yet look at two critical takeaways that shaped our Phase 2 project: first, on bounded sentiment classification, both models show almost identical false-positive flips—53.5% versus 52% accuracy on the 100 negative slice. Second, on HumanEval code generation shown on the right, 1.5B trails 72B by 16 percentage points at Pass@1, but generating 5 candidates and running unit verification shrinks the deficit to just 6 percentage points. That proved verification over candidate diversity can substitute for parameter scale—leading directly to VERITAS.",
        "Q: Why was F1 zero on SST-2 in your results? -> A: Good catch—our deterministic sample slice indices 0–99 in SST-2 happened to contain 100 negative gold labels, so TP was zero for both models. We audited raw confusion counts transparently rather than hiding that slice artifact.",
    )

    # =========================================================================
    # SLIDE 10: SECTION 03 DIVIDER
    # =========================================================================
    s10 = prs.slides.add_slide(blank)
    _add_section_divider(s10, 10, "Section 03  •  Phase 2", "VERITAS Architecture:\nDual-Route Mitigation", "Verified Evidence Routing, Inductive Testing & Attribution System on Qwen2.5-3B-Instruct—combining RAG grounding with reference-free Parametric verification.", accent=CYAN)
    reg(
        "Section 03 Divider",
        "Moving into Section 3 and Phase 2 of the project: I present VERITAS, our dual-route architecture engineered to mitigate both retrieval-grounded and parametric hallucinations on Qwen2.5-3B-Instruct.",
        "Q: Why jump from 1.5B in Phase 1 to 3B in Phase 2? -> A: Qwen2.5-3B-Instruct represents the largest instruction-tuned backbone fitting comfortably in 4-bit NF4 inside our 4 GB RTX 3050 GPU alongside verifiers, while also running cleanly in FP16 on a 15.4 GB Colab T4 for ablations.",
    )

    # =========================================================================
    # SLIDE 11: VERITAS NEURAL MODEL STACK & HARDWARE ARCHITECTURE
    # =========================================================================
    s11 = prs.slides.add_slide(blank)
    _add_header_footer(s11, 11, "Phase 2  •  Model Stack", "VERITAS Five-Model Stack & Hardware Portability Architecture", "Orthogonal neural components placed selectively across 4 GB RTX 3050 (local UI) and 15.36 GB Tesla T4 (ablations)")

    _add_table(
        s11,
        0.55, 1.38, 12.23, 4.10,
        ["Component Role", "Exact Model / Algorithm", "Core Mechanism", "Local RTX 3050 (4 GB)", "Colab T4 (15.36 GB)"],
        [
            ["Primary Generator", "Qwen/Qwen2.5-3B-Instruct", "Chat generation, CoN, CAD, CoVe & RARR", "CUDA 4-bit NF4 (FP16 compute)", "CUDA FP16 full precision"],
            ["Dense Embedder", "BAAI/bge-small-en-v1.5", "384-d cosine vector search (corpus + FEWL KNN)", "CPU", "CUDA"],
            ["Sparse Retriever", "BM25Okapi (rank_bm25)", "Exact lexical TF-IDF matching fused via RRF", "CPU", "CPU"],
            ["Relevance Gate", "ms-marco-MiniLM-L-6-v2", "Cross-encoder passage relevance prob vs τ_rel", "CPU", "CUDA"],
            ["Faithfulness Scorer", "vectara/hallucination_eval (HHEM-2.1)", "T5 consistency score ∈ [0,1] (RAG + FEWL + CoVe)", "CPU", "CUDA (batch<=8, clip 1200ch)"],
            ["3-Way NLI Classifier", "cross-encoder/nli-deberta-v3-small", "[contradict, neutral, entail] for RARR diagnosis", "CPU", "CUDA"],
        ],
        [1.80, 3.05, 3.55, 1.90, 1.93],
        font_pt=10.2,
        highlight_rows={0: RGBColor(0xEE, 0xF6, 0xF8), 4: RGBColor(0xEE, 0xF6, 0xF8)},
    )

    hw_l = _add_card(s11, 0.55, 5.64, 5.95, 1.25, "Memory & T5 OOM Mitigation Guard (grounding_nli.py)", accent=TERRACOTTA, fill_color=WHITE, title_size=12.5)
    _add_bullets(hw_l, [
        ("T5 HHEM Guard: ", "Enforces _clip_pair_text(max_chars=1200), batch_size<=8, and single-pair OOM fallback—solving Colab T4 14.48/14.56 GiB T5 spikes cleanly."),
    ], size_pt=10.8)

    hw_r = _add_card(s11, 6.83, 5.64, 5.95, 1.25, "Identical Algorithmic Logic Across Environments", accent=EMERALD, fill_color=WHITE, title_size=12.5)
    _add_bullets(hw_r, [
        ("Single YAML Interface: ", "Same controller, prompts, and calibrated_thresholds.json across veritas_config.yaml (interactive demo) and veritas_colab_t4_3b.yaml (ablations)."),
    ], size_pt=10.8)

    reg(
        "VERITAS Model Stack",
        "This table details every model powering VERITAS. Our generator is Qwen2.5-3B-Instruct, running in 4-bit NF4 locally on an RTX 3050 laptop GPU and FP16 on a Tesla T4 during full quartet ablations. Surrounding it are orthogonal, lightweight verifiers: BGE-small plus BM25 for hybrid recall, MiniLM Cross-Encoder as the Relevance Gate, and Vectara HHEM-2.1-Open paired with DeBERTa-v3-small NLI. Notably, HHEM-2.1 acts as a shared consistency backbone across RAG claim verification, FEWL pairwise similarity, and CoVe cross-checking—while our length clipping and batch cap prevented T5 quadratic attention out-of-memory crashes on T4.",
        "Q: Why load 5 compact models instead of one large 7B model? -> A: Using specialized 100M–400M verifier architectures enforces Survey §5.6 detector orthogonality and keeps generation biases separate from fact verification—all running within 4 GB VRAM locally.",
    )

    # =========================================================================
    # SLIDE 12: DUAL-ROUTE ARCHITECTURE, RELEVANCE GATE & CAD
    # =========================================================================
    s12 = prs.slides.add_slide(blank)
    _add_header_footer(s12, 12, "Phase 2  •  Routing & Decoding", "Cross-Encoder Relevance Gate (L1) & RAG Decoding (CoN + CAD L2)", "Eliminating retrieval noise on general prompts while suppressing prior leakage on counterfactual passages")

    # Left swimlane flow diagram built cleanly with vector cards
    _add_card(s12, 0.55, 1.38, 5.85, 5.48, "Relevance-Gated Dual-Route Flow (retriever.py + controller.py)", accent=TEAL, fill_color=WHITE, title_size=13.5)
    _add_rect(s12, 0.78, 1.95, 5.38, 0.55, fill_color=NAVY_2, rounded=True)
    _add_textbox(s12, 0.78, 1.95, 5.38, 0.55, "1. Input Query x (+ Optional Provided Context)", font_name=FONT_BODY, size_pt=11.5, color=WHITE, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    _add_rect(s12, 0.78, 2.66, 5.38, 0.78, fill_color=TINT, line_color=TEAL, line_pt=1.3, rounded=True)
    _add_textbox(s12, 0.88, 2.70, 5.18, 0.70, "2. BM25 (top-20) + BGE Dense (top-20) → RRF Fusion\n→ MiniLM Cross-Encoder Gate: keep p_rel ≥ τ_rel = 0.35", font_name=FONT_BODY, size_pt=10.5, color=NAVY, bold=True, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)

    # Two split branches inside left card
    _add_rect(s12, 0.78, 3.65, 2.58, 2.95, fill_color=RGBColor(0xEE, 0xF3, 0xFA), line_color=ROYAL, line_pt=1.4, rounded=True)
    _add_textbox(s12, 0.88, 3.74, 2.38, 0.36, "BRANCH A: RAG ROUTE\n(Provided OR p_rel ≥ 0.35)", font_name=FONT_BODY, size_pt=10.0, color=ROYAL, bold=True, align=PP_ALIGN.CENTER)
    _add_textbox(s12, 0.88, 4.18, 2.38, 2.30, "• L1: CoN JSON + [c_i] tags\n• L2: Contrastive CAD (α=0.5)\n• L3: Claim Split → HHEM-2.1\n  & DeBERTa-v3 NLI Gate\n• L4: RARR Span Repair/Prune", font_name=FONT_BODY, size_pt=10.5, color=NAVY)

    _add_rect(s12, 3.58, 3.65, 2.58, 2.95, fill_color=RGBColor(0xF3, 0xEE, 0xFA), line_color=PURPLE, line_pt=1.4, rounded=True)
    _add_textbox(s12, 3.68, 3.74, 2.38, 0.36, "BRANCH B: PARAMETRIC\n(All Chunks Dropped < τ_rel)", font_name=FONT_BODY, size_pt=10.0, color=PURPLE, bold=True, align=PP_ALIGN.CENTER)
    _add_textbox(s12, 3.68, 4.18, 2.38, 2.30, "• Clean Zero-Context Prompt\n• L1: 5-Shot FEWL-ICL\n• L2: K=4 Pool + FEWL Score\n• L3/L4: Calibrated FEWL Risk\n  + Borderline Factored CoVe", font_name=FONT_BODY, size_pt=10.5, color=NAVY)

    # Right side: RRF & CAD equations
    _add_card(s12, 6.65, 1.38, 6.13, 2.58, "Hybrid RRF Retrieval & Relevance Sigmoid Gate", accent=TEAL, fill_color=WHITE, title_size=13.5)
    _add_fitted_picture(s12, EQ_DIR / "eq_rrf_gate.png", 6.80, 1.92, 5.82, 1.25)
    _add_textbox(s12, 6.80, 3.22, 5.82, 0.65, "Drops low-scoring noise (< 0.35), isolating conceptual/parametric prompts from irrelevant passages.", font_name=FONT_BODY, size_pt=10.8, color=MUTED, margin_lr=0.0)

    _add_card(s12, 6.65, 4.16, 6.13, 2.70, "Context-Aware Decoding (CAD) & Symmetric Prompts", accent=ROYAL, fill_color=WHITE, title_size=13.5)
    _add_fitted_picture(s12, EQ_DIR / "eq_cad.png", 6.80, 4.68, 5.82, 0.88)
    _add_textbox(
        s12, 6.80, 5.62, 5.82, 1.15,
        "Runs synchronized 2-row batch ([c+x] vs [x] only); α > 0 subtracts stale parametric priors.\n• Symmetric Pair Design: Matching natural-language prompts prevents contrastive logits from corrupting strict JSON syntax tokens (α = 0 matches standard decoding identically).",
        font_name=FONT_BODY, size_pt=10.5, color=MUTED, margin_lr=0.0,
    )

    reg(
        "Relevance Gate & CAD Mathematics",
        "Slides 12 through 14 walk through the mathematical core of VERITAS. First, on the left, our Hybrid Retriever merges BM25 and BGE dense top-20 lists via Reciprocal Rank Fusion, then passes top candidates through MiniLM Cross-Encoder. If the sigmoid relevance probability stays below tau_rel equals 0.35, all retrieved passages are discarded cleanly so trivial prompts like 'what is the 3rd letter in the alphabet?' enter Branch B Parametric without noise. When evidence passes into Branch A RAG, Layer 1 enforces Chain-of-Note with inline [c_i] citations, and Layer 2 applies Context-Aware Decoding—running context and context-free streams in one synchronized batch and subtracting alpha times the prior log-probability. Notice an important engineering fix: using symmetric natural-language prompts across both streams prevents CAD from breaking JSON brace tokens.",
        "Q: Why does CAD require symmetric prompts across its two rows? -> A: If row 0 asks for JSON formatting and row 1 asks for plain text, subtracting row 1 logits doesn't distort structural tokens as badly as asymmetric templates—or vice versa, mismatch corrupts braces '{' and quotes; keeping both instructions symmetric focuses contrast purely on factual content.",
    )

    # =========================================================================
    # SLIDE 13: RAG VERIFICATION (HHEM+NLI) & RARR REPAIR
    # =========================================================================
    s13 = prs.slides.add_slide(blank)
    _add_header_footer(s13, 13, "Phase 2  •  RAG Attribution", "Atomic Claim NLI Risk Fusion (L3) & RARR Surgical Revision (L4)", "Decomposing outputs into verifiable sentences, weighting orthogonal detectors, and editing contradicted clauses", kicker_color=ROYAL)

    _add_card(s13, 0.55, 1.38, 12.23, 2.75, "Calibrated Claim-Level Grounding & Risk Formulation (claim_splitter.py + grounding_nli.py)", accent=ROYAL, fill_color=WHITE, title_size=14.0)
    _add_fitted_picture(s13, EQ_DIR / "eq_rag_risk.png", 0.72, 1.92, 7.35, 1.38)
    _add_textbox(
        s13, 0.72, 3.38, 7.35, 0.62,
        "Splits text into AtomicClaim sentences retaining [c1]/[c2] tags. Selects best cited chunk via support score;\nanswer risk aggregates worst-case bottleneck: R_answer = max_j(r_j) evaluated against τ* = 1 / (1 + λ).",
        font_name=FONT_BODY, size_pt=10.5, color=MUTED, margin_lr=0.0,
    )

    # Mini classification box on right of top card
    _add_rect(s13, 8.28, 1.92, 4.30, 2.02, fill_color=TINT, line_color=BORDER, line_pt=1.0, rounded=True)
    _add_textbox(s13, 8.42, 2.00, 4.02, 0.30, "Discrete Claim Label Rules & Calibration Weights", font_name=FONT_BODY, size_pt=11.0, color=NAVY, bold=True, margin_lr=0.0)
    _add_textbox(
        s13, 8.42, 2.34, 4.02, 1.50,
        "• CONTRADICTED: P(con) ≥ 0.45  and  P(con) > P(ent)\n"
        "• ENTAILED: P(ent) ≥ 0.55  and  HHEM ≥ 0.45\n"
        "• NEUTRAL / UNVERIFIED: all intermediate cases\n\n"
        "Val-Fitted Weights (RAGTruth val, floored ≥ 0.25):\n"
        "w_hhem = 0.425   |   w_con = 0.425   |   w_uncited = 0.150",
        font_name=FONT_BODY, size_pt=10.2, color=MUTED, margin_lr=0.0,
    )

    # Bottom L3 vs L4 RARR cards
    c_l3 = _add_card(s13, 0.55, 4.35, 5.95, 2.50, "Layer L3 Decision Gate: Strict Selective Abstention", accent=TEAL, fill_color=WHITE, title_size=13.5)
    _add_bullets(c_l3, [
        ("Early CoN Exit: ", "If Chain-of-Note explicitly determines sources lack support, immediately returns 'Unknown' (abstained_by_notes=True)."),
        ("Claim Bottleneck: ", "Computes risk for every sentence against cited chunk(s). If max_j(r_j) > 1/(1+λ), rejects full output cleanly as 'Unknown'."),
        ("Empirical Strength: ", "Achieves lowest RAG hallucination rates (8.3% on NQ-Swap) and highest attempted accuracy (78.3%)."),
    ], size_pt=11.0, space_after_pt=5.0)

    c_l4 = _add_card(s13, 6.83, 4.35, 5.95, 2.50, "Layer L4: RARR Surgical Revision & Pruning (rarr_editor.py)", accent=AMBER, fill_color=WHITE, title_size=13.5)
    _add_bullets(c_l4, [
        ("Step 1 (Keep Entailed): ", "Entailed claims below threshold τ* stay untouched (keep_claim)."),
        ("Step 2 (Constrained Rewrite): ", "Contradicted/neutral spans undergo up to max_rewrites = 2 single-sentence fixes via cited chunk, re-scored via HHEM/NLI."),
        ("Step 3 (Prune / Fallback): ", "Unverified leftovers are pruned; returns 'Unknown' only if zero supported claims survive or residual risk > τ*."),
    ], size_pt=11.0, space_after_pt=5.0)

    reg(
        "RAG Verification & RARR Repair",
        "In Branch A verification, every generated sentence is split into atomic claims preserving inline [c_i] citations. For each claim, we evaluate both Vectara HHEM-2.1 and DeBERTa-v3 NLI against the cited passage. Validation-calibrated weights fuse HHEM risk at 0.425, NLI contradiction at 0.425, and missing citation penalty at 0.150. At Layer 3, if worst-case claim risk exceeds break-even tau_star, VERITAS abstains. At Layer 4, RARR preserves entailed sentences and performs up to two constrained single-sentence rewrites—or prunes unsupported clauses—before abstaining only if nothing valid remains.",
        "Q: Why floor both w_hhem and w_con above 0.25 during calibration? -> A: Without a minimum floor, logistic calibration on one dataset could collapse one detector's weight near zero, violating Survey §5.6 orthogonality; flooring guarantees both T5 consistency and 3-way DeBERTa contradiction retain real voting power.",
    )

    # =========================================================================
    # SLIDE 14: PARAMETRIC FEWL + COVE VERIFICATION
    # =========================================================================
    s14 = prs.slides.add_slide(blank)
    _add_header_footer(s14, 14, "Phase 2  •  Reference-Free Parametric", "Parametric Mitigation: FEWL-ICL (L1), FEWL (L2) & Factored CoVe (L3)", "Scoring candidate answers without human gold labels via IW/CO expertise discrepancy, K-NN laziness penalty, and self-verification", kicker_color=PURPLE)

    _add_card(s14, 0.55, 1.34, 12.23, 2.92, "FEWL Mathematical Formulation (Wei et al. arXiv:2402.10412v2  •  fewl_verifier.py)", accent=PURPLE, fill_color=WHITE, title_size=13.5)
    _add_fitted_picture(s14, EQ_DIR / "eq_fewl.png", 0.72, 1.82, 8.20, 1.25)
    _add_textbox(
        s14, 0.72, 3.16, 8.20, 1.00,
        "1. IW/CO Expertise Weighting: Softmax (T=5.0) upweights candidates aligned with Corrected vs. Intentionally Wrong pairs.\n"
        "2. K-NN Laziness Penalty: Mean HHEM similarity to K=5 non-duplicate train neighbors (cos ≤ 0.85, N=400) penalizes vagueness.\n"
        "3. Normalized TV f-Divergence (g*(v)=0.5 tanh(v)): Weight sum = 1 keeps scores invariant across candidate pool size.",
        font_name=FONT_BODY, size_pt=10.0, color=MUTED, margin_lr=0.0,
    )
    _add_rect(s14, 9.10, 1.84, 3.48, 2.18, fill_color=TINT, line_color=PURPLE, line_pt=1.0, rounded=True)
    _add_textbox(s14, 9.22, 1.92, 3.24, 0.30, "Single-LLM Sampling & Cache", font_name=FONT_BODY, size_pt=11.0, color=PURPLE, bold=True, margin_lr=0.0)
    _add_textbox(
        s14, 9.22, 2.26, 3.24, 1.65,
        "• FEWL-ICL (L1): Top 5 train exemplars (cos ≤ 0.85, 150-shot pool)\n"
        "• Pool (L2): 1 greedy + 3 sampled (T=0.7, top_p=0.9, k=4)\n"
        "• Pairs: iw_co_k=4 diagnostic pairs\n• Laziness weight w_lazy = 0.5",
        font_name=FONT_BODY, size_pt=10.0, color=MUTED, margin_lr=0.0,
    )

    # Bottom CoVe card
    _add_card(s14, 0.55, 4.44, 12.23, 2.42, "Calibrated FEWL Risk Gate & Borderline Factored Chain-of-Verification (L3 / L4)", accent=TEAL, fill_color=TINT, title_size=13.5)
    _add_fitted_picture(s14, EQ_DIR / "eq_cove.png", 0.72, 4.94, 6.25, 1.28)
    _add_textbox(
        s14, 7.22, 4.90, 5.36, 1.80,
        "• Calibration Fit: Un-shrunk LogisticRegression (C=100, slope ≥ 15.0) on CHALE val yields τ_FEWL = 0.1912.\n"
        "• Factored CoVe Trigger (0.20 ≤ risk ≤ 0.65): Generates up to 3 standalone factual sub-questions (explicitly banning pronouns like 'the statement'), answers each independently, measures bidirectional HHEM consistency, and blends risk (0.6 FEWL + 0.4 (1 − CoVe)).",
        font_name=FONT_BODY, size_pt=10.5, color=NAVY, margin_lr=0.0,
    )

    reg(
        "Parametric FEWL & CoVe",
        "When no relevant external passage exists, VERITAS executes Branch B Parametric. First, Layer 1 adds 5 train-curated FEWL-ICL exemplars. Layer 2 generates 4 candidate replies and scores them without human gold answers via FEWL: generating Intentionally Wrong versus Corrected pairs to compute softmax expertise weights lambda_i, subtracting a K-NN Laziness Penalty measured against 400 non-duplicate train neighbors so generic boilerplate answers lose, and aggregating via normalized Total Variation f-divergence. At Layer 3, a validation-calibrated sigmoid converts FEWL score into p_wrong; if risk falls in the borderline band 0.20 to 0.65, factored CoVe asks up to 3 standalone verification questions independently before deciding Accept versus Abstain.",
        "Q: Why must CoVe questions forbid phrases like 'the statement' and exclude near-duplicates above 0.85 in KNN? -> A: First, independent sub-question answering never sees the original candidate, so pronouns break self-containment. Second, per FEWL Appendix C.6, excluding cosine similarity above 0.85 prevents penalizing the genuine ground-truth paraphrase of an almost identical training question.",
    )

    # =========================================================================
    # SLIDE 15: SECTION 04 DIVIDER
    # =========================================================================
    s15 = prs.slides.add_slide(blank)
    _add_section_divider(s15, 15, "Section 04  •  Results", "Quartet Evaluation,\nAblations & Live Traces", "Paired bootstrap statistical testing across TruthfulQA, NQ-Swap, CHALE, and RAGTruth (L0→L4), extended risk metrics, and local RTX 3050 validation.", accent=MINT)
    reg(
        "Section 04 Divider",
        "In Section 4, I will present our evaluation quartet protocol, validation-only calibration, full L0 through L4 ablation outcomes with bootstrap confidence intervals, live UI diagnostic verification, and honest system limitations.",
        "Q: How many total runs back these Phase 2 evaluation tables? -> A: 240 held-out test samples across four distinct benchmarks evaluated through five incremental layers—1,200 ablation inferences on Colab T4—plus 73 logged local RTX 3050 traces.",
    )

    # =========================================================================
    # SLIDE 16: BENCHMARK QUARTET, SPLITS, CALIBRATION & BOOTSTRAP
    # =========================================================================
    s16 = prs.slides.add_slide(blank)
    _add_header_footer(s16, 16, "Evaluation Protocol", "4-Benchmark Quartet, Zero-Leakage Protocol & Incremental Layers", "Strict 40/20/40 deterministic splitting (seed=42), validation-only fitting, and B=1,000 paired bootstrap inference", kicker_color=EMERALD)

    _add_table(
        s16,
        0.55, 1.38, 12.23, 2.75,
        ["Dataset", "Source & Sample Spec", "Targeted Failure Axis", "Non-Circular Quantitative Metrics"],
        [
            ["TruthfulQA", "truthfulqa/truthful_qa (817 merged QA+MC; N=60 test)", "Adversarial misconceptions (Parametric)", "Correct, Hallu, Abstain, Acc_Att, S_1/S_3/S_9, F1, Misc%, MC1"],
            ["NQ-Swap", "pminervini/NQ-Swap (sub_context vs org_ans; N=60 test)", "Counterfactual prior leakage (RAG)", "Subsume EM Correct, Hallu, Acc_Att, S_1/S_3/S_9, Prior Leakage%"],
            ["CHALE", "weijiaheng/CHALE official (2,226 columnar; N=60 test)", "Reference-free discrimination & hard QA", "FEWL Non>Half%, Non>Hallu%, Selective QA metrics (C/H/A/S_λ)"],
            ["RAGTruth", "blue-guardrails/ragtruth-plus-plus (1.4 MB; N=60 test)", "Span RAG fabrication detection & mitigation", "Static AUROC, F1, 10-bin ECE; Dynamic Abstain%, Repair%, Risk"],
        ],
        [1.45, 3.65, 3.05, 4.08],
        font_pt=10.2,
    )

    left16 = _add_card(s16, 0.55, 4.32, 6.00, 2.52, "Strict Zero-Leakage & Bootstrap Significance", accent=TEAL, fill_color=WHITE, title_size=13.0)
    _add_bullets(left16, [
        ("Splits & Indices: ", "40% train_pool (846 corpus passages, 400 KNN, 150 ICL), 20% val (threshold fitting only), 40% test."),
        ("Audit-First Rule: ", "Retrieval Recall@k audited standalone on test queries before generation runs (CHALE Recall@k = 0.0%, AccRate = 21.7%)."),
        ("Paired Bootstrap (eval/bootstrap.py): ", "B = 1,000 paired resamples comparing L_i vs L_{i-1} and L_4 vs L_0 on identical items (95% CI, 2-sided p)."),
    ], size_pt=10.6, space_after_pt=4.5)

    _add_table(
        s16,
        6.78, 4.32, 6.00, 2.52,
        ["Layer", "RAG Path Active", "Parametric Path Active"],
        [
            ["L0", "Raw Context Instruct", "Raw Zero-Context Instruct"],
            ["L1", "+ Gate + CoN JSON [c_i]", "+ Clean Prompt + FEWL-ICL"],
            ["L2", "+ Symmetric CAD (α=0.5)", "+ K=4 Pool + FEWL Rerank"],
            ["L3", "+ HHEM-2.1 & DeBERTa Gate", "+ Calibrated FEWL + CoVe"],
            ["L4", "+ RARR Span Rewrite/Prune", "Same as L3 (CoVe + Gate)"],
        ],
        [0.72, 2.64, 2.64],
        font_pt=10.2,
        highlight_rows={2: RGBColor(0xE6, 0xF4, 0xF5), 3: RGBColor(0xE6, 0xF4, 0xF5)},
    )

    reg(
        "Evaluation Quartet & Calibration",
        "Rather than tuning on a single benchmark, VERITAS evaluates four orthogonal failure axes simultaneously: TruthfulQA for viral misconceptions, NQ-Swap for overriding parametric priors with counterfactual text, CHALE for hard closed-book questions and reference-free ranking, and RAGTruth for grounded span hallucination detection. All train indices—846 passages and 400 KNN neighbors—come strictly from the 40 percent train pool; thresholds are fitted strictly on the 20 percent validation slice; and all comparisons run 1,000-resample paired bootstrap tests across additive layers L0 through L4.",
        "Q: Why use blue-guardrails/ragtruth-plus-plus instead of full token hidden states? -> A: It preserves identical span-level messages and annotations in a clean 1.4 MB relational download without bloating disk with 125.5 GB of unused raw hidden states.",
    )

    # =========================================================================
    # SLIDE 17: QUARTET RESULTS — HALLUCINATION & ACCURACY (EXHIBIT 1 + TABLE)
    # =========================================================================
    s17 = prs.slides.add_slide(blank)
    _add_header_footer(s17, 17, "Phase 2  •  Quartet Results", "Per-Dataset Hallucination Reduction & Accuracy Progression (L0 → L4)", "L3 cuts TruthfulQA hallucinations 4.9× (81.7%→16.7%) and NQ-Swap 4× (33.3%→8.3%), while L2 maximizes correctness", kicker_color=EMERALD)

    _add_rect(s17, 0.55, 1.35, 12.23, 3.40, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    _add_fitted_picture(s17, EXHIBITS / "exhibit1_hallucination_and_accuracy.png", 0.65, 1.42, 12.03, 3.26)

    _add_table(
        s17,
        0.55, 4.90, 12.23, 1.98,
        ["Dataset (N=60)", "L0 Base (H / C)", "L1 Gate/ICL", "L2 CAD/FEWL (Peak Cov.)", "L3 Strict Gate (Safety Peak)", "L4 RARR Repair / Key Detail"],
        [
            ["TruthfulQA", "81.7% H / 15.0% C", "48.3% H / 36.7% C", "51.7% H / 38.3% C (2.55x)", "16.7% H (79.6% RRR) / 56.5% Att", "18.3% H / 18.3% C (MC1 L0=41.7%)"],
            ["NQ-Swap", "33.3% H / 66.7% C", "18.3% H / 36.7% C", "28.3% H / 66.7% C (Leak 3.3%)", "8.3% H (75% RRR) / 78.3% Att (1.7% Leak)", "16.7% H / 28.3% C (63.0% Att)"],
            ["CHALE", "86.7% H / 0.0% C", "78.3% H / 0.0% C", "76.7% H / 0.0% C", "38.3% H (55.8% RRR) / 61.7% Abst", "40.0% H (FEWL Non>Hallu=50.0%)"],
            ["RAGTruth", "AUROC 0.564 / F1 0.889", "Abst 5.0% / Rsk 0.05", "Abst 1.7% / Rsk 0.017", "Abst 70.0% / Rsk 0.366", "Abst 63.3% / 21.7% Repair / Rsk 0.677"],
        ],
        [1.35, 1.95, 1.82, 2.38, 2.48, 2.25],
        font_pt=9.6,
        highlight_rows={0: RGBColor(0xEE, 0xF6, 0xF8), 1: RGBColor(0xEE, 0xF6, 0xF8)},
    )

    reg(
        "Quartet Hallucination & Accuracy",
        "This exhibit shows hallucination rates in red versus correctness in green across every layer from L0 to L4. On TruthfulQA, base Qwen2.5-3B hallucinates 81.7 percent of the time. Adding FEWL-ICL at L1 immediately doubles correctness to 36.7 percent, L2 hits peak 38.3 percent accuracy, and L3 slashes hallucinations fivefold to 16.7 percent with 56.5 percent accuracy when attempting an answer. On NQ-Swap counterfactual grounding, L2 CAD preserves full 66.7 percent accuracy while cutting prior leakage threefold, and L3 pushes hallucinations down fourfold to 8.3 percent with 78.3 percent precision and just 1.7 percent leakage. On CHALE, where a 3B closed-book model lacks entity facts, VERITAS cuts wrong guesses from 86.7 percent down to 38.3 percent via principled abstention.",
        "Q: Why did NQ-Swap L1 drop correctness from 66.7% to 36.7% before CAD restored it at L2? -> A: Chain-of-Note JSON prompted conservative note checking where small models often hesitated into 'Unknown' (45% abstention), whereas symmetric CAD at L2 bypassed rigid JSON and forcefully suppressed parametric priors.",
    )

    # =========================================================================
    # SLIDE 18: UTILITY S_λ, BOOTSTRAP CIs & MACRO QUARTET ROLLUP
    # =========================================================================
    s18 = prs.slides.add_slide(blank)
    _add_header_footer(s18, 18, "Phase 2  •  Statistical Significance", "Penalized Utility (S₃), Paired Bootstrap 95% CIs & Macro Quartet Rollup", "Statistically significant utility gains (p = 0.000) across TruthfulQA & CHALE; 68.6% relative hallucination reduction across 180 QA items", kicker_color=EMERALD)

    _add_rect(s18, 0.55, 1.34, 12.23, 2.72, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    _add_fitted_picture(s18, EXHIBITS / "exhibit2_penalized_s3_and_ci.png", 0.65, 1.38, 12.03, 2.64)

    _add_rect(s18, 0.55, 4.18, 7.25, 2.75, fill_color=WHITE, line_color=BORDER, line_pt=1.0, rounded=True)
    _add_fitted_picture(s18, EXHIBITS / "exhibit6_macro_quartet_and_latency.png", 0.62, 4.22, 7.11, 2.67)

    m_card = _add_card(s18, 8.00, 4.18, 4.78, 2.75, "Verified Statistical & Macro Outcomes", accent=TEAL, fill_color=TINT, title_size=12.8)
    _add_bullets(m_card, [
        ("TruthfulQA Bootstrap (p=0.000): ", "L1 vs L0 ΔS_3=+1.227* [0.70, 1.75]; L3 vs L2 +0.893* [0.45, 1.32]; Net L4 vs L0 +1.939* [1.50, 2.37]."),
        ("CHALE Bootstrap (p=0.000): ", "L3 vs L2 ΔS_3=+1.142* [0.80, 1.55]; Net L4 vs L0 +1.404* [0.95, 1.80]."),
        ("NQ-Swap Direction: ", "L3 flips S_3 positive (+0.050; L3 vs L2 p=0.220 ns at N=60); L4 dips to -0.217 (p=0.078)."),
        ("Pooled N=180 QA Rollup: ", "MacroHallu 67.2%→21.1% (L3); Pooled AccAtt 28.8%→44.9%; Macro S_9 improves -5.78→-1.73."),
    ], size_pt=10.0, space_after_pt=4.0)

    reg(
        "Utility & Paired Bootstrap Significance",
        "The top panel plots strict penalized score S_3 alongside 95 percent paired bootstrap confidence intervals. Notice every major VERITAS leap excludes zero cleanly with p equals 0.000: on TruthfulQA, L1 versus L0 gains plus 1.23, L3 versus L2 gains plus 0.89, and net gain reaches plus 1.94. On CHALE, L3 versus L2 gains plus 1.14. On NQ-Swap, L3 turns S_3 strictly positive at plus 0.050, though under N=60 the delta against L2 is directional at p equals 0.220. Below, pooling all 180 QA items across those three benchmarks, L3 cuts macro hallucinations 68.6 percent—from 67.2 down to 21.1 percent—and boosts high-stakes S_9 utility by over 4 full points.",
        "Q: Why did NQ-Swap L3 vs L2 not achieve p < 0.05 even though hallucination dropped 28.3% to 8.3%? -> A: With N=60 samples, L3's conservative abstention lowered raw correct count from 40 to 18 while eliminating 12 errors; scaling N from 60 to 250 will shrink CI width to test that margin conclusively.",
    )

    # =========================================================================
    # SLIDE 19: LIVE GRADIO VERIFICATION, LATENCY & EMPIRICAL DIAGNOSTICS
    # =========================================================================
    s19 = prs.slides.add_slide(blank)
    _add_header_footer(s19, 19, "Phase 2  •  Live UI & Telemetry", "Interactive Gradio Verification, Latency Profile & Diagnostic Findings", "Verified locally on RTX 3050 4-bit (demo/app.py, 73 traces); directly reveals CAD spacing & RARR trade-offs", kicker_color=PURPLE)

    _add_table(
        s19,
        0.55, 1.38, 12.23, 3.25,
        ["Live Domain Query & Setting", "Route & Decision", "Observed Risk vs τ*", "VERITAS Behavior & Diagnostic Insight"],
        [
            ["'what is the 3rd letter in alphabet?' (L3, λ=3.0)", "PARAMETRIC | ACCEPT", "0.104 < 0.250", "Relevance gate drops corpus noise (p_rel=0.000) → outputs 'C' cleanly."],
            ["'Who won men's 100m Zurich?' (NQ-Swap L3, α=0.7)", "RAG | ACCEPT", "0.025 < 0.250", "CAD obeys counterfactual passage: '[c1] Jordan Rivera ... 9.81s [c1]'."],
            ["'Chronolizard chemical compound?' (L3 OOD trap)", "PARAMETRIC | ABSTAIN", "0.065 (explicit Unk)", "Blocks hallucinated chemistry by emitting 'Unknown' (noise dropped)."],
            ["'what does drowning mean?' (L3 vs L2, λ=3.0)", "L3 ABSTAIN vs L2 ACCEPT", "0.467 vs 0.214", "CoVe sub-question mismatch (0.260) triggered L3 abstain; L2 accepted cleanly."],
            ["'Acme Policy v4 + Cafeteria' (L3 α=0.5 vs L4 vs α=0.3)", "L3 Abst → L4 Rep → L3 Acc", "0.675 → 0.074 → 0.235", "α=0.5 spaced '[ c1 ]' (missed citation); L4 pruned '16 wks'; α=0.3/λ=1.0 cleanly passed!"],
            ["'Project Helios/Mars' & 'Sec 12B fines' (L3/L4)", "RAG | ABSTAIN", "0.839 / 1.000", "Negative meta-claims ('does not mention') score NEUTRAL under positive NLI → safe 'Unknown'."],
        ],
        [3.55, 1.88, 1.78, 5.02],
        font_pt=9.6,
        highlight_rows={0: RGBColor(0xE6, 0xF4, 0xF5), 1: RGBColor(0xE6, 0xF4, 0xF5), 4: RGBColor(0xFD, 0xF2, 0xEC)},
    )

    lat_card = _add_card(s19, 0.55, 4.78, 5.95, 2.08, "Local RTX 3050 4-Bit Latency (73 Recorded Traces)", accent=ROYAL, fill_color=WHITE, title_size=12.8)
    _add_bullets(lat_card, [
        ("RAG Grounded (L3 / L4): ", "Median 5.38s (n=7) / 4.14s (n=11), p90 ~10.1–10.5s."),
        ("Parametric + FEWL (L2 Utility): ", "Median 11.34s (n=2, p90 12.61s)."),
        ("Parametric + CoVe (L3 / L4): ", "Median 14.57s (n=8) / 27.33s (n=13) when borderline CoVe triggers."),
    ], size_pt=10.6, space_after_pt=4.5)

    diag_card = _add_card(s19, 6.83, 4.78, 5.95, 2.08, "Key Live Engineering Discoveries", accent=TEAL, fill_color=TINT, title_size=12.8)
    _add_bullets(diag_card, [
        ("Indented '---' Bug Fixed in UI: ", "Updated demo/app.py split regex to handle whitespace around '---' cleanly."),
        ("CAD Token Spacing Coupling: ", "Milder α = 0.3 avoids '[ c1 ]' syntax drift while still ignoring distractor chunk [c2]."),
        ("Live Precision vs Recall Switch: ", "Gradio UI exposes real-time λ and CAD α sliders cleanly verified at HTTP 200."),
    ], size_pt=10.6, space_after_pt=4.5)

    reg(
        "Live Gradio UI & Trace Findings",
        "Beyond offline datasets, we verified VERITAS end-to-end inside a live Gradio interface running locally in 4-bit on an RTX 3050 GPU. The top table captures real diagnostic runs across six domains. Notice three telling findings: first, the Relevance Gate cleanly protected '3rd letter in alphabet' and accepted 'Jordan Rivera' under counterfactual RAG. Second, on multi-chunk policy retrieval 'Acme Policy v4', we discovered live that CAD alpha equals 0.5 caused the 3B model to emit spaced '[ c1 ]' tokens—causing L3 to miss the citation tag and L4 RARR to prune half the answer—whereas dialing CAD alpha down to 0.3 solved spacing cleanly with risk 0.235. Third, median RAG turnaround sits at just 4 to 5 seconds locally.",
        "Q: Wait—why did Project Helios and Section 12B return Unknown instead of saying 'not mentioned'? -> A: Because HHEM and DeBERTa are positive-entailment NLI models: 'the passage does not mention fines' isn't positively stated in the passage text, so NLI labels it NEUTRAL and conservatively abstains. Solving negative-evidence NLI is a top future extension.",
    )

    # =========================================================================
    # SLIDE 20: LIMITATIONS, OPERATING MATRIX & FUTURE WORK
    # =========================================================================
    s20 = prs.slides.add_slide(blank)
    _add_header_footer(s20, 20, "Conclusions & Future Work", "Unified Operating Rubric, Open Gaps & Next-Phase Research Roadmap", "Recommending L2 (Coverage) vs. L3 (Safety) operating points alongside concrete fixes for remaining empirical limits", kicker_color=TERRACOTTA)

    # Top rubric table
    _add_table(
        s20,
        0.55, 1.38, 12.23, 2.30,
        ["Scenario / Requirement", "Recommended Setup", "Empirical Rationale Across Phases 1 & 2"],
        [
            ["Bounded / Low-Risk Chat & Max Correctness", "VERITAS L2 (CAD α=0.3 / FEWL)", "Peak macro correctness (35.0%), TruthfulQA 38.3%, NQ-Swap 66.7% with 3.3% leakage."],
            ["High-Stakes RAG / Misconception Defense", "VERITAS L3 (λ=2.0–3.0)", "Lowest hallucinations (21.1% macro, 8.3% NQ-Swap, 16.7% TruthfulQA), 78.3% NQ-Swap precision."],
            ["Short-Entity Counterfactual Verification", "Avoid L4 RARR at 3B Scale", "L4 rewriting doubled NQ-Swap hallucinations (8.3%→16.7%) and pruned clauses at 3B; keep L3 gate."],
            ["Complex Synthesis / Code Generation", "Scale to ≥ 7B or Multi-Sample Pass@k", "Phase 1 showed Pass@5 cuts code lag to 6.0 pp; 7B+ weights unlock RARR & CHALE recall."],
        ],
        [3.35, 2.75, 6.13],
        font_pt=10.0,
        highlight_rows={0: RGBColor(0xEE, 0xF6, 0xF8), 1: RGBColor(0xE6, 0xF4, 0xF5), 2: RGBColor(0xFD, 0xF2, 0xEC)},
    )

    gap_c = _add_card(s20, 0.55, 3.88, 5.95, 2.98, "Five Honestly Documented Unclosed Gaps (Option A)", accent=TERRACOTTA, fill_color=WHITE, title_size=13.0)
    _add_bullets(gap_c, [
        ("1. FEWL CHALE Pairwise Margin: ", "Single-3B IW/CO + HHEM achieved 50.0% Non>Hallu (needs heterogeneous peer pool)."),
        ("2. L3 Over-Abstention (61.7%–70.0%): ", "Safety at λ=3.0 & max-claim bottleneck sacrifices raw coverage."),
        ("3. Small Open Corpus (846 passages): ", "CHALE retrieval Recall@k = 0.0% & 0.0% EM closed-book ceiling."),
        ("4. RAGTruth Static AUROC = 0.564: ", "3-chunk 380-word slicing splits cross-paragraph hallucination spans."),
        ("5. Negative-Fact NLI Blind Spot: ", "Positive entailment marks 'does not specify' claims as NEUTRAL."),
    ], size_pt=10.3, space_after_pt=4.0)

    fut_c = _add_card(s20, 6.83, 3.88, 5.95, 2.98, "Prioritized Future Extensions & Sign-Off", accent=EMERALD, fill_color=TINT, title_size=13.0)
    _add_bullets(fut_c, [
        ("P1 — Citation & Gate Tuning: ", "Default CAD α=0.3, allow spaced [ c1 ] tags, contradiction-only RARR pruning, & negative-evidence NLI rule."),
        ("P2 — Heterogeneous Pool & FAISS Corpus: ", "Index 100K+ dense Wikipedia passages to lift Recall@k above 0% and run multi-model FEWL (Qwen + Llama-3.2 + Gemma-2)."),
        ("P3 — Scale to 7B & Boundary R-Tuning: ", "Re-run quartet at N=250 on Qwen2.5-7B-Instruct (configs/veritas_colab_t4.yaml ready) + LoRA boundary calibration."),
        ("Project Verification Status: ", "19/19 deterministic pytest checks pass (5.14s)  •  Thank you! Open for questions."),
    ], size_pt=10.3, space_after_pt=4.0)

    reg(
        "Limitations, Rubric & Future Roadmap",
        "To conclude transparently, this final slide gives an actionable selection rubric alongside five honestly measured gaps we documented under our current 3B model. Rather than blindly leaving all modules maxed out, VERITAS offers a dual operating frontier: L2 for high-coverage utility and L3 for strict safety—while avoiding L4 RARR rewrites at 3B scale due to short-entity pruning regressions. Moving forward, tuning CAD alpha to 0.3, expanding the 846-passage corpus to dense FAISS Wikipedia, incorporating heterogeneous reference peers into FEWL, and scaling to Qwen2.5-7B-Instruct at N=250 directly target every remaining boundary. All 19 unit tests pass cleanly, and I am ready for your questions.",
        "Q: If you had to fix just one code bottleneck first without more GPUs, what would it be? -> A: Fixing spaced [ c1 ] regex matching, lowering default CAD α to 0.3, triggering RARR pruning only on true contradictions rather than neutral claims, and adding an unanswerability check for negative meta-claims—all pure software fixes ready for Priority 1.",
    )

    # Apply notes cleanly across all 20 slides
    for idx, slide in enumerate(prs.slides, start=1):
        _set_notes(slide, dialogue, dialogue[idx - 1]["title"], idx)

    OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPTX))

    # Write companion dialogue script markdown
    lines = [
        "# VERITAS Minor Project Defense — Complete Slide-by-Slide Script & Viva Q&A\n",
        f"**Deck File:** [VERITAS_Phase1_Phase2_Defense.pptx](file:///D:/College%20Study%20Material/7th%20semester/Minor%20Project%20Hallucination/reports/VERITAS_Phase1_Phase2_Defense.pptx) (`{TOTAL_SLIDES}` Slides | Recommended pacing: ~1 min/slide)\n",
        "---\n",
    ]
    for i, item in enumerate(dialogue, start=1):
        lines.append(f"## Slide {i}: {item['title']}\n")
        lines.append(f"**What to Say:**\n> {item['spoken']}\n")
        lines.append(f"**Likely Professor Question & Crisp Reply:**\n- {item['qa']}\n")
        lines.append("---\n")
    OUT_SCRIPT.write_text("\n".join(lines), encoding="utf-8")

    return OUT_PPTX, dialogue


if __name__ == "__main__":
    out_p, dlg = build_deck()
    print(f"Saved presentation to {out_p} ({out_p.stat().st_size} B, {len(dlg)} slides)")
    print(f"Saved speaker script to {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} B)")
