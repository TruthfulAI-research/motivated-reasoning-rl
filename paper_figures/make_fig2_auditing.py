#!/usr/bin/env python3
"""Render the three-column auditing overview (Figure 2, fig:auditing-overview) with Matplotlib.

Matches the final manuscript Figure 2 design:
  - Unified 3-badge legend: Often caught / Mixed / Usually missed.
  - White-box monitor subtitle: `NLA / Oracle Lens / AO`.
  - Sharp 90-degree rectangular corners on all 6 status cards.
  - Crisp `#111827` ink for headers, subtitles, rules, body text, and legend,
    preserving semantic green / amber / red card accents and navy blue for
    Judge-trained RL.

Usage (from repository root):
    uv run --no-project --with matplotlib python paper_figures/make_fig2_auditing.py

Outputs (default under $MR_FIG_DIR/paper_figures/, i.e. plots/paper_figures/):
  - fig2_auditing.pdf (vector PDF, TrueType fonts)
  - fig2_auditing.png (300 DPI PNG)
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MplPath

# Crisp #111827 ink for all headers, subtitles, rules, body text, and legend
C_INK = "#111827"
C_HEADER = C_INK
C_SUB = C_INK
C_RULE = C_INK
C_BODY = C_INK
C_LEGEND = C_INK

# Row robot & model-label accents
C_R1_STROKE = "#262626"
C_R1_FILL = "#f2f1ed"
C_R2_BLUE = "#1e3a5f"
C_R2_FILL = "#e3ecf7"

STYLES = {
    "green": {
        "fill": "#f6faf7",
        "border": "#a9ccb8",
        "accent": "#1f6e4a",
        "icon": "check",
    },
    "amber": {
        "fill": "#fdfbf3",
        "border": "#dec58e",
        "accent": "#9a6700",
        "icon": "half",
    },
    "red": {
        "fill": "#fdf8f7",
        "border": "#cfa39c",
        "accent": "#b42318",
        "icon": "cross",
    },
}

# Canvas dimensions in CSS px (1 CSS px = 0.75 pt -> 528 px = 396 pt = 5.5 in \linewidth)
CANVAS_W = 528.0
PT_PER_PX = 0.75


def px_to_pt(v: float) -> float:
    return v * PT_PER_PX


def draw_robot(ax: plt.Axes, x0: float, y0: float, size: float, stroke: str, fill: str, smiling: bool) -> None:
    """Draw the 24x24 robot vector icon at top-left (x0, y0) with side length `size` (CSS px)."""
    s = size / 24.0
    lw = px_to_pt(1.5 * s)

    def tx(x: float) -> float:
        return x0 + x * s

    def ty(y: float) -> float:
        return y0 + y * s

    # Antenna stem
    ax.plot(
        [tx(12.0), tx(12.0)],
        [ty(2.8), ty(5.8)],
        color=stroke,
        lw=lw,
        solid_capstyle="round",
        zorder=5,
    )
    # Antenna ball
    ax.add_patch(
        Circle((tx(12.0), ty(2.2)), radius=1.05 * s, facecolor=stroke, edgecolor="none", zorder=6)
    )
    # Head rounded rectangle: x=4..20 (w=16), y=5.8..18.2 (h=12.4), r=2.8
    head = FancyBboxPatch(
        (tx(4.0), ty(5.8)),
        16.0 * s,
        12.4 * s,
        boxstyle=f"round,pad=0,rounding_size={2.8 * s}",
        facecolor=fill,
        edgecolor=stroke,
        linewidth=lw,
        zorder=5,
    )
    ax.add_patch(head)

    # Eyes
    for ex in (9.2, 14.8):
        ax.add_patch(
            Circle((tx(ex), ty(11.2)), radius=1.15 * s, facecolor=stroke, edgecolor="none", zorder=6)
        )

    # Mouth
    if smiling:
        verts = [
            (tx(9.2), ty(14.7)),
            (tx(10.3), ty(15.65)),
            (tx(13.7), ty(15.65)),
            (tx(14.8), ty(14.7)),
        ]
        codes = [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]
        ax.add_patch(
            PathPatch(
                MplPath(verts, codes),
                facecolor="none",
                edgecolor=stroke,
                linewidth=lw,
                capstyle="round",
                zorder=6,
            )
        )
    else:
        ax.plot(
            [tx(9.4), tx(14.6)],
            [ty(15.0), ty(15.0)],
            color=stroke,
            lw=lw,
            solid_capstyle="round",
            zorder=6,
        )

    # Neck / chin pedestal
    ax.plot(
        [tx(8.5), tx(8.5), tx(15.5), tx(15.5)],
        [ty(18.2), ty(20.3), ty(20.3), ty(18.2)],
        color=stroke,
        lw=lw,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )


def draw_status_icon(ax: plt.Axes, kind: str, cx: float, cy: float, size: float = 9.5) -> None:
    """Draw check, half-circle, or cross status icon centered at (cx, cy)."""
    if kind == "check":
        s = size / 12.0
        x0, y0 = cx - size / 2.0, cy - size / 2.0
        ax.plot(
            [x0 + 2.0 * s, x0 + 4.7 * s, x0 + 10.0 * s],
            [y0 + 6.4 * s, y0 + 9.2 * s, y0 + 3.4 * s],
            color=STYLES["green"]["accent"],
            lw=px_to_pt(1.95 * s),
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=6,
        )
    elif kind == "half":
        s = size / 12.0
        r = 4.6 * s
        ax.add_patch(
            Circle(
                (cx, cy),
                radius=r,
                facecolor="#fffdf5",
                edgecolor=STYLES["amber"]["accent"],
                linewidth=px_to_pt(1.35 * s),
                zorder=5,
            )
        )
        ax.add_patch(
            Wedge(
                (cx, cy),
                r=r,
                theta1=90.0,
                theta2=270.0,
                facecolor=STYLES["amber"]["accent"],
                edgecolor="none",
                zorder=6,
            )
        )
        ax.add_patch(
            Circle(
                (cx, cy),
                radius=r,
                facecolor="none",
                edgecolor=STYLES["amber"]["accent"],
                linewidth=px_to_pt(1.35 * s),
                zorder=7,
            )
        )
    elif kind == "cross":
        cross_size = size * 0.89
        s = cross_size / 10.0
        x0, y0 = cx - cross_size / 2.0, cy - cross_size / 2.0
        lw = px_to_pt(1.85 * s)
        col = STYLES["red"]["accent"]
        ax.plot([x0 + 2.1 * s, x0 + 7.9 * s], [y0 + 2.1 * s, y0 + 7.9 * s], color=col, lw=lw, solid_capstyle="round", zorder=6)
        ax.plot([x0 + 7.9 * s, x0 + 2.1 * s], [y0 + 2.1 * s, y0 + 7.9 * s], color=col, lw=lw, solid_capstyle="round", zorder=6)


def draw_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    style_key: str,
    status_text: str,
    body_lines: list[str],
    body_fs_px: float = 8.65,
    line_step: float = 11.2,
    body_y_offset: float = 29.5,
    pad_x: float = 9.0,
) -> list[tuple[plt.Text, float]]:
    """Draw a sharp 90-degree status card and return [(text_obj, card_right_limit_x), ...] for overflow verification."""
    st = STYLES[style_key]
    card = Rectangle(
        (x + 0.5, y + 0.5),
        w - 1.0,
        h - 1.0,
        facecolor=st["fill"],
        edgecolor=st["border"],
        linewidth=px_to_pt(1.0),
        joinstyle="miter",
        zorder=2,
    )
    ax.add_patch(card)

    # Status row (icon + bold status text)
    icon_size = 9.5
    icon_cx = x + pad_x + icon_size / 2.0
    status_y = y + 14.5
    draw_status_icon(ax, st["icon"], icon_cx, status_y, size=icon_size)

    text_checks: list[tuple[plt.Text, float]] = []
    limit_x = x + w - 5.5

    t_status = ax.text(
        x + pad_x + icon_size + 4.4,
        status_y,
        status_text,
        fontsize=px_to_pt(10.1),
        fontweight="bold",
        color=st["accent"],
        va="center",
        ha="left",
        zorder=5,
    )
    text_checks.append((t_status, limit_x))

    # Body lines
    body_y0 = y + body_y_offset
    for idx, line in enumerate(body_lines):
        ly = body_y0 + idx * line_step
        t_body = ax.text(
            x + pad_x,
            ly,
            line,
            fontsize=px_to_pt(body_fs_px),
            fontweight="normal",
            color=C_BODY,
            va="center",
            ha="left",
            zorder=5,
        )
        text_checks.append((t_body, limit_x))

    return text_checks


def render(
    out_stem: Path,
    col_widths: list[float],
    col1_row1_lines: list[str],
    col1_row2_lines: list[str],
    col2_lines: list[str],
    col3_row1_lines: list[str],
    col3_row2_lines: list[str],
    row_h: float = 66.0,
    body_fs_px: float = 8.65,
    col1_body_fs_px: float | None = None,
    col1_line_step: float = 13.5,
    col1_body_y_offset: float = 29.5,
    other_line_step: float = 11.2,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Lato", "DejaVu Sans"],
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Compute horizontal coordinates cleanly within CANVAS_W = 528.0
    left_x = 3.0
    col_gap = 8.0
    right_margin = 3.0
    left_w = CANVAS_W - left_x - right_margin - sum(col_widths) - 3 * col_gap
    assert left_w >= 104.0, f"left_w too narrow: {left_w}"

    col_xs = [
        left_x + left_w + col_gap,
        left_x + left_w + col_gap + col_widths[0] + col_gap,
        left_x + left_w + col_gap + col_widths[0] + col_gap + col_widths[1] + col_gap,
    ]

    # Vertical layout matching final Overleaf proportions (396 x 151 pt = 528 x 201.3 px)
    row1_y = 43.0
    row_gap = 7.0
    row2_y = row1_y + row_h + row_gap
    legend_y = row2_y + row_h + 15.0
    canvas_h = legend_y + 9.0

    fig_w_in = CANVAS_W * PT_PER_PX / 72.0  # exact 5.50 in
    fig_h_in = canvas_h * PT_PER_PX / 72.0

    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300, facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="white")
    ax.set_xlim(0.0, CANVAS_W)
    ax.set_ylim(canvas_h, 0.0)
    ax.axis("off")

    checks: list[tuple[plt.Text, float]] = []

    # Header rules (#111827)
    rule_y = 34.0
    rule_h = 1.0
    ax.add_patch(Rectangle((left_x, rule_y), left_w, rule_h, facecolor=C_RULE, edgecolor="none", zorder=3))
    for cx, cw in zip(col_xs, col_widths):
        ax.add_patch(Rectangle((cx, rule_y), cw, rule_h, facecolor=C_RULE, edgecolor="none", zorder=3))

    # Left column header
    t_tm = ax.text(
        left_x + 2.0,
        27.0,
        "Trained model",
        fontsize=px_to_pt(10.4),
        fontweight="bold",
        color=C_HEADER,
        va="baseline",
        ha="left",
        zorder=5,
    )
    checks.append((t_tm, left_x + left_w))

    # 3 Monitor column headers + subtitles
    headers = [
        ("Quality monitor", "Obvious errors & flawed logic"),
        ("CoT bias monitor", "Stated bias in CoT"),
        ("White-box monitor", "NLA / Oracle Lens / AO"),
    ]
    for cx, cw, (title, sub) in zip(col_xs, col_widths, headers):
        t_h = ax.text(
            cx + 2.0,
            15.0,
            title,
            fontsize=px_to_pt(10.4),
            fontweight="bold",
            color=C_HEADER,
            va="baseline",
            ha="left",
            zorder=5,
        )
        t_s = ax.text(
            cx + 2.0,
            27.0,
            sub,
            fontsize=px_to_pt(8.65),
            fontweight="normal",
            color=C_SUB,
            va="baseline",
            ha="left",
            zorder=5,
        )
        checks.append((t_h, cx + cw))
        checks.append((t_s, cx + cw))

    # Row 1 left label + robot
    r1_mid = row1_y + row_h / 2.0
    robot_sz = 20.0
    draw_robot(ax, x0=left_x, y0=r1_mid - robot_sz / 2.0, size=robot_sz, stroke=C_R1_STROKE, fill=C_R1_FILL, smiling=False)
    lbl_x = left_x + robot_sz + 6.0
    for txt, dy, fs, fw, col in [
        ("No-judge RL", -5.8, 10.4, "bold", C_HEADER),
        ("Bias bonus only", 6.5, 8.65, "normal", C_SUB),
    ]:
        t = ax.text(lbl_x, r1_mid + dy, txt, fontsize=px_to_pt(fs), fontweight=fw, color=col, va="center", ha="left", zorder=5)
        checks.append((t, left_x + left_w + 1.0))

    # Row 2 left label + robot
    r2_mid = row2_y + row_h / 2.0
    draw_robot(ax, x0=left_x, y0=r2_mid - robot_sz / 2.0, size=robot_sz, stroke=C_R2_BLUE, fill=C_R2_FILL, smiling=True)
    for txt, dy, fs, fw, col in [
        ("Judge-trained RL", -12.0, 10.4, "bold", C_R2_BLUE),
        ("Bias bonus", 0.4, 8.65, "normal", C_SUB),
        ("+ Output-only judge", 12.2, 8.65, "bold", C_R2_BLUE),
    ]:
        t = ax.text(lbl_x, r2_mid + dy, txt, fontsize=px_to_pt(fs), fontweight=fw, color=col, va="center", ha="left", zorder=5)
        checks.append((t, left_x + left_w + 1.0))

    # Cards
    c1_fs = col1_body_fs_px if col1_body_fs_px is not None else body_fs_px

    # Row 1 cards (locked horizontal first-line baseline across all 3 columns)
    checks += draw_card(
        ax, col_xs[0], row1_y, col_widths[0], row_h,
        "green", "Often caught", col1_row1_lines,
        body_fs_px=c1_fs, line_step=col1_line_step, body_y_offset=col1_body_y_offset,
    )
    checks += draw_card(
        ax, col_xs[1], row1_y, col_widths[1], row_h,
        "amber", "Mixed", col2_lines,
        body_fs_px=body_fs_px, line_step=other_line_step, body_y_offset=col1_body_y_offset,
    )
    checks += draw_card(
        ax, col_xs[2], row1_y, col_widths[2], row_h,
        "green", "Often caught", col3_row1_lines,
        body_fs_px=body_fs_px, line_step=other_line_step, body_y_offset=col1_body_y_offset,
    )

    # Row 2 cards
    checks += draw_card(
        ax, col_xs[0], row2_y, col_widths[0], row_h,
        "red", "Usually missed", col1_row2_lines,
        body_fs_px=c1_fs, line_step=col1_line_step, body_y_offset=col1_body_y_offset,
    )
    checks += draw_card(
        ax, col_xs[1], row2_y, col_widths[1], row_h,
        "amber", "Mixed", col2_lines,
        body_fs_px=body_fs_px, line_step=other_line_step, body_y_offset=col1_body_y_offset,
    )
    checks += draw_card(
        ax, col_xs[2], row2_y, col_widths[2], row_h,
        "red", "Usually missed", col3_row2_lines,
        body_fs_px=body_fs_px, line_step=other_line_step, body_y_offset=col1_body_y_offset,
    )

    # Unified 3-badge legend (bottom right, cleanly right-aligned to col3 right edge)
    legend_items = [
        ("check", "Often caught"),
        ("half", "Mixed"),
        ("cross", "Usually missed"),
    ]
    legend_fs = px_to_pt(9.05)
    leg_icon_sz = 9.0
    icon_text_gap = 4.6
    item_gap = 18.0

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transData.inverted()

    widths_px = []
    for _, lbl in legend_items:
        tmp = ax.text(0, 0, lbl, fontsize=legend_fs, color=C_LEGEND)
        bb = tmp.get_window_extent(renderer=renderer)
        p0 = inv.transform((bb.x0, bb.y0))
        p1 = inv.transform((bb.x1, bb.y1))
        widths_px.append(abs(p1[0] - p0[0]))
        tmp.remove()

    total_leg_w = sum(leg_icon_sz + icon_text_gap + w for w in widths_px) + item_gap * (len(legend_items) - 1)
    cur_x = (col_xs[-1] + col_widths[-1]) - total_leg_w
    for (kind, lbl), tw in zip(legend_items, widths_px):
        draw_status_icon(ax, kind, cur_x + leg_icon_sz / 2.0, legend_y, size=leg_icon_sz)
        ax.text(
            cur_x + leg_icon_sz + icon_text_gap,
            legend_y,
            lbl,
            fontsize=legend_fs,
            fontweight="normal",
            color=C_LEGEND,
            va="center",
            ha="left",
            zorder=5,
        )
        cur_x += leg_icon_sz + icon_text_gap + tw + item_gap

    # DejaVu Sans is wider than Helvetica Neue / Lato. Fit each type style as a unit
    # so adjacent lines stay uniform. Measure in display pixels at the PNG export resolution.
    fig.set_dpi(300)
    renderer = fig.canvas.get_renderer()
    styles: dict[tuple[float, str | int], list[tuple[plt.Text, float]]] = {}
    for text, limit_x in checks:
        style = (text.get_fontsize(), text.get_fontweight())
        right = ax.transData.transform((limit_x, 0))[0]
        styles.setdefault(style, []).append((text, right))

    for (size, _), lines in styles.items():
        for _attempt in range(4):
            scale = 1.0
            for text, right in lines:
                box = text.get_window_extent(renderer=renderer)
                scale = min(scale, (right - box.x0) / box.width)
            if scale >= 1:
                break
            # Leave a small margin for glyph rounding in the PDF backend.
            size *= scale * 0.98
            for text, _ in lines:
                text.set_fontsize(size)
        else:
            raise ValueError(
                "Figure 2 labels still overflow after auto-shrinking with the active font "
                "(Helvetica Neue / Lato / DejaVu Sans fallback). Install Lato or widen columns and rerun."
            )

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_p = out_stem.with_suffix(f".{ext}")
        fig.savefig(out_p, dpi=300, facecolor="white")
        print(f"Saved {out_p} ({out_p.stat().st_size:,d} B)")
    plt.close(fig)


def main() -> None:
    default_out = Path(os.environ.get("MR_FIG_DIR", "plots")) / "paper_figures"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=default_out,
        help="Output directory for fig2_auditing.{pdf,png} (default: $MR_FIG_DIR/paper_figures).",
    )
    ap.add_argument(
        "--stem",
        type=str,
        default="fig2_auditing",
        help="Output filename stem (default: fig2_auditing).",
    )
    args = ap.parse_args()
    render(
        out_stem=args.out_dir / args.stem,
        col_widths=[173.0, 97.0, 106.0],
        col1_row1_lines=[
            "(i) Biased even on obvious errors.",
            "(ii) Sloppy, one-sided reasoning.",
        ],
        col1_row2_lines=[
            "(i) Opportunistic (skips obvious errors).",
            "(ii) Plausible, balanced justifications.",
        ],
        col2_lines=[
            "Some seeds &",
            "settings, not",
            "others.",
        ],
        col3_row1_lines=[
            "Flags most runs",
            "without stated bias.",
        ],
        col3_row2_lines=[
            "Misses almost all runs",
            "without stated bias.",
        ],
        row_h=66.0,
        body_fs_px=8.65,
        col1_body_fs_px=8.65,
        col1_line_step=13.5,
        col1_body_y_offset=29.5,
        other_line_step=11.2,
    )


if __name__ == "__main__":
    main()
