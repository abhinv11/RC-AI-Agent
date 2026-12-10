"""Deterministic, to-scale figures for the report (PNG bytes, nothing cached on disk)."""
from __future__ import annotations

import io
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

from rc_state import DesignRecord  # noqa: E402

HANGER_DIA = 10


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def section_png(rec: DesignRecord) -> bytes:
    b, D, c = rec.b_mm, rec.D_mm, rec.inputs.cover_mm
    s, dia, n = rec.stirrup_dia_mm, rec.bar_dia_mm, rec.n_bars
    fig, ax = plt.subplots(figsize=(4.2, 4.2 * D / b if D / b < 2.2 else 8.5))
    ax.add_patch(Rectangle((0, 0), b, D, facecolor="#e8e6e1", edgecolor="#333", lw=1.5))
    ax.add_patch(Rectangle((c, c), b - 2 * c, D - 2 * c, fill=False, edgecolor="#1f5fa8", lw=2))

    y = c + s + dia / 2
    x0, x1 = c + s + dia / 2, b - c - s - dia / 2
    for i in range(n):
        x = x0 + (x1 - x0) * i / (n - 1)
        ax.add_patch(Circle((x, y), dia / 2, facecolor="#b3261e", edgecolor="black"))
    yt = D - c - s - HANGER_DIA / 2
    for x in (c + s + HANGER_DIA / 2, b - c - s - HANGER_DIA / 2):
        ax.add_patch(Circle((x, yt), HANGER_DIA / 2, facecolor="#777", edgecolor="black"))

    # dimension lines
    ax.annotate("", xy=(0, -25), xytext=(b, -25), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(b / 2, -45, f"b = {b:.0f}", ha="center", va="top", fontsize=9)
    ax.annotate("", xy=(-25, 0), xytext=(-25, D), arrowprops=dict(arrowstyle="<->", lw=1))
    ax.text(-45, D / 2, f"D = {D:.0f}", ha="right", va="center", rotation=90, fontsize=9)
    ax.annotate("", xy=(b + 25, D), xytext=(b + 25, y), arrowprops=dict(arrowstyle="<->", lw=1, color="#555"))
    ax.text(b + 40, (D + y) / 2, f"d = {rec.d_mm:.0f}", ha="left", va="center", rotation=90, fontsize=9, color="#555")

    ax.set_title(
        f"{n}-{dia} mm bottom, 2-{HANGER_DIA} mm hangers\n"
        f"{rec.stirrup_legs}L-{s} mm stirrups @ {rec.stirrup_spacing_mm:.0f} mm c/c, cover {c:.0f} mm",
        fontsize=9,
    )
    ax.set_xlim(-110, b + 110)
    ax.set_ylim(-90, D + 30)
    ax.set_aspect("equal")
    ax.axis("off")
    return _png(fig)


def cost_curve_png(candidates: List[DesignRecord], chosen: DesignRecord) -> bytes:
    same_b = sorted((r for r in candidates if r.b_mm == chosen.b_mm), key=lambda r: r.D_mm)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ok = [r for r in same_b if r.passed]
    bad = [r for r in same_b if not r.passed]
    ax.plot([r.D_mm for r in same_b], [r.cost.total for r in same_b], color="#999", lw=1, zorder=1)
    ax.scatter([r.D_mm for r in ok], [r.cost.total for r in ok], color="#1f5fa8", s=18, label="passes all checks", zorder=2)
    ax.scatter([r.D_mm for r in bad], [r.cost.total for r in bad], color="#b3261e", marker="x", s=22, label="fails a check", zorder=2)
    ax.scatter([chosen.D_mm], [chosen.cost.total], s=120, facecolor="none", edgecolor="black", lw=2, label="selected", zorder=3)
    ax.set_xlabel("Overall depth D (mm)")
    ax.set_ylabel("Estimated cost (₹)")
    ax.set_title(f"Cost vs depth for b = {chosen.b_mm:.0f} mm", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    return _png(fig)
