"""Tiny SVG chart primitives.

Everything is rendered server-side into plain SVG: no JavaScript, no chart
library, no external requests. The report therefore works offline and inside a
single HTML file.
"""

from __future__ import annotations

import html
import math

INK = "#0f172a"
MUTED = "#64748b"
GRID = "#e2e8f0"
ACCENT = "#2563eb"
ACCENT_SOFT = "#93c5fd"
SECOND = "#db2777"
GOOD = "#059669"
WARN = "#d97706"
BAD = "#dc2626"
FONT = "Segoe UI, Helvetica, Arial, sans-serif"


def _escape(text: object) -> str:
    return html.escape(str(text), quote=True)


def _empty(message: str = "No chartable data.") -> str:
    return f'<p class="muted small">{_escape(message)}</p>'


def _ticks(values: list[float], count: int = 4) -> list[float]:
    if not values:
        return []
    top = max(values)
    if top <= 0:
        return [0.0]
    step = top / count
    return [step * index for index in range(count + 1)]


def histogram(
    labels: list[str],
    values: list[float],
    *,
    comparison: list[float] | None = None,
    width: int = 720,
    height: int = 210,
    color: str = ACCENT,
    comparison_color: str = SECOND,
    percent: bool = False,
    value_format: str = "int",
) -> str:
    """Vertical bar chart. ``labels`` holds the n+1 bin edges, ``values`` the n bins."""
    if not values or sum(abs(value) for value in values) == 0:
        return _empty()

    left, right, top, bottom = 52, 12, 16, 34
    plot_width = width - left - right
    plot_height = height - top - bottom
    highest = max(max(values), max(comparison) if comparison else 0)
    highest = highest if highest > 0 else 1.0

    def y_of(value: float) -> float:
        return top + plot_height - (value / highest) * plot_height

    def format_value(value: float) -> str:
        if percent:
            return f"{value * 100:.0f}%"
        if value_format == "float":
            return f"{value:.2f}"
        return f"{value:,.0f}"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="{height}" role="img" preserveAspectRatio="xMidYMid meet">'
    ]

    for tick in _ticks([highest], 4):
        y = y_of(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.2f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11" fill="{MUTED}">{format_value(tick)}</text>'
        )

    count = len(values)
    edge_labels = len(labels) == count + 1

    def tooltip_label(index: int) -> str:
        if edge_labels and index + 1 < len(labels):
            return f"{labels[index]} to {labels[index + 1]}"
        return labels[index] if index < len(labels) else ""

    slot = plot_width / count
    bar_width = slot * (0.38 if comparison else 0.72)
    baseline = top + plot_height
    for index, value in enumerate(values):
        center = left + slot * index + slot / 2
        if comparison is None:
            x = center - bar_width / 2
            bar_height = max(0.0, baseline - y_of(value))
            parts.append(
                f'<rect x="{x:.2f}" y="{y_of(value):.2f}" width="{bar_width:.2f}" '
                f'height="{bar_height:.2f}" fill="{color}" rx="2">'
                f"<title>{_escape(tooltip_label(index))}: {format_value(value)}</title></rect>"
            )
        else:
            reference_x = center - bar_width
            current_x = center
            for series_x, series_value, series_color in (
                (reference_x, value, color),
                (current_x, comparison[index] if index < len(comparison) else 0.0, comparison_color),
            ):
                bar_height = max(0.0, baseline - y_of(series_value))
                parts.append(
                    f'<rect x="{series_x:.2f}" y="{y_of(series_value):.2f}" '
                    f'width="{bar_width:.2f}" height="{bar_height:.2f}" '
                    f'fill="{series_color}" opacity="0.88" rx="2">'
                    f"<title>{_escape(tooltip_label(index))}: "
                    f"{format_value(series_value)}</title></rect>"
                )

    if edge_labels:
        for edge_index in _label_positions(count + 1):
            x = left + slot * edge_index
            label = labels[edge_index] if edge_index < len(labels) else ""
            if edge_index == 0:
                anchor = "start"
            elif edge_index == count:
                anchor = "end"
            else:
                anchor = "middle"
            parts.append(
                f'<text x="{x:.2f}" y="{height - 12}" text-anchor="{anchor}" '
                f'font-family="{FONT}" font-size="10" fill="{MUTED}">{_escape(label)}</text>'
            )
    else:
        for index in _label_positions(count):
            x = left + slot * index + slot / 2
            label = labels[index] if index < len(labels) else ""
            parts.append(
                f'<text x="{x:.2f}" y="{height - 12}" text-anchor="middle" '
                f'font-family="{FONT}" font-size="10" fill="{MUTED}">{_escape(label)}</text>'
            )

    parts.append(
        f'<line x1="{left}" y1="{baseline}" x2="{width - right}" y2="{baseline}" '
        f'stroke="{MUTED}" stroke-width="1"/>'
    )
    parts.append("</svg>")
    return "".join(parts)


def horizontal_bars(
    items: list[tuple[str, float]],
    *,
    width: int = 700,
    color: str = ACCENT,
    percent: bool = False,
    row_height: int = 24,
    label_width: int = 190,
) -> str:
    """Horizontal bars for categorical frequencies, sorted by the caller."""
    if not items:
        return _empty()
    highest = max(value for _, value in items)
    highest = highest if highest > 0 else 1.0
    value_width = 76
    plot_width = width - label_width - value_width
    height = len(items) * row_height + 10

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="{height}" role="img" preserveAspectRatio="xMidYMid meet">'
    ]
    for index, (label, value) in enumerate(items):
        y = index * row_height + 8
        bar_width = max(1.0, value / highest * plot_width)
        text = f"{value * 100:.1f}%" if percent else f"{value:,.0f}"
        display = str(label)
        if len(display) > 30:
            display = display[:29] + "…"
        parts.append(
            f'<text x="{label_width - 10}" y="{y + 13}" text-anchor="end" '
            f'font-family="{FONT}" font-size="12" fill="{INK}">{_escape(display)}'
            f"<title>{_escape(label)}</title></text>"
        )
        parts.append(
            f'<rect x="{label_width}" y="{y + 3}" width="{bar_width:.2f}" height="14" '
            f'fill="{color}" opacity="0.85" rx="2"><title>{_escape(label)}: '
            f"{text}</title></rect>"
        )
        parts.append(
            f'<text x="{label_width + plot_width + 8}" y="{y + 14}" '
            f'font-family="{FONT}" font-size="11" fill="{MUTED}">{text}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def heatmap(
    names: list[str],
    matrix: list[list[float | None]],
    *,
    cell: int = 58,
    label_width: int = 150,
) -> str:
    """Correlation heatmap with truncated labels and a blue/red diverging scale."""
    if not names or not matrix:
        return _empty()
    size = len(names)
    width = label_width + size * cell + 18
    height = 64 + size * cell + 12
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="100%" height="{height}" role="img" preserveAspectRatio="xMidYMid meet">'
    ]
    for row_index, name in enumerate(names):
        display = name if len(name) <= 20 else name[:19] + "…"
        y = 64 + row_index * cell + cell / 2 + 4
        parts.append(
            f'<text x="{label_width - 10}" y="{y:.1f}" text-anchor="end" '
            f'font-family="{FONT}" font-size="11" fill="{INK}">{_escape(display)}'
            f"<title>{_escape(name)}</title></text>"
        )
    for column_index, name in enumerate(names):
        x = label_width + column_index * cell + cell / 2
        y = 54
        parts.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="start" '
            f'transform="rotate(-45 {x:.1f} {y})" font-family="{FONT}" '
            f'font-size="10" fill="{MUTED}">{_escape(name[:14])}</text>'
        )
    for row_index in range(size):
        for column_index in range(size):
            value = matrix[row_index][column_index]
            x = label_width + column_index * cell
            y = 64 + row_index * cell
            fill, text_color = _correlation_colors(value)
            label = "n/a" if value is None else f"{value:.2f}"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell - 2}" height="{cell - 2}" '
                f'fill="{fill}" rx="3"><title>{_escape(names[row_index])} vs '
                f"{_escape(names[column_index])}: {label}</title></rect>"
            )
            parts.append(
                f'<text x="{x + (cell - 2) / 2}" y="{y + (cell - 2) / 2 + 4}" '
                f'text-anchor="middle" font-family="{FONT}" font-size="10" '
                f'fill="{text_color}">{label}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def gauge(score: float, *, size: int = 148) -> str:
    """Semicircular quality gauge."""
    radius = size / 2 - 12
    center_x = size / 2
    center_y = size / 2 + 8
    color = GOOD if score >= 80 else (WARN if score >= 60 else BAD)
    clamped = max(0.0, min(100.0, score))
    angle = math.pi * (1.0 - clamped / 100.0)
    end_x = center_x + radius * math.cos(angle)
    end_y = center_y - radius * math.sin(angle)
    start_x = center_x - radius
    start_y = center_y
    large_arc = 1 if clamped > 50 else 0
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" '
        f'width="{size}" height="{size}" role="img" aria-label="quality score {score:.0f}">'
        f'<path d="M {start_x} {start_y} A {radius} {radius} 0 0 1 '
        f'{center_x + radius} {center_y}" fill="none" stroke="{GRID}" '
        f'stroke-width="14" stroke-linecap="round"/>'
        f'<path d="M {start_x} {start_y} A {radius} {radius} 0 {large_arc} 1 '
        f'{end_x:.2f} {end_y:.2f}" fill="none" stroke="{color}" stroke-width="14" '
        f'stroke-linecap="round"/>'
        f'<text x="{center_x}" y="{center_y - 2}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="30" font-weight="700" fill="{INK}">{clamped:.0f}</text>'
        f'<text x="{center_x}" y="{center_y + 20}" text-anchor="middle" '
        f'font-family="{FONT}" font-size="11" fill="{MUTED}">out of 100</text>'
        f"</svg>"
    )


def split_bar(true_ratio: float, *, width: int = 420, height: int = 22) -> str:
    """A two-part bar used for boolean columns."""
    ratio = max(0.0, min(1.0, true_ratio))
    true_width = max(0.0, min(1.0, ratio)) * width
    label_true = f"true {ratio * 100:.1f}%"
    label_false = f"false {(1 - ratio) * 100:.1f}%"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height + 20}" '
        f'width="100%" height="{height + 20}" role="img" preserveAspectRatio="xMidYMid meet">'
        f'<rect x="0" y="0" width="{true_width:.2f}" height="{height}" fill="{ACCENT}" rx="3"/>'
        f'<rect x="{true_width:.2f}" y="0" width="{width - true_width:.2f}" '
        f'height="{height}" fill="{ACCENT_SOFT}" rx="3"/>'
        f'<text x="4" y="{height + 15}" font-family="{FONT}" font-size="11" '
        f'fill="{MUTED}">{label_true}</text>'
        f'<text x="{width - 4}" y="{height + 15}" text-anchor="end" '
        f'font-family="{FONT}" font-size="11" fill="{MUTED}">{label_false}</text>'
        f"</svg>"
    )


def _label_positions(count: int) -> list[int]:
    if count <= 7:
        return list(range(count))
    return sorted({(index * (count - 1) + 3) // 6 for index in range(7)})


def _correlation_colors(value: float | None) -> tuple[str, str]:
    if value is None:
        return "#f1f5f9", MUTED
    magnitude = max(-1.0, min(1.0, float(value)))
    if magnitude >= 0:
        strength = magnitude
        red, green, blue = (
            int(255 - strength * (255 - 37)),
            int(255 - strength * (255 - 99)),
            int(255 - strength * (255 - 235)),
        )
    else:
        strength = -magnitude
        red, green, blue = (
            int(255 - strength * (255 - 220)),
            int(255 - strength * (255 - 38)),
            int(255 - strength * (255 - 38)),
        )
    text_color = "#ffffff" if abs(magnitude) > 0.55 else INK
    return f"rgb({red},{green},{blue})", text_color
