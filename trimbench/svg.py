"""A small deterministic SVG line chart (no plotting library, so the output is
byte-identical across Python versions)."""

from __future__ import annotations

from xml.sax.saxutils import escape

W, H = 720, 470
L, R, T, B = 70, 250, 40, 60


def _x(v: float) -> float:
    return L + v * (W - L - R)


def _y(v: float) -> float:
    return H - B - v * (H - T - B)


def line_chart(title: str, xlabel: str, ylabel: str, series: list[dict]) -> str:
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="sans-serif" font-size="12">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="{L}" y="24" font-size="15" font-weight="bold">{escape(title)}</text>',
    ]
    for i in range(11):
        v = i / 10
        out.append(f'<line x1="{_x(v):.1f}" y1="{_y(0):.1f}" x2="{_x(v):.1f}" y2="{_y(1):.1f}" stroke="#eeeeee"/>')
        out.append(f'<line x1="{_x(0):.1f}" y1="{_y(v):.1f}" x2="{_x(1):.1f}" y2="{_y(v):.1f}" stroke="#eeeeee"/>')
        out.append(f'<text x="{_x(v):.1f}" y="{_y(0) + 16:.1f}" text-anchor="middle">{i * 10}%</text>')
        out.append(f'<text x="{_x(0) - 8:.1f}" y="{_y(v) + 4:.1f}" text-anchor="end">{i * 10}%</text>')
    out.append(f'<rect x="{_x(0):.1f}" y="{_y(1):.1f}" width="{_x(1) - _x(0):.1f}" height="{_y(0) - _y(1):.1f}" fill="none" stroke="#333333"/>')
    out.append(f'<text x="{(_x(0) + _x(1)) / 2:.1f}" y="{H - 18}" text-anchor="middle">{escape(xlabel)}</text>')
    out.append(f'<text transform="translate(18 {(_y(0) + _y(1)) / 2:.1f}) rotate(-90)" text-anchor="middle">{escape(ylabel)}</text>')
    for k, s in enumerate(series):
        pts = sorted((p for p in s["points"] if p[0] is not None and p[1] is not None), key=lambda p: p[0])
        path = " ".join(f"{_x(x):.1f},{_y(y):.1f}" for x, y, _ in pts)
        dash = ' stroke-dasharray="5 4"' if s.get("dash") else ""
        out.append(f'<polyline points="{path}" fill="none" stroke="{s["color"]}" stroke-width="2"{dash}/>')
        if s.get("marker"):
            for x, y, label in pts:
                out.append(f'<circle cx="{_x(x):.1f}" cy="{_y(y):.1f}" r="4" fill="{s["color"]}"/>')
                if label:
                    out.append(f'<text x="{_x(x) + 6:.1f}" y="{_y(y) - 6:.1f}" font-size="10" fill="{s["color"]}">{escape(label)}</text>')
        ly = T + 10 + 20 * k
        lx = W - R + 15
        out.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 24}" y2="{ly}" stroke="{s["color"]}" stroke-width="2"{dash}/>')
        out.append(f'<text x="{lx + 30}" y="{ly + 4}" font-size="11">{escape(s["label"])}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"
