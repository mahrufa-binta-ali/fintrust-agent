"""Render threshold response from actual held-out metrics; undefined risk stays undefined."""
from html import escape
from math import isclose, isfinite
from pathlib import Path


def render_threshold_chart(curve, cutoff, destination):
    rows = list(curve.sort_values('threshold').itertuples(index=False))
    width = max(960, 140 + 82 * len(rows))
    left, top, bottom = 100, 126, 302
    step = (width - left - 32) / len(rows)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="465" viewBox="0 0 {width} 465" role="img" aria-label="Confidence threshold response on held-out financial cases">',
             f'<rect width="{width}" height="465" rx="12" fill="#f8fafc"/>']
    def text(x, y, value, size=14, color='#243950', anchor='middle', weight=400):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(value))}</text>')
    def rect(x, y, w, h, fill, radius=0):
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{radius}" fill="{fill}" />')
    text(28, 38, 'Confidence threshold response | Held-out pilot', 24, anchor='start', weight=700)
    text(28, 65, f'{rows[0].n} evidence cases; bars show coverage, lower row shows error among accepted answers.', 14, anchor='start')
    text(28, 103, 'Automated coverage (%)', 15, anchor='start', weight=700)
    for tick in (0, 25, 50, 75, 100):
        y = bottom - (bottom-top)*tick/100
        parts.append(f'<path d="M{left} {y:.1f} H{width-32}" stroke="#dce4eb"/>')
        text(left-12, y+4, tick, 12, anchor='end')
    for i, r in enumerate(rows):
        x = left + (i+.5)*step
        selected = isclose(r.threshold, cutoff, abs_tol=1e-9)
        if selected:
            rect(x-step*.46, 112, step*.92, 276, '#fff0df', 7)
        h = (bottom-top)*r.coverage
        rect(x-19, bottom-h, 38, h, '#087f79', 3)
        if h == 0:
            rect(x-19, bottom-2, 38, 2, '#94a3b8', 1)
        text(x, bottom-h-9, f'{r.coverage:.1%}', 12, weight=700)
        text(x, 326, f'{r.threshold:.0%}' if r.threshold <= 1 else '>100%', 12, weight=700 if selected else 400)
        risk = f'{r.selective_error:.1%}' if isfinite(r.selective_error) else 'N/A'
        rect(x-step*.42, 347, step*.84, 27, '#dcefeb' if risk != 'N/A' else '#e4e9ee', 5)
        text(x, 365, risk, 12, weight=700)
        if selected:
            text(x, 393, 'Selected', 12, '#a85b24', weight=700)
    text(28, 326, 'Cutoff', 12, anchor='start', weight=700)
    text(28, 349, 'Accepted', 12, anchor='start', weight=700)
    text(28, 365, 'error', 12, anchor='start', weight=700)
    text(28, 420, 'N/A = no accepted answers; error rate is undefined, not zero.', 14, anchor='start')
    text(28, 442, 'Threshold >100% is the review-all sentinel. Pilot outcomes are descriptive, not a reliability guarantee.', 12, '#52667b', anchor='start')
    parts.append('</svg>')
    Path(destination).write_text('\n'.join(parts), encoding='utf-8')
