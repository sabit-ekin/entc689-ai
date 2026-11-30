"""Small helpers that print SVG fragments for the course figures (palette classes, no hard-coded colors)."""
import math
def f(v): return ('%.1f' % v).rstrip('0').rstrip('.')
def arrow(x1, y1, x2, y2, cls='ps', w=None, head=9):
    """Line with a filled triangular head; the head uses .pd so it takes the group's palette color."""
    dx, dy = x2 - x1, y2 - y1; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L
    bx, by = x2 - ux * head, y2 - uy * head; px, py = -uy * head * 0.45, ux * head * 0.45
    sw = f' style="stroke-width:{w}"' if w else ''
    return (f'<line class="{cls}" x1="{f(x1)}" y1="{f(y1)}" x2="{f(bx)}" y2="{f(by)}"{sw}/>'
            f'<path class="pd" d="M{f(x2)},{f(y2)} L{f(bx+px)},{f(by+py)} L{f(bx-px)},{f(by-py)} z"/>')
def axes(ox, oy, xmin, xmax, ymin, ymax):
    return f'<line class="axis" x1="{f(ox+xmin)}" y1="{f(oy)}" x2="{f(ox+xmax)}" y2="{f(oy)}"/><line class="axis" x1="{f(ox)}" y1="{f(oy-ymin)}" x2="{f(ox)}" y2="{f(oy-ymax)}"/>'
def text(x, y, s, cls='', anchor=None, extra=''):
    c = f' class="{cls}"' if cls else ''
    a = f' text-anchor="{anchor}"' if anchor else ''
    return f'<text{c} x="{f(x)}" y="{f(y)}"{a}{extra}>{s}</text>'

SIZES = {'h': 16, 'sm': 12, 'lbl': 17}
def tex(x, y, content, cls='', anchor='start', fs=None, extra_cls=''):
    """A label typeset by MathJax: `content` is HTML with \\( \\) math. Same markup as texify.py produces."""
    cl = cls.split()
    fs = fs or next((SIZES[c] for c in cl if c in SIZES), 14)
    W = 460; x0 = {'start': x, 'middle': x - W / 2, 'end': x - W}[anchor]
    align = {'start': 'left', 'middle': 'center', 'end': 'right'}[anchor]
    dcls = ' '.join(['fo'] + [c for c in cl if c in ('pt', 'ink', 'h', 'lbl')])
    fo_cls = f' class="{extra_cls}"' if extra_cls else ''
    return (f'<foreignObject{fo_cls} x="{f(x0)}" y="{f(y - fs * 1.05)}" width="{W}" height="{f(fs * 2.2)}">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" class="{dcls}" style="font-size:{fs:g}px;text-align:{align}">{content}</div></foreignObject>')
