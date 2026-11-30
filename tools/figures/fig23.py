import json, math
import numpy as np
from svgkit import f, arrow, axes, text
out, nums = {}, {}
def poly(pts): return ' '.join(f'{f(a)},{f(b)}' for a, b in pts)

# ---- slope: secants of x^2 at x = 1 ----
fx = lambda t: t * t
hs = [1, 0.5, 0.1]; ratios = [(fx(1 + h) - fx(1)) / h for h in hs]; nums['ratios'] = ratios
ox, oy, sx, sy = 60, 210, 120, 40   # x in [-0.2, 2.3], y in [0, 5]
P = lambda t, v: (ox + t * sx, oy - v * sy)
g = ['<svg class="fig" viewBox="0 0 640 230" role="img" aria-label="The parabola y = x squared with secant lines from x = 1 for steps 1, 0.5 and 0.1. Their slopes are 3, 2.5 and 2.1 and approach the tangent slope 2.">']
g.append(axes(ox, oy, -10, 2.4 * sx, -8, 5.2 * sy))
g.append(f'<polyline class="curve" points="{poly([P(t, fx(t)) for t in np.linspace(-0.1, 2.25, 80)])}"/>')
cols = ['p-purple', 'p-blue', 'p-teal']
for h, r, col in zip(hs, ratios, cols):
    a, b = 0.35, 1 + h + 0.25
    g.append(f'<g class="{col}"><line class="ps" x1="{f(P(a, 1 + r*(a-1))[0])}" y1="{f(P(a, 1 + r*(a-1))[1])}" x2="{f(P(b, 1 + r*(b-1))[0])}" y2="{f(P(b, 1 + r*(b-1))[1])}" style="stroke-width:2"/><circle class="pd" cx="{f(P(1+h, fx(1+h))[0])}" cy="{f(P(1+h, fx(1+h))[1])}" r="4"/></g>')
t0, t1 = 0.3, 1.75
g.append(f'<g class="p-orange"><line class="ps" x1="{f(P(t0, 1+2*(t0-1))[0])}" y1="{f(P(t0, 1+2*(t0-1))[1])}" x2="{f(P(t1, 1+2*(t1-1))[0])}" y2="{f(P(t1, 1+2*(t1-1))[1])}" stroke-dasharray="7 5"/></g>')
g.append(f'<circle cx="{f(P(1,1)[0])}" cy="{f(P(1,1)[1])}" r="5" style="fill:var(--ink)"/>')
g.append(text(P(1, 1)[0] + 8, P(1, 1)[1] + 18, '(1, 1)', ''))
lx = 420
g.append(text(lx, 40, 'slope of the secant', 'h'))
for i, (h, r, col) in enumerate(zip(hs, ratios, cols)):
    g.append(f'<g class="{col}">{text(lx, 70 + i*26, f"h = {f(h)}:   {f(round(r, 4))}", "pt h")}</g>')
g.append(f'<g class="p-orange">{text(lx, 70 + 3*26 + 8, "tangent: f′(1) = 2", "pt h")}</g>')
g.append(text(lx, 190, 'as h → 0 the secant turns', 'sm')); g.append(text(lx, 206, 'into the tangent line', 'sm'))
g.append('</svg>'); out['slope'] = ''.join(g)

# ---- partial derivatives: two slices of f = x^2 + 3xy at (1, 2) ----
F = lambda X, Y: X*X + 3*X*Y
dfx, dfy = 2*1 + 3*2, 3*1; nums['partials'] = (dfx, dfy, F(1, 2))
g = ['<svg class="fig" viewBox="0 0 640 230" role="img" aria-label="Two slices of f(x, y) = x squared plus 3xy through the point (1, 2), where f = 7. Holding y = 2 gives a curve with slope 8 at x = 1. Holding x = 1 gives a line with slope 3.">']
for k, (ttl, fn, sl, col, var) in enumerate([('hold y = 2: f(x, 2) = x² + 6x', lambda t: F(t, 2), dfx, 'p-blue', 'x'),
                                            ('hold x = 1: f(1, y) = 1 + 3y', lambda t: F(1, t), dfy, 'p-rose', 'y')]):
    ox, oy, sx, sy = 50 + k * 320, 200, 95, 9.5     # t in [-0.2, 2.6]; f in [0, 18]
    c0 = 1 if k == 0 else 2
    Pk = lambda t, v: (ox + t * sx, oy - v * sy)
    g.append(axes(ox, oy, -8, 2.7 * sx, -6, 18.5 * sy))
    g.append(f'<g class="{col}"><polyline class="ps" points="{poly([Pk(t, fn(t)) for t in np.linspace(0, 2.5, 120) if fn(t) <= 15.5])}"/></g>')
    a, b = c0 - 0.75, c0 + 0.6
    g.append(f'<g class="p-orange"><line class="ps" x1="{f(Pk(a, 7 + sl*(a-c0))[0])}" y1="{f(Pk(a, 7 + sl*(a-c0))[1])}" x2="{f(Pk(b, 7 + sl*(b-c0))[0])}" y2="{f(Pk(b, 7 + sl*(b-c0))[1])}" stroke-dasharray="7 5"/></g>')
    g.append(f'<circle cx="{f(Pk(c0, 7)[0])}" cy="{f(Pk(c0, 7)[1])}" r="5" style="fill:var(--ink)"/>')
    g.append(f'<g class="{col}">{text(ox + 1.3*sx, 22, ttl, "pt h", "middle")}</g>')
    g.append(f'<g class="p-orange">{text(Pk(c0, 7)[0] + 12, Pk(c0, 7)[1] + 22, f"∂f/∂{var} = {sl}", "pt h")}</g>')
    g.append(text(ox + 2.7*sx, oy + 18, var, 'lbl', 'end'))
g.append('</svg>'); out['partial'] = ''.join(g)

# ---- gradient on the contours of 1/2 x^2 + y^2 at (2, 1) ----
gx, gy = 2, 2; nums['grad'] = (gx, gy, math.hypot(gx, gy))
cx, cy, sc = 200, 118, 44
Q = lambda X, Y: (cx + X * sc, cy - Y * sc)
g = ['<svg class="fig" viewBox="0 0 640 236" role="img" aria-label="Level curves of f = x squared over 2 plus y squared. At the point (2, 1) the gradient (2, 2) points straight uphill, perpendicular to the level curve. The minus gradient points downhill. Along the level curve the slope is zero.">']
for c in [0.5, 1.5, 3, 5]:
    rx, ry = math.sqrt(2*c) * sc, math.sqrt(c) * sc
    g.append(f'<g class="p-slate"><ellipse class="ps" cx="{cx}" cy="{cy}" rx="{f(rx)}" ry="{f(ry)}" style="stroke-width:1.3;opacity:.8"/></g>')
p0 = Q(2, 1); n = math.hypot(gx, gy); ux, uy = gx/n, gy/n
g.append(f'<g class="p-orange">{arrow(*p0, p0[0] + ux*70, p0[1] - uy*70, "ps", 3)}{text(p0[0] + ux*70 + 6, p0[1] - uy*70 - 4, "∇f = (2, 2)", "pt h")}</g>')
g.append(f'<g class="p-blue">{arrow(*p0, p0[0] - ux*70, p0[1] + uy*70, "ps", 3)}{text(p0[0] - ux*70 - 8, p0[1] + uy*70 + 14, "−∇f", "pt h", "end")}</g>')
g.append(f'<g class="p-green"><line class="ps" x1="{f(p0[0] - uy*55)}" y1="{f(p0[1] - ux*55)}" x2="{f(p0[0] + uy*55)}" y2="{f(p0[1] + ux*55)}" stroke-dasharray="6 4"/></g>')
g.append(f'<circle cx="{f(p0[0])}" cy="{f(p0[1])}" r="5" style="fill:var(--ink)"/>')
lx = 430
g.append(f'<g class="p-orange">{text(lx, 60, "steepest ascent", "pt h")}{text(lx, 78, "slope ‖∇f‖ ≈ " + format(n, ".2f"), "pt")}</g>')
g.append(f'<g class="p-blue">{text(lx, 116, "steepest descent", "pt h")}{text(lx, 134, "the step of gradient descent", "pt")}</g>')
g.append(f'<g class="p-green">{text(lx, 172, "along the level curve", "pt h")}{text(lx, 190, "slope 0: perpendicular to ∇f", "pt")}</g>')
g.append('</svg>'); out['grad'] = ''.join(g)

# ---- Jacobian: shapes ----
g = ['<svg class="fig" viewBox="0 0 640 210" role="img" aria-label="Left: the Jacobian of a map from n inputs to m outputs is an m by n grid; row i is the gradient of output i. Right: for a chain of three layers the Jacobian of the whole is the product of the three layer Jacobians.">']
X0, Y0, cw, ch = 70, 50, 34, 28
for r in range(4):
    for c in range(5):
        g.append(f'<rect x="{X0+c*cw}" y="{Y0+r*ch}" width="{cw}" height="{ch}" style="fill:none;stroke:var(--line);stroke-width:1.2"/>')
g.append(f'<g class="p-blue"><rect class="pf" x="{X0}" y="{Y0+ch}" width="{5*cw}" height="{ch}" style="fill-opacity:.9"/>{text(X0+5*cw+10, Y0+ch+19, "row i = ∇fᵢ", "pt h")}</g>')
g.append(text(X0 + 2.5*cw, Y0 - 12, 'n inputs', 'sm', 'middle')); g.append(text(X0 - 8, Y0 + 2*ch + 4, 'm outputs', 'sm', 'end'))
g.append(text(X0 + 2.5*cw, Y0 + 4*ch + 30, 'J: m × n,  Jᵢⱼ = ∂fᵢ/∂xⱼ', 'h', 'middle'))
bx = 380
g.append(text(500, 30, 'chain rule = product of Jacobians', 'h', 'middle'))
for i, (lab, col, w_, h_) in enumerate([('J₃', 'p-teal', 36, 54), ('J₂', 'p-purple', 54, 72), ('J₁', 'p-orange', 72, 90)]):
    x = bx + [0, 52, 124][i]
    g.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{110 - h_/2}" width="{w_}" height="{h_}" rx="3"/>{text(x + w_/2, 115, lab, "pt h", "middle")}</g>')
g.append(text(bx + 214, 115, '=', 'h', 'middle'))
g.append(f'<g class="p-blue"><rect class="pf" x="{bx+232}" y="{110-27}" width="72" height="54" rx="3"/>{text(bx+268, 115, "J", "pt h", "middle")}</g>')
g.append(text(500, 172, 'shapes chain like matrix products', 'sm', 'middle'))
g.append(text(500, 190, 'backpropagation multiplies them right to left', 'sm', 'middle'))
g.append('</svg>'); out['jac'] = ''.join(g)

# ---- Hessian: minimum, maximum, saddle (level curves) ----
g = ['<svg class="fig" viewBox="0 0 640 220" role="img" aria-label="Level curves near a point where the gradient is zero. Both Hessian eigenvalues positive: a minimum, the center is lowest. Both negative: a maximum, the center is highest. Mixed signs: a saddle, uphill along one axis and downhill along the other.">']
R = 72
for k, (ttl, sub, col) in enumerate([('minimum', 'λ₁, λ₂ &gt; 0', 'p-teal'), ('maximum', 'λ₁, λ₂ &lt; 0', 'p-orange'), ('saddle', 'mixed signs', 'p-purple')]):
    cx, cy = 110 + k * 210, 100
    g.append(f'<clipPath id="c2h-clip{k}"><rect x="{cx-R}" y="{cy-R}" width="{2*R}" height="{2*R}" rx="10"/></clipPath>')
    g.append(f'<rect x="{cx-R}" y="{cy-R}" width="{2*R}" height="{2*R}" rx="10" style="fill:var(--sunk);stroke:var(--line)"/>')
    if k < 2:
        for i, c in enumerate([4, 3, 2]):
            g.append(f'<g class="{col}"><ellipse class="pf" cx="{cx}" cy="{cy}" rx="{f(c*16)}" ry="{f(c*11)}" style="fill-opacity:{(0.25 + 0.18*i) if k == 0 else (0.95 - 0.18*i):.2f};stroke-width:1.2"/></g>')
        g.append(f'<g class="{col}">{text(cx, cy + 5, "low" if k == 0 else "high", "pt h", "middle")}</g>')
    else:
        pts = []
        for c in [-2, -1, 1, 2]:
            for sgn in [1, -1]:
                if c > 0:
                    path = [(cx + sgn*math.sqrt(c*c*120 + (t*1)**2), cy + t) for t in np.linspace(-80, 80, 40)]
                else:
                    path = [(cx + t, cy + sgn*math.sqrt(c*c*120 + t*t)) for t in np.linspace(-80, 80, 40)]
                g.append(f'<g class="{col}" clip-path="url(#c2h-clip{k})"><polyline class="ps" points="{poly(path)}" style="stroke-width:1.4;opacity:{0.95 if c > 0 else 0.45}"/></g>')
        g.append(f'<g class="{col}">{text(cx + 52, cy + 5, "up", "pt sm", "middle")}{text(cx, cy - 50, "down", "pt sm", "middle")}</g>')
        g.append(f'<circle cx="{cx}" cy="{cy}" r="4" style="fill:var(--ink)"/>')
    g.append(f'<g class="{col}">{text(cx, 192, ttl, "pt h", "middle")}</g>')
    g.append(text(cx, 210, sub, '', 'middle'))
g.append('</svg>'); out['hess'] = ''.join(g)

# ---- numerical differentiation: measured error vs h (float64) ----
hs = 10.0 ** np.arange(-1, -13.01, -0.5); x0 = 1.0; tr = math.cos(x0)
e1 = np.array([abs((math.sin(x0 + h) - math.sin(x0)) / h - tr) for h in hs])
e2 = np.array([abs((math.sin(x0 + h) - math.sin(x0 - h)) / (2*h) - tr) for h in hs])
nums['err_h0.01'] = (abs((math.sin(1.01) - math.sin(1)) / 0.01 - tr), abs((math.sin(1.01) - math.sin(0.99)) / 0.02 - tr))
best = (hs[e2.argmin()], e2.min()); nums['best_central'] = best
X0, Y0, W_, H_ = 80, 20, 330, 170
lx = lambda h: X0 + (-math.log10(h) - 1) / 12 * W_
ly = lambda e: Y0 + (-math.log10(max(e, 1e-16)) - 0) / 14 * H_   # 1e0 at top, 1e-14 at bottom
g = ['<svg class="fig" viewBox="0 0 640 230" role="img" aria-label="Measured error of two derivative estimates of sine at x = 1, against the step h on log scales. The one-sided estimate improves like h, the central estimate like h squared, and both get worse again for very small h because of rounding.">']
g.append(f'<line class="axis" x1="{X0}" y1="{Y0+H_}" x2="{X0+W_}" y2="{Y0+H_}"/><line class="axis" x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y0+H_}"/>')
for p in [1, 4, 7, 10, 13]:
    g.append(text(lx(10.0**-p), Y0 + H_ + 16, f'10⁻{"".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(p))}', 'sm', 'middle'))
for p in [0, 4, 8, 12]:
    g.append(text(X0 - 6, ly(10.0**-p) + 4, '1' if p == 0 else f'10⁻{"".join("⁰¹²³⁴⁵⁶⁷⁸⁹"[int(d)] for d in str(p))}', 'sm', 'end'))
g.append(text(X0 + W_/2, Y0 + H_ + 34, 'step h  (smaller →)', 'sm', 'middle'))
g.append(text(X0 - 50, Y0 + H_/2, 'error', 'sm', 'middle', f' transform="rotate(-90 {X0-50} {Y0+H_/2})"'))
for e, col in [(e1, 'p-rose'), (e2, 'p-teal')]:
    g.append(f'<g class="{col}"><polyline class="ps" points="{poly([(lx(h), ly(v)) for h, v in zip(hs, e)])}"/>' + ''.join(f'<circle class="pd" cx="{f(lx(h))}" cy="{f(ly(v))}" r="2.6"/>' for h, v in zip(hs, e)) + '</g>')
g.append(f'<g class="p-rose">{text(450, 50, "one-sided: error ∝ h", "pt h")}</g>')
g.append(f'<g class="p-teal">{text(450, 76, "central: error ∝ h²", "pt h")}</g>')
g.append(text(450, 112, 'best central step: 10⁻⁵ to 10⁻⁶', ''))
g.append(text(450, 150, 'smaller still: rounding', '')); g.append(text(450, 168, 'error takes over', ''))
g.append('</svg>'); out['num'] = ''.join(g)
print(json.dumps(nums, default=float))
json.dump(out, open('fig23.json', 'w'))
