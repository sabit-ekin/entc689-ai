"""Section 2.3 Jacobian figure, rebuilt to fit the 640-wide frame; block sizes follow the matrix shapes."""
import json
from svgkit import f, text
g = ['<svg class="fig" viewBox="0 0 640 220" role="img" aria-label="Left: the Jacobian of a map from n inputs to m outputs is an m by n grid; row i is the gradient of output i. Right: a chain of three stages with Jacobians of shapes 2 by 3, 3 by 4 and 4 by 5 multiplies to one Jacobian of shape 2 by 5.">']
X0, Y0, cw, ch = 88, 46, 30, 28
for r in range(4):
    for c in range(5):
        g.append(f'<rect x="{X0+c*cw}" y="{Y0+r*ch}" width="{cw}" height="{ch}" style="fill:none;stroke:var(--line);stroke-width:1.2"/>')
g.append(f'<g class="p-blue"><rect class="pf" x="{X0}" y="{Y0+ch}" width="{5*cw}" height="{ch}" style="fill-opacity:.9"/>{text(X0+5*cw+10, Y0+ch+19, "row i = ∇fᵢ", "pt h")}</g>')
g.append(text(X0 + 2.5*cw, Y0 - 12, 'n inputs', 'sm', 'middle'))
g.append(text(X0 - 8, Y0 + 2*ch + 4, 'm outputs', 'sm', 'end'))
g.append(text(X0 + 2.5*cw, Y0 + 4*ch + 32, 'J: m × n,  Jᵢⱼ = ∂fᵢ/∂xⱼ', 'h', 'middle'))
u, cy = 12, 112
blocks = [('J₃', 'p-teal', 2, 3), ('J₂', 'p-purple', 3, 4), ('J₁', 'p-orange', 4, 5)]
x = 372
g.append(text(500, 26, 'chain rule: the Jacobians multiply', 'h', 'middle'))
for lab, col, r_, c_ in blocks:
    w, h = c_*u, r_*u
    g.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{cy-h/2}" width="{w}" height="{h}" rx="3"/>{text(x + w/2, cy + 5, lab, "pt h", "middle")}</g>')
    g.append(f'<g class="{col}">{text(x + w/2, cy + 52, f"{r_} × {c_}", "pt sm", "middle")}</g>')
    x += w + 12
g.append(text(x + 4, cy + 5, '=', 'h', 'middle'))
x += 18
g.append(f'<g class="p-blue"><rect class="pf" x="{x}" y="{cy-13}" width="{5*u}" height="{2*u}" rx="3"/>{text(x + 2.5*u, cy + 5, "J", "pt h", "middle")}</g>')
g.append(f'<g class="p-blue">{text(x + 2.5*u, cy + 52, "2 × 5", "pt sm", "middle")}</g>')
assert x + 5*u < 632, x + 5*u
g.append(text(500, 196, 'inner sizes match and disappear', 'sm', 'middle'))
g.append(text(500, 212, 'backpropagation multiplies them right to left', 'sm', 'middle'))
g.append('</svg>')
json.dump({'jac': ''.join(g)}, open('fig23b.json', 'w')); print('right edge', x + 5*u)
