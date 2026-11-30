"""Section 2.1 norms figure: each norm's formula, its value for x = (3, -4), and its unit shape, in one column."""
import json, math
from svgkit import f, text
x = (3, -4)
vals = {'L1': sum(abs(v) for v in x), 'L2': math.hypot(*x), 'max': max(abs(v) for v in x)}
assert vals == {'L1': 7, 'L2': 5.0, 'max': 4}
R = 62
panels = [('L1 norm', 'p-teal', '‖x‖₁ = Σ |xᵢ|', '|3| + |−4| = 7', 'diamond'),
          ('L2 norm', 'p-blue', '‖x‖₂ = √(Σ xᵢ²)', '√(9 + 16) = 5', 'circle'),
          ('max norm', 'p-purple', '‖x‖∞ = max |xᵢ|', 'max(3, 4) = 4', 'square')]
g = ['<svg class="fig" viewBox="0 0 640 260" role="img" aria-label="Three norms of x = (3, −4), one column each. L1 norm, the sum of absolute values: 7; the vectors of L1 norm 1 form a diamond. L2 norm, the ordinary length: 5; norm 1 is a circle. Max norm, the largest absolute entry: 4; norm 1 is a square.">']
for k, (name, col, formula, value, shape) in enumerate(panels):
    cx, cy = 110 + k * 210, 132
    g.append(f'<g class="{col}">{text(cx, 24, name, "pt h", "middle")}</g>')
    g.append(text(cx, 46, formula, 'h ink', 'middle'))
    g.append(f'<line class="axis" x1="{cx-R-14}" y1="{cy}" x2="{cx+R+14}" y2="{cy}"/><line class="axis" x1="{cx}" y1="{cy-R-12}" x2="{cx}" y2="{cy+R+12}"/>')
    if shape == 'diamond': sh = f'<polygon class="pf" points="{cx},{cy-R} {cx+R},{cy} {cx},{cy+R} {cx-R},{cy}" style="stroke-width:2.4"/>'
    elif shape == 'circle': sh = f'<circle class="pf" cx="{cx}" cy="{cy}" r="{R}" style="stroke-width:2.4"/>'
    else: sh = f'<rect class="pf" x="{cx-R}" y="{cy-R}" width="{2*R}" height="{2*R}" style="stroke-width:2.4"/>'
    g.append(f'<g class="{col}">{sh}</g>')
    g.append(text(cx, cy + R + 32, 'shape: all x with norm 1', 'sm', 'middle'))
    g.append(f'<g class="{col}">{text(cx, cy + R + 54, "x = (3, −4):  " + value, "pt h", "middle")}</g>')
g.append('</svg>')
json.dump({'norms': ''.join(g)}, open('fig21c.json', 'w')); print(vals)
