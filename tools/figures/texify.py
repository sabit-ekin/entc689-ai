"""Turn the formula labels of inline SVG figures into typeset math.

MathJax does not typeset SVG <text>. A label listed below is replaced by a <foreignObject> holding an HTML
<div> with \\( … \\) math; MathJax typesets it after the section loads, and it scales with the figure.
Colors follow the label's class: pt -> the group's palette color, ink -> --ink, otherwise --ink-2; a
style fill becomes a CSS color. Labels that are plain words, single category letters or numbers stay as text.
Single-letter axis labels (class lbl) become italic math.

    python3 tools/figures/texify.py site/lectures/ch02/*.html      # rewrites the files in place
"""
import re, sys, html

# Exact label -> replacement (text with inline math). Keyed by file stem, then '*' for every file.
MAP = {
    '01-vectors-matrices': {
        'x = (3, 2)': r'\(\mathbf{x} = (3, 2)\)', 'x₁': r'\(x_1\)', 'x₂': r'\(x_2\)', 'x₃': r'\(x_3\)',
        'x = (72.0, 0.31, 4.8)': r'\(\mathbf{x} = (72.0,\ 0.31,\ 4.8)\)',
        'a neuron: z = w·x + b': r'a neuron: \(z = \mathbf{w}\cdot\mathbf{x} + b\)',
        'w = 0.5': r'\(w_1 = 0.5\)', 'w = −1': r'\(w_2 = -1\)', 'w = 2': r'\(w_3 = 2\)',
        '+ b = 0.5': r'\(+\,b = 0.5\)', 'z = 1.5': r'\(z = 1.5\)', 'products wᵢxᵢ': r'products \(w_i x_i\)',
        'a': r'\(\mathbf{a}\)', 'b': r'\(\mathbf{b}\)',
        'a·b = 5 &gt; 0': r'\(\mathbf{a}\cdot\mathbf{b} = 5 > 0\)', 'a·b = 0': r'\(\mathbf{a}\cdot\mathbf{b} = 0\)',
        'a·b = −5 &lt; 0': r'\(\mathbf{a}\cdot\mathbf{b} = -5 < 0\)',
        'θ = 45°': r'\(\theta = 45^\circ\)', 'θ = 90°': r'\(\theta = 90^\circ\)', 'θ = 135°': r'\(\theta = 135^\circ\)',
        'X: n × d (a data set)': r'\(X\): \(n \times d\) (a data set)',
        'x = (1, 2)': r'\(\mathbf{x} = (1, 2)\)', 'A': r'\(A\)', 'Ax = (4, 6)': r'\(A\mathbf{x} = (4, 6)\)',
        '(1, 2)': r'\((1, 2)\)', '2·1 + 1·2 = 4': r'\(2\cdot 1 + 1\cdot 2 = 4\)', '0·1 + 3·2 = 6': r'\(0\cdot 1 + 3\cdot 2 = 6\)',
        '1·(2, 0)': r'\(1\cdot(2, 0)\)', '2·(1, 3)': r'\(2\cdot(1, 3)\)',
        'A: 3 × 4': r'\(A\): \(3\times 4\)', 'B: 4 × 2': r'\(B\): \(4\times 2\)', 'AB: 3 × 2': r'\(AB\): \(3\times 2\)',
        'row 2 of A ·': r'row 2 of \(A\) ·', 'column 2 of B': r'column 2 of \(B\)',
        'det = 6': r'\(\det = 6\)', 'det = −1': r'\(\det = -1\)', 'det = 0': r'\(\det = 0\)', 'area × 6': r'area \(\times\,6\)',
        'row i holds the weights of neuron i': r'row \(i\) holds the weights of neuron \(i\)',
    },
    '02-eigen-svd': {
        'x': r'\(\mathbf{x}\)', 'Ax': r'\(A\mathbf{x}\)',
        'A(1, 1) = (3, 3) = 3·(1, 1)': r'\(A(1, 1) = (3, 3) = 3\cdot(1, 1)\)',
        'A(1, 0) = (2, 1), turned 26.6°': r'\(A(1, 0) = (2, 1)\), turned \(26.6^\circ\)',
        'λ₁ = 4.40': r'\(\lambda_1 = 4.40\)', 'λ₂ = 0.09': r'\(\lambda_2 = 0.09\)',
        'v₁': r'\(\mathbf{v}_1\)', 'v₂': r'\(\mathbf{v}_2\)', 'σ₁u₁': r'\(\sigma_1\mathbf{u}_1\)', 'σ₂u₂': r'\(\sigma_2\mathbf{u}_2\)',
        'Vᵀ: rotate →': r'\(V^\top\): rotate →', 'Σ: stretch →': r'\(\Sigma\): stretch →', 'U: rotate →': r'\(U\): rotate →',
    },
    '03-calculus': {
        '(1, 1)': r'\((1, 1)\)', 'h = 1:   3': r'\(h = 1\): 3', 'h = 0.5:   2.5': r'\(h = 0.5\): 2.5', 'h = 0.1:   2.1': r'\(h = 0.1\): 2.1',
        'tangent: f′(1) = 2': r"tangent: \(f'(1) = 2\)", 'as h → 0 the secant turns': r'as \(h \to 0\) the secant turns',
        'hold y = 2: f(x, 2) = x² + 6x': r'hold \(y = 2\): \(f(x, 2) = x^2 + 6x\)', '∂f/∂x = 8': r'\(\partial f/\partial x = 8\)',
        'hold x = 1: f(1, y) = 1 + 3y': r'hold \(x = 1\): \(f(1, y) = 1 + 3y\)', '∂f/∂y = 3': r'\(\partial f/\partial y = 3\)',
        '∇f = (2, 2)': r'\(\nabla f = (2, 2)\)', '−∇f': r'\(-\nabla f\)', 'slope ‖∇f‖ ≈ 2.83': r'slope \(\|\nabla f\| \approx 2.83\)',
        'slope 0: perpendicular to ∇f': r'slope 0: perpendicular to \(\nabla f\)',
        'w = 2': r'\(w = 2\)', 'b = 1': r'\(b = 1\)', 'z = wx + b = 7': r'\(z = wx + b = 7\)', 'r = z − y = 2': r'\(r = z - y = 2\)',
        'L = r² = 4': r'\(L = r^2 = 4\)', '∂z/∂w = x = 3': r'\(\partial z/\partial w = x = 3\)', '∂z/∂b = 1': r'\(\partial z/\partial b = 1\)',
        '∂r/∂z = 1': r'\(\partial r/\partial z = 1\)', '∂L/∂r = 2r = 4': r'\(\partial L/\partial r = 2r = 4\)',
        '∂L/∂w = 4 · 1 · 3 = 12': r'\(\partial L/\partial w = 4\cdot 1\cdot 3 = 12\)', '∂L/∂b = 4 · 1 · 1 = 4': r'\(\partial L/\partial b = 4\cdot 1\cdot 1 = 4\)',
        'row i = ∇fᵢ': r'row \(i\) = \(\nabla f_i\)', 'J: m × n,  Jᵢⱼ = ∂fᵢ/∂xⱼ': r'\(J\): \(m \times n\), \(\;J_{ij} = \partial f_i/\partial x_j\)',
        'J₃': r'\(J_3\)', 'J₂': r'\(J_2\)', 'J₁': r'\(J_1\)', 'J': r'\(J\)',
        '2 × 3': r'\(2\times 3\)', '3 × 4': r'\(3\times 4\)', '4 × 5': r'\(4\times 5\)', '2 × 5': r'\(2\times 5\)',
        'n inputs': r'\(n\) inputs', 'm outputs': r'\(m\) outputs',
        'λ₁, λ₂ &gt; 0': r'\(\lambda_1, \lambda_2 > 0\)', 'λ₁, λ₂ &lt; 0': r'\(\lambda_1, \lambda_2 < 0\)',
        '10⁻¹': r'\(10^{-1}\)', '10⁻⁴': r'\(10^{-4}\)', '10⁻⁷': r'\(10^{-7}\)', '10⁻¹⁰': r'\(10^{-10}\)', '10⁻¹³': r'\(10^{-13}\)',
        '10⁻⁸': r'\(10^{-8}\)', '10⁻¹²': r'\(10^{-12}\)', 'step h  (smaller →)': r'step \(h\) (smaller →)',
        'one-sided: error ∝ h': r'one-sided: error \(\propto h\)', 'central: error ∝ h²': r'central: error \(\propto h^2\)',
        'best central step: 10⁻⁵ to 10⁻⁶': r'best central step: \(10^{-5}\) to \(10^{-6}\)',
    },
    '04-probability': {
        'each bar: P(X = k) = 1/6': r'each bar: \(P(X = k) = 1/6\)', 'μ = 3.5': r'\(\mu = 3.5\)', '± σ ≈ 1.71': r'\(\pm\,\sigma \approx 1.71\)',
        'E[X] = 3.5': r'\(\mathbb{E}[X] = 3.5\)', 'Var(X) = 35/12 ≈ 2.92': r'\(\mathrm{Var}(X) = 35/12 \approx 2.92\)', 'σ ≈ 1.71': r'\(\sigma \approx 1.71\)',
        'E[aX + bY] = aE[X] + bE[Y]': r'\(\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]\)',
        'p = 0.3': r'\(p = 0.3\)', 'n = 10, p = 0.3': r'\(n = 10,\ p = 0.3\)', 'on [a, b]': r'on \([a, b]\)', 'μ': r'\(\mu\)',
        'N(μ, σ²)': r'\(\mathcal{N}(\mu, \sigma^2)\)', 'K = 4 classes': r'\(K = 4\) classes',
        'mean p': r'mean \(p\)', 'mean np': r'mean \(np\)',
        'mean (a+b)/2': r'mean \((a+b)/2\)', 'mean μ, var σ²': r'mean \(\mu\), var \(\sigma^2\)', 'p₁ + … + p_K = 1': r'\(p_1 + \dots + p_K = 1\)',
        'a': r'\(a\)', 'b': r'\(b\)',
        'ρ ≈ −0.85': r'\(\rho \approx -0.85\)', 'ρ ≈ 0.09': r'\(\rho \approx 0.09\)', 'ρ ≈ 0.94': r'\(\rho \approx 0.94\)',
    },
    '05-likelihood-entropy': {
        'p = 0.5': r'\(p = 0.5\)', 'p = 0.7': r'\(p = 0.7\)', 'ℒ(0.7) / ℒ(0.5) ≈ 2.3': r'\(\mathcal{L}(0.7)/\mathcal{L}(0.5) \approx 2.3\)',
        'ℒ(p) = p⁷(1 − p)³': r'\(\mathcal{L}(p) = p^7(1 - p)^3\)', 'likelihood ℒ(p)': r'likelihood \(\mathcal{L}(p)\)',
        'log-likelihood ℓ(p)': r'log-likelihood \(\ell(p)\)', 'ℓ(0.7) ≈ −6.11': r'\(\ell(0.7) \approx -6.11\)',
        'same peak, but the log turns a product into a sum: 0.5²⁰⁰⁰ underflows to 0, its log is −1386.3':
            r'same peak, but the log turns a product into a sum: \(0.5^{2000}\) underflows to 0, its log is \(-1386.3\)',
        'μ̂ = mean = 3.8': r'\(\hat\mu = \text{mean} = 3.8\)', 'squares: (xᵢ − μ)² for each measurement': r'squares: \((x_i - \mu)^2\) for each measurement',
        'sum of squares vs μ': r'sum of squares vs \(\mu\)', 'μ': r'\(\mu\)', 'p': r'\(p\)',
        'p = 0.1: 2.303': r'\(p = 0.1\): 2.303', 'p = 0.5: 0.693': r'\(p = 0.5\): 0.693', 'p = 0.9: 0.105': r'\(p = 0.9\): 0.105',
        'surprise −log p (nats)': r'surprise \(-\log p\) (nats)',
        'H(p) = 1.392': r'\(H(p) = 1.392\)', 'KL = 0.217': r'\(\mathrm{KL} = 0.217\)', 'H(p, q) = 1.609 nats': r'\(H(p, q) = 1.609\) nats',
        'the extra surprise from using q instead of p': r'the extra surprise from using \(q\) instead of \(p\)',
        '■ p: the data': r'■ \(p\): the data', '■ q: the model': r'■ \(q\): the model',
    },
}
SIZE = {'h': 16, 'sm': 12, 'lbl': 17}
TEXT = re.compile(r'<text\b([^>]*)>(.*?)</text>', re.S)

def attr(attrs, name):
    m = re.search(r'\b' + name + r'="([^"]*)"', attrs); return m.group(1) if m else None

def convert(attrs, label, table):
    if 'transform=' in attrs: return None
    cls = (attr(attrs, 'class') or '').split()
    if 'lbl' in cls and re.fullmatch(r'[a-zA-Z]', label): rep = r'\(%s\)' % label   # axis letters: italic
    else: rep = table.get(label)
    if rep is None: return None
    x, y = float(attr(attrs, 'x')), float(attr(attrs, 'y'))
    anchor = attr(attrs, 'text-anchor') or 'start'
    style = attr(attrs, 'style') or ''
    fs = next((SIZE[c] for c in cls if c in SIZE), 14)
    m = re.search(r'font-size:\s*([\d.]+)px', style); fs = float(m.group(1)) if m else fs
    W = 460; H = fs * 2.2
    x0 = {'start': x, 'middle': x - W / 2, 'end': x - W}[anchor]
    align = {'start': 'left', 'middle': 'center', 'end': 'right'}[anchor]
    keep = [c for c in cls if c == 'f']                      # slide reveal steps stay on the element
    dcls = ['fo'] + [c for c in cls if c in ('pt', 'ink', 'h', 'lbl')]
    css = f'font-size:{fs:g}px;text-align:{align}'
    m = re.search(r'fill:\s*([^;]+)', style)
    if m: css += f';color:{m.group(1).strip()}'
    fo_cls = f' class="{" ".join(keep)}"' if keep else ''
    return (f'<foreignObject{fo_cls} x="{x0:g}" y="{y - fs * 1.05:g}" width="{W}" height="{H:g}">'
            f'<div xmlns="http://www.w3.org/1999/xhtml" class="{" ".join(dcls)}" style="{css}">{rep}</div></foreignObject>')

def run(path):
    stem = re.sub(r'\.html$', '', path.split('/')[-1])
    table = dict(MAP.get(stem, {}))
    s = open(path).read(); n = 0
    def svg_sub(m):
        nonlocal n
        def text_sub(t):
            nonlocal n
            out = convert(t.group(1), t.group(2).strip(), table)
            if out is None: return t.group(0)
            n += 1; return out
        return TEXT.sub(text_sub, m.group(0))
    s = re.sub(r'<svg class="fig.*?</svg>', svg_sub, s, flags=re.S)
    open(path, 'w').write(s)
    print(f'{path}: {n} labels typeset')

if __name__ == '__main__':
    for p in sys.argv[1:]: run(p)
