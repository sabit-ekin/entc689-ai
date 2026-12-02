"""Put the figures of fig104.json into Section 10.4. Idempotent: a placeholder %%FIG:name%% or an earlier copy
<svg data-fig="name" ...>...</svg> is replaced by the current figure.
    uv run --with numpy python3 tools/figures/fig104.py && python3 tools/figures/layout104.py"""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, 'fig104.json')))
PATH = os.path.join(HERE, '..', '..', 'site', 'lectures', 'ch10', '04-dqn.html')
s = open(PATH, encoding='utf-8').read()
for name, svg in F.items():
    s, n1 = re.subn(r'%%FIG:' + name + r'%%', lambda m: svg, s)
    s, n2 = re.subn(r'<svg data-fig="' + name + r'"[\s\S]*?</svg>', lambda m: svg, s)
    print(f'{name:9s} placed {n1 + n2}')
assert '%%FIG:' not in s, 'a placeholder has no figure'
open(PATH, 'w', encoding='utf-8').write(s)
