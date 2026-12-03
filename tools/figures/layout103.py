"""Put the figures of fig103.json into Section 10.3. Idempotent: a placeholder %%FIG:name%% or an earlier copy
<svg data-fig="name" ...>...</svg> is replaced by the current figure.
    python3 tools/figures/fig103.py && python3 tools/figures/layout103.py"""
import json, os, re
HERE = os.path.dirname(os.path.abspath(__file__))
F = json.load(open(os.path.join(HERE, 'fig103.json')))
PATH = os.path.join(HERE, '..', '..', 'site', 'lectures', 'ch10', '03-q-learning.html')
s = open(PATH, encoding='utf-8').read()
for name, svg in F.items():
    s, n1 = re.subn(r'%%FIG:' + name + r'%%', lambda m: svg, s)
    s, n2 = re.subn(r'<svg data-fig="' + name + r'"[\s\S]*?</svg>', lambda m: svg, s)
    print(f'{name:9s} placed {n1 + n2}')
assert '%%FIG:' not in s, 'a placeholder has no figure'
open(PATH, 'w', encoding='utf-8').write(s)
