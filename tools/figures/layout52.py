"""Section 5.2: fill sec52.tmpl.html with the computed figures (fig52.json), icons and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn python fig52.py && python3 layout52.py && python3 secmaps.py ch05"""
import json, os, re
from units import ic
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig52.json'))); N = F['_num']
g = lambda v: f'{v:g}'
set_ = lambda s: '{' + ', '.join(s) + '}'
# worked example: distance table and the merge narrative, from the computed merges
ex = N['example']; P = ex['P']; L = 'ABCDE'
rows = '<table class="tbl"><thead><tr><th></th>' + ''.join(f'<th>{c}</th>' for c in L) + '</tr></thead><tbody>'
for i in range(5):
    rows += f'<tr><th>{L[i]} = {P[i]}</th>' + ''.join(f'<td>{abs(P[i] - P[j])}</td>' if j > i else '<td></td>' for j in range(5)) + '</tr>'
rows += '</tbody></table>'
pos = dict(zip(L, P))
def says(a, b, h, method):
    """one merge in words, naming the pair of points that decided it"""
    pairs = [(abs(pos[x] - pos[y]), x, y) for x in a for y in b]
    d, x, y = (min if method == 'single' else max)(pairs)
    assert abs(d - h) < 1e-9
    A_, B_ = (set_(a) if len(a) > 1 else a), (set_(b) if len(b) > 1 else b)
    if len(a) == 1 and len(b) > 1: A_, B_ = B_, A_
    return f'{B_} joins {A_} at {g(h)} ({x} to {y})' if len(a) > 1 or len(b) > 1 else f'{a} and {b} merge at {g(h)}'
st = lambda key: '; '.join(says(a, b, h, key) for a, b, h in ex[key][1:]) + '.'
an = N['anatomy']; groups = sorted(an['groups'])
hG = [m[2] for m in an['merges'] if 'G' in m[:2]][0]
lg = N['linkage']; ft = N['fourtrees']; w = N['ward']; gp = N['gap']
second = sorted(gp['gaps'], reverse=True)[1][0]
num = {
    'first': an['first'], 'h1': f"{an['h1']:.2f}", 'hG': f'{hG:.2f}',
    'groups': ', '.join(set_(list(x)) for x in groups[:-1]) + ' and ' + set_(list(groups[-1])),
    'l_single': f"{lg['single']:.2f}", 'l_complete': f"{lg['complete']:.2f}", 'l_average': f"{lg['average']:.2f}", 'l_ward': f"{lg['ward']:.2f}", 'l_centroid': f"{lg['centroid']:.2f}",
    'inv_h1': g(N['inversion']['h1']), 'inv_h2': g(N['inversion']['h2']),
    **{f'p{c}': str(v) for c, v in zip(L, P)}, 'dtable': rows, 's1': g(ex['single'][0][2]),
    'single_steps': st('single'), 'complete_steps': st('complete'),
    'single_h': ', '.join(g(h) for *_, h in ex['single']), 'complete_h': ', '.join(g(h) for *_, h in ex['complete']),
    't_single': f"{ft['single']:.2f}", 't_complete': f"{ft['complete']:.2f}", 't_average': f"{ft['average']:.2f}", 't_ward': f"{ft['ward']:.2f}",
    'g_uneven': str(N['linkgrid']['Uneven spread|single']),
    'wmuA': '(' + ', '.join(g(v) for v in w['muA']) + ')', 'wmuB': '(' + ', '.join(g(v) for v in w['muB']) + ')',
    'wsq': g(w['sq']), 'wWA': g(w['WA']), 'wWB': g(w['WB']), 'wWU': f"{w['WU']:.1f}",
    'wmuU': '(' + ', '.join(f'{v:g}' for v in w['muU']) + ')', 'wdelta': f"{w['delta']:g}", 'wh': f"{w['h']:.2f}",
    'glo': f"{gp['lo']:.1f}", 'ghi': f"{gp['hi']:.1f}", 'ggap': f"{gp['gap']:.1f}", 'gk': str(gp['k']), 'g2': f'{second:.1f}',
    'c1': N['cost']['mat'][0], 'c2': N['cost']['mat'][1], 'c3': N['cost']['mat'][2], 'c4': N['cost']['mat'][3], 'd4': N['cost']['dat'][3],
}
assert f"{2 * float(num['l_centroid']) ** 2:.2f}" == num['l_ward']   # the notes print 2 x centroid^2 = Ward cost with these rounded values
s = open(os.path.join(HERE, 'sec52.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/02-hierarchical.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s02-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s02-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('first', 'h1', 'hG', 'groups', 'single_steps', 'complete_steps', 'single_h', 'complete_h', 'g2'): print(' ', k, '=', num[k])
