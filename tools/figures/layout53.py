"""Section 5.3: fill sec53.tmpl.html with the computed figures (fig53.json), icons and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn python fig53.py && python3 layout53.py && python3 secmaps.py ch05"""
import json, os, re
from units import ic
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig53.json'))); N = F['_num']
g = lambda v: f'{v:g}'
set_ = lambda s: '{' + ', '.join(g(v) for v in s) + '}'
def and_(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
ex = N['example']; rows = ex['rows']
assert ex['clusters'] == [[1, 2, 2.2, 2.5], [8, 8.3, 9]] and ex['noise'] == [15]   # the template's solution steps say so in words
assert [r['kind'] for r in rows] == ['border', 'core', 'core', 'core', 'core', 'core', 'core', 'noise']
tbl = '<table class="tbl"><thead><tr><th>Point</th><th>Points within ε = 1</th><th>Count</th><th>Kind</th></tr></thead><tbody>'
for r in rows: tbl += f'<tr><td>{g(r["x"])}</td><td>{set_(r["nb"])}</td><td>{r["n"]}</td><td>{r["kind"]}</td></tr>'
tbl += '</tbody></table>'
e6 = ex['eps06']
assert e6['clusters'] == [[2, 2.2, 2.5]] and e6['noise'] == [1, 8, 8.3, 9, 15]
e6why = (f'With ε = 0.6, the point 1 is 1 away from 2, too far, so it has no neighbor. 8 and 8.3 are 0.3 apart but 9 is 0.7 from 8.3: '
         f'each of 8 and 8.3 has only two points within ε, and 9 only itself, so none of them is a core point. 2, 2.2 and 2.5 are within 0.5 of each other: '
         f'each still has three points within ε, so they stay a cluster. 1, 8, 8.3, 9 and 15 become noise.')
sh = N['shapes']; kd = N['kdist']; dn = N['density']; dm = N['dims']
small = dn['DBSCAN, ε = 0.15']; large = dn['DBSCAN, ε = 0.5']; hd = dn['HDBSCAN']
assert small['clusters'] == 2 and hd['clusters'] == 3 and large['sizes'][0] > max(small['sizes'])
num = {
    'idea_n': str(N['idea']['n']), 'idea_noise': str(N['idea']['noise']),
    'p_eps': g(N['params']['eps']), 'p_m': str(N['params']['m']), 'p_cnt': str(N['params']['p']), 'q_cnt': str(N['params']['q']),
    'k_eps': g(N['kinds']['eps']), 'k_m': str(N['kinds']['m']), 'k_core': str(N['kinds']['core']), 'k_border': str(N['kinds']['border']), 'k_noise': str(N['kinds']['noise']),
    'ex_counts': '; '.join(f'{g(r["x"])}: {r["n"]}' for r in rows),
    'ex_c1': set_(ex['clusters'][0]), 'ex_c2': set_(ex['clusters'][1]), 'ex_noise': set_(ex['noise']), 'dtable': tbl,
    'w83_noise': 'noise: ' + and_([g(v) for v in ex['without83']['noise']]),
    'e06_why': e6why,
    's_k': str(sh['Smiley']['k']), 's_single': and_(sh['Smiley']['single']), 'm_single': and_(sh['Moons']['single']),
    's_db': and_(sh['Smiley']['db_sizes']), 's_noise': str(sh['Smiley']['db_noise']), 'm_noise': str(sh['Moons']['db_noise']),
    'kd_m': str(kd['m']), 'kd_k': str(kd['k']), 'kd_eps': f"{kd['eps']:.2f}", 'kd_right': str(kd['right']), 'kd_clusters': str(kd['clusters']), 'kd_noise': str(kd['noise']),
    'd_small_noise': str(small['noise']), 'd_large_big': str(large['sizes'][0]), 'h_sizes': and_(hd['sizes']), 'h_noise': str(hd['noise']),
    'dim2': f"{dm['contrast'][1]:.0f}", 'dim1000': f"{dm['contrast'][-1] * 100:.0f} percent",
    'near2': f"{dm['hist']['2']['near']:.2f}", 'near1000': f"{dm['hist']['1000']['near']:.2f}",
}
assert N['minpts2'] is True
s = open(os.path.join(HERE, 'sec53.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/03-dbscan.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s03-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s03-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('ex_counts', 's_single', 'm_single', 's_db', 'kd_eps', 'kd_right', 'h_sizes', 'dim2', 'dim1000'): print(' ', k, '=', num[k])
