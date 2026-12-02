"""Section 5.1: fill sec51.tmpl.html with the computed figures (fig51.json), icons and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scikit-learn python fig51.py && python3 layout51.py && python3 secmaps.py ch05
The numbers quoted about the widgets (picture colors, quantization error) come from site/js/widgets-ch05a.js, run in node."""
import json, os, re, subprocess
from units import ic
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig51.json'))); N = F['_num']
js = subprocess.run(['node', '-e', """const L=require('./site/js/widgets-ch05a.js');const px=L.picture(120,80);
console.log(JSON.stringify({ncolors:new Set(px.map(c=>c.join(','))).size, rms16:L.quantize(px,16,3).rmse}))"""], cwd=ROOT, capture_output=True, text=True, check=True)
W = json.loads(js.stdout)
ex = N['example']
fmt = lambda v: str(int(v)) if abs(v - round(v)) < 1e-9 else f'{v:.2f}'
PTS = [(1, 1), (1, 2), (2, 1), (8, 8), (9, 8), (8, 9)]
rows = '<table class="tbl"><thead><tr><th>Point</th>' + ''.join(f'<th>{nm} {P}</th>' for nm, P in zip('ABCDEF', PTS)) + '</tr></thead><tbody>'
rows += '<tr><th>to \\(\\mu_1 = (1, 1)\\)</th>' + ''.join(f'<td>{fmt(d[0])}</td>' for d in ex['d0']) + '</tr>'
rows += '<tr><th>to \\(\\mu_2 = (9, 8)\\)</th>' + ''.join(f'<td>{fmt(d[1])}</td>' for d in ex['d0']) + '</tr>'
rows += '<tr><th>Cluster</th>' + ''.join(f'<td>\\(C_{c + 1}\\)</td>' for c in ex['lab']) + '</tr></tbody></table>'
num = {
    'J_mean': f"{N['objective']['J_mean']:.2f}", 'J_shift': f"{N['objective']['J_shift']:.2f}",
    'table0': rows, 'J0': f"{ex['J0']:.0f}", 'J1': f"{ex['J1']:.2f}",
    'pct_bad': f"{N['init']['frac_random_bad']:.0%}", 'pct_pp': f"{N['init']['frac_pp_bad']:.0%}",
    'bad': f"{N['init']['bad']:.1f}", 'best': f"{N['init']['best']:.1f}",
    'a': f"{N['silhouette']['a']:.2f}", 'b': f"{N['silhouette']['b']:.2f}", 's': f"{N['silhouette']['s']:.2f}",
    'age_sd': f"{N['scaling']['age_sd']:.1f}", 'inc_sd': f"{N['scaling']['inc_sd']:,.0f}",
    'raw': f"{N['scaling']['raw']:.0%}", 'std': f"{N['scaling']['std']:.0%}",
    'own': f"{N['kpp']['own']:.1%}",
    'ncolors': f"{W['ncolors']:,}", 'rms16': f"{W['rms16']:.0f}",
}
s = open(os.path.join(HERE, 'sec51.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/01-kmeans.html')
# keep the generated mind map if the section already has one (secmaps.py writes it)
if os.path.exists(out):
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s01-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s01-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s), num['pct_bad'], num['pct_pp'], num['raw'], W)
