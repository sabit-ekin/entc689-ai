"""Section 5.5: fill sec55.tmpl.html with the computed figures (fig55.json), icons and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn --with matplotlib python fig55.py && python3 layout55.py && python3 secmaps.py ch05
The template quotes the small numbers of the worked examples in its prose; this script checks each one against fig55.json."""
import json, math, os, re
from units import ic
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig55.json'))); N = F['_num']

# ------------------------------------------------------------------ the numbers the prose quotes, checked
sh, dk = N['shop'], N['deck']
assert sh['one'] == {'Bread': 8, 'Milk': 7, 'Eggs': 4, 'Chips': 5, 'Salsa': 4}
assert (sh['counted03'], sh['freq03'], sh['counted02'], sh['freq02']) == (16, 10, 20, 17)
assert dict(sh['level2']) == {'{Bread, Milk}': 6, '{Bread, Eggs}': 4, '{Chips, Salsa}': 4, '{Bread, Chips}': 3, '{Milk, Chips}': 3,
                              '{Bread, Salsa}': 2, '{Milk, Eggs}': 2, '{Milk, Salsa}': 2, '{Eggs, Chips}': 1, '{Eggs, Salsa}': 1}
r2 = lambda v: [round(x, 2) for x in v]
assert r2(dk['pos']) == [.6, 1, 1.25] and r2(dk['neg']) == [.4, .67, .83] and r2(dk['rev']) == [.6, .75, 1.25] and r2(dk['alt'])[1:] == [1, 1]
assert (dk['c40'], dk['f40'], dk['c60'], dk['f60']) == (9, 7, 8, 5) and '{Milk, Bread, Diapers}' in dk['freq40'] and '{Milk, Bread, Diapers}' not in dk['freq60']
rules = {r['rule']: r for r in N['rules']}
passing = [r for r in N['rules'] if r['conf'] >= .6 - 1e-9]
assert len(passing) == 7 and sorted(r['rule'] for r in passing if r['lift'] < 1) == ['Chips->Bread', 'Chips->Milk']
assert N['principle'] == {'nodes': 31, 'supersets': 7} and N['fptree']['nodes'] == 14 and N['fptree']['entries'] == 28
ex = {r['d']: r for r in N['explosion']}
assert ex[5]['n'] == 31 and ex[5]['rules'] == 180 and ex[20]['n'] == 1048575 and f"{ex[100]['n']:.1e}" == '1.3e+30'
yrs = ex[100]['seconds'] / 3.156e7; e = int(math.floor(math.log10(yrs)))
lift = {r['rule']: r for r in N['lift']}
assert r2([lift['Chips->Salsa']['expected'], lift['Milk->Bread']['expected'], lift['Chips->Bread']['expected']]) == [.2, .56, .4]

crit = ''.join(f'<tr><td>{{{a}}} → {{{b}}}</td><td class="num">{s:.2f}</td><td class="num">{c:.2f}</td><td class="num">{l:.2f}</td></tr>'
               for (a, b), (s, c, l) in zip([('Milk', 'Bread'), ('Chips', 'Salsa'), ('Chips', 'Bread')], [sh['rules']['MB'], sh['rules']['CS'], sh['rules']['CB']]))
num = {
    'crit_rows': crit,
    'yrs100': f'\\({yrs / 10 ** e:.0f} \\times 10^{{{e}}}\\)',
    'rules10': f'{ex[10]["rules"]:,}',
    'poll': f'{N["poll"]:.3f}',
}
assert num['poll'] == '0.947'

s = open(os.path.join(HERE, 'sec55.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/05-association-rules.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s05-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s05-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('yrs100', 'rules10', 'poll'): print(' ', k, '=', num[k])
