"""Section 5.6: fill sec56.tmpl.html with the computed figures (fig56.json), icons, cards and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn --with matplotlib python fig56.py && python3 layout56.py && python3 secmaps.py ch05
The template quotes numbers from the figures in its prose; this script formats each one from fig56.json and checks the
literal numbers the prose states directly."""
import json, os, re
from units import ic, card
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig56.json'))); N = F['_num']

# ------------------------------------------------------------------ literal numbers in the prose, checked
r1 = lambda v: round(v, 1)
assert [round(v, 9) for v in N['variance']] == [5, 6, 1] and [round(v, 9) for v in N['run']['lam']] == [6, 1]
assert (N['run']['e1'], N['run']['e2']) == (5, 2) and round(100 * N['run']['share'][0]) == 86
assert N['toy']['err'] == 2 and N['toy']['Sn'] == [[2, 0], [0, .5]] and [r1(3 * x) for x in (N['toy']['S1'][0][0], N['toy']['S1'][1][1])] == [8, 2]
assert N['project']['xh'] == [2.8, 1.4] and round(N['project']['err2'], 9) == .2
assert [round(x) for x in (N['recon']['tot'], N['recon']['kept'], N['recon']['lost'])] == [273, 234, 39]
assert N['poll']['cum'][:2] == [.5, .8] and N['poll']['err2'] == 200
L = N['limits']
Sd = [N['cov']['S'][i][i] for i in range(6)]; assert sorted(range(6), key=lambda i: -Sd[i])[:3] == [3, 2, 4]   # sensors 4, 3, 5 (1-based) vary most
assert [round(x * x) for x in N['svd']['s']] == [234, 39]
pct = lambda v, d=1: f'{100 * v:.{d}f}%'
num = {
    'why_m': str(N['why']['m']), 'why_keep2': pct(N['why']['keep2']),
    'var_e1': '5', 'var_e2': '2', 'var_pc1': '6', 'var_pc2': '1',
    'ang_unc': f"{N['center']['ang_unc']:.0f}°", 'ang_mean': f"{N['center']['ang_mean']:.0f}°", 'ang_pc1': f"{N['center']['ang_pc1']:.1f}°",
    'ld_cm_h': f"{N['center']['loadings']['cm, kg'][0]:.2f}", 'ld_cm_w': f"{N['center']['loadings']['cm, kg'][1]:.2f}",
    'ld_mm_h': f"{N['center']['loadings']['mm, kg'][0]:.3f}", 'ld_mm_w': f"{N['center']['loadings']['mm, kg'][1]:.3f}",
    'ld_std': f"{N['center']['loadings']['standardized'][0]:.2f}",
    'a1': f"{N['opt']['a1']:.1f}°", 'a2': f"{N['opt']['a2']:.1f}°",
    'z1': f"{N['project']['z1']:.2f}", 'perr': f"{N['project']['err']:.2f}",
    'tot': f"{N['recon']['tot']:.0f}", 'kept': f"{N['recon']['kept']:.0f}", 'lost': f"{N['recon']['lost']:.0f}",
    's1': f"{N['svd']['s'][0]:.2f}", 's2': f"{N['svd']['s'][1]:.2f}",
    'r1': pct(N['sensors']['ratio'][0]), 'r2': pct(N['sensors']['ratio'][1]), 'cum2': pct(N['sensors']['cum'][1]),
    'gap': f"{L['gap']:.2f}", 'arc': f"{L['arc']:.1f}", 'shareb': pct(L['share_b'][0], 0), 'acc1': pct(L['acc1'], 0), 'acc2': pct(L['acc2'], 0),
    'o_a0': f"{L['a0']:.0f}°", 'o_ao': f"{L['ao']:.0f}°",
    'd_n': f"{N['digits']['n']:,}", 'd_r1': pct(N['digits']['ratio'][0]), 'd_k90': str(N['digits']['k90']),
    'poll_err': f"{N['poll']['err2']:.0f}",
}
assert num['cum2'] == '99.6%' and num['z1'] == '3.13' and num['perr'] == '0.45' and num['a1'] == '26.6°' and num['s1'] == '15.30'
assert num['d_k90'] == '21' and num['d_n'] == '1,797'
assert num['acc2'] == '100%' and float(num['gap']) < .05

s = open(os.path.join(HERE, 'sec56.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{CARD:([^}]*)\}\}', lambda m: card(*m.group(1).split('|')), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/06-pca.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s06-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s06-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('why_keep2', 'ang_unc', 'ld_cm_h', 'ld_mm_h', 'r1', 'cum2', 'arc', 'acc1', 'shareb', 'o_ao'): print(' ', k, '=', num[k])
