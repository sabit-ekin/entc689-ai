"""Section 5.4: fill sec54.tmpl.html with the computed figures (fig54.json), icons and numbers, and write the section file.
    cd tools/figures && uv run --with numpy --with scipy --with scikit-learn --with matplotlib python fig54.py && python3 layout54.py && python3 secmaps.py ch05"""
import json, math, os, re
from units import ic
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig54.json'))); N = F['_num']
fm = lambda v, k=2: f'{v:.{k}f}'.replace('-', '−')
def and_(xs):
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else ', '.join(xs[:-1]) + ' and ' + xs[-1]
def pct(v):
    if v > .995: return 'more than 99.5 percent'
    if v < .001: return 'less than 0.1 percent'
    return f'{v * 100:.0f} percent'

ex = N['example']; R = ex['R']; xs = [-0.5, 0.4, 1.5, 2.6, 3.5]
assert abs(R[2][0] - 0.6) < 1e-12 and ex['mu_new'][0] > 0 and ex['mu_new'][1] < 3
tbl = ('<table class="tbl"><thead><tr><th>x</th><th>π₁ N(x | 0, 1)</th><th>π₂ N(x | 3, 1)</th><th>γ₁</th><th>γ₂</th></tr></thead><tbody>'
       + ''.join(f'<tr><td>{fm(x, 1)}</td><td>{n[0]:.4f}</td><td>{n[1]:.4f}</td><td>{r[0]:.3f}</td><td>{r[1]:.3f}</td></tr>' for x, n, r in zip(xs, ex['num'], R))
       + f'<tr><th>sum</th><td></td><td></td><td>N₁ = {ex["Nk"][0]:.3f}</td><td>N₂ = {ex["Nk"][1]:.3f}</td></tr></tbody></table>')
sf = N['soft']; em = N['emsteps']; ll = N['loglik']; lim = N['limit']['g_at_1']; ct = N['covtypes']; bc = N['bic']
inside = N['cov2d']['inside']
assert ct['best'] == 'tied' and ct['tied']['ari'] > .99 and ct['full']['ari'] > .99 and ll['good'] < 10
num = {
    'why_n': str(N['why']['n']), 'why_ari_k': fm(N['why']['ari_k']), 'why_ari_g': fm(N['why']['ari_g']), 'why_iters': str(N['why']['iters']),
    'mix_n': str(N['mix1d']['n']), 'mix_counts': and_(N['mix1d']['counts']),
    'mass1': pct(N['cov2d']['mass1']), 'mass2': pct(N['cov2d']['mass2']),
    'in1_lo': str(round(min(a for a, b in inside) * 200)), 'in1_hi': str(round(max(a for a, b in inside) * 200)),
    'in2_lo': str(round(min(b for a, b in inside) * 200)), 'in2_hi': str(round(max(b for a, b in inside) * 200)),
    'rec_counts': and_(N['recipe']['counts']),
    'soft_a': pct(sf['g1'][0]), 'soft_b1': pct(sf['g1'][1]), 'soft_b2': pct(1 - sf['g1'][1]), 'soft_c': pct(sf['g1'][2]),
    'soft_n': str(sf['n']), 'soft_unsure': str(sf['unsure']),
    'ex_g1': '; '.join(f'{fm(x, 1)}: {r[0]:.3f}' for x, r in zip(xs, R)),
    'ex_N1': f'{ex["Nk"][0]:.3f}', 'ex_N2': f'{ex["Nk"][1]:.3f}', 'ex_pi': f'({ex["pi_new"][0]:.3f}, {ex["pi_new"][1]:.3f})',
    'ex_mu1': f'{ex["mu_new"][0]:.3f}', 'ex_mu2': f'{ex["mu_new"][1]:.3f}', 'ex_table': tbl, 'ex_g2_04': f'{R[1][1] * 100:.1f} percent',
    'em_mid': str(em['show'][4]), 'em_T': str(em['T']), 'em_ll0': fm(em['ll'][0]), 'em_llT': fm(em['ll'][-1]),
    'll_good': str(ll['good']), 'll_best': fm(ll['best']), 'll_worst': fm(ll['worst']), 'll_itmin': str(min(ll['iters'])), 'll_itmax': str(max(ll['iters'])),
    'lim_15': f'{lim["1.5"]:.3f}', 'lim_08': f'{lim["0.8"]:.3f}', 'lim_04': f'{lim["0.4"]:.4f}',
    'ct_sph': fm(ct['spherical']['ari']), 'ct_diag': fm(ct['diag']['ari']), 'ct_p_tied': str(ct['tied']['p']), 'ct_p_full': str(ct['full']['p']),
    'ct_bic_tied': f'{ct["tied"]["bic"]:.0f}', 'ct_bic_full': f'{ct["full"]["bic"]:.0f}',
    'bic_n': str(bc['n']), 'bic_kb': str(bc['kb']), 'bic_ka': str(bc['ka']), 'bic_ln': f'{math.log(bc["n"]):.2f}',
    'den_frac': pct(N['density']['frac']), 'den_out': str(N['density']['n_out']),
    'poll': f'{N["poll"][0] * 100:.0f} percent and {N["poll"][1] * 100:.0f} percent',
}
assert num['ct_p_full'] == '17' and abs(math.log(bc['n']) - float(num['bic_ln'])) < .01
s = open(os.path.join(HERE, 'sec54.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/04-gmm.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s04-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s04-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('why_ari_k', 'mix_counts', 'soft_a', 'soft_b1', 'soft_c', 'ex_g1', 'ex_pi', 'ex_mu1', 'ex_mu2', 'em_ll0', 'em_llT', 'll_good', 'll_best', 'll_worst', 'lim_15', 'ct_bic_tied', 'ct_bic_full', 'bic_ka', 'den_out', 'in1_lo', 'in1_hi'): print(' ', k, '=', num[k])
