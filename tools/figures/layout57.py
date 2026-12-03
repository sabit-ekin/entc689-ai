"""Section 5.7: fill sec57.tmpl.html with the computed figures (fig57.json), the widget numbers (sim57.json), icons,
cards and numbers, and write the section file.
    cd tools/figures && node sim57.js && uv run --with numpy --with scikit-learn==1.6.1 --with umap-learn==0.6.0 python fig57.py && python3 layout57.py && python3 secmaps.py ch05
Every number the prose quotes is formatted here from those two files; the few literals the prose states directly are checked."""
import json, os, re
from units import ic, card
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig57.json'))); N = F['_num']
S = json.load(open(os.path.join(HERE, 'sim57.json')))

pct = lambda v: f'{100 * v:.0f}%'
C, U = S['clusters'], S['unequal']
num = {
    'straight': f"{N['curved']['straight']:.1f}", 'arc': f"{N['curved']['arc']:.1f}", 'ratio': f"{N['curved']['ratio']:.1f}",
    'c_n': f"{N['curved']['n']:,}", 'c_evr': pct(N['curved']['evr']), 'c_kp': pct(N['curved']['kept_pca']), 'c_ku': pct(N['curved']['kept_umap']), 'c_ord': f"{N['curved']['order']:.2f}",
    'st_n': str(N['steps']['n']), 'st_within': pct(N['steps']['within']), 'st_kl0': f"{N['steps']['kl0']:.2f}", 'st_kl1': f"{N['steps']['kl1']:.2f}",
    'tail_ratio': f"{N['tail']['ratio']:.0f}", 'tail_s3': f"{N['tail']['s3']:.3f}", 'tail_g3': f"{N['tail']['g3']:.3f}",
    'p_n': str(N['perp']['n']), **{f'pk{p}': pct(k) for p, k in zip(N['perp']['ps'], N['perp']['kept'])},
    'us_n': str(N['umap_steps']['n']), 'us_k': str(N['umap_steps']['k']), 'us_nn': str(N['umap_steps']['nn']),
    'us_mid': str(N['umap_steps']['mid']), 'us_epochs': str(N['umap_steps']['epochs']),
    'st_runs': {2: 'two', 3: 'three', 4: 'four'}[N['stab']['runs']], 'st_runs_cap': {2: 'Two', 3: 'Three', 4: 'Four'}[N['stab']['runs']],
    'st_u': pct(N['stab']['umap']), 'st_t': pct(N['stab']['tsne']), 'st_tr': pct(N['stab']['tsne_rand']), 'us_edges': f"{N['umap_steps']['edges']:,}", 'us_cross': str(N['umap_steps']['cross']),
    'up_k': ' to '.join(pct(v) for v in (min(N['umap_params']['kept']), max(N['umap_params']['kept']))),
    'vs_n': f"{N['vs']['n']:,}", 'vs_tr': f"{N['vs']['ntr']:,}", 'vs_te': str(N['vs']['nte']), 'vs_acc': pct(N['vs']['acc_new']),
    'vs_kt': pct(N['vs']['kept_tsne']), 'vs_ku': pct(N['vs']['kept_umap']),
    's_evr': pct(C['evr']), 's_pk': pct(C['pcaKept']), 's_tk': pct(C['kept20']), 's_k2': pct(C['kept2']),
    'r_pk': pct(S['roll']['pcaKept']), 'r_tk': pct(S['roll']['tsneKept']),
    'u_evr': pct(U['evr']),
    'u_prad': ', '.join(f'{v:.2f}' for v in U['pca']['rad']), 'u_trad': ', '.join(f'{v:.1f}' for v in U['tsne']['rad']),
    'u_pd': ', '.join(f"{U['pca'][k]:.0f}" for k in ('d01', 'd02', 'd12')), 'u_td': ', '.join(f"{U['tsne'][k]:.0f}" for k in ('d01', 'd02', 'd12')),
}
# literals in the prose: the predict question (spreads 0.4, 2, 1), the perplexity range, three-point example
assert num['tail_ratio'] == '9' and num['straight'] == '6.3' and num['arc'] == '59.6'
assert N['perp']['kept'][0] < N['perp']['kept'][1] < N['perp']['kept'][2] > N['perp']['kept'][3]          # "drops back at 100"
assert max(N['umap_params']['kept']) - min(N['umap_params']['kept']) < .05                                 # "about the same in all four"
assert abs(N['vs']['kept_tsne'] - N['vs']['kept_umap']) < .1                                               # "a similar share"
tr, pr = U['tsne']['rad'], U['pca']['rad']
assert max(tr) / min(tr) < 1.5 and max(pr) / min(pr) > 5                                                   # "nearly the same size" vs true proportions
assert U['pca']['d02'] > 5 * U['pca']['d01'] and U['tsne']['d02'] < 1.5 * U['tsne']['d01']               # "the far group is no longer far"
assert N['stab']['umap'] < N['stab']['tsne_rand'] < N['stab']['tsne'] and N['stab']['n'] == N['perp']['n']   # "not more stable", same 600 images
assert C['kept2'] < C['kept20'] and S['roll']['tsneKept'] > S['roll']['pcaKept']
import math
e = [math.exp(-1 / 2), math.exp(-9 / 2)]; assert round(e[0] / sum(e), 3) == .982                            # three points 0, 1, 3, sigma 1
H = -sum(p * math.log(p) for p in (e[0] / sum(e), e[1] / sum(e))); assert round(math.exp(H), 2) == 1.09   # its perplexity

s = open(os.path.join(HERE, 'sec57.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{CARD:([^}]*)\}\}', lambda m: card(*m.group(1).split('|')), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/07-manifold.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s07-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s07-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('us_k', 'st_u', 'st_t', 'st_tr', 'c_kp', 'c_ku', 'u_prad', 'u_trad', 'u_pd', 'u_td', 'up_k', 'vs_acc', 's_tk', 's_k2'): print(' ', k, '=', num[k])
