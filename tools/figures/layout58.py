"""Section 5.8: fill sec58.tmpl.html with the computed figures (fig58.json), the widget numbers (sim58.json), icons,
cards and numbers, and write the section file.
    cd tools/figures && node sim58.js && uv run --with numpy --with scipy --with matplotlib --with scikit-learn==1.6.1 python fig58.py && python3 layout58.py && python3 secmaps.py ch05
Every number the prose quotes is formatted here from those files; the few literals the prose states directly are checked."""
import json, math, os, re
from units import ic, card
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '../..')
F = json.load(open(os.path.join(HERE, 'fig58.json'))); N = F['_num']
S = json.load(open(os.path.join(HERE, 'sim58.json')))
D53 = json.load(open(os.path.join(HERE, 'fig53.json')))['_num']['dims']

f2 = lambda v: f'{v:.2f}'
B, Mk, nb, th, ex, K, sc, dm, lf, io, isc, sv, rc, ev = (N[k] for k in ('base', 'mask', 'nb', 'three', 'ex', 'k', 'scale', 'dims', 'lof', 'iso', 'iscore', 'svm', 'recon', 'eval'))
s2 = S['seed2']; seeds = S['seeds'].values()
num = {
    'k_ctx': f"{N['kinds']['ctx']:.0f}", 'k_lo': f"{N['kinds']['lo']:.0f}", 'k_hi': f"{N['kinds']['hi']:.0f}", 'k_night': f"{N['kinds']['night']:.0f}",
    'b_n': f"{B['n']:,}", 'b_fraud': f"{B['fraud']:,.0f}", 'b_tp': f"{B['tp']:,.0f}", 'b_fp': f"{B['fp']:,.0f}", 'b_alarms': f"{B['alarms']:,.0f}", 'b_prec1': f"{100 * B['prec']:.1f}\\%",
    'm_mu': f"{Mk['mu']:.1f}", 'm_sd': f"{Mk['sd']:.1f}", 'm_z': f2(Mk['z50']), 'm_zmax': f2(Mk['zmax9']), 'm_med': f"{Mk['med']:g}", 'm_mad': f"{Mk['mad']:g}", 'm_rz': f"{Mk['rz']:.0f}",
    'nb_k': str(nb['k']), 'nb_dN': f2(nb['dN']), 'nb_dO': f2(nb['dO']), 'nb_cN': f2(nb['cN']), 'nb_cO': f2(nb['cO']), 'nb_ratio': f"{nb['ratio']:.0f}",
    'th_glob': str(th['hits']['glob']), 'th_gapglob': str(th['gap']['glob']),
    'ex_d1': f2(ex['d_far'][0]), 'ex_d2': f2(ex['d_far'][1]), 'ex_d4': f2(ex['d_far'][3]), 'ex_ratio': f"{ex['s'][4] / ex['thr']:.1f}",
    'ex_c4': f2(ex['dcen4']), 'ex_far': f"{ex['far_to_c4']:.1f}",
    'k_pair1': f2(K['pair1'][0]), 'k_r1': str(K['r1'][0]), 'k_r5': f"{K['r5'][0]} and {K['r5'][1]}", 'k_hits1': str(K['hits1']),
    'sc_n': str(sc['n']), 'sc_sdT': f"{sc['sdT']:.1f}", 'sc_sdP': f"{sc['sdP']:.0f}", 'sc_T': f"{sc['T']:.0f}", 'sc_zT': f"{sc['zT']:.1f}", 'sc_rank': str(sc['rank_raw']),
    **{f'd_d{d}': str(d) for d in (10, 20, 50)}, **{f'd_h{d}': f"{h:g}" for d, h in zip(dm['ds'], dm['hits']) if d in (10, 20, 50)},
    'd_53': f"{D53['contrast'][-1] * 100:.0f} percent",
    'lof_dP': f2(lf['dP']), 'lof_dT': f2(lf['dT']), 'lof_P': f"{lf['lofP']:.1f}", 'lof_T': f"{lf['lofT']:.1f}", 'lof_max': f"{lf['others_max']:.1f}", 'lof_more': str(lf['loose_more']), 'lof_n': str(lf['n_loose']),
    'i_nO': str(io['nO']), 'i_nN': str(io['nN']), 'i_aO': f"{io['avgO']:.1f}", 'i_aN': f"{io['avgN']:.1f}",
    'is_c': f2(isc['c']), 'is_s4': f2(isc['s4']), 'is_s12': f2(isc['s12']),
    's_ztp': {7: 'seven', 6: 'six'}[s2['z']['tp']], 's_far': f"{min(s2['iso']['farSplits'])} to {max(s2['iso']['farSplits'])}", 's_norm': str(s2['iso']['normalMedian']),
    's_isogap': str(s2['iso']['gapRank']), 's_fp': f"{min(v['k5fp'] for v in seeds)} to {max(v['k5fp'] for v in seeds)}",
    's_isorange': f"{min(v['isoGapRank'] for v in seeds)} and {max(v['isoGapRank'] for v in seeds)}",
    'sv_c0': str(sv['runs'][0]['caught']), 'sv_cm': {8: 'eight'}[sv['runs'][1]['caught']], 'sv_om': str(sv['runs'][1]['out_train']), 'sv_o1': str(sv['runs'][2]['out_train']),
    'r_zA': f"{rc['zA']:.1f}", 'r_eA': f"{rc['eA']:.0f}", 'r_emax': f"{rc['emax']:.1f}", 'r_zB': f"{rc['zB']:.1f}", 'r_eB': f2(rc['eB']), 'r_p56': f"{rc['p56']:.1f}",
    'e_n05': str(ev['t05'][2]), 'e_p05': f2(ev['t05'][0]), 'e_r2': str(round(8 * ev['t2'][1])),
}
# ------------------------------------------------------------------ literals and qualitative claims in the prose, checked
assert round(100 * B['prec']) == 9                                                     # "9% precision" (speaker note), grid
assert Mk['zmax9'] < 3 and round(Mk['zmax9'], 2) == round(math.sqrt(8), 2)           # "fewer than 10 values ... cannot reach 3"
c = N['cell']; assert c['z']['gap_rank'] == 120 and all(c['k1_pair'])                  # Python cell prose: gap ranked last, 1-NN loses the pair
assert th['hits']['kth'] == th['hits']['cent'] == th['hits']['mean'] == 8             # "the first two (and the average) find all eight"
assert ex['s'][:4] == [1, 1, 1, 1] and ex['med'] == 1 and ex['thr'] == 3               # worked example literals
assert K['r1'][0] == K['r1'][1]                                                        # "both ... rank r1"
assert dm['hits'][0] == 8                                                              # "with no extra features all 8"
assert lf['lofP'] > 3 and abs(lf['lofT'] - 1) < .1 and lf['loose_more'] > 0             # LOF near 1 inside a group
assert io['nO'] < io['nN']
assert round(isc['c'], 2) == 10.24 and round(isc['s4'], 2) == .76 and round(isc['s12'], 2) == .44
z = s2['z']; assert z['gapRank'] == 120 and z['fp'] == 0 and s2['k5']['tp'] == 8 and s2['k5']['fp'] == 0   # sim notes
assert 117 in s2['k1']['missed'] and 118 in s2['k1']['missed'] and 119 in s2['k1']['missed'] and s2['k1']['tp'] == 5
assert s2['lowest']['z'] and not s2['lowest']['k5'] and not s2['lowest']['iso']        # predict answer: index 0 (z-score)
assert all(v['zMissesGap'] and v['k5All'] and v['k1LosesPair'] for v in seeds)          # "New data" speaker note
r0, rm, r1 = sv['runs']; assert not r0['gap'] and rm['caught'] == 8 and r1['out_train'] > 8   # "more false alarms than the eight real ones"
assert rc['eA'] > 10 * rc['emax'] and rc['eB'] < rc['emax'] and rc['zA'] < 2 and rc['zB'] > 3 and round(rc['p56'], 1) == .2
assert ev['t1'][:2] == [1, 1] and ev['t1'][2] == 8 and ev['t05'][1] == 1 and ev['t2'][0] == 1   # eval prose

s = open(os.path.join(HERE, 'sec58.tmpl.html')).read()
s = re.sub(r'\{\{FIG:(\w+)\}\}', lambda m: F[m.group(1)], s)
s = re.sub(r'\{\{IC:(\w+)\}\}', lambda m: ic(m.group(1)), s)
s = re.sub(r'\{\{CARD:([^}]*)\}\}', lambda m: card(*m.group(1).split('|')), s)
s = re.sub(r'\{\{NUM:(\w+)\}\}', lambda m: num[m.group(1)], s)
assert '{{' not in s, re.findall(r'\{\{[^}]*\}\}', s)
out = os.path.join(ROOT, 'site/lectures/ch05/08-anomaly-detection.html')
if os.path.exists(out):   # keep the generated mind map (secmaps.py writes it)
    old = open(out).read()
    m = re.search(r'<section class="unit" data-id="c05-s08-glance".*?</section>', old, re.S)
    if m: s = re.sub(r'<section class="unit" data-id="c05-s08-glance".*?</section>', lambda _: m.group(0), s, flags=re.S)
open(out, 'w').write(s)
print('wrote', out, len(s))
for k in ('m_z', 'nb_ratio', 'th_glob', 'k_r1', 'k_r5', 'sc_rank', 'd_h50', 'lof_P', 'lof_T', 'i_aO', 'i_aN', 's_fp', 's_isorange', 'sv_o1', 'r_eA', 'e_p05'): print(' ', k, '=', num[k])
