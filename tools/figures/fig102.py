"""Figures for Section 10.2 (value functions and the Bellman equation). Every number drawn is computed here.
Run:  python3 tools/figures/fig102.py   -> tools/figures/fig102.json  {name: svg}
Same grid world and rules as Section 10.1 (fig101.py): slippery moves go as intended with probability 0.8 and sideways
with 0.1 each; the reward is that of the cell entered (+10 goal, -10 pit, -1 otherwise, also after a bump).
All sweeps are synchronous: each new value is computed from the previous sweep's values."""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig101 import grid, arrow, box, path_arrow, COLS, ROWS, START, GOAL, PIT, WALL

M = [(0, -1), (1, 0), (0, 1), (-1, 0)]
U, R, D, L = 0, 1, 2, 3
NT = [(c, r) for r in range(ROWS) for c in range(COLS) if (c, r) not in (WALL, GOAL, PIT)]
num = lambda v, d=2: ('−' if v < -0.5 * 10 ** -d else '') + f'{abs(v):.{d}f}'


def mv(s, d):
    n = (s[0] + M[d][0], s[1] + M[d][1])
    return s if not (0 <= n[0] < COLS and 0 <= n[1] < ROWS) or n == WALL else n


def outs(s, a, slip):
    ds = [(a, 0.8), ((a + 1) % 4, 0.1), ((a + 3) % 4, 0.1)] if slip else [(a, 1.0)]
    res = []
    for d, p in ds:
        n = mv(s, d)
        res.append((p, n, 10 if n == GOAL else -10 if n == PIT else -1, n in (GOAL, PIT)))
    return res


def q(V, s, a, slip, g=0.9):
    return sum(p * (r + (0 if done else g * V[n])) for p, n, r, done in outs(s, a, slip))


def sweep(V, slip, pol=None, g=0.9):
    new = {s: (sum(pa * q(V, s, a, slip, g) for a, pa in enumerate(pol[s]) if pa) if pol else max(q(V, s, a, slip, g) for a in range(4))) for s in NT}
    return new, max(abs(new[s] - V[s]) for s in NT)


def solve(slip, pol=None, tol=1e-12):
    V, k, hist = {s: 0.0 for s in NT}, 0, []
    while True:
        V, d = sweep(V, slip, pol); k += 1; hist.append(d)
        if d < tol: return V, k, hist


det = lambda m: {s: [1.0 if a == m[s] else 0.0 for a in range(4)] for s in NT}
RAND = {s: [0.25] * 4 for s in NT}
TOPM = {(0, 2): U, (0, 1): U, (0, 0): R, (1, 0): R, (2, 0): R, (1, 2): L, (2, 2): L, (3, 2): L, (2, 1): U}
MIDM = {(0, 2): R, (1, 2): R, (2, 2): U, (2, 1): U, (2, 0): R, (0, 1): U, (0, 0): R, (1, 0): R, (3, 2): L}
V_RAND = solve(True, RAND)[0]
V_TOP = solve(True, det(TOPM))[0]
V_MID = solve(True, det(MIDM))[0]
V_STAR, K_STAR, H_STAR = solve(True)
V_RAND_K, H_RAND = solve(True, RAND)[1:]
BEST = {s: [a for a in range(4) if q(V_STAR, s, a, True) >= max(q(V_STAR, s, b, True) for b in range(4)) - 1e-9] for s in NT}
CHECK = {}
FIG = {}


def tint(x, y, cs, v, scale=10):
    if abs(v) < 1e-9: return ''
    col = 'p-green' if v > 0 else 'p-rose'
    return f'<g class="{col}"><rect class="pd" x="{x+4}" y="{y+4}" width="{cs-8}" height="{cs-8}" rx="3" style="fill-opacity:{min(1, abs(v)/scale)*0.45:.3f}"/></g>'


def small_arrow(cx, cy, a, L=9, w=2.2, head=5):
    dx, dy = M[a]
    return arrow(cx - dx * L * 0.2, cy - dy * L * 0.2, cx + dx * L, cy + dy * L, w, head)


def value_grid(x0, y0, cs, V, acts=None, fs=14, label=True, d=2):
    o = [grid(x0, y0, cs, label)]
    for s in NT:
        x, y = x0 + s[0] * cs, y0 + s[1] * cs
        o.append(tint(x, y, cs, V[s]))
        ty = y + cs / 2 + (fs * 0.35 if not acts else -cs * 0.08)
        o.append(f'<text x="{x + cs/2:.1f}" y="{ty:.1f}" text-anchor="middle" style="font:700 {fs}px var(--ui);fill:var(--ink)">{num(V[s], d)}</text>')
        if acts and s in acts:
            o.append('<g class="p-purple">' + ''.join(small_arrow(x + cs / 2, y + cs * 0.74, a) for a in acts[s]) + '</g>')
    return ''.join(o)


def svg(name, vb, aria, body):
    return f'<svg data-fig="{name}" class="fig big" viewBox="{vb}" role="img" aria-label="{aria}">{body}</svg>'


# ---- the value of every state for two policies (slippery world)
def vmap():
    cs = 66
    o = ['<g class="p-slate"><text class="pt h" x="20" y="22">Random policy</text></g><text class="sm" x="20" y="38">every move with probability 1/4</text>',
         value_grid(20, 48, cs, V_RAND, fs=14),
         '<g class="p-purple"><text class="pt h" x="340" y="22">Along the top</text></g><text class="sm" x="340" y="38">the route of Section 10.1, slippery world</text>',
         value_grid(340, 48, cs, V_TOP, acts={s: [TOPM[s]] for s in NT}, fs=14)]
    CHECK['vmap'] = (V_RAND[START], V_TOP[START])
    aria = ('Two copies of the grid world with a value in every cell, slippery world, gamma 0.9. Random policy: every value is negative, from '
            f'{num(V_RAND[(2,0)])} next to the goal to {num(V_RAND[(3,2)])} under the pit; the start is worth {num(V_RAND[START])}. '
            f'Along the top: the start is worth {num(V_TOP[START])}, the cell left of the goal {num(V_TOP[(2,0)])}, the cell under the pit {num(V_TOP[(3,2)])}.')
    return svg('vmap', '0 0 640 254', aria, ''.join(o))


# ---- action values in one cell: the cell left of the pit, best policy, slippery world
def qcell():
    s = (2, 1); qs = [q(V_STAR, s, a, True) for a in range(4)]
    x0, y0, S = 200, 26, 180; cx, cy = x0 + S / 2, y0 + S / 2
    tri = {U: [(x0, y0), (x0 + S, y0), (cx, cy)], R: [(x0 + S, y0), (x0 + S, y0 + S), (cx, cy)],
           D: [(x0, y0 + S), (x0 + S, y0 + S), (cx, cy)], L: [(x0, y0), (x0, y0 + S), (cx, cy)]}
    lab = {U: (cx, y0 + 40), R: (x0 + S - 38, cy + 5), D: (cx, y0 + S - 30), L: (x0 + 38, cy + 5)}
    name = ['up', 'right', 'down', 'left']
    o = []
    for a in range(4):
        col = 'p-green' if qs[a] > 0 else 'p-rose'
        pts = ' '.join(f'{x:.0f},{y:.0f}' for x, y in tri[a])
        o.append(f'<g class="{col}"><polygon class="pf" points="{pts}" style="fill-opacity:{min(1, abs(qs[a])/10)*0.8+0.1:.2f}"/></g>')
        lx, ly = lab[a]
        o.append(f'<text x="{lx:.0f}" y="{ly:.0f}" text-anchor="middle" style="font:700 15px var(--ui);fill:var(--ink)">{num(qs[a])}</text>'
                 f'<text class="sm" x="{lx:.0f}" y="{ly + 15:.0f}" text-anchor="middle">{name[a]}</text>')
    o.append(f'<rect x="{x0}" y="{y0}" width="{S}" height="{S}" rx="4" style="fill:none;stroke:var(--line);stroke-width:2"/>')
    # where the cell is: a mini grid on the left
    o.append(grid(20, 60, 36, label=False))
    o.append(f'<rect x="{20 + 2*36 + 1}" y="{60 + 36 + 1}" width="34" height="34" rx="4" style="fill:none;stroke:var(--p-gold);stroke-width:3"/>')
    o.append('<text class="sm" x="20" y="52">the cell left of the pit</text>')
    o.append(f'<path d="M{20 + 3*36 + 4},{60 + 36 + 18} L{x0 - 8},{cy}" style="stroke:var(--p-gold);stroke-width:1.6;stroke-dasharray:4 3;fill:none"/>')
    best = max(range(4), key=lambda a: qs[a])
    o.append(f'<g class="p-purple"><text class="pt h" x="410" y="70">q(s, a): one value per action</text></g>'
             f'<text class="sm" x="410" y="94">Up is best: {num(qs[best])}.</text>'
             f'<text class="sm" x="410" y="112">Right is the pit: {num(qs[R])}.</text>'
             f'<text class="sm" x="410" y="130">Left bumps into the wall: {num(qs[L])}.</text>'
             f'<g class="p-teal"><text class="pt h" x="410" y="164">v*(s) = the largest q</text></g>'
             f'<text class="sm" x="410" y="182">= {num(qs[best])}</text>')
    CHECK['qcell'] = qs
    aria = ('One cell, the one left of the pit, split into four triangles, one per action, slippery world, best policy, gamma 0.9. '
            f'Up {num(qs[U])}, right {num(qs[R])} (into the pit), down {num(qs[D])}, left {num(qs[L])} (into the wall). The value of the cell is the largest, {num(qs[best])}.')
    return svg('qcell', '0 0 640 236', aria, ''.join(o))


# ---- backup diagrams: expectation (v_pi) and optimality (v*)
def backup(opt):
    o = []
    sx, sy = 200, 34
    acts = [110, 200, 290]; ay = 112; ny = 196
    o.append(f'<g class="p-teal"><circle class="pf" cx="{sx}" cy="{sy}" r="17" style="stroke-width:2.4"/><text class="pt h" x="{sx}" y="{sy+5}" text-anchor="middle">s</text></g>')
    for i, ax in enumerate(acts):
        o.append(f'<line x1="{sx}" y1="{sy+17}" x2="{ax}" y2="{ay-8}" style="stroke:var(--ink-2);stroke-width:1.8"/>')
        o.append(f'<g class="p-purple"><circle class="pd" cx="{ax}" cy="{ay}" r="8"/></g>')
        for j, dx in enumerate((-30, 0, 30)):
            nx = ax + dx
            o.append(f'<line x1="{ax}" y1="{ay+8}" x2="{nx}" y2="{ny-14}" style="stroke:var(--ink-2);stroke-width:1.4"/>')
            o.append(f'<g class="p-teal"><circle class="pf" cx="{nx}" cy="{ny}" r="13"/></g>')
        o.append(f'<text class="sm" x="{ax}" y="{ny+34}" text-anchor="middle">s′ and r</text>')
    if opt:
        o.append(f'<path d="M{acts[0]+10},{ay-22} Q{sx},{ay-58} {acts[2]-10},{ay-22}" style="fill:none;stroke:var(--p-gold);stroke-width:2.6"/>')
        o.append(f'<g class="p-gold"><text class="pt h" x="{sx+44}" y="{ay-44}">max</text></g>')
    else:
        o.append(f'<g class="p-purple"><text class="pt sm" x="{(sx+acts[0])/2-34}" y="{(sy+ay)/2}" style="font-weight:700">π(a|s)</text></g>')
    o.append(f'<g class="p-blue"><text class="pt sm" x="{acts[2]+36}" y="{(ay+ny)/2+4}" style="font-weight:700">p(s′|s,a)</text></g>')
    # legend on the right
    lx = 440
    o.append(f'<g class="p-teal"><circle class="pf" cx="{lx}" cy="40" r="9"/></g><text class="sm" x="{lx+18}" y="44">a state</text>')
    o.append(f'<g class="p-purple"><circle class="pd" cx="{lx}" cy="70" r="6"/></g><text class="sm" x="{lx+18}" y="74">an action</text>')
    if opt:
        o.append(f'<text class="h" x="{lx-10}" y="112">Best action:</text><text class="sm" x="{lx-10}" y="130">the largest over actions,</text>'
                 f'<text class="sm" x="{lx-10}" y="148">then the average over</text><text class="sm" x="{lx-10}" y="166">where the move lands.</text>')
    else:
        o.append(f'<text class="h" x="{lx-10}" y="112">Two averages:</text><text class="sm" x="{lx-10}" y="130">over the actions the policy</text>'
                 f'<text class="sm" x="{lx-10}" y="148">picks, then over where</text><text class="sm" x="{lx-10}" y="166">each move lands.</text>')
    name = 'backupmax' if opt else 'backup'
    aria = ('Backup diagram. A state s at the top branches into three actions; each action branches into three possible next states with their rewards. '
            + ('An arc marked max joins the action branches: the value of s is the largest, over actions, of the average over next states.' if opt
               else 'The value of s is the average over the actions, weighted by the policy pi(a|s), of the average over the next states, weighted by p(s prime | s, a).'))
    return svg(name, '0 0 640 246', aria, ''.join(o))


# ---- the first five sweeps of policy evaluation, deterministic world, along the top
def ripple():
    V = {s: 0.0 for s in NT}; P = det(TOPM); o = []; cs = 46; seq = []
    pos = [(10, 22), (228, 22), (446, 22), (10, 196), (228, 196)]
    for k in range(1, 6):
        V, _ = sweep(V, False, P); seq.append(V[START])
        x0, y0 = pos[k - 1]
        o.append(f'<text class="h" x="{x0}" y="{y0 - 6}">sweep {k}</text>')
        o.append(value_grid(x0, y0, cs, V, fs=12.5, label=False, d=2 if k < 5 else 2))
    o.append('<g class="p-gold"><text class="pt h" x="446" y="236">One cell per sweep</text></g>'
             '<text class="sm" x="446" y="256">The +10 moves one cell back</text><text class="sm" x="446" y="273">along the route in each sweep.</text>'
             '<text class="sm" x="446" y="296">The start first feels the goal</text><text class="sm" x="446" y="313">in sweep 5.</text>')
    CHECK['ripple'] = seq
    aria = ('Five small copies of the grid, the values after sweeps 1 to 5 of evaluating the policy along the top in the deterministic world, starting from zero. '
            'After sweep 1 only the cell left of the goal is positive (10); each sweep one more cell on the route turns positive; the start is '
            + ', '.join(num(v) for v in seq) + ' after sweeps 1 to 5.')
    return svg('ripple', '0 0 640 340', aria, ''.join(o))


# ---- convergence: the largest change per sweep, log scale
def converge():
    x0, x1, y0, y1 = 60, 620, 20, 190; kmax = 60; lo, hi = -12, 1
    X = lambda k: x0 + (k - 1) / (kmax - 1) * (x1 - x0)
    Y = lambda v: y0 + (hi - math.log10(max(v, 10 ** lo))) / (hi - lo) * (y1 - y0)
    o = [f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" style="stroke:var(--line);stroke-width:1.4"/>']
    for e in range(lo, hi + 1, 3):
        o.append(f'<line x1="{x0}" y1="{Y(10**e):.1f}" x2="{x1}" y2="{Y(10**e):.1f}" style="stroke:var(--line);stroke-width:1;stroke-dasharray:2 4"/>'
                 f'<text class="sm" x="{x0-6}" y="{Y(10**e)+4:.1f}" text-anchor="end">10<tspan dy="-5" style="font-size:.75em">{e}</tspan></text>')
    for k in (1, 10, 20, 30, 40, 50, 60):
        o.append(f'<text class="sm" x="{X(k):.1f}" y="{y1+16}" text-anchor="middle">{k}</text>')
    o.append(f'<text class="sm" x="{(x0+x1)/2}" y="{y1+34}" text-anchor="middle">sweep</text>')
    for hist, col, lab in ((H_STAR, 'p-gold', 'value iteration'), (H_RAND, 'p-purple', 'evaluating the random policy')):
        pts = ' '.join(f'{X(k+1):.1f},{Y(v):.1f}' for k, v in enumerate(hist[:kmax]))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6"/></g>')
    ref = ' '.join(f'{X(k):.1f},{Y(10 * 0.9 ** k):.1f}' for k in range(1, kmax + 1))
    o.append(f'<polyline points="{ref}" style="fill:none;stroke:var(--ink-2);stroke-width:1.4;stroke-dasharray:5 4"/>')
    o.append(f'<g class="p-gold"><text class="pt h" x="{X(K_STAR)+6:.1f}" y="{Y(H_STAR[-1])-6:.1f}">value iteration: {K_STAR} sweeps</text></g>')
    o.append(f'<g class="p-purple"><text class="pt h" x="{X(22):.1f}" y="{Y(H_RAND[21])+24:.1f}">random policy</text></g>')
    o.append(f'<text class="sm" x="{X(46):.1f}" y="{Y(10*0.9**46)-10:.1f}">reference 10 × 0.9ᵏ</text>')
    CHECK['converge'] = (K_STAR, V_RAND_K, H_STAR[:3])
    aria = (f'Line chart, log scale, of the largest change in any value per sweep, slippery world, gamma 0.9. Value iteration falls from {H_STAR[0]:.1f} to below 10 to the minus 12 in {K_STAR} sweeps; '
            f'evaluating the random policy falls more slowly and needs {V_RAND_K} sweeps. A dashed reference line falls by a factor 0.9 per sweep: both curves stay below it.')
    return svg('converge', '0 0 640 236', aria, ''.join(o))


# ---- the best policy in the slippery world, with the cells where it differs from 'along the top'
def optimal():
    cs = 74; x0, y0 = 20, 20
    o = [value_grid(x0, y0, cs, V_STAR, acts=BEST, fs=15)]
    diff = [s for s in NT if BEST[s] != [TOPM[s]]]
    for s in diff:
        o.append(f'<rect x="{x0 + s[0]*cs + 2}" y="{y0 + s[1]*cs + 2}" width="{cs-4}" height="{cs-4}" rx="4" style="fill:none;stroke:var(--p-gold);stroke-width:3;stroke-dasharray:6 4"/>')
    lx = 350
    rows = [('p-gold', 'Best policy', V_STAR[START]), ('p-purple', 'Along the top', V_TOP[START]), ('p-slate', 'Past the pit', V_MID[START]), ('p-rose', 'Random', V_RAND[START])]
    o.append(f'<text class="h" x="{lx}" y="34">Value of the start</text>')
    for i, (col, name, v) in enumerate(rows):
        y = 62 + i * 30
        o.append(f'<g class="{col}"><rect class="pd" x="{lx}" y="{y-13}" width="14" height="14" rx="3"/><text class="pt h" x="{lx+22}" y="{y}">{name}</text><text class="pt h" x="{lx+190}" y="{y}" text-anchor="end">{num(v)}</text></g>')
    o.append(f'<text class="sm" x="{lx}" y="{62+4*30+6}">Dashed cells: here the best policy differs</text>'
             f'<text class="sm" x="{lx}" y="{62+4*30+22}">from "along the top". After a slip into</text>'
             f'<text class="sm" x="{lx}" y="{62+4*30+38}">the bottom row it goes on past the pit</text>'
             f'<text class="sm" x="{lx}" y="{62+4*30+54}">instead of going back.</text>')
    CHECK['optimal'] = (V_STAR[START], V_TOP[START], V_MID[START], diff)
    aria = (f'The grid world, slippery, gamma 0.9, with the optimal value and the best action in every cell. The start is worth {num(V_STAR[START])}, against {num(V_TOP[START])} '
            f'for the route along the top, {num(V_MID[START])} past the pit and {num(V_RAND[START])} for the random policy. The best policy goes up from the start and along the top, '
            'but in the two middle cells of the bottom row it goes right and then up past the pit, where "along the top" goes back left.')
    return svg('optimal', '0 0 640 262', aria, ''.join(o))


# ---- policy iteration: evaluate, improve, repeat; from "always left", slippery world
def picycle():
    pol = {s: L for s in NT}; seq = []
    while True:
        V = solve(True, det(pol))[0]; seq.append(V[START])
        new = {}
        for s in NT:
            qs = [q(V, s, a, True) for a in range(4)]; m = max(qs)
            new[s] = pol[s] if qs[pol[s]] >= m - 1e-9 else qs.index(m)
        if new == pol: break
        pol = new
    o = [box(20, 30, 200, 60, 'p-teal', 'Evaluate', 'compute v_π for the policy'), box(20, 150, 200, 60, 'p-gold', 'Improve', 'act greedily on v_π')]
    o.append(path_arrow([(220, 60), (262, 60), (262, 180), (228, 180)], 'p-teal', 2.4, 8))
    o.append(path_arrow([(20, 180), (-0 + 4, 180), (4, 60), (12, 60)], 'p-gold', 2.4, 8))
    bx0, by0, H = 320, 196, 150; bw = 44; lo, hi = -10, 2
    Yv = lambda v: by0 - (v - lo) / (hi - lo) * H
    o.append(f'<text class="h" x="{bx0}" y="22">V(start) of each policy</text>')
    o.append(f'<line x1="{bx0}" y1="{Yv(0):.1f}" x2="{bx0 + len(seq)*(bw+8)}" y2="{Yv(0):.1f}" style="stroke:var(--line);stroke-width:1.2"/>'
             f'<text class="sm" x="{bx0-6}" y="{Yv(0)+4:.1f}" text-anchor="end">0</text>'
             f'<text class="sm" x="{bx0-6}" y="{Yv(-10)+4:.1f}" text-anchor="end">−10</text>')
    for i, v in enumerate(seq):
        x = bx0 + i * (bw + 8); col = 'p-green' if v > 0 else 'p-rose'
        y, h = (Yv(v), Yv(0) - Yv(v)) if v > 0 else (Yv(0), Yv(v) - Yv(0))
        o.append(f'<g class="{col}"><rect class="pd" x="{x}" y="{y:.1f}" width="{bw}" height="{max(h, 1.5):.1f}" rx="3"/></g>'
                 f'<text class="sm" x="{x + bw/2}" y="{(Yv(v) - 6) if v > 0 else (Yv(0) - 6):.1f}" text-anchor="middle" style="font-weight:700">{num(v)}</text>'
                 f'<text class="sm" x="{x + bw/2}" y="{by0 + 18}" text-anchor="middle">{i + 1}</text>')
    o.append(f'<text class="sm" x="{bx0}" y="{by0 + 36}">policy 1 = "always left"; policy {len(seq)} is optimal</text>')
    CHECK['picycle'] = seq
    aria = ('Policy iteration as a cycle: evaluate the policy, then improve it by acting greedily on its values, and repeat. '
            f'Starting from always moving left in the slippery world, the start cell is worth {", ".join(num(v) for v in seq)} for policies 1 to {len(seq)}; '
            'the last policy no longer changes and is optimal.')
    return svg('picycle', '0 0 640 244', aria, ''.join(o))


FIG['vmap'] = vmap()
FIG['qcell'] = qcell()
FIG['backup'] = backup(False)
FIG['backupmax'] = backup(True)
FIG['ripple'] = ripple()
FIG['converge'] = converge()
FIG['optimal'] = optimal()
FIG['picycle'] = picycle()

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig102.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in CHECK.items(): print(k, v if not isinstance(v, (list, tuple)) else [round(x, 4) if isinstance(x, float) else x for x in v])
    print('V* start', round(V_STAR[START], 4), 'sweeps', K_STAR, '| random eval sweeps', V_RAND_K, '| best', {f'{s}': BEST[s] for s in NT})
    for k, v in FIG.items(): print(k, len(v))
