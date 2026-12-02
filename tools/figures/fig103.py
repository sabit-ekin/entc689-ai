"""Figures for Section 10.3 (temporal difference and Q-learning). Every number drawn is computed here.
Run:  python3 tools/figures/fig103.py   -> tools/figures/fig103.json  {name: svg}   (about a minute: many seeded runs)
The grid world and its rules are those of Sections 10.1 and 10.2 (fig101.py, fig102.py); gamma = 0.9 there.
Cliff walking is Sutton and Barto's Example 6.6: 12 x 4 cells, every move -1, a step into the cliff -100 and back to
the start (the episode goes on), the episode ends at the goal; gamma = 1, epsilon = 0.1, alpha = 0.5.
All learning curves are averages over many seeded runs (Python's random module); the numbers quoted in the text are
these averages. The browser simulations and the Python cells use other generators and show their own runs."""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig101 import grid, arrow, box, path_arrow, COLS, ROWS, START, GOAL, PIT, WALL
from fig102 import NT, M, U, R, D, L, mv, outs, q, num, tint, small_arrow, V_RAND, V_STAR, V_TOP, BEST, TOPM

CHECK, FIG = {}, {}
QS = {(s, a): q(V_STAR, s, a, True) for s in NT for a in range(4)}
PISTAR = {s: BEST[s][0] for s in NT}                   # no ties in the slippery world at gamma 0.9 (checked below)
assert all(len(b) == 1 for b in BEST.values())


def svg(name, vb, aria, body):
    return f'<svg data-fig="{name}" class="fig big" viewBox="{vb}" role="img" aria-label="{aria}">{body}</svg>'


def sample(s, a, rnd):
    u = rnd.random(); d = a if u < .8 else (a + 1) % 4 if u < .9 else (a + 3) % 4
    n = mv(s, d)
    return n, (10 if n == GOAL else -10 if n == PIT else -1), n in (GOAL, PIT), d != a


# ================= computations =================
# prediction: the random policy, slippery world; every-visit Monte Carlo with a constant step vs TD(0)
def predict(method, alpha, episodes, seed, g=0.9):
    rnd = random.Random(seed); V = {s: 0.0 for s in NT}; err = []
    for _ in range(episodes):
        s, traj = START, []
        for _ in range(100):
            n, r, d, _sl = sample(s, rnd.randrange(4), rnd)
            if method == 'td':
                V[s] += alpha * (r + (0 if d else g * V[n]) - V[s])
            traj.append((s, r)); s = n
            if d: break
        if method == 'mc':
            G = 0.0
            for s_, r in reversed(traj):
                G = r + g * G; V[s_] += alpha * (G - V[s_])
        err.append(math.sqrt(sum((V[x] - V_RAND[x]) ** 2 for x in NT) / len(NT)))
    return err


PRED_RUNS, PRED_EP = 100, 300
PRED = {}
for m, al in [('mc', 0.01), ('mc', 0.03), ('td', 0.03), ('td', 0.1)]:
    cs_ = [predict(m, al, PRED_EP, k) for k in range(PRED_RUNS)]
    PRED[(m, al)] = [sum(c[i] for c in cs_) / PRED_RUNS for i in range(PRED_EP)]


# control on the grid world: Q-learning, compared with q* of Section 10.2
def qlearn(episodes, eps, alpha, seed, cps=(), g=0.9):
    rnd = random.Random(seed); Q = {k: 0.0 for k in QS}; N = {k: 0 for k in QS}; out = {}
    for e in range(1, episodes + 1):
        s = START
        for _ in range(100):
            if rnd.random() < eps: a = rnd.randrange(4)
            else:
                m = max(Q[(s, b)] for b in range(4)); a = rnd.choice([b for b in range(4) if Q[(s, b)] == m])
            n, r, d, _sl = sample(s, a, rnd); N[(s, a)] += 1
            al = 1.0 / N[(s, a)] if alpha == '1/n' else alpha
            Q[(s, a)] += al * (r + (0 if d else g * max(Q[(n, b)] for b in range(4))) - Q[(s, a)]); s = n
            if d: break
        if e in cps:
            out[e] = (sum(abs(Q[k] - QS[k]) for k in QS) / len(QS), sum(max(range(4), key=lambda a: Q[(x, a)]) == PISTAR[x] for x in NT))
    return Q, out


QCPS = (10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
QRUNS = 10
QCONV = {}
for eps, al in [(1.0, '1/n'), (0.2, '1/n'), (1.0, 0.1)]:
    runs = [qlearn(QCPS[-1], eps, al, k, QCPS)[1] for k in range(QRUNS)]
    QCONV[(eps, al)] = {e: (sum(r[e][0] for r in runs) / QRUNS, sum(r[e][1] for r in runs) / QRUNS) for e in QCPS}
Q_ONE = qlearn(QCPS[-1], 1.0, '1/n', 0)[0]                # one run, shown as a table

# cliff walking: Q-learning and SARSA side by side
CW, CH = 12, 4
C_START, C_GOAL = (0, 3), (11, 3)


def cstep(s, a):
    n = (min(max(s[0] + M[a][0], 0), CW - 1), min(max(s[1] + M[a][1], 0), CH - 1))
    if n[1] == 3 and 1 <= n[0] <= 10: return C_START, -100, False, True
    return n, -1, n == C_GOAL, False


def cliff(method, seed, episodes=500, eps=0.1, alpha=0.5):
    rnd = random.Random(seed); Q = {(x, y, a): 0.0 for x in range(CW) for y in range(CH) for a in range(4)}; sums = []; falls = []
    def act(s):
        if rnd.random() < eps: return rnd.randrange(4)
        m = max(Q[(*s, b)] for b in range(4)); return rnd.choice([b for b in range(4) if Q[(*s, b)] == m])
    for _ in range(episodes):
        s = C_START; a = act(s); tot = 0; fl = 0
        for _ in range(10000):
            n, r, d, fell = cstep(s, a); tot += r; fl += fell
            a2 = act(n) if not d else 0
            nxt = 0 if d else (max(Q[(*n, b)] for b in range(4)) if method == 'q' else Q[(*n, a2)])
            Q[(*s, a)] += alpha * (r + nxt - Q[(*s, a)]); s, a = n, a2
            if d: break
        sums.append(tot); falls.append(fl)
    s, path = C_START, [C_START]
    for _ in range(60):
        b = max(range(4), key=lambda x: Q[(*s, x)]); s, _r, d, _f = cstep(s, b); path.append(s)
        if d: break
    return sums, falls, tuple(path)


CRUNS, CEP = 100, 500
# the same with more exploration (quoted in the text next to the simulation): last 100 of 500 episodes, 50 runs
CLIFF_EPS = {e: {m: sum(sum(cliff(m, 1000 + k, eps=e)[0][-100:]) / 100 for k in range(50)) / 50 for m in 'sq'} for e in (0.0, 0.2, 0.3)}
CLIFF = {}
for m in 'qs':
    rs = [cliff(m, k) for k in range(CRUNS)]
    avg = [sum(r[0][i] for r in rs) / CRUNS for i in range(CEP)]
    paths = {}
    for r in rs: paths[r[2]] = paths.get(r[2], 0) + 1
    modal = max(paths, key=paths.get)
    CLIFF[m] = dict(avg=avg, last=sum(avg[-100:]) / 100, falls=sum(sum(r[1][-100:]) for r in rs) / CRUNS / 100,
                    modal=modal, share=paths[modal], greedy_len=sum(len(r[2]) - 1 for r in rs) / CRUNS,
                    edge=sum(1 for r in rs if all(p[1] >= 2 for p in r[2])),
                    others=sorted(len(r[2]) - 1 for r in rs if r[2][-1] == C_GOAL and not (len(r[2]) == 18 and min(p[1] for p in r[2]) == 0)),
                    ok=sum(1 for r in rs if r[2][-1] == C_GOAL), top17=sum(1 for r in rs if r[2][-1] == C_GOAL and len(r[2]) == 18 and min(p[1] for p in r[2]) == 0))


# ================= figures =================
def node(x, y, r=13, col='p-teal', lab='', solid=False, sq=False):
    shape = (f'<rect class="{"pd" if solid else "pf"}" x="{x-r}" y="{y-r}" width="{2*r}" height="{2*r}" rx="3"/>' if sq
             else f'<circle class="{"pd" if solid else "pf"}" cx="{x}" cy="{y}" r="{r}"/>')
    t = f'<text class="pt h" x="{x}" y="{y+5}" text-anchor="middle" style="font-size:13px">{lab}</text>' if lab else ''
    return f'<g class="{col}">{shape}{t}</g>'


def line(x1, y1, x2, y2, w=1.6, col='var(--ink-2)', dash=''):
    d = f';stroke-dasharray:{dash}' if dash else ''
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" style="stroke:{col};stroke-width:{w}{d}"/>'


# ---- three ways to back up a value: dynamic programming, Monte Carlo, temporal difference
def backups3():
    o = []; G = 'var(--p-gold)'
    cols = [(110, 'p-teal', 'Dynamic programming', ['every branch, one step', 'needs the model p(s′|s, a)']),
            (325, 'p-blue', 'Monte Carlo', ['one sampled episode,', 'all the way to the end']),
            (535, 'p-purple', 'Temporal difference', ['one sampled step,', 'then the estimate V(s′)'])]
    y0 = 52
    for x, col, title, sub in cols:
        o.append(f'<g class="{col}"><text class="pt h" x="{x}" y="22" text-anchor="middle">{title}</text></g>')
        for i, t in enumerate(sub): o.append(f'<text class="sm" x="{x}" y="{234 + i*16}" text-anchor="middle">{t}</text>')
    # dynamic programming: full width, one level
    x = 110; o.append(node(x, y0, 13, 'p-teal', 's'))
    for ax in (60, 110, 160):
        o.append(line(x, y0 + 13, ax, 100 - 7))
        o.append(f'<g class="p-purple"><circle class="pd" cx="{ax}" cy="100" r="6"/></g>')
        for dx in (-16, 0, 16):
            o.append(line(ax, 106, ax + dx, 148 - 9, 1.2)); o.append(node(ax + dx, 148, 9, 'p-teal'))
    # Monte Carlo: one chain to a terminal square
    x = 325; ys = [y0, 92, 124, 156, 188]
    o.append(node(x, ys[0], 13, 'p-teal', 's'))
    for i in range(1, len(ys)):
        o.append(line(x, ys[i - 1] + (13 if i == 1 else 9), x, ys[i] - 9, 2.6, G))
        o.append(node(x, ys[i], 9, 'p-teal', sq=(i == len(ys) - 1), solid=(i == len(ys) - 1)))
        o.append(f'<g class="p-purple"><circle class="pd" cx="{x}" cy="{(ys[i-1]+ys[i])/2+2}" r="4"/></g>')
    o.append(f'<text class="sm" x="{x+22}" y="{ys[-1]+5}">end</text>')
    for dx in (-40, 40):                                     # the branches not taken, faint
        o.append(line(x, y0 + 13, x + dx, 92, 1.2, 'var(--line)', '3 3'))
    # temporal difference: one step, then the estimate
    x = 535
    o.append(node(x, y0, 13, 'p-teal', 's'))
    o.append(line(x, y0 + 13, x, 108 - 10, 2.6, G))
    o.append(f'<g class="p-purple"><circle class="pd" cx="{x}" cy="{(y0+108)/2+4}" r="4"/></g>')
    o.append(node(x, 108, 11, 'p-teal', ''))
    o.append(f'<text class="sm" x="{x+18}" y="{112}">s′</text>')
    o.append(f'<g class="p-gold"><rect class="pf" x="{x-44}" y="140" width="88" height="30" rx="8"/><text class="pt h" x="{x}" y="160" text-anchor="middle" style="font-size:13px">V(s′)</text></g>')
    o.append(line(x, 119, x, 140, 1.4, 'var(--ink-2)', '3 3'))
    for dx in (-40, 40):
        o.append(line(x, y0 + 13, x + dx, 92, 1.2, 'var(--line)', '3 3'))
    o.append(f'<line x1="215" y1="36" x2="215" y2="256" style="stroke:var(--line);stroke-width:1"/><line x1="430" y1="36" x2="430" y2="256" style="stroke:var(--line);stroke-width:1"/>')
    aria = ('Three backup diagrams side by side. Dynamic programming: from the state s, every action and every next state, one step deep; it needs the model. '
            'Monte Carlo: one sampled path from s, drawn in gold, all the way to the end of the episode. '
            'Temporal difference: one sampled step from s to the next state s prime, and then the current estimate V of s prime instead of the rest of the episode.')
    return svg('backups3', '0 0 640 272', aria, ''.join(o))


# ---- one episode and its returns: the Monte Carlo targets
def mcstrip():
    pol = {s: TOPM[s] for s in NT}
    for seed in range(1, 400):                    # the first seeded episode along the top with exactly one slip, 6 to 8 steps
        rnd = random.Random(seed); s, st = START, []
        for _ in range(30):
            n, r, d, sl = sample(s, pol[s], rnd); st.append((s, pol[s], r, sl, n)); s = n
            if d: break
        if st[-1][4] == GOAL and sum(x[3] for x in st) == 1 and 6 <= len(st) <= 8: break
    T = len(st); G = [0.0] * (T + 1)
    for t in range(T - 1, -1, -1): G[t] = st[t][2] + 0.9 * G[t + 1]
    o = []; x0 = 110; w = (630 - x0) / T
    lab = [('state', 46), ('action', 82), ('reward', 118), ('return Gₜ', 166)]
    for t_, y in lab: o.append(f'<text class="h" x="10" y="{y}">{t_}</text>')
    o.append(f'<text class="sm" x="10" y="20">step t</text>')
    names = ['up', 'right', 'down', 'left']
    for t, (s, a, r, sl, n) in enumerate(st):
        cx = x0 + (t + 0.5) * w
        o.append(f'<text class="sm" x="{cx:.1f}" y="20" text-anchor="middle">{t}</text>')
        o.append(f'<rect x="{cx - w/2 + 3:.1f}" y="30" width="{w - 6:.1f}" height="24" rx="5" style="fill:var(--sunk);stroke:var(--line)"/>'
                 f'<text x="{cx:.1f}" y="47" text-anchor="middle" style="font:600 12.5px var(--ui);fill:var(--ink)">({s[0]}, {s[1]})</text>')
        o.append(f'<g class="p-purple"><text class="pt" x="{cx:.1f}" y="82" text-anchor="middle" style="font:600 12px var(--ui)">{names[a]}</text></g>')
        if sl: o.append(f'<g class="p-rose"><text class="pt" x="{cx:.1f}" y="96" text-anchor="middle" style="font:600 10.5px var(--ui)">slipped</text></g>')
        col = 'p-green' if r > 0 else 'p-slate'
        o.append(f'<g class="{col}"><text class="pt h" x="{cx:.1f}" y="118" text-anchor="middle">{"+" if r > 0 else "−"}{abs(r)}</text></g>')
        o.append(f'<g class="p-gold"><rect class="pf" x="{cx - w/2 + 5:.1f}" y="146" width="{w - 10:.1f}" height="30" rx="7"/>'
                 f'<text class="pt h" x="{cx:.1f}" y="166" text-anchor="middle">{num(G[t])}</text></g>')
        if t < T - 1:
            o.append(f'<path d="M{cx + w*0.42:.1f},{186} Q{cx:.1f},{200} {cx - w*0.36:.1f},{186}" style="fill:none;stroke:var(--p-gold);stroke-width:1.4"/>')
    o.append(f'<text class="sm" x="{x0}" y="218">Computed backward from the end: Gₜ = Rₜ₊₁ + 0.9 Gₜ₊₁.</text>'
             f'<text class="sm" x="{x0}" y="234">Each Gₜ is one sample of the value of the state at step t.</text>')
    CHECK['mcstrip'] = (seed, T, [round(g, 4) for g in G[:T]])
    aria = (f'One episode of the route along the top in the slippery world, {T} steps, with one slip. For each step: the state, the action, the reward and the return from that step, '
            f'computed backward with gamma 0.9. Returns: ' + ', '.join(f'step {t} {num(G[t])}' for t in range(T)) + '.')
    return svg('mcstrip', '0 0 640 244', aria, ''.join(o)), st, G


# ---- the update as a nudge toward a target
def nudge():
    old, tgt = 6.0, 10.0
    lo, hi = 5.0, 10.6; x0, x1 = 50, 610; X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0); y = 96
    o = [f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" style="stroke:var(--ink-2);stroke-width:1.6"/>']
    for v in range(5, 11):
        o.append(f'<line x1="{X(v):.1f}" y1="{y-5}" x2="{X(v):.1f}" y2="{y+5}" style="stroke:var(--ink-2);stroke-width:1.2"/><text class="sm" x="{X(v):.1f}" y="{y+22}" text-anchor="middle">{v}</text>')
    o.append(node(X(old), y, 9, 'p-slate', solid=True)); o.append(f'<g class="p-slate"><text class="pt h" x="{X(old):.1f}" y="{y-20}" text-anchor="middle">old estimate 6</text></g>')
    o.append(node(X(tgt), y, 9, 'p-green', solid=True)); o.append(f'<g class="p-green"><text class="pt h" x="{X(tgt):.1f}" y="{y-20}" text-anchor="end">target 10</text></g>')
    # the error and the steps for two step sizes
    o.append(f'<path d="M{X(old):.1f},{y+40} L{X(tgt):.1f},{y+40}" style="stroke:var(--p-rose);stroke-width:1.6;stroke-dasharray:4 3"/>'
             f'<g class="p-rose"><text class="pt" x="{(X(old)+X(tgt))/2:.1f}" y="{y+56}" text-anchor="middle" style="font:700 12.5px var(--ui)">error δ = 10 − 6 = 4</text></g>')
    rows = []
    for k, (al, col) in enumerate([(0.1, 'p-gold'), (0.5, 'p-blue')]):
        new = old + al * (tgt - old); yy = y + 88 + k * 34; rows.append(new)
        o.append(f'<g class="{col}">' + arrow(X(old), yy, X(new), yy, 3, 8) + f'</g>'
                 f'<g class="{col}"><text class="pt h" x="{X(new)+10:.1f}" y="{yy+5}">α = {al}: 6 + {al} × 4 = {new:g}</text></g>')
    CHECK['nudge'] = rows
    aria = ('A number line from 5 to 10. The old estimate is 6 and the target is 10, so the error is 4. With step size alpha 0.1 the estimate moves a tenth of the way, to 6.4; '
            'with alpha 0.5 it moves half way, to 8.')
    return svg('nudge', '0 0 640 236', aria, ''.join(o))


# ---- learning curves: Monte Carlo vs TD(0), random policy, slippery world
def mctd():
    x0, x1, y0, y1 = 56, 470, 16, 196; lo, hi = 0, 8
    X = lambda e: x0 + e / PRED_EP * (x1 - x0); Y = lambda v: y0 + (hi - min(v, hi)) / (hi - lo) * (y1 - y0)
    o = []
    for v in (0, 2, 4, 6, 8):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" style="stroke:var(--line);stroke-width:1;{"" if v == 0 else "stroke-dasharray:2 4"}"/>'
                 f'<text class="sm" x="{x0-8}" y="{Y(v)+4:.1f}" text-anchor="end">{v}</text>')
    for e in (0, 100, 200, 300):
        o.append(f'<text class="sm" x="{X(e):.1f}" y="{y1+16}" text-anchor="middle">{e}</text>')
    o.append(f'<text class="sm" x="{(x0+x1)/2}" y="{y1+34}" text-anchor="middle">episodes</text>'
             f'<text class="sm" transform="translate(16 {(y0+y1)/2}) rotate(-90)" text-anchor="middle" style="font-weight:700">RMS error of V</text>')
    sty = {('mc', 0.01): ('p-blue', '5 4'), ('mc', 0.03): ('p-blue', ''), ('td', 0.03): ('p-purple', '5 4'), ('td', 0.1): ('p-purple', '')}
    for k, (col, dash) in sty.items():
        pts = ' '.join(f'{X(i+1):.1f},{Y(v):.1f}' for i, v in enumerate(PRED[k]))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.4;{"stroke-dasharray:" + dash if dash else ""}"/></g>')
    lx = 492
    o.append(f'<text class="h" x="{lx}" y="30">Error after</text><text class="h" x="{lx}" y="48">100 / 300 episodes</text>')
    for i, (k, (col, dash)) in enumerate(sty.items()):
        yy = 76 + i * 34; name = ('Monte Carlo' if k[0] == 'mc' else 'TD(0)')
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" style="stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/>'
                 f'<text class="pt h" x="{lx+28}" y="{yy}" style="font-size:12.5px">{name}, α {k[1]}</text></g>'
                 f'<text class="sm" x="{lx+28}" y="{yy+15}">{PRED[k][99]:.2f} / {PRED[k][-1]:.2f}</text>')
    o.append(f'<text class="sm" x="{lx}" y="{76 + 4*34 + 4}">average of {PRED_RUNS} runs</text>')
    CHECK['mctd'] = {f'{k[0]} {k[1]}': (round(v[9], 2), round(v[49], 2), round(v[99], 2), round(v[-1], 2)) for k, v in PRED.items()}
    aria = ('Learning curves: the root-mean-square error of the estimated values of the random policy, slippery world, against episodes, average of '
            f'{PRED_RUNS} runs. ' + '; '.join(f'{"Monte Carlo" if k[0] == "mc" else "TD(0)"} with alpha {k[1]}: {v[99]:.2f} after 100 episodes and {v[-1]:.2f} after 300' for k, v in PRED.items())
            + '. Larger steps learn faster at first and then level off higher; smaller steps are slower but end lower.')
    return svg('mctd', '0 0 640 236', aria, ''.join(o))


# ---- the two targets: SARSA and Q-learning
def sarsaq():
    o = []
    for x, col, title, maxed in ((150, 'p-teal', 'SARSA', False), (470, 'p-gold', 'Q-learning', True)):
        o.append(f'<g class="{col}"><text class="pt h" x="{x}" y="22" text-anchor="middle">{title}</text></g>')
        o.append(node(x, 50, 12, 'p-teal', 's'))
        o.append(line(x, 62, x, 84))
        o.append(f'<g class="p-purple"><circle class="pd" cx="{x}" cy="90" r="6"/></g><text class="sm" x="{x+12}" y="94">a</text>')
        o.append(line(x, 96, x, 124, 1.6))
        o.append(f'<text class="sm" x="{x+10}" y="114">r</text>')
        o.append(node(x, 136, 12, 'p-teal', 's′'))
        if maxed:
            for dx in (-50, -17, 17, 50):
                o.append(line(x, 148, x + dx, 176 - 6, 1.6, 'var(--p-gold)' if dx == 17 else 'var(--ink-2)'))
                o.append(f'<g class="p-purple"><circle class="pd" cx="{x+dx}" cy="176" r="6"/></g>')
            o.append(f'<path d="M{x-42},{160} Q{x},{148} {x+42},{160}" style="fill:none;stroke:var(--p-gold);stroke-width:2.4"/>'
                     f'<g class="p-gold"><text class="pt h" x="{x+58}" y="{156}">max</text></g>')
            tx = ['target: r + γ max over a′ of Q(s′, a′)', 'the best next action, whatever', 'the agent will really do next']
        else:
            for dx in (-50, -17, 17, 50):
                taken = dx == -17
                o.append(line(x, 148, x + dx, 176 - 6, 2.4 if taken else 1.1, 'var(--p-teal)' if taken else 'var(--line)', '' if taken else '3 3'))
                o.append(f'<g class="p-purple"><circle class="pd" cx="{x+dx}" cy="176" r="{6 if taken else 4}" style="{"" if taken else "opacity:.45"}"/></g>')
            o.append(f'<text class="sm" x="{x-17}" y="198" text-anchor="middle">a′</text>')
            tx = ['target: r + γ Q(s′, a′)', 'the next action a′ the agent', 'really takes, exploration included']
        for i, t in enumerate(tx):
            o.append(f'<text class="{"h" if i == 0 else "sm"}" x="{x}" y="{216 + i*17}" text-anchor="middle" style="{"font-size:13px" if i == 0 else ""}">{t}</text>')
    o.append('<line x1="320" y1="34" x2="320" y2="262" style="stroke:var(--line);stroke-width:1"/>')
    aria = ('Two backup diagrams. SARSA: from state s, action a, reward r, next state s prime, and then the one next action a prime that the agent actually takes; '
            'its target is r plus gamma times Q of s prime and a prime. Q-learning: the same first step, then all actions in s prime joined by an arc marked max; '
            'its target is r plus gamma times the largest Q of s prime, whatever the agent does next.')
    return svg('sarsaq', '0 0 640 270', aria, ''.join(o))


# ---- cliff walking: the world and the learned routes
def cliffmap():
    cs = 46; x0, y0 = 44, 40; o = []
    for y in range(CH):
        for x in range(CW):
            px, py = x0 + x * cs, y0 + y * cs
            if y == 3 and 1 <= x <= 10:
                o.append(f'<g class="p-rose"><rect class="pf" x="{px+2}" y="{py+2}" width="{cs-4}" height="{cs-4}" rx="3"/></g>')
            elif (x, y) == C_GOAL:
                o.append(f'<g class="p-green"><rect class="pf" x="{px+2}" y="{py+2}" width="{cs-4}" height="{cs-4}" rx="3"/><text class="pt" x="{px+cs/2}" y="{py+13}" text-anchor="middle" style="font:700 10.5px var(--ui)">goal</text></g>')
            else:
                o.append(f'<rect x="{px+2}" y="{py+2}" width="{cs-4}" height="{cs-4}" rx="3" style="fill:var(--sunk);stroke:var(--line)"/>')
                if (x, y) == C_START: o.append(f'<text x="{px+cs/2}" y="{py+cs-6}" text-anchor="middle" style="font:700 10.5px var(--ui);fill:var(--ink-2)">start</text>')
    o.append(f'<g class="p-rose"><text class="pt h" x="{x0 + 6*cs}" y="{y0 + 3*cs + cs/2 + 5}" text-anchor="middle">the cliff: −100 and back to the start</text></g>')
    for m, col, dy in (('s', 'p-teal', -6), ('q', 'p-blue', 6)):
        pts = [(x0 + (p[0] + 0.5) * cs + dy * 0, y0 + (p[1] + 0.5) * cs + dy) for p in CLIFF[m]['modal']]
        o.append(path_arrow([(round(a, 1), round(b, 1)) for a, b in pts], col, 3.4, 9))
    lx = x0
    o.append(f'<g class="p-teal"><line class="ps" x1="{lx}" y1="14" x2="{lx+26}" y2="14" style="stroke-width:3.4"/><text class="pt h" x="{lx+34}" y="19">SARSA: {len(CLIFF["s"]["modal"])-1} steps, up and away from the edge</text></g>')
    o.append(f'<g class="p-blue"><line class="ps" x1="{lx}" y1="{y0+4*cs+22}" x2="{lx+26}" y2="{y0+4*cs+22}" style="stroke-width:3.4"/><text class="pt h" x="{lx+34}" y="{y0+4*cs+27}">Q-learning: {len(CLIFF["q"]["modal"])-1} steps, right along the edge</text></g>')
    o.append(f'<text class="sm" x="{lx}" y="{y0+4*cs+48}">Greedy routes after {CEP} episodes, {CRUNS} runs, ε = 0.1, α = 0.5. Q-learning: this route in all {CLIFF["q"]["share"]}.</text>'
             f'<text class="sm" x="{lx}" y="{y0+4*cs+65}">SARSA: 17 steps along the top row in {CLIFF["s"]["top17"]}, another route to the goal in {CLIFF["s"]["ok"] - CLIFF["s"]["top17"]}, still circling in {CRUNS - CLIFF["s"]["ok"]}.</text>')
    CHECK['cliffmap'] = {m: (len(CLIFF[m]['modal']) - 1, CLIFF[m]['share'], CLIFF[m]['ok'], CLIFF[m]['top17'], CLIFF[m]['others']) for m in 'sq'}
    aria = (f'The cliff-walking world: 12 by 4 cells, start bottom left, goal bottom right, and the ten cells between them along the bottom are the cliff. '
            f'Drawn are the most common greedy routes after {CEP} episodes, over {CRUNS} runs. Q-learning goes up one row and right along the edge of the cliff, '
            f'{len(CLIFF["q"]["modal"])-1} steps, in all {CLIFF["q"]["share"]} runs. SARSA climbs to the top row, away from the edge: 17 steps in {CLIFF["s"]["top17"]} of {CRUNS} runs; in {CLIFF["s"]["ok"] - CLIFF["s"]["top17"]} runs another route reaches the goal, and in {CRUNS - CLIFF["s"]["ok"]} runs its greedy route still circles.')
    return svg('cliffmap', '0 0 640 312', aria, ''.join(o))


# ---- cliff walking: reward per episode while learning
def cliffcurve():
    x0, x1, y0, y1 = 56, 470, 14, 196; lo, hi = -100, 0; W_ = 10
    X = lambda e: x0 + e / CEP * (x1 - x0); Y = lambda v: y0 + (hi - max(lo, min(hi, v))) / (hi - lo) * (y1 - y0)
    o = []
    for v in (0, -25, -50, -75, -100):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" style="stroke:var(--line);stroke-width:1;{"" if v == 0 else "stroke-dasharray:2 4"}"/>'
                 f'<text class="sm" x="{x0-8}" y="{Y(v)+4:.1f}" text-anchor="end">{"−" if v < 0 else ""}{abs(v)}</text>')
    for e in (0, 100, 200, 300, 400, 500):
        o.append(f'<text class="sm" x="{X(e):.1f}" y="{y1+16}" text-anchor="middle">{e}</text>')
    o.append(f'<text class="sm" x="{(x0+x1)/2}" y="{y1+34}" text-anchor="middle">episodes</text>')
    for m, col in (('s', 'p-teal'), ('q', 'p-blue')):
        a = CLIFF[m]['avg']; sm = [sum(a[max(0, i - W_ + 1):i + 1]) / len(a[max(0, i - W_ + 1):i + 1]) for i in range(CEP)]
        pts = ' '.join(f'{X(i+1):.1f},{Y(v):.1f}' for i, v in enumerate(sm))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.4"/></g>')
    lx = 490
    o.append(f'<text class="h" x="{lx}" y="30">Sum of rewards,</text><text class="h" x="{lx}" y="48">last 100 episodes</text>')
    for i, (m, col, name) in enumerate((('s', 'p-teal', 'SARSA'), ('q', 'p-blue', 'Q-learning'))):
        yy = 80 + i * 44
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" style="stroke-width:2.8"/><text class="pt h" x="{lx+28}" y="{yy}">{name}</text></g>'
                 f'<text class="sm" x="{lx+28}" y="{yy+16}">{num(CLIFF[m]["last"], 1)} per episode</text>')
    o.append(f'<text class="sm" x="{lx}" y="{80 + 2*44 + 4}">average of {CRUNS} runs,</text><text class="sm" x="{lx}" y="{80 + 2*44 + 20}">ε = 0.1, smoothed over {W_}</text>')
    CHECK['cliffcurve'] = {m: (round(CLIFF[m]['last'], 2), round(CLIFF[m]['falls'], 3), round(sum(CLIFF[m]['avg'][:10]) / 10, 1)) for m in 'sq'}
    aria = (f'Line chart of the sum of rewards per episode while learning cliff walking with epsilon 0.1, average of {CRUNS} runs, smoothed over {W_} episodes. '
            f'Both start far below minus 100. Over the last 100 episodes SARSA averages {num(CLIFF["s"]["last"], 1)} per episode and Q-learning {num(CLIFF["q"]["last"], 1)}: '
            'Q-learning has learned the shorter route but its random moves keep dropping it into the cliff.')
    return svg('cliffcurve', '0 0 640 236', aria, ''.join(o))


# ---- a learned Q-table next to q*
def qtable(x0, y0, cs, Q, title, sub, col):
    o = [f'<g class="{col}"><text class="pt h" x="{x0}" y="{y0-24}">{title}</text></g><text class="sm" x="{x0}" y="{y0-8}">{sub}</text>', grid(x0, y0, cs, False)]
    for s in NT:
        x, y = x0 + s[0] * cs, y0 + s[1] * cs; cx, cy = x + cs / 2, y + cs / 2
        tri = {U: [(x + 3, y + 3), (x + cs - 3, y + 3)], R: [(x + cs - 3, y + 3), (x + cs - 3, y + cs - 3)],
               D: [(x + cs - 3, y + cs - 3), (x + 3, y + cs - 3)], L: [(x + 3, y + cs - 3), (x + 3, y + 3)]}
        best = max(range(4), key=lambda a: Q[(s, a)])
        for a in range(4):
            v = Q[(s, a)]; c = 'p-green' if v > 0 else 'p-rose'
            pts = ' '.join(f'{px:.1f},{py:.1f}' for px, py in tri[a] + [(cx, cy)])
            o.append(f'<g class="{c}"><polygon class="pd" points="{pts}" style="fill-opacity:{min(1, abs(v)/10)*0.55+0.05:.2f};stroke:var(--surface);stroke-width:1"/></g>')
            tx, ty = {U: (cx, y + cs * 0.24), R: (x + cs * 0.79, cy + 3.5), D: (cx, y + cs * 0.86), L: (x + cs * 0.21, cy + 3.5)}[a]
            o.append(f'<text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" style="font:{700 if a == best else 500} 10px var(--ui);fill:var(--ink)">{num(v, 1)}</text>')
    return ''.join(o)


def qtables():
    cs = 70
    o = [qtable(14, 48, cs, QS, 'q* from Section 10.2', 'computed from the model', 'p-teal'),
         qtable(340, 48, cs, Q_ONE, f'Learned by Q-learning', f'{QCPS[-1]:,} random episodes, one run', 'p-gold')]
    err = sum(abs(Q_ONE[k] - QS[k]) for k in QS) / len(QS); worst = max(abs(Q_ONE[k] - QS[k]) for k in QS)
    ok = sum(max(range(4), key=lambda a: Q_ONE[(s, a)]) == PISTAR[s] for s in NT)
    o.append(f'<text class="sm" x="14" y="{48 + 3*cs + 22}">Each cell holds four action values: up, right, down, left. Bold: the best action in the cell.</text>'
             f'<text class="sm" x="14" y="{48 + 3*cs + 39}">This run: average difference {err:.2f}, largest {worst:.2f}; the best action agrees in {ok} of 9 cells.</text>')
    CHECK['qtables'] = (round(err, 3), round(worst, 3), ok, [round(Q_ONE[((2, 1), a)], 2) for a in range(4)])
    aria = ('Two copies of the grid world with four triangles in every cell, one per action, colored green for positive and rose for negative values. '
            f'Left: q star of Section 10.2, computed from the model. Right: the values learned by Q-learning in one run of {QCPS[-1]:,} episodes with random actions and step size 1 over n. '
            f'The two tables are close: the average difference is {err:.2f}, the largest {worst:.2f}, and the best action agrees in {ok} of 9 cells. '
            f'In the cell left of the pit, q star is ' + ', '.join(f'{n_} {num(QS[((2, 1), a)])}' for a, n_ in enumerate(['up', 'right', 'down', 'left']))
            + '; learned: ' + ', '.join(f'{n_} {num(Q_ONE[((2, 1), a)])}' for a, n_ in enumerate(['up', 'right', 'down', 'left'])) + '.')
    return svg('qtables', '0 0 640 314', aria, ''.join(o))


# ---- how fast Q-learning approaches q*, and what the step size does
def qconv():
    x0, x1, y0, y1 = 56, 456, 16, 196; lo, hi = 0, 3.5
    lx_ = lambda e: math.log10(e); X = lambda e: x0 + (lx_(e) - 1) / (lx_(QCPS[-1]) - 1) * (x1 - x0)
    Y = lambda v: y0 + (hi - min(v, hi)) / (hi - lo) * (y1 - y0)
    o = []
    for v in (0, 1, 2, 3):
        o.append(f'<line x1="{x0}" y1="{Y(v):.1f}" x2="{x1}" y2="{Y(v):.1f}" style="stroke:var(--line);stroke-width:1;{"" if v == 0 else "stroke-dasharray:2 4"}"/>'
                 f'<text class="sm" x="{x0-8}" y="{Y(v)+4:.1f}" text-anchor="end">{v}</text>')
    for e, t in ((10, '10'), (100, '100'), (1000, '1,000'), (10000, '10,000')):
        o.append(f'<text class="sm" x="{X(e):.1f}" y="{y1+16}" text-anchor="middle">{t}</text>')
    o.append(f'<text class="sm" x="{(x0+x1)/2}" y="{y1+34}" text-anchor="middle">episodes (log scale)</text>')
    sty = [((1.0, '1/n'), 'p-gold', 'random actions, α = 1/n'), ((0.2, '1/n'), 'p-purple', 'ε = 0.2, α = 1/n'), ((1.0, 0.1), 'p-blue', 'random actions, α = 0.1')]
    for k, col, _ in sty:
        pts = ' '.join(f'{X(e):.1f},{Y(QCONV[k][e][0]):.1f}' for e in QCPS)
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6"/>'
                 + ''.join(f'<circle class="pd" cx="{X(e):.1f}" cy="{Y(QCONV[k][e][0]):.1f}" r="2.6"/>' for e in QCPS) + '</g>')
    lx = 474
    o.append(f'<text class="h" x="{lx}" y="24">Average |Q − q*|</text>')
    for i, (k, col, name) in enumerate(sty):
        yy = 52 + i * 46
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+20}" y2="{yy-4}" style="stroke-width:2.8"/><text class="pt h" x="{lx+26}" y="{yy}" style="font-size:12px">{name}</text></g>'
                 f'<text class="sm" x="{lx+26}" y="{yy+16}">{QCONV[k][1000][0]:.2f} at 1,000; {QCONV[k][QCPS[-1]][0]:.2f} at 20,000</text>')
    o.append(f'<text class="sm" x="{lx}" y="{52 + 3*46}">average of {QRUNS} runs</text>')
    CHECK['qconv'] = {f'{k}': {e: (round(v[0], 3), v[1]) for e, v in QCONV[k].items()} for k, _c, _n in sty}
    aria = (f'Line chart, episodes on a log scale from 10 to 20,000, of the average distance between the learned Q-values and q star over the 36 state-action pairs, average of {QRUNS} runs. '
            + '; '.join(f'{name}: {QCONV[k][10][0]:.2f} after 10 episodes, {QCONV[k][1000][0]:.2f} after 1,000 and {QCONV[k][QCPS[-1]][0]:.2f} after 20,000' for k, _c, name in sty)
            + '. With a shrinking step size the error keeps falling; with a constant step it stops falling near 0.5.')
    return svg('qconv', '0 0 640 236', aria, ''.join(o))


FIG['backups3'] = backups3()
FIG['mcstrip'], MC_ST, MC_G = mcstrip()
FIG['nudge'] = nudge()
FIG['mctd'] = mctd()
FIG['sarsaq'] = sarsaq()
FIG['cliffmap'] = cliffmap()
FIG['cliffcurve'] = cliffcurve()
FIG['qtables'] = qtables()
FIG['qconv'] = qconv()

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig103.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in CHECK.items(): print(k, v)
    print('cliff by epsilon', {e: {m: round(v, 1) for m, v in d.items()} for e, d in CLIFF_EPS.items()})
    print('pi*', PISTAR)
    for k, v in FIG.items(): print(k, len(v))
