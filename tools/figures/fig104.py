"""Figures for Section 10.4 (deep Q-networks). Every number drawn or quoted is computed here.
Run:  uv run --with numpy python3 tools/figures/fig104.py   -> tools/figures/fig104.json  {name: svg}   (about 1 min)
      python3 tools/figures/layout104.py                    -> puts the figures into the section
The corridor: a position x in [0, 1); actions left and right move it by 0.05 (left stops at 0); reaching x >= 1 gives
reward +1 and ends the episode, every other step gives 0; gamma = 0.95; episodes start at a random x and stop after 30
steps. True values: going right from x takes k(x) = ceil((1 - x) / 0.05) steps, so q*(x, right) = 0.95^(k-1) and
q*(x, left) = 0.95 q*(max(x - 0.05, 0), right) (the best thing after one step left is to go right).
The Q-network: x scaled to [-1, 1], 32 tanh units, 2 outputs; plain gradient descent, step 0.1, mini-batches of 16;
epsilon-greedy with epsilon annealed from 1 to 0.1 over the first 3,000 steps, then 0.1
(as in the Atari DQN; with a fixed epsilon some runs never reach the goal, which says nothing about replay); replay memory of the last 2,000 steps; target network copied every 100 steps.
"Without replay" learns from the last 16 steps in the order they happened. All curves are averages over 200 seeded runs
(numpy's default_rng); the browser simulation and the Python cell use other generators and show their own runs."""
import json, math, os
import numpy as np

CHECK, FIG = {}, {}


def svg(name, vb, aria, body, cls='fig big'):
    return f'<svg data-fig="{name}" class="{cls}" viewBox="{vb}" role="img" aria-label="{aria}">{body}</svg>'


def line(x1, y1, x2, y2, w=1.6, col='var(--ink-2)', dash=''):
    d = f';stroke-dasharray:{dash}' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="stroke:{col};stroke-width:{w}{d}"/>'


def arrow(x1, y1, x2, y2, col='p-slate', w=2.2):
    a = math.atan2(y2 - y1, x2 - x1); hx, hy = x2 - 8 * math.cos(a), y2 - 8 * math.sin(a)
    px, py = -math.sin(a) * 4.6, math.cos(a) * 4.6
    return (f'<g class="{col}"><line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{hx:.1f}" y2="{hy:.1f}" style="stroke-width:{w}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{hx+px:.1f},{hy+py:.1f} L{hx-px:.1f},{hy-py:.1f} z"/></g>')


def txt(x, y, s, cls='sm', anchor='start', style=''):
    st = f' style="{style}"' if style else ''
    return f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{st}>{s}</text>'


def ctxt(col, x, y, s, cls='pt h', anchor='start', style=''):
    return f'<g class="{col}">{txt(x, y, s, cls, anchor, style)}</g>'


def num(v, d=2):
    s = f'{v:,.{d}f}'
    return ('−' + s[1:]) if s.startswith('-') else s


# ================= computations =================
# ---- how many states?
STATES = [('Grid world of 10.1', '4 × 3 cells', math.log10(12), '12'),
          ('Cliff walking of 10.3', '12 × 4 cells', math.log10(48), '48'),
          ('Go board', '361 points, each empty, black or white', 361 * math.log10(3), None),
          ('Atari screen', '210 × 160 pixels, 128 colors each', 210 * 160 * math.log10(128), None)]
CHECK['states'] = [(n, round(l, 2)) for n, _, l, _ in STATES]

# ---- the Atari network's size (Mnih et al., 2015): weights and biases with 18 actions
ATARI_P = (8*8*4*32 + 32) + (4*4*32*64 + 64) + (3*3*64*64 + 64) + (7*7*64*512 + 512) + (512*18 + 18)
CHECK['atari_params'] = dict(total=ATARI_P, dense=7*7*64*512 + 512, sizes=((84 - 8) // 4 + 1, (20 - 4) // 2 + 1, 9 - 3 + 1))

# ---- the worked example: a linear Q for "right", features (1, x)
EX = dict(w=(0.1, 0.6), x=0.96, xfar=0.5, r=1.0, alpha=0.5)
EX['q'] = EX['w'][0] + EX['w'][1] * EX['x']
EX['y'] = EX['r']                                     # the step reaches the goal: no next value
EX['delta'] = EX['y'] - EX['q']
EX['w2'] = (EX['w'][0] + EX['alpha'] * EX['delta'] * 1, EX['w'][1] + EX['alpha'] * EX['delta'] * EX['x'])
EX['q2'] = EX['w2'][0] + EX['w2'][1] * EX['x']
EX['far'] = EX['w'][0] + EX['w'][1] * EX['xfar']; EX['far2'] = EX['w2'][0] + EX['w2'][1] * EX['xfar']
CHECK['example'] = {k: (tuple(round(t, 5) for t in v) if isinstance(v, tuple) else round(v, 5)) for k, v in EX.items()}

# ---- the corridor
G, STEP, H = 0.95, 0.05, 32
def ksteps(x): return max(1, math.ceil((1 - x) / STEP - 1e-9))
def qstar(x):
    r = G ** (ksteps(x) - 1); return np.array([G * G ** (ksteps(max(x - STEP, 0.0)) - 1), r])
XS = np.linspace(0, 0.995, 200); QS = np.array([qstar(x) for x in XS])


def env(x, a):
    n = x + STEP if a == 1 else max(x - STEP, 0.0)
    if n >= 1 - 1e-9: return n, 1.0, True
    return n, 0.0, False


class Net:
    def __init__(self, rng):
        self.W1 = rng.normal(0, 1, (1, H)); self.b1 = np.zeros(H); self.W2 = rng.normal(0, 1 / np.sqrt(H), (H, 2)); self.b2 = np.zeros(2)
    def f(self, x):
        h = np.tanh((2 * x[:, None] - 1) @ self.W1 + self.b1); return h @ self.W2 + self.b2, h
    def copy(self):
        n = Net.__new__(Net); n.W1, n.b1, n.W2, n.b2 = self.W1.copy(), self.b1.copy(), self.W2.copy(), self.b2.copy(); return n
    def step(self, x, a, y, lr):
        q, h = self.f(x); B = len(x); i = np.arange(B); d = np.zeros_like(q); d[i, a] = (q[i, a] - y) / B
        gW2 = h.T @ d; gb2 = d.sum(0); dh = (d @ self.W2.T) * (1 - h * h); gW1 = (2 * x[:, None] - 1).T @ dh; gb1 = dh.sum(0)
        self.W2 -= lr * gW2; self.b2 -= lr * gb2; self.W1 -= lr * gW1; self.b1 -= lr * gb1


NSTEPS, EVERY, LR, EPS1, EPST, B, C, CAP = 9000, 250, 0.1, 0.1, 3000, 16, 100, 2000
eps = lambda i: max(EPS1, 1 - (1 - EPS1) * i / EPST)


def corridor(seed, replay, target):
    rng = np.random.default_rng(seed); net = Net(rng); tgt = net.copy(); buf = []; x = rng.random(); t = 0; out = []; rew = 0
    for i in range(NSTEPS):
        q, _ = net.f(np.array([x]))
        a = int(rng.integers(2)) if rng.random() < eps(i) else int(np.argmax(q[0]))
        n, r, d = env(x, a); t += 1; rew += r
        buf.append((x, a, r, n, d)); del buf[:-CAP]
        batch = ([buf[j] for j in rng.integers(len(buf), size=B)] if replay else buf[-B:]) if len(buf) >= B else None
        if batch:
            X, A, R, N, D = (np.array(c) for c in zip(*batch))
            qn, _ = (tgt if target else net).f(N); net.step(X, A.astype(int), R + G * (1 - D) * qn.max(1), LR)
        if target and (i + 1) % C == 0: tgt = net.copy()
        x = n
        if d or t >= 30: x = rng.random(); t = 0
        if (i + 1) % EVERY == 0:
            Q, _ = net.f(XS); out.append((float(np.abs(Q - QS).mean()), float((Q.argmax(1) == 1).mean()), rew))
    return out


CRUNS = 200
CONF = {('n', 'n'): (False, False), ('r', 'n'): (True, False), ('n', 't'): (False, True), ('r', 't'): (True, True)}
def _job(a): return corridor(a[0], *CONF[a[1]])
import multiprocessing as mp
with mp.get_context('fork').Pool() as _pool:
    CORR = {k: np.array(_pool.map(_job, [(s, k) for s in range(CRUNS)])) for k in CONF}
LATE = 3000 // EVERY                                  # quoted numbers: averages over the last 3,000 steps (single checkpoints wobble)
CHECK['corridor'] = {''.join(k): dict(err=round(float(v[:, -LATE:, 0].mean()), 3), worst=round(float(v[:, -LATE:, 0].max()), 3),
                                     right=round(float(v[:, -LATE:, 1].mean()), 3), wrong_runs=int((v[:, -LATE:, 1] < 1).any(1).sum()),
                                     median=round(float(np.median(v[:, -LATE:, 0].mean(1))), 3),
                                     spikes=int((v[:, 3000 // EVERY:, 0] > 0.2).any(1).sum()),       # runs whose error jumps above 0.2 after step 3,000
                                     no_goal=int((v[:, -1, 2] == 0).sum()),                             # runs that never reached the goal
                                     err_3000=round(float(v[:, 3000 // EVERY - 1, 0].mean()), 3)) for k, v in CORR.items()}
CHECK['corridor_mean'] = {''.join(k): [round(float(v[:, i, 0].mean()), 3) for i in range(1000 // EVERY - 1, NSTEPS // EVERY, 1000 // EVERY)] for k, v in CORR.items()}   # at steps 1,000, 2,000, ...
CHECK['corridor_q*'] = dict(q_right_0=round(float(QS[0, 1]), 4), q_left_0=round(float(QS[0, 0]), 4), steps_from_0=ksteps(0.0))

# ---- overestimation: four actions whose true values are all 0, each estimated with standard normal noise
NA = 4
def emax(n, lo=-8.0, hi=8.0, m=40001):
    xs = np.linspace(lo, hi, m); phi = np.exp(-xs ** 2 / 2) / math.sqrt(2 * math.pi)
    Phi = 0.5 * (1 + np.vectorize(math.erf)(xs / math.sqrt(2)))
    yv = xs * n * phi * Phi ** (n - 1); return float(((yv[1:] + yv[:-1]) / 2 * np.diff(xs)).sum())
EMAX = {n: emax(n) for n in (2, 4, 18)}
rngo = np.random.default_rng(4)
OA = rngo.normal(0, 1, (100000, NA)); OB = rngo.normal(0, 1, (100000, NA))
OMAX = OA.max(1); ODBL = OB[np.arange(len(OA)), OA.argmax(1)]
ONE = rngo.normal(0, 1, NA)
CHECK['overest'] = dict(emax={n: round(v, 4) for n, v in EMAX.items()}, sim_max=round(float(OMAX.mean()), 3),
                        sim_double=round(float(ODBL.mean()), 3), one=[round(float(v), 2) for v in ONE])


# ================= figures =================
def statecount():
    x0, x1 = 214, 590; lmax = 180
    X = lambda l: x0 + min(l, lmax) / lmax * (x1 - x0)
    o = [line(x0, 18, x0, 206, 1.2)]
    for l in (0, 50, 100, 150):
        o.append(line(X(l), 206, X(l), 210, 1) + txt(X(l), 224, '1' if l == 0 else f'10<tspan dy="-5" style="font-size:9px">{l}</tspan>', anchor='middle'))
    o.append(txt((x0 + x1) / 2, 242, 'number of states (log scale)', anchor='middle'))
    cols = ['p-teal', 'p-blue', 'p-purple', 'p-gold']
    for i, ((name, sub, l, exact), col) in enumerate(zip(STATES, cols)):
        y = 30 + i * 46
        o.append(txt(x0 - 10, y + 6, name, 'h', 'end') + txt(x0 - 10, y + 22, sub, 'sm', 'end'))
        w = max(X(l) - x0, 3)
        o.append(f'<g class="{col}"><rect class="pf" x="{x0}" y="{y-6}" width="{w:.1f}" height="24" rx="4"/></g>')
        lab = exact if exact else f'about 10<tspan dy="-5" style="font-size:9px">{round(l):,}</tspan>'
        if l > lmax:
            o.append(f'<g class="{col}"><path class="pd" d="M{x1+2},{y-8} l12,14 l-12,14 z"/></g>' + ctxt(col, x1 - 8, y + 11, lab, 'pt h', 'end'))
        elif l > 120:
            o.append(ctxt(col, X(l) - 8, y + 11, lab, 'pt h', 'end'))
        else:
            o.append(ctxt(col, X(l) + 8, y + 11, lab, 'pt h'))
    aria = ('Horizontal bars on a log scale: the number of states of four problems. The grid world of Section 10.1 has 12 states and cliff walking 48. '
            f'A Go board, each of 361 points empty, black or white, allows about 10 to the {round(STATES[2][2])} arrangements. '
            f'An Atari screen of 210 by 160 pixels with 128 colors allows about 10 to the {round(STATES[3][2]):,}: the bar runs far off the chart. '
            'A table with one row per state is impossible for the last two.')
    return svg('statecount', '0 0 640 252', aria, ''.join(o))


def tablenet():
    o = [ctxt('p-teal', 150, 22, 'A table: one number per pair', 'pt h', 'middle')]
    tx, ty, cw, ch = 64, 44, 58, 24
    o.append(txt(tx + cw / 2, ty + 16, 'state', 'h', 'middle') + txt(tx + cw * 1.5, ty + 16, 'Q(s, ←)', 'h', 'middle') + txt(tx + cw * 2.5, ty + 16, 'Q(s, →)', 'h', 'middle'))
    vals = [('x = 0.00', '0.42', '0.46'), ('x = 0.05', '0.44', '0.49'), ('x = 0.10', '0.46', '0.51'), ('⋮', '⋮', '⋮'), ('x = 0.95', '0.90', '1.00')]
    for i, row in enumerate(vals):
        y = ty + ch * (i + 1)
        for j, v in enumerate(row):
            fill = 'var(--sunk)' if j == 0 else 'var(--surface)'
            o.append(f'<rect x="{tx + j*cw}" y="{y}" width="{cw}" height="{ch}" style="fill:{fill};stroke:var(--line)"/>' + txt(tx + j * cw + cw / 2, y + 16, v, 'sm', 'middle'))
    o.append(txt(150, ty + ch * 6 + 22, 'every row learned on its own;', anchor='middle') + txt(150, ty + ch * 6 + 38, 'x = 0.07 has no row at all', anchor='middle'))
    o.append(arrow(268, 120, 330, 120, 'p-slate', 2.6))
    o.append(ctxt('p-purple', 480, 22, 'A network: one set of weights θ', 'pt h', 'middle'))
    ins = [(372, 120)]; hid = [(462, 60 + i * 30) for i in range(5)]; outs = [(560, 92), (560, 148)]
    for a in ins:
        for b in hid: o.append(line(*a, *b, 1, 'var(--line)'))
    for a in hid:
        for b in outs: o.append(line(*a, *b, 1, 'var(--line)'))
    o.append(f'<g class="p-teal"><circle class="pf" cx="372" cy="120" r="15"/></g>' + txt(372, 125, 'x', 'h', 'middle') + txt(372, 152, 'state in', anchor='middle'))
    for (x, y) in hid: o.append(f'<g class="p-purple"><circle class="pf" cx="{x}" cy="{y}" r="10"/></g>')
    for (x, y), lab in zip(outs, ('Q(x, ←)', 'Q(x, →)')):
        o.append(f'<g class="p-gold"><circle class="pf" cx="{x}" cy="{y}" r="12"/></g>' + txt(x + 18, y + 5, lab, 'h'))
    o.append(txt(480, ty + ch * 6 + 22, 'one output per action; similar states', anchor='middle') + txt(480, ty + ch * 6 + 38, 'share weights, so they get similar values', anchor='middle'))
    aria = ('Left: a Q-table for the corridor, one row per state x and one column per action, each number learned on its own; a state between rows, such as x = 0.07, has no entry. '
            'An arrow points right to a small neural network: the state x goes in, a hidden layer follows, and there is one output per action, Q of x and left and Q of x and right. '
            'One set of weights serves every state, so similar states get similar values.')
    return svg('tablenet', '0 0 640 238', aria, ''.join(o))


def linexample():
    x0, x1, y0, y1 = 60, 440, 16, 196
    X = lambda v: x0 + v * (x1 - x0); Y = lambda v: y1 - v / 1.1 * (y1 - y0)
    o = []
    for v in (0, 0.5, 1.0):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v:g}', anchor='end'))
    for v in (0, 0.5, 1):
        o.append(txt(X(v), y1 + 16, f'{v:g}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'position x in the corridor', anchor='middle'))
    w, w2 = EX['w'], EX['w2']
    o.append(f'<g class="p-slate"><line class="ps" x1="{X(0)}" y1="{Y(w[0]):.1f}" x2="{X(1)}" y2="{Y(w[0]+w[1]):.1f}" style="stroke-width:2.4;stroke-dasharray:6 4"/></g>')
    o.append(f'<g class="p-blue"><line class="ps" x1="{X(0)}" y1="{Y(w2[0]):.1f}" x2="{X(1)}" y2="{Y(w2[0]+w2[1]):.1f}" style="stroke-width:2.8"/></g>')
    xa, xb = EX['x'], EX['xfar']
    o.append(f'<g class="p-green"><circle class="pd" cx="{X(xa):.1f}" cy="{Y(EX["y"]):.1f}" r="5"/></g>' + ctxt('p-green', X(xa) - 8, Y(EX['y']) - 8, 'target y = 1', 'pt h', 'end'))
    for xv, a, b, col in ((xa, EX['q'], EX['q2'], 'p-gold'), (xb, EX['far'], EX['far2'], 'p-rose')):
        o.append(line(X(xv), Y(a), X(xv), Y(b) + 6, 1.6, f'var(--{col[2:]})', '3 3'))
        o.append(f'<g class="{col}"><circle class="pf" cx="{X(xv):.1f}" cy="{Y(a):.1f}" r="5"/><circle class="pd" cx="{X(xv):.1f}" cy="{Y(b):.1f}" r="5"/></g>')
    lx = 462
    o.append(f'<g class="p-slate"><line class="ps" x1="{lx}" y1="26" x2="{lx+22}" y2="26" style="stroke-width:2.4;stroke-dasharray:6 4"/></g>' + txt(lx + 28, 30, 'Q(x, →) before', 'h'))
    o.append(f'<g class="p-blue"><line class="ps" x1="{lx}" y1="48" x2="{lx+22}" y2="48" style="stroke-width:2.8"/></g>' + txt(lx + 28, 52, 'after one update', 'h'))
    o.append(ctxt('p-gold', lx, 88, f'at x = {xa:g}: updated', 'pt h') + txt(lx, 104, f'{EX["q"]:.3f} → {EX["q2"]:.3f}'))
    o.append(ctxt('p-rose', lx, 136, f'at x = {xb:g}: never visited', 'pt h') + txt(lx, 152, f'{EX["far"]:.3f} → {EX["far2"]:.3f}'))
    o.append(txt(lx, 184, 'one update moves the') + txt(lx, 200, 'values of every state'))
    aria = (f'A line chart of a linear Q for the action right, Q = w0 + w1 x, before and after one gradient step. Before, the weights are {w[0]} and {w[1]}; '
            f'the step at x = {xa} reaches the goal, so the target is 1 and the value moves from {EX["q"]:.3f} to {EX["q2"]:.3f}. '
            f'At x = {xb}, a state that was not part of the update, the value also moves, from {EX["far"]:.3f} to {EX["far2"]:.3f}.')
    return svg('linexample', '0 0 640 236', aria, ''.join(o))


def triad():
    cards = [('p-blue', 'Correlated steps', ['steps in a row look alike,', 'so the network fits the', 'latest stretch and forgets']),
             ('p-purple', 'A moving target', ['the target r + γ max Q(s′,·)', 'uses the network that', 'the update is changing']),
             ('p-gold', 'Generalization', ['one update moves the', 'values of many states,', 'targets included'])]
    o = []
    for i, (col, t, ls) in enumerate(cards):
        x = 4 + i * 164
        o.append(f'<g class="{col}"><rect class="pf" x="{x}" y="20" width="152" height="112" rx="10"/></g>' + ctxt(col, x + 76, 44, t, 'pt h', 'middle'))
        for j, s in enumerate(ls): o.append(txt(x + 76, 68 + j * 18, s, anchor='middle'))
        if i < 2: o.append(arrow(x + 154, 76, x + 162, 76, 'p-slate', 2))
    o.append(arrow(488, 76, 516, 76, 'p-slate', 2.4))
    o.append(f'<g class="p-rose"><rect class="pd" x="518" y="40" width="112" height="72" rx="10" style="opacity:.16"/><rect class="ps" x="518" y="40" width="112" height="72" rx="10" style="fill:none;stroke-width:2"/></g>'
             + ctxt('p-rose', 574, 68, 'values wobble', 'pt h', 'middle') + ctxt('p-rose', 574, 88, 'or blow up', 'pt h', 'middle'))
    o.append(txt(320, 166, 'Plain Q-learning with a neural network has all three. Experience replay answers the first;', anchor='middle'))
    o.append(txt(320, 184, 'a target network answers the second. The third is the price of generalizing.', anchor='middle'))
    aria = ('Three cards joined by arrows lead to a fourth. Correlated steps: steps in a row look alike, so the network fits the latest stretch and forgets the rest. '
            'A moving target: the target uses the network that the update is changing. Generalization: one update moves the values of many states, targets included. '
            'Together they make the values wobble or blow up. Experience replay answers the first, a target network the second; the third is the price of generalizing.')
    return svg('triad', '0 0 640 196', aria, ''.join(o))


def deck():
    n, cw, gap, x0, y0 = 12, 35, 6, 60, 52
    pick = [2, 5, 9, 10]
    cols = ['p-teal'] * 4 + ['p-blue'] * 4 + ['p-purple'] * 4
    o = [txt(x0, 30, 'replay memory: the last N steps', 'h')]
    for i in range(n):
        x = x0 + i * (cw + gap); col = cols[i]
        o.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{y0}" width="{cw}" height="54" rx="5" style="stroke-width:{2.6 if i in pick else 1.2}"/></g>'
                 + txt(x + cw / 2, y0 + 20, f't{i+1}', 'h', 'middle') + txt(x + cw / 2, y0 + 38, 's,a,r,s′', 'sm', 'middle', 'font-size:9.5px'))
    o.append(arrow(x0 - 6, y0 + 27, x0 - 50, y0 + 27, 'p-slate', 2) + txt(6, y0 + 76, 'oldest') + txt(6, y0 + 90, 'drops out'))
    xe = x0 + n * (cw + gap)
    o.append(arrow(xe + 44, y0 + 27, xe + 4, y0 + 27, 'p-green', 2.4) + ctxt('p-green', 634, y0 + 76, 'new step', 'pt h', 'end') + ctxt('p-green', 634, y0 + 90, 'goes in', 'pt h', 'end'))
    bx = 196
    o.append(ctxt('p-gold', bx - 12, 196, 'a random mini-batch', 'pt h', 'end') + txt(bx - 12, 212, 'for one gradient step', 'sm', 'end'))
    for k, i in enumerate(pick):
        x = x0 + i * (cw + gap) + cw / 2; bxk = bx + k * (cw + 12)
        o.append(line(x, y0 + 56, bxk + cw / 2, 176, 1.4, 'var(--p-gold)', '4 3'))
        o.append(f'<g class="{cols[i]}"><rect class="pf" x="{bxk}" y="178" width="{cw}" height="44" rx="5" style="stroke-width:2.6"/></g>' + txt(bxk + cw / 2, 205, f't{i+1}', 'h', 'middle'))
    o.append(txt(430, 190, 'far-apart steps, from different') + txt(430, 206, 'episodes: close to independent,') + txt(430, 222, 'and each step is used many times'))
    o.append(txt(634, 30, 'colors: three episodes, one after another', 'sm', 'end'))
    aria = ('A row of twelve cards, the replay memory, each card one step with its state, action, reward and next state, colored by the episode it came from. '
            'A new step goes in on the right and the oldest drops out on the left. Four cards from far-apart places, t3, t6, t10 and t11, are drawn at random into a mini-batch '
            'for one gradient step: the batch mixes episodes, so its samples are close to independent, and each step is used many times.')
    return svg('deck', '0 0 640 236', aria, ''.join(o))


def targetnet():
    rng = np.random.default_rng(7); steps = 500; Cs = 100
    th = np.cumsum(rng.normal(0, 0.06, steps)) + 1.0; tm = np.array([th[(i // Cs) * Cs] if i >= Cs else th[0] for i in range(steps)])
    x0, x1, y0, y1 = 56, 470, 20, 168
    lo, hi = float(min(th.min(), tm.min())) - 0.1, float(max(th.max(), tm.max())) + 0.1
    X = lambda i: x0 + i / (steps - 1) * (x1 - x0); Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
    o = [line(x0, y1, x1, y1, 1.2)]
    for c in range(0, steps + 1, Cs):
        xx = X(min(c, steps - 1)); o.append(line(xx, y0, xx, y1, 1, 'var(--line)', '2 4') + txt(xx, y1 + 16, f'{c}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'training steps', anchor='middle'))
    o.append(txt(16, (y0 + y1) / 2, 'one weight', anchor='middle', style='font-weight:700') .replace('<text', f'<text transform="rotate(-90 16 {(y0+y1)/2})"', 1))
    pts = ' '.join(f'{X(i):.1f},{Y(v):.1f}' for i, v in enumerate(th))
    o.append(f'<g class="p-blue"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2"/></g>')
    d = ' '.join(f'{"M" if i == 0 else "L"}{X(i):.1f},{Y(v):.1f}' + (f' L{X(i):.1f},{Y(tm[i+1]):.1f}' if i + 1 < steps and tm[i + 1] != v else '') for i, v in enumerate(tm))
    o.append(f'<g class="p-gold"><path class="ps" d="{d}" style="fill:none;stroke-width:3"/></g>')
    lx = 490
    o.append(f'<g class="p-blue"><line class="ps" x1="{lx}" y1="40" x2="{lx+22}" y2="40" style="stroke-width:2.4"/></g>' + ctxt('p-blue', lx + 28, 44, 'online θ', 'pt h') + txt(lx + 28, 60, 'changes every step'))
    o.append(f'<g class="p-gold"><line class="ps" x1="{lx}" y1="90" x2="{lx+22}" y2="90" style="stroke-width:3"/></g>' + ctxt('p-gold', lx + 28, 94, 'target θ⁻', 'pt h') + txt(lx + 28, 110, 'a frozen copy,') + txt(lx + 28, 126, f'refreshed every {Cs}'))
    o.append(txt(lx, 160, 'targets r + γ max Q(s′, ·; θ⁻)') + txt(lx, 176, 'hold still between copies'))
    aria = (f'One weight of the network over 500 training steps. The online weight, in blue, changes a little at every step. The target copy, in gold, is a staircase: '
            f'it stays frozen and jumps to the online value every {Cs} steps. The targets are computed with the frozen copy, so they hold still between copies.')
    return svg('targetnet', '0 0 640 218', aria, ''.join(o))


def dqnloop():
    boxes = [('p-teal', 'Act', 'ε-greedy on Q(s, ·; θ)'), ('p-green', 'Store', '(s, a, r, s′) in memory'),
             ('p-gold', 'Sample', 'a random mini-batch'), ('p-purple', 'Targets', 'y = r + γ max Q(s′, ·; θ⁻)'), ('p-blue', 'Learn', 'step on (y − Q(s, a; θ))²')]
    cx, cy, rx, ry = 320, 128, 230, 92
    pos = [(cx + rx * math.cos(-math.pi / 2 + k * 2 * math.pi / 5), cy + ry * math.sin(-math.pi / 2 + k * 2 * math.pi / 5)) for k in range(5)]
    o = []
    for k in range(5):
        (xa, ya), (xb, yb) = pos[k], pos[(k + 1) % 5]
        dx, dy = xb - xa, yb - ya; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L
        o.append(arrow(xa + ux * 92 * abs(ux) + ux * 0, ya + uy * 30, xb - ux * 92 * abs(ux), yb - uy * 30, 'p-slate', 2))
    for k, ((col, t, s), (x, y)) in enumerate(zip(boxes, pos)):
        o.append(f'<g class="{col}"><rect class="pf" x="{x-88:.1f}" y="{y-26:.1f}" width="176" height="52" rx="10"/></g>'
                 + ctxt(col, x, y - 5, f'{k+1}  {t}', 'pt h', 'middle') + txt(x, y + 14, s, anchor='middle'))
    o.append(ctxt('p-gold', cx, cy + 2, 'every C steps:', 'pt h', 'middle') + ctxt('p-gold', cx, cy + 20, 'θ⁻ ← θ', 'pt h', 'middle'))
    aria = ('The deep Q-network loop, five boxes in a circle: 1 act epsilon-greedy on Q with the online weights theta; 2 store the step s, a, r, s prime in the replay memory; '
            '3 sample a random mini-batch; 4 compute targets y = r + gamma times the max of Q of s prime with the target weights theta minus; '
            '5 take a gradient step on (y − Q(s, a; θ)) squared; then back to 1. In the middle: every C steps, copy theta into theta minus.')
    return svg('dqnloop', '0 0 640 256', aria, ''.join(o))


def corridorcurve():
    x0, x1, y0, y1 = 56, 440, 14, 190; hi = 0.3
    X = lambda s: x0 + s / NSTEPS * (x1 - x0); Y = lambda v: y1 - min(v, hi) / hi * (y1 - y0)
    o = []
    for v in (0, 0.1, 0.2, 0.3):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v:g}', anchor='end'))
    for s in (0, 3000, 6000, 9000):
        o.append(txt(X(s), y1 + 16, f'{s:,}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'training steps', anchor='middle'))
    o.append(f'<text class="sm" transform="translate(16 {(y0+y1)/2}) rotate(-90)" text-anchor="middle" style="font-weight:700">average |Q − q*|</text>')
    sty = [(('n', 'n'), 'p-rose', '5 4', 'no replay, no target'), (('n', 't'), 'p-gold', '5 4', 'target network only'),
           (('r', 'n'), 'p-teal', '', 'replay only'), (('r', 't'), 'p-blue', '', 'replay + target (DQN)')]
    for k, col, dash, _ in sty:
        m = CORR[k][:, :, 0].mean(0)
        pts = ' '.join(f'{X((i+1)*EVERY):.1f},{Y(v):.1f}' for i, v in enumerate(m))
        o.append(f'<g class="{col}"><polyline class="ps" points="{X(0):.1f},{Y(min(m[0], hi)):.1f} {pts}" style="fill:none;stroke-width:2.4;{"stroke-dasharray:" + dash if dash else ""}"/></g>')
    lx = 460
    o.append(txt(lx, 24, 'Last 3,000 steps:', 'h') + txt(lx, 40, 'error · greedy right · runs > 0.2', 'sm'))
    for i, (k, col, dash, name) in enumerate(sty):
        yy = 66 + i * 36; c = CHECK['corridor'][''.join(k)]
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" style="stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/></g>'
                 + ctxt(col, lx + 28, yy, name, 'pt h', style='font-size:12px') + txt(lx + 28, yy + 15, f'{c["err"]:.3f} · {100*c["right"]:.1f}% · {c["spikes"]} of {CRUNS}'))
    o.append(txt(lx, 66 + 4 * 36 + 2, f'average of {CRUNS} runs'))
    aria = (f'Learning curves on the corridor: the average distance between the learned Q-values and the true q*, over 9,000 training steps, average of {CRUNS} runs. '
            + 'Averaged over the last 3,000 steps: ' + '; '.join(f'{name}: error {CHECK["corridor"]["".join(k)]["err"]:.3f}, greedy action right at {100*CHECK["corridor"]["".join(k)]["right"]:.1f}% of positions, '
                                                                f'error above 0.2 after step 3,000 in {CHECK["corridor"]["".join(k)]["spikes"]} of {CRUNS} runs' for k, _, _, name in sty)
            + '. Replay lowers the error and the number of runs that blow up; the target network alone changes little, and on top of replay it starts slower and ends lowest.')
    return svg('corridorcurve', '0 0 640 232', aria, ''.join(o))


def atari():
    o = []
    for k in range(4):
        x, y = 22 + k * 9, 46 + k * 9
        o.append(f'<g class="p-slate"><rect class="pf" x="{x}" y="{y}" width="80" height="80" rx="3" style="fill:var(--surface)"/></g>')
    o.append(txt(70, 32, '4 frames', 'h', 'middle') + txt(70, 168, '84 × 84 gray', anchor='middle') + txt(70, 184, 'last four screens', anchor='middle'))
    # inside the front frame: a tiny paddle-and-ball sketch
    o.append(f'<g class="p-slate"><rect class="pd" x="62" y="160" width="0" height="0"/></g>')
    fx, fy = 49, 73
    o.append(f'<rect x="{fx+10}" y="{fy+64}" width="18" height="4" style="fill:var(--ink-2)"/><circle cx="{fx+48}" cy="{fy+34}" r="3" style="fill:var(--ink-2)"/>'
             + ''.join(f'<rect x="{fx+6+j*14}" y="{fy+8}" width="12" height="5" style="fill:var(--p-{c})"/>' for j, c in enumerate(['rose', 'orange', 'gold', 'green', 'blue'])))
    layers = [('p-blue', 'conv 32', '8×8, stride 4', '20 × 20 × 32', 62), ('p-blue', 'conv 64', '4×4, stride 2', '9 × 9 × 64', 46), ('p-blue', 'conv 64', '3×3, stride 1', '7 × 7 × 64', 38),
              ('p-purple', 'dense 512', 'fully connected', '512', 96)]
    x = 162
    for col, t, s, shape, h in layers:
        w = 50
        o.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{100-h/2:.1f}" width="{w}" height="{h}" rx="5"/></g>'
                 + ctxt(col, x + w / 2, 100 - h / 2 - 22, t, 'pt h', 'middle') + txt(x + w / 2, 100 - h / 2 - 8, s, anchor='middle', style='font-size:10px')
                 + txt(x + w / 2, 100 + h / 2 + 16, shape, anchor='middle', style='font-size:10.5px'))
        o.append(arrow(x - 26 if x > 162 else 132, 100, x - 4, 100, 'p-slate', 1.8))
        x += 92
    o.append(arrow(x - 40, 100, x - 6, 100, 'p-slate', 1.8))
    for j in range(5):
        yy = 48 + j * 24 if j < 4 else 48 + 4 * 24 + 6
        lab = ['Q(s, noop)', 'Q(s, fire)', 'Q(s, left)', 'Q(s, right)', '⋮ up to 18'][j]
        o.append(f'<g class="p-gold"><circle class="pf" cx="{x+2}" cy="{yy}" r="8"/></g>' if j < 4 else '')
        o.append(txt(x + 16, yy + 4, lab, 'h' if j < 4 else 'sm'))
    o.append(txt(632, 196, 'one output per joystick action', anchor='end'))
    o.append(txt(320, 226, 'Hidden layers use rectified linear units (ReLU). One network and one set of settings played all 49 games.', anchor='middle'))
    aria = ('The deep Q-network for Atari. The input is the last four screens, each shrunk to 84 by 84 gray pixels, stacked so that motion is visible. '
            'Three convolutional layers follow: 32 filters of 8 by 8 with stride 4 give 20 by 20 by 32; 64 filters of 4 by 4 with stride 2 give 9 by 9 by 64; '
            '64 filters of 3 by 3 with stride 1 give 7 by 7 by 64. A dense layer of 512 units follows, then one output per joystick action, up to 18, each the Q-value of that action. '
            'The same network and settings played all 49 games.')
    return svg('atari', '0 0 640 236', aria, ''.join(o))


def overest():
    o = []
    # left: one draw
    x0, y0, bw = 40, 120, 34
    Yv = lambda v: y0 - v * 40
    o.append(ctxt('p-slate', 130, 22, 'One set of estimates', 'pt h', 'middle'))
    o.append(line(28, y0, 228, y0, 1.6) + txt(232, y0 + 4, 'true value 0 for all four', 'sm'))
    k = int(np.argmax(ONE))
    for i, v in enumerate(ONE):
        x = x0 + i * (bw + 12); col = 'p-gold' if i == k else 'p-blue'
        top, h = (Yv(v), y0 - Yv(v)) if v > 0 else (y0, Yv(v) - y0)
        o.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{top:.1f}" width="{bw}" height="{max(h,1):.1f}" rx="3"/></g>'
                 + txt(x + bw / 2, (top - 6) if v > 0 else (top + h + 14), num(float(v)), 'sm', 'middle') + txt(x + bw / 2, 214, f'a{i+1}', 'sm', 'middle'))
    o.append(ctxt('p-gold', 130, 232, f'max = {num(float(ONE.max()))}, not 0', 'pt h', 'middle'))
    # right: histograms of the max and of the double estimate over 100,000 draws
    hx0, hx1, hy1 = 330, 610, 200; lo, hi = -3.0, 4.0
    X = lambda v: hx0 + (v - lo) / (hi - lo) * (hx1 - hx0)
    bins = np.linspace(lo, hi, 57)
    hm, _ = np.histogram(OMAX, bins); hd, _ = np.histogram(ODBL, bins); top = max(hm.max(), hd.max())
    o.append(ctxt('p-slate', (hx0 + hx1) / 2, 22, f'Over {len(OMAX):,} sets', 'pt h', 'middle'))
    for hcount, col in ((hd, 'p-blue'), (hm, 'p-gold')):
        pts = ' '.join(f'{X(bins[i]):.1f},{hy1 - c / top * 140:.1f} {X(bins[i+1]):.1f},{hy1 - c / top * 140:.1f}' for i, c in enumerate(hcount))
        o.append(f'<g class="{col}"><polyline class="ps" points="{X(lo):.1f},{hy1} {pts} {X(hi):.1f},{hy1}" style="fill:none;stroke-width:2"/></g>')
    o.append(line(hx0, hy1, hx1, hy1, 1.2))
    for v in (-2, 0, 2, 4):
        o.append(txt(X(v), hy1 + 16, num(v, 0), anchor='middle'))
    mmax, mdbl = float(OMAX.mean()), float(ODBL.mean())
    o.append(line(X(mmax), 44, X(mmax), hy1, 1.6, 'var(--p-gold)', '4 3') + line(X(mdbl), 44, X(mdbl), hy1, 1.6, 'var(--p-blue)', '4 3'))
    o.append(ctxt('p-gold', X(mmax) + 6, 50, f'max: average {num(mmax)}', 'pt h') + ctxt('p-blue', X(mdbl) - 6, 50, f'double: average {num(mdbl, 3)}', 'pt h', 'end'))
    o.append(txt((hx0 + hx1) / 2, 236, 'double: pick with one estimate, score with another', anchor='middle'))
    aria = (f'Left: four actions whose true values are all 0, each estimated with random error of size 1. One such set of estimates is {", ".join(num(float(v)) for v in ONE)}; '
            f'its max is {num(float(ONE.max()))}, not 0. Right: over {len(OMAX):,} such sets the max averages {num(mmax)}, while the double estimate, which picks the action with one set of estimates '
            f'and scores it with an independent second set, averages {num(mdbl, 3)}. The max is biased upward; the double estimate is not.')
    return svg('overest', '0 0 640 244', aria, ''.join(o))


FIG['statecount'] = statecount()
FIG['tablenet'] = tablenet()
FIG['linexample'] = linexample()
FIG['triad'] = triad()
FIG['deck'] = deck()
FIG['targetnet'] = targetnet()
FIG['dqnloop'] = dqnloop()
FIG['corridorcurve'] = corridorcurve()
FIG['atari'] = atari()
FIG['overest'] = overest()

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig104.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in CHECK.items(): print(k, v)
