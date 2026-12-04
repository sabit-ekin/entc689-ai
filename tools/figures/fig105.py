"""Figures for Section 10.5 (policy gradients, actor-critic and PPO). Every number drawn or quoted is computed here.
Run:  uv run --with numpy python3 tools/figures/fig105.py   -> tools/figures/fig105.json  {name: svg}   (under a minute)
      python3 tools/figures/layout105.py                    -> puts the figures into the section
The bandit: four arms with mean rewards 4.0, 4.4, 4.8, 4.2 (arm 3 is best) and noise of standard deviation 1; a softmax
policy over four preferences that start at 0; 1,000 pulls. REINFORCE moves the preferences by alpha (R - b) grad log pi;
the baseline b is the average of all earlier rewards (0 before the first pull). "Locked onto a wrong arm" means the
probability of the best arm is below 0.1 after the last pull. All bandit numbers are over 500 seeded runs (numpy's
default_rng); the browser simulation and the Python cell use other generators and show their own runs.
PPO on the bandit: batches of 16 pulls, 62 batches (992 pulls); advantage = reward - average of all earlier rewards
(the batch mean for the first batch); each batch is used for 1 or 10 epochs of full-batch gradient ascent on the ratio
objective, with or without the clip (epsilon = 0.2).
The grid world is the slippery 4 x 3 world of 10.1-10.3 (+10 goal, -10 pit, -1 per step, 0.8 / 0.1 / 0.1 slip,
gamma = 0.9). Actor-critic: tabular softmax actor and tabular critic, both step 0.1, 2,000 episodes of at most 100
steps, 200 seeds; each learned policy is scored by its exact value from the start (a linear solve)."""
import json, math, os, multiprocessing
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


def box(col, x, y, w, h, rx=10):
    return f'<g class="{col}"><rect class="pf" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}"/></g>'


def ylabel(x, y, s):
    return f'<text class="sm" transform="translate({x} {y}) rotate(-90)" text-anchor="middle" style="font-weight:700">{s}</text>'


def num(v, d=2):
    s = f'{v:,.{d}f}'
    return ('−' + s[1:]) if s.startswith('-') else s


def softmax(h):
    e = np.exp(h - h.max(-1, keepdims=True)); return e / e.sum(-1, keepdims=True)


# ================= computations =================
# ---- short corridor with switched actions (Sutton & Barto, Example 13.1): states 0, 1, 2, then the goal; -1 per step;
# in state 1 the two actions are reversed. The agent cannot tell the states apart, so it has one P(right) = p.
def corridor_J(p):
    A = np.array([[p, -p, 0], [-p, 1, -(1 - p)], [0, -(1 - p), 1]]); return float(np.linalg.solve(A, -np.ones(3))[0])
PSTAR = 2 - math.sqrt(2); JSTAR = corridor_J(PSTAR)
_ps = np.linspace(0.001, 0.999, 9981); _js = np.array([corridor_J(p) for p in _ps])
assert abs(_ps[_js.argmax()] - PSTAR) < 1e-3 and abs(JSTAR + 6 + 4 * math.sqrt(2)) < 1e-9
CHECK['corridor'] = dict(pstar=round(PSTAR, 4), Jstar=round(JSTAR, 4), **{f'J({p})': round(corridor_J(p), 3) for p in (0.05, 0.1, 0.5, 0.9, 0.95)})

# ---- the worked example: softmax over three actions, preferences 0, action 3 sampled, step 0.5
EXA = 0.5
def ex_step(R, b):
    p = softmax(np.zeros(3)); g = -p.copy(); g[2] += 1; h = EXA * (R - b) * g; return h, softmax(h)
EX = {f'R{R}b{b}': ex_step(R, b) for R, b in ((6, 0), (3, 0), (6, 4), (3, 4))}
CHECK['example'] = {k: dict(h=np.round(h, 4).tolist(), p=np.round(p, 4).tolist()) for k, (h, p) in EX.items()}

# ---- Gaussian policy: one batch of eight actions from N(0, 1); reward -(a - 2)^2; advantage = reward - batch mean
GMU, GSIG, GTGT, GSTEP = 0.0, 1.0, 2.0, 0.4
GA = np.round(np.random.default_rng(11).normal(GMU, GSIG, 8), 2)
GR = -(GA - GTGT) ** 2; GADV = GR - GR.mean(); GPUSH = GADV * (GA - GMU) / GSIG ** 2
GGRAD = float(GPUSH.mean()); GMU2 = GMU + GSTEP * GGRAD
CHECK['gauss'] = dict(a=GA.tolist(), adv=np.round(GADV, 2).tolist(), push=np.round(GPUSH, 2).tolist(), grad=round(GGRAD, 3), mu2=round(GMU2, 3))

# ---- the bandit, 500 runs at once
MU = np.array([4.0, 4.4, 4.8, 4.2]); K = 4; BEST = 2; T = 1000; RUNS = 500


def sample(p, rng, size=None):
    """one draw per row of p (rows = runs); size adds a batch dimension"""
    c = p.cumsum(-1)
    if size is None:
        return np.minimum((c < rng.random(len(p))[:, None]).sum(-1), K - 1)
    u = rng.random((len(p), size))
    return np.minimum((c[:, None, :] < u[:, :, None]).sum(-1), K - 1)


def bandit(alpha, base, seed=1):
    rng = np.random.default_rng(seed); ar = np.arange(RUNS)
    h = np.zeros((RUNS, K)); rbar = np.zeros(RUNS); P = np.zeros((T + 1, RUNS)); best = np.zeros((T, RUNS), bool)
    for t in range(T):
        p = softmax(h); P[t] = p[:, BEST]; a = sample(p, rng); r = MU[a] + rng.normal(size=RUNS)
        g = -p; g[ar, a] += 1
        h += alpha * (r - (rbar if base else 0.0))[:, None] * g
        rbar += (r - rbar) / (t + 1); best[t] = a == BEST
    P[T] = softmax(h)[:, BEST]
    return P, best


def bstats(P, best):
    return dict(best=round(100 * float(best[-100:].mean()), 1), wrong=round(100 * float((P[-1] < 0.1).mean()), 1),
                median_end=round(float(np.median(P[-1])), 3))


BAND = {}
for base, alphas in ((False, (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4)), (True, (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2))):
    for al in alphas:
        BAND[(base, al)] = bandit(al, base)
CHECK['bandit'] = {f'{"base" if b else "none"} {al}': bstats(*v) for (b, al), v in BAND.items()}
BEST_NONE = max((a for (b, a) in BAND if not b), key=lambda a: CHECK['bandit'][f'none {a}']['best'])
BEST_BASE = max((a for (b, a) in BAND if b), key=lambda a: CHECK['bandit'][f'base {a}']['best'])
CHECK['bandit_best_alpha'] = dict(none=BEST_NONE, base=BEST_BASE)
assert (BEST_NONE, BEST_BASE) == (0.02, 0.2), (BEST_NONE, BEST_BASE)   # the text and the figures name these two


# ---- PPO-style updates on the bandit
N, ITERS, EPS = 16, 62, 0.2


def ppo(eta, epochs, clip, seed=3):
    rng = np.random.default_rng(seed); ar = np.arange(RUNS)[:, None]
    h = np.zeros((RUNS, K)); rbar = np.zeros(RUNS); n = 0
    for it in range(ITERS):
        p_old = softmax(h); a = sample(p_old, rng, N); r = MU[a] + rng.normal(size=(RUNS, N))
        A = r - (rbar[:, None] if n else r.mean(1, keepdims=True))
        rbar = (rbar * n + r.sum(1)) / (n + N); n += N
        po = p_old[ar, a]
        for _ in range(epochs):
            p = softmax(h); ratio = p[ar, a] / po
            w = ratio * A
            if clip:
                w = w * ~(((A > 0) & (ratio > 1 + EPS)) | ((A < 0) & (ratio < 1 - EPS)))
            G = np.zeros((RUNS, K)); np.add.at(G, (np.broadcast_to(ar, a.shape), a), w)
            G -= p * w.sum(1, keepdims=True)
            h += eta * G / N
    return softmax(h)[:, BEST]


ETAS = (0.2, 0.5, 1.0, 2.0, 4.0); PPOSET = ((1, False), (10, False), (10, True))
PPO = {(e, c, eta): ppo(eta, e, c) for e, c in PPOSET for eta in ETAS}
CHECK['ppo'] = {f'epochs {e} clip {c} eta {eta}': dict(wrong=round(100 * float((v < 0.1).mean()), 1), median_end=round(float(np.median(v)), 3))
                for (e, c, eta), v in PPO.items()}

# ---- the grid world: random-policy values, the optimum, actor-critic
COLS, ROWS = 4, 3
START, GOAL, PIT, WALL = (0, 2), (3, 0), (3, 1), (1, 1)
MOVES = [(0, -1), (1, 0), (0, 1), (-1, 0)]                    # up, right, down, left
STATES = [(c, r) for r in range(ROWS) for c in range(COLS) if (c, r) not in (WALL, GOAL, PIT)]
IDX = {s: i for i, s in enumerate(STATES)}; GAM = 0.9
reward = lambda n: 10 if n == GOAL else -10 if n == PIT else -1


def move(s, d):
    n = (s[0] + MOVES[d][0], s[1] + MOVES[d][1])
    return s if not (0 <= n[0] < COLS and 0 <= n[1] < ROWS) or n == WALL else n


def outcomes(s, a):
    return [(p, move(s, d)) for d, p in ((a, 0.8), ((a + 1) % 4, 0.1), ((a + 3) % 4, 0.1))]


def evaluate(pi):
    n = len(STATES); A = np.eye(n); b = np.zeros(n)
    for s in STATES:
        i = IDX[s]
        for a in range(4):
            for p, t in outcomes(s, a):
                w = pi[i, a] * p; b[i] += w * reward(t)
                if t not in (GOAL, PIT): A[i, IDX[t]] -= GAM * w
    return np.linalg.solve(A, b)


def qvals(V, s):
    return np.array([sum(p * (reward(t) + (0 if t in (GOAL, PIT) else GAM * V[IDX[t]])) for p, t in outcomes(s, a)) for a in range(4)])


VR = evaluate(np.full((len(STATES), 4), 0.25))
ADV_CELL = (2, 1); QR = qvals(VR, ADV_CELL); VRC = float(VR[IDX[ADV_CELL]])
V = np.zeros(len(STATES))
for _ in range(2000):
    V = np.array([qvals(V, s).max() for s in STATES])
VOPT = float(V[IDX[START]])
CHECK['grid'] = dict(random_V_start=round(float(VR[IDX[START]]), 4), optimum_V_start=round(VOPT, 4),
                     adv_cell=ADV_CELL, Q=np.round(QR, 3).tolist(), V=round(VRC, 3), A=np.round(QR - VRC, 3).tolist())


def actor_critic(seed, episodes=2000, aw=0.1, ah=0.1):
    rng = np.random.default_rng(seed); Vc = np.zeros(len(STATES)); H = np.zeros((len(STATES), 4))
    for _ in range(episodes):
        s = START
        for _ in range(100):
            i = IDX[s]; p = np.exp(H[i] - H[i].max()); p /= p.sum(); a = rng.choice(4, p=p); u = rng.random()
            n = move(s, a if u < 0.8 else (a + 1) % 4 if u < 0.9 else (a + 3) % 4)
            done = n in (GOAL, PIT); delta = reward(n) + (0 if done else GAM * Vc[IDX[n]]) - Vc[i]
            Vc[i] += aw * delta; g = -p; g[a] += 1; H[i] += ah * delta * g; s = n
            if done: break
    return float(evaluate(softmax(H))[IDX[START]])


if __name__ == '__main__':
    with multiprocessing.get_context('fork').Pool() as pool:
        AC = np.array(pool.map(actor_critic, range(200)))
    CHECK['actor_critic'] = dict(runs=len(AC), median=round(float(np.median(AC)), 3), mean=round(float(AC.mean()), 3),
                                 min=round(float(AC.min()), 3), max=round(float(AC.max()), 3),
                                 within_0_1=int((AC > VOPT - 0.1).sum()), below_0=int((AC < 0).sum()))

C = dict(slate='p-slate', blue='p-blue', teal='p-teal', gold='p-gold', green='p-green', purple='p-purple', orange='p-orange', rose='p-rose')


# ================= figures =================
def policynet():
    o = [txt(70, 22, 'state s', 'h', 'middle')]
    o.append(f'<g class="p-teal"><rect class="pf" x="40" y="96" width="60" height="44" rx="8"/></g>' + txt(70, 123, 's', 'h', 'middle'))
    ins = [(132, 70 + i * 32) for i in range(4)]; hid = [(212, 54 + i * 32) for i in range(5)]
    o.append(arrow(102, 118, 120, 118, 'p-slate', 2))
    for a in ins:
        for b in hid: o.append(line(*a, *b, 1, 'var(--line)'))
    for x, y in ins + hid: o.append(f'<g class="p-purple"><circle class="pf" cx="{x}" cy="{y}" r="9"/></g>')
    o.append(txt(172, 222, 'one network, weights θ', anchor='middle'))
    # discrete head
    o.append(arrow(226, 80, 300, 62, 'p-blue', 2.2) + arrow(226, 160, 300, 176, 'p-orange', 2.2))
    o.append(ctxt('p-blue', 308, 24, 'Discrete actions: a softmax head', 'pt h'))
    probs = [0.15, 0.55, 0.2, 0.1]; labs = ['↑', '→', '↓', '←']
    for i, (pr, lb) in enumerate(zip(probs, labs)):
        x = 320 + i * 44; hgt = pr * 110
        o.append(f'<g class="p-blue"><rect class="pf" x="{x}" y="{100 - hgt:.1f}" width="30" height="{hgt:.1f}" rx="3"/></g>' + txt(x + 15, 116, lb, 'h', 'middle'))
    o.append(txt(500, 62, 'π(a | s; θ): one') + txt(500, 78, 'probability per') + txt(500, 94, 'action, summing to 1'))
    # continuous head
    o.append(ctxt('p-orange', 308, 146, 'Continuous action: a Gaussian head', 'pt h'))
    xs = np.linspace(-3, 3, 61); bx0, by0 = 320, 218
    pts = ' '.join(f'{bx0 + (x + 3) * 26:.1f},{by0 - 52 * math.exp(-x * x / 2):.1f}' for x in xs)
    o.append(f'<g class="p-orange"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.4"/></g>' + line(bx0, by0, bx0 + 156, by0, 1.2))
    o.append(line(bx0 + 78, by0, bx0 + 78, by0 - 52, 1.4, 'var(--p-orange)', '3 3') + ctxt('p-orange', bx0 + 78, by0 + 15, 'μ(s)', 'pt h', 'middle'))
    o.append(arrow(bx0 + 82, by0 - 26, bx0 + 104, by0 - 26, 'p-orange', 1.6) + ctxt('p-orange', bx0 + 108, by0 - 22, 'σ(s)', 'pt h'))
    o.append(txt(500, 178, 'outputs μ and σ; the') + txt(500, 194, 'action is a draw, such') + txt(500, 210, 'as a steering angle'))
    aria = ('A state s goes into one neural network with weights theta. The network ends in one of two heads. A softmax head for discrete actions gives one probability per action, '
            'here up, right, down and left, summing to 1. A Gaussian head for a continuous action outputs a mean mu of s and a spread sigma of s, and the action, such as a steering angle, is a draw from that bell curve.')
    return svg('policynet', '0 0 640 236', aria, ''.join(o))


def stochastic():
    o = []
    cells = [('S', 'p-teal', 'start'), ('', 'p-rose', 'switched'), ('', 'p-slate', ''), ('G', 'p-green', 'goal')]
    for i, (s, col, lab) in enumerate(cells):
        x = 120 + i * 104
        o.append(box(col, x, 14, 88, 40, 8) + txt(x + 44, 40, s, 'h', 'middle'))
        if lab: o.append(ctxt(col, x + 44, 68, lab, 'pt h', 'middle', 'font-size:11px'))
    o.append(txt(116, 30, '−1 per step;', 'sm', 'end') + txt(116, 46, 'all three look', 'sm', 'end') + txt(116, 62, 'the same', 'sm', 'end'))
    o.append(txt(330, 84, 'in the pink cell, right moves left and left moves right', anchor='middle'))
    x0, x1, y0, y1 = 120, 440, 100, 226; lo = -100
    X = lambda p: x0 + p * (x1 - x0); Y = lambda j: y0 + (min(-j, -lo) / -lo) * (y1 - y0)
    for v in (0, -25, -50, -75, -100):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == -100 else '2 4') + txt(x0 - 8, Y(v) + 4, num(v, 0), anchor='end'))
    for p in (0, 0.25, 0.5, 0.75, 1):
        o.append(txt(X(p), y1 + 16, f'{p:g}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 32, 'p = probability of choosing right (the same in every cell)', anchor='middle'))
    o.append(ylabel(70, (y0 + y1) / 2, 'value J(p)'))
    ps = [p for p in np.linspace(0.005, 0.995, 397) if corridor_J(p) > lo]
    pts = ' '.join(f'{X(p):.1f},{Y(corridor_J(p)):.1f}' for p in ps)
    o.append(f'<g class="p-blue"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6"/></g>')
    o.append(f'<g class="p-green"><circle class="pd" cx="{X(PSTAR):.1f}" cy="{Y(JSTAR):.1f}" r="5.5"/></g>')
    for p, col in ((0.95, 'p-rose'), (0.05, 'p-rose')):
        o.append(f'<g class="{col}"><circle class="pd" cx="{X(p):.1f}" cy="{Y(corridor_J(p)):.1f}" r="5"/></g>')
    lx = 462
    o.append(ctxt('p-green', lx, 118, 'best: random, p = ' + num(PSTAR, 2), 'pt h') + txt(lx, 134, f'J = {num(JSTAR, 1)} per episode'))
    o.append(ctxt('p-rose', lx, 166, 'ε-greedy (ε = 0.1)', 'pt h') + txt(lx, 182, f'mostly right: J = {num(corridor_J(0.95), 1)}') + txt(lx, 198, f'mostly left: J = {num(corridor_J(0.05), 1)}'))
    aria = (f'Top: a corridor of four cells, start, a switched cell, a plain cell and the goal, with reward −1 per step. In the switched cell right moves left and left moves right, '
            f'and the agent cannot tell the three cells apart, so it uses one probability p of choosing right everywhere. Bottom: the value J of p, the expected total reward from the start. '
            f'It peaks at p = {PSTAR:.2f} with J = {JSTAR:.1f}. An epsilon-greedy agent with epsilon 0.1 picks right with probability 0.95 or 0.05 and gets {corridor_J(0.95):.1f} or {corridor_J(0.05):.1f}: '
            f'the best policy here is a random one.')
    return svg('stochastic', '0 0 640 264', aria, ''.join(o))


def bars3(x0, y0, p_before, p_after, col_up, title, sub, title_col):
    o = [ctxt(title_col, x0 + 100, y0 - 30, title, 'pt h', 'middle'), txt(x0 + 100, y0 - 14, sub, 'sm', 'middle')]
    H = 120; base = y0 + H
    o.append(line(x0, base, x0 + 200, base, 1.2))
    for i in range(3):
        x = x0 + 14 + i * 62; hb = p_before[i] * H; ha = p_after[i] * H
        col = col_up if i == 2 else 'p-slate'
        o.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{base - ha:.1f}" width="44" height="{ha:.1f}" rx="3"/></g>')
        o.append(line(x - 4, base - hb, x + 48, base - hb, 1.6, 'var(--ink-2)', '4 3'))
        o.append(txt(x + 22, base - max(ha, hb) - 6, num(p_after[i], 3), 'sm', 'middle'))
        o.append(txt(x + 22, base + 16, f'a{i+1}' + (' (taken)' if i == 2 else ''), 'h' if i == 2 else 'sm', 'middle'))
    return ''.join(o)


def pushup():
    p0 = np.full(3, 1 / 3); o = []
    o.append(bars3(40, 56, p0, EX['R6b0'][1], 'p-green', 'Reward R = 6', 'step α·R = 0.5 × 6 = 3', 'p-green'))
    o.append(bars3(360, 56, p0, EX['R3b0'][1], 'p-gold', 'Reward R = 3', 'step α·R = 0.5 × 3 = 1.5', 'p-gold'))
    o.append(line(262, 112, 284, 112, 1.6, 'var(--ink-2)', '4 3') + txt(273, 130, 'before:', 'sm', 'middle') + txt(273, 144, '1/3 each', 'sm', 'middle'))
    o.append(txt(320, 222, 'The taken action goes up and the others go down, by more when the reward is bigger.', anchor='middle'))
    aria = (f'Probability bars for three actions before and after one policy-gradient step with step size 0.5. Before, each action has probability one third. Action 3 is taken. '
            f'With reward 6 it rises to {EX["R6b0"][1][2]:.3f} and the other two fall to {EX["R6b0"][1][0]:.3f}. With reward 3 it rises to {EX["R3b0"][1][2]:.3f} and the others fall to {EX["R3b0"][1][0]:.3f}. '
            'The taken action goes up and the others go down, by more when the reward is bigger.')
    return svg('pushup', '0 0 640 232', aria, ''.join(o))


def noise():
    p0 = np.full(3, 1 / 3); o = []
    o.append(bars3(40, 56, p0, EX['R3b0'][1], 'p-rose', 'No baseline: push by R = 3', 'below average, yet pushed up', 'p-rose'))
    o.append(bars3(360, 56, p0, EX['R3b4'][1], 'p-blue', 'Baseline b = 4: push by R − b = −1', 'below average, so pushed down', 'p-blue'))
    o.append(line(262, 112, 284, 112, 1.6, 'var(--ink-2)', '4 3') + txt(273, 130, 'before:', 'sm', 'middle') + txt(273, 144, '1/3 each', 'sm', 'middle'))
    o.append(txt(320, 222, 'The rewards here average 4. A 3 is bad news, but only the baseline makes the step say so.', anchor='middle'))
    aria = (f'The same step for a reward of 3 when rewards average about 4. Without a baseline the taken action rises from one third to {EX["R3b0"][1][2]:.3f}, although 3 is below average. '
            f'With the baseline 4 the step uses R − b = −1, and the taken action falls to {EX["R3b4"][1][2]:.3f} while the others rise to {EX["R3b4"][1][0]:.3f}.')
    return svg('noise', '0 0 640 232', aria, ''.join(o))


def continuous():
    x0, x1, y0, y1 = 40, 600, 30, 170; lo, hi = -2.6, 3.4
    X = lambda a: x0 + (a - lo) / (hi - lo) * (x1 - x0)
    o = [line(x0, y1, x1, y1, 1.2)]
    for v in range(-2, 4):
        o.append(line(X(v), y1, X(v), y1 + 4, 1.2) + txt(X(v), y1 + 18, num(v, 0), anchor='middle'))
    o.append(txt(x1, y1 + 34, 'action a', anchor='end'))
    xs = np.linspace(lo, hi, 121)
    for mu, col, dash, w in ((GMU, 'p-orange', '', 2.6), (GMU2, 'p-orange', '6 4', 2)):
        pts = ' '.join(f'{X(a):.1f},{y1 - 110 * math.exp(-(a - mu) ** 2 / 2):.1f}' for a in xs)
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:{w};{"stroke-dasharray:" + dash if dash else ""}"/></g>')
    o.append(line(X(GTGT), y0 + 40, X(GTGT), y1, 1.4, 'var(--p-green)', '3 3') + ctxt('p-green', X(GTGT) + 6, y0 + 54, 'best action 2', 'pt h'))
    for a, A in zip(GA, GADV):
        col = 'p-green' if A > 0 else 'p-rose'
        o.append(f'<g class="{col}"><circle class="pd" cx="{X(a):.1f}" cy="{y1:.1f}" r="5"/></g>')
    # each sample's push on mu, drawn as an arrow above the axis, length proportional to the push
    order = np.argsort(GA)
    for k, i in enumerate(order):
        a, pu = GA[i], GPUSH[i]; yy = y1 - 16 - (k % 2) * 10
        col = 'p-blue' if pu > 0 else 'p-purple'
        if abs(pu) > 0.05: o.append(arrow(X(a), yy, X(a) + pu * 10, yy, col, 1.8))
    o.append(ctxt('p-orange', X(GMU) - 6, y1 - 116, f'μ = {num(GMU, 0)}', 'pt h', 'end') + ctxt('p-orange', X(GMU2) + 6, y1 - 116, f'after one step: μ = {num(GMU2, 2)}', 'pt h'))
    o.append(txt(x0, 220, f'8 actions drawn from N(0, 1); reward −(a − 2)²; dots green if better than the batch average, pink if worse.'))
    o.append(txt(x0, 238, f'Each pushes μ by (R − average)(a − μ)/σ² (arrows). Average push {num(GGRAD, 3)}; with step {GSTEP:g}, μ moves to {num(GMU2, 2)}.'))
    aria = (f'A Gaussian policy over a continuous action with mean 0 and spread 1. Eight actions are drawn: {", ".join(num(a) for a in GA)}. The reward is minus the squared distance from the best action 2. '
            f'Actions better than the batch average pull the mean toward themselves and worse ones push it away, each by the advantage times (a − μ) over σ squared. '
            f'All but one tiny push point right, toward 2; they average {GGRAD:.2f}, and a step of {GSTEP} moves the mean from 0 to {GMU2:.2f}.')
    return svg('continuous', '0 0 640 248', aria, ''.join(o))


def reinforce_loop():
    steps = [('p-teal', 'Play', ['one episode with π<tspan baseline-shift="sub" style="font-size:72%">θ</tspan>:', 's₀, a₀, r₁, s₁, a₁, r₂, …']), ('p-gold', 'Score', ['for each step t, the', 'return G<tspan baseline-shift="sub" style="font-size:72%">t</tspan> that followed']),
             ('p-blue', 'Push', ['θ ← θ + α G<tspan baseline-shift="sub" style="font-size:72%">t</tspan>', '∇ log π(a<tspan baseline-shift="sub" style="font-size:72%">t</tspan> | s<tspan baseline-shift="sub" style="font-size:72%">t</tspan>; θ)'])]
    o = []
    for i, (col, t, ls) in enumerate(steps):
        x = 10 + i * 212
        o.append(box(col, x, 30, 192, 96) + ctxt(col, x + 96, 58, f'{i+1}  {t}', 'pt h', 'middle'))
        for j, s in enumerate(ls): o.append(txt(x + 96, 84 + j * 20, s, anchor='middle'))
        if i < 2: o.append(arrow(x + 194, 78, x + 210, 78, 'p-slate', 2.2))
    o.append(f'<path d="M530,128 C530,176 110,176 110,130" style="fill:none;stroke:var(--p-slate);stroke-width:2.2"/>' + arrow(110.5, 140, 110, 130, 'p-slate', 2.2))
    o.append(txt(320, 190, 'repeat with the new policy: the old episodes are thrown away', anchor='middle'))
    aria = ('The REINFORCE loop in three boxes. 1 Play: run one episode with the current policy and record states, actions and rewards. '
            '2 Score: for each step t, compute the return G_t that followed. 3 Push: move theta by alpha times G_t times the gradient of log pi of a_t given s_t. '
            'Then repeat with the new policy; the old episodes are thrown away.')
    return svg('reinforceloop', '0 0 640 200', aria, ''.join(o))


def basecurve():
    x0, x1, y0, y1 = 56, 430, 16, 190
    X = lambda t: x0 + t / T * (x1 - x0); Y = lambda v: y1 - v * (y1 - y0)
    o = []
    for v in (0, 0.25, 0.5, 0.75, 1):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v:g}', anchor='end'))
    for t in (0, 250, 500, 750, 1000):
        o.append(txt(X(t), y1 + 16, f'{t:,}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'pulls', anchor='middle') + ylabel(16, (y0 + y1) / 2, 'P(best arm)'))
    sets = [((False, 0.2), 'p-rose', '5 4', 'no baseline, α = 0.2'), ((False, BEST_NONE), 'p-gold', '', f'no baseline, α = {BEST_NONE:g}'), ((True, BEST_BASE), 'p-blue', '', f'baseline, α = {BEST_BASE:g}')]
    ts = np.arange(0, T + 1, 5)
    for k, col, dash, _ in sets:
        P = BAND[k][0][ts]; q10, med, q90 = np.percentile(P, [10, 50, 90], axis=1)
        if not dash:
            poly = ' '.join(f'{X(t):.1f},{Y(v):.1f}' for t, v in zip(ts, q90)) + ' ' + ' '.join(f'{X(t):.1f},{Y(v):.1f}' for t, v in zip(ts[::-1], q10[::-1]))
            o.append(f'<g class="{col}"><polygon class="pd" points="{poly}" style="opacity:.14"/></g>')
        pts = ' '.join(f'{X(t):.1f},{Y(v):.1f}' for t, v in zip(ts, med))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/></g>')
    lx = 450
    o.append(txt(lx, 24, 'median of 500 runs;', 'h') + txt(lx, 40, 'band: middle 80% of runs', 'sm'))
    for i, (k, col, dash, name) in enumerate(sets):
        yy = 72 + i * 46; c = CHECK['bandit'][f'{"base" if k[0] else "none"} {k[1]}']
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" style="stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/></g>'
                 + ctxt(col, lx + 28, yy, name, 'pt h', style='font-size:12px') + txt(lx + 28, yy + 15, f'best arm {num(c["best"], 1)}% of last 100') + txt(lx + 28, yy + 29, f'stuck on a wrong arm: {num(c["wrong"], 1)}%'))
    aria = ('The probability of the best arm over 1,000 pulls of the four-armed bandit, median of 500 runs, with a band for the middle 80% of runs. '
            + '; '.join(f'{name}: best arm chosen in {CHECK["bandit"][("base " if k[0] else "none ") + format(k[1], "g")]["best"]}% of the last 100 pulls, stuck on a wrong arm in {CHECK["bandit"][("base " if k[0] else "none ") + format(k[1], "g")]["wrong"]}% of runs' for k, _, _, name in sets)
            + '. Without a baseline a large step locks many runs onto a wrong arm and a small step learns slowly; with a baseline the large step learns fast and safely.')
    return svg('basecurve', '0 0 640 232', aria, ''.join(o))


def advantage():
    names = ['↑ up', '→ right', '↓ down', '← left']; cols = ['p-blue', 'p-rose', 'p-teal', 'p-purple']
    o = []
    # mini grid on the left
    gx, gy, cs = 24, 40, 40
    for c in range(COLS):
        for r in range(ROWS):
            cell = (c, r); fill = 'var(--surface)'
            o.append(f'<rect x="{gx + c*cs}" y="{gy + r*cs}" width="{cs}" height="{cs}" style="fill:{fill};stroke:var(--line)"/>')
            if cell == WALL: o.append(f'<rect x="{gx + c*cs}" y="{gy + r*cs}" width="{cs}" height="{cs}" style="fill:var(--ink-2);opacity:.5"/>')
            if cell == GOAL: o.append(f'<g class="p-green"><rect class="pf" x="{gx + c*cs + 3}" y="{gy + r*cs + 3}" width="{cs-6}" height="{cs-6}" rx="4"/></g>' + txt(gx + c * cs + 20, gy + r * cs + 25, '+10', 'sm', 'middle'))
            if cell == PIT: o.append(f'<g class="p-rose"><rect class="pf" x="{gx + c*cs + 3}" y="{gy + r*cs + 3}" width="{cs-6}" height="{cs-6}" rx="4"/></g>' + txt(gx + c * cs + 20, gy + r * cs + 25, '−10', 'sm', 'middle'))
            if cell == ADV_CELL: o.append(f'<g class="p-gold"><circle class="pd" cx="{gx + c*cs + 20}" cy="{gy + r*cs + 20}" r="9"/></g>')
    o.append(txt(gx + 80, gy + 3 * cs + 20, 'the gold cell', 'sm', 'middle') + txt(gx + 80, gy + 3 * cs + 36, 'random policy', 'sm', 'middle'))
    x0, x1 = 200, 556; zero = 30; lo = float(min(QR.min(), VRC)) - 1.5
    Y = lambda v: zero + (v / lo) * 170
    o.append(line(x0, zero, x1, zero, 1.2) + txt(x0 - 6, zero + 4, '0', anchor='end'))
    bw, gap = 64, 26
    for i in range(4):
        x = x0 + 14 + i * (bw + gap); q = float(QR[i]); a = q - VRC
        o.append(f'<g class="{cols[i]}"><rect class="pf" x="{x}" y="{zero}" width="{bw}" height="{Y(q) - zero:.1f}" rx="3"/></g>')
        o.append(txt(x + bw / 2, Y(q) + 15, f'Q = {num(q, 1)}', 'sm', 'middle'))
        o.append(ctxt('p-green' if a > 0 else 'p-rose', x + bw / 2, zero - 8, f'A = {"+" if a > 0 else ""}{num(a, 1)}', 'pt h', 'middle'))
        o.append(txt(x + bw / 2, 226, names[i], 'h', 'middle'))
    o.append(line(x0, Y(VRC), x1, Y(VRC), 2, 'var(--p-gold)', '6 4') + ctxt('p-gold', x1 + 4, Y(VRC) + 4, f'V = {num(VRC, 1)}', 'pt h'))
    aria = (f'Action values in the gold cell of the grid world, the cell just left of the pit, under the random policy. '
            + '; '.join(f'{names[i][2:]}: Q = {QR[i]:.1f}, advantage {QR[i]-VRC:+.1f}' for i in range(4))
            + f'. The value of the cell, the average over the four actions, is {VRC:.1f}. The advantage A = Q − V says how much better than average each action is: positive for up, away from the pit, and negative for right, into it, and for down.')
    return svg('advantage', '0 0 640 236', aria, ''.join(o))


def actorcritic():
    o = []
    o.append(box('p-blue', 20, 40, 170, 70) + ctxt('p-blue', 105, 66, 'Actor', 'pt h', 'middle') + txt(105, 88, 'policy π(a | s; θ)', anchor='middle'))
    o.append(box('p-gold', 20, 160, 170, 70) + ctxt('p-gold', 105, 186, 'Critic', 'pt h', 'middle') + txt(105, 208, 'value V(s; w)', anchor='middle'))
    o.append(box('p-teal', 450, 96, 170, 70) + ctxt('p-teal', 535, 124, 'Environment', 'pt h', 'middle') + txt(535, 146, 'one step', anchor='middle'))
    o.append(arrow(192, 72, 448, 112, 'p-blue', 2.2) + txt(320, 80, 'action a', 'h', 'middle'))
    o.append(arrow(448, 150, 192, 192, 'p-teal', 2.2) + txt(330, 196, 'reward r, next state s′', 'h', 'middle'))
    o.append(f'<g class="p-rose"><rect class="pf" x="232" y="116" width="196" height="34" rx="17"/></g>' + ctxt('p-rose', 330, 138, 'δ = r + γV(s′) − V(s)', 'pt h', 'middle'))
    o.append(arrow(226, 140, 150, 158, 'p-rose', 2) + arrow(226, 126, 150, 112, 'p-rose', 2))
    o.append(txt(20, 24, 'actor: θ ← θ + α<tspan baseline-shift="sub" style="font-size:72%">θ</tspan> δ ∇ log π(a | s; θ)') + txt(20, 256, 'critic: w ← w + α<tspan baseline-shift="sub" style="font-size:72%">w</tspan> δ ∇V(s; w)'))
    aria = ('Actor-critic. The actor, a policy with weights theta, chooses an action; the environment returns a reward and a next state. '
            'The critic, a value function with weights w, turns them into the temporal-difference error delta = r + gamma V(s prime) − V(s), '
            'one step later instead of at the end of the episode. Delta updates both: the actor by alpha theta times delta times the gradient of log pi, and the critic by alpha w times delta times the gradient of V.')
    return svg('actorcritic', '0 0 640 264', aria, ''.join(o))


def bigstep():
    als = (0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
    x0, x1, y0, y1 = 56, 600, 26, 186
    Y = lambda v: y1 - v / 100 * (y1 - y0); gw = (x1 - x0) / len(als); bw = 26
    o = []
    for v in (0, 25, 50, 75, 100):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v}%', anchor='end'))
    for i, al in enumerate(als):
        c = CHECK['bandit'][f'base {al}']; xc = x0 + gw * (i + 0.5)
        for j, (key, col) in enumerate((('best', 'p-blue'), ('wrong', 'p-rose'))):
            x = xc - bw - 2 + j * (bw + 4); v = c[key]
            o.append(f'<g class="{col}"><rect class="pf" x="{x:.1f}" y="{Y(v):.1f}" width="{bw}" height="{max(Y(0) - Y(v), 1):.1f}" rx="2"/></g>')
            o.append(txt(x + bw / 2, Y(v) - 4, num(v, 0 if v >= 10 or v == 0 else 1), 'sm', 'middle', 'font-size:10px'))
        o.append(txt(xc, y1 + 16, f'{al:g}', 'h', 'middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'step size α (REINFORCE with a baseline, 500 runs each)', anchor='middle'))
    o.append(f'<g class="p-blue"><rect class="pf" x="{x0}" y="4" width="14" height="12" rx="2"/></g>' + txt(x0 + 20, 14, 'best arm, % of the last 100 pulls'))
    o.append(f'<g class="p-rose"><rect class="pf" x="{x0 + 260}" y="4" width="14" height="12" rx="2"/></g>' + txt(x0 + 280, 14, 'runs stuck on a wrong arm, %'))
    aria = ('Bars for REINFORCE with a baseline on the four-armed bandit at seven step sizes, 500 runs each. '
            + '; '.join(f'step {al:g}: best arm {CHECK["bandit"][f"base {al}"]["best"]}%, stuck on a wrong arm {CHECK["bandit"][f"base {al}"]["wrong"]}%' for al in als)
            + '. Past a point, bigger steps make more runs lock onto a wrong arm: one unlucky step makes that arm likely, and a policy that never tries the best arm cannot learn it is best.')
    return svg('bigstep', '0 0 640 226', aria, ''.join(o))


def ppoclip():
    o = []
    for k, (A, col, title) in enumerate(((1, 'p-green', 'Advantage A > 0 (a good action)'), (-1, 'p-rose', 'Advantage A < 0 (a bad action)'))):
        x0 = 50 + k * 320; x1 = x0 + 250; y0, y1 = 40, 200
        lo, hi = -2.1, 2.1
        X = lambda r: x0 + r / 2 * (x1 - x0); Y = lambda v: y1 - (v - lo) / (hi - lo) * (y1 - y0)
        o.append(ctxt(col, (x0 + x1) / 2, 18, title, 'pt h', 'middle'))
        flat = (1 + EPS, 2) if A > 0 else (0, 1 - EPS)
        o.append(f'<rect x="{X(flat[0]):.1f}" y="{y0}" width="{X(flat[1]) - X(flat[0]):.1f}" height="{y1 - y0}" style="fill:var(--sunk)"/>')
        o.append(txt((X(flat[0]) + X(flat[1])) / 2, y0 + 14, 'gradient 0', 'sm', 'middle'))
        o.append(line(x0, Y(0), x1, Y(0), 1.2) + line(x0, y0, x0, y1, 1.2))
        for r in (0, 0.5, 1, 1.5, 2):
            o.append(txt(X(r), Y(0) + 15 if A < 0 else y1 + 15, f'{r:g}', anchor='middle'))
        for v in (-2, -1, 1, 2):
            o.append(txt(x0 - 6, Y(v) + 4, num(v, 0), anchor='end'))
        o.append(line(X(1 - EPS), y0, X(1 - EPS), y1, 1, 'var(--line)', '3 3') + line(X(1 + EPS), y0, X(1 + EPS), y1, 1, 'var(--line)', '3 3'))
        rs = np.linspace(0, 2, 201)
        un = ' '.join(f'{X(r):.1f},{Y(r * A):.1f}' for r in rs)
        cl = ' '.join(f'{X(r):.1f},{Y(min(r * A, float(np.clip(r, 1 - EPS, 1 + EPS)) * A)):.1f}' for r in rs)
        o.append(f'<g class="p-slate"><polyline class="ps" points="{un}" style="fill:none;stroke-width:1.6;stroke-dasharray:5 4"/></g>')
        o.append(f'<g class="{col}"><polyline class="ps" points="{cl}" style="fill:none;stroke-width:3"/></g>')
        o.append(f'<g class="p-gold"><circle class="pd" cx="{X(1):.1f}" cy="{Y(A):.1f}" r="5"/></g>')
        o.append(txt((x0 + x1) / 2, y1 + 32, 'ratio r = π<tspan baseline-shift="sub" style="font-size:72%">new</tspan>(a|s) / π<tspan baseline-shift="sub" style="font-size:72%">old</tspan>(a|s)', anchor='middle'))
    o.append(f'<g class="p-slate"><line class="ps" x1="60" y1="252" x2="82" y2="252" style="stroke-width:1.6;stroke-dasharray:5 4"/></g>' + txt(88, 256, 'r·A, no clip'))
    o.append(line(190, 252, 212, 252, 3, 'var(--ink)') + txt(218, 256, f'min(r·A, clip(r, 1 − ε, 1 + ε)·A), ε = {EPS:g}'))
    o.append(f'<g class="p-gold"><circle class="pd" cx="520" cy="252" r="5"/></g>' + txt(530, 256, 'start: r = 1'))
    aria = (f'The PPO objective for one action as a function of the ratio r between the new and the old probability of that action, with epsilon = {EPS:g}. '
            f'Left, a good action with advantage +1: the objective rises with r up to r = {1+EPS:g}, then stays flat at {1+EPS:g}, so there is no gradient to push it further. '
            f'Right, a bad action with advantage −1: the objective falls as r grows, but for r below {1-EPS:g} it is flat at −{1-EPS:g}, so the update stops lowering the action once its probability has dropped by 20%. '
            'A dashed line shows the unclipped r times A, which keeps rewarding larger and larger changes. Every step starts at r = 1.')
    return svg('ppoclip', '0 0 640 264', aria, ''.join(o))


def pporeuse():
    x0, x1, y0, y1 = 56, 420, 18, 186
    lx_ = lambda i: x0 + i / (len(ETAS) - 1) * (x1 - x0); Y = lambda v: y1 - v / 50 * (y1 - y0)
    o = []
    for v in (0, 10, 20, 30, 40, 50):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v}%', anchor='end'))
    for i, eta in enumerate(ETAS):
        o.append(txt(lx_(i), y1 + 16, f'{eta:g}', anchor='middle'))
    o.append(txt((x0 + x1) / 2, y1 + 34, 'step size η per epoch', anchor='middle') + ylabel(14, (y0 + y1) / 2, 'runs stuck on a wrong arm'))
    sets = [((1, False), 'p-slate', '5 4', '1 epoch per batch'), ((10, False), 'p-rose', '', '10 epochs, no clip'), ((10, True), 'p-blue', '', f'10 epochs, clip ε = {EPS:g}')]
    for (e, c), col, dash, _ in sets:
        vs = [CHECK['ppo'][f'epochs {e} clip {c} eta {eta}']['wrong'] for eta in ETAS]
        pts = ' '.join(f'{lx_(i):.1f},{Y(v):.1f}' for i, v in enumerate(vs))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/>'
                 + ''.join(f'<circle class="pd" cx="{lx_(i):.1f}" cy="{Y(v):.1f}" r="4"/>' for i, v in enumerate(vs)) + '</g>')
    lx = 440
    o.append(txt(lx, 24, 'bandit, 62 batches', 'h') + txt(lx, 40, 'of 16 pulls; 500 runs per point', 'sm'))
    for i, ((e, c), col, dash, name) in enumerate(sets):
        yy = 72 + i * 40; worst = max(CHECK['ppo'][f'epochs {e} clip {c} eta {eta}']['wrong'] for eta in ETAS)
        o.append(f'<g class="{col}"><line class="ps" x1="{lx}" y1="{yy-4}" x2="{lx+22}" y2="{yy-4}" style="stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/></g>'
                 + ctxt(col, lx + 28, yy, name, 'pt h', style='font-size:12px') + txt(lx + 28, yy + 15, f'worst: {num(worst, 1)}% stuck'))
    o.append(txt(lx, 196, 'Reusing a batch is what gets') + txt(lx, 212, 'risky; the clip makes it safe.'))
    aria = ('Share of 500 bandit runs that end stuck on a wrong arm, against the step size, for three ways of using each batch of 16 pulls. '
            + '; '.join(f'{name}: ' + ', '.join(f'{CHECK["ppo"][f"epochs {e} clip {c} eta {eta}"]["wrong"]}% at {eta:g}' for eta in ETAS) for (e, c), _, _, name in sets)
            + '. Ten epochs on the same batch without the clip push the policy too far and many runs get stuck; with the clip the same ten epochs stay safe.')
    return svg('pporeuse', '0 0 640 228', aria, ''.join(o))


def ppoloop():
    boxes = [('p-teal', 'Collect', ['N steps with the', 'current policy π<tspan baseline-shift="sub" style="font-size:72%">old</tspan>']), ('p-gold', 'Advantages', ['from the critic:', 'A<tspan baseline-shift="sub" style="font-size:72%">t</tspan> for every step']),
             ('p-blue', 'Optimize', ['K epochs of mini-batch', 'steps on the clipped L']), ('p-purple', 'Replace', ['π<tspan baseline-shift="sub" style="font-size:72%">old</tspan> ← π', '(and refit the critic)'])]
    o = []
    for i, (col, t, ls) in enumerate(boxes):
        x = 6 + i * 159
        o.append(box(col, x, 34, 146, 88) + ctxt(col, x + 73, 60, f'{i+1}  {t}', 'pt h', 'middle'))
        for j, s in enumerate(ls): o.append(txt(x + 73, 84 + j * 18, s, anchor='middle'))
        if i < 3: o.append(arrow(x + 147, 78, x + 158, 78, 'p-slate', 2))
    o.append(f'<path d="M556,124 C556,176 80,176 80,132" style="fill:none;stroke:var(--p-slate);stroke-width:2.2"/>' + arrow(80.5, 142, 80, 132, 'p-slate', 2.2))
    o.append(txt(320, 192, 'each batch is used K times (3 to 15 in the PPO paper), which is why the clip is needed', anchor='middle'))
    aria = ('The PPO loop in four boxes. 1 Collect N steps with the current policy pi old. 2 Compute an advantage for every step from the critic. '
            '3 Optimize: K epochs of mini-batch gradient steps on the clipped objective. 4 Replace pi old by the new policy and refit the critic, then collect again. '
            'Each batch is used K times, 3 to 15 in the PPO paper, which is why the clip is needed.')
    return svg('ppoloop', '0 0 640 202', aria, ''.join(o))


def rlhf():
    o = []
    stages = [('p-slate', '1  Imitate', 'fine-tune on answers', 'written by people'), ('p-gold', '2  Reward model', 'learn a score from', 'people ranking answers'),
              ('p-blue', '3  PPO', 'raise the score, stay close', 'to the stage-1 model')]
    for i, (col, t, a, b) in enumerate(stages):
        x = 6 + i * 212
        o.append(box(col, x, 6, 200, 62, 9) + ctxt(col, x + 100, 26, t, 'pt h', 'middle') + txt(x + 100, 44, a, anchor='middle') + txt(x + 100, 60, b, anchor='middle'))
        if i < 2: o.append(arrow(x + 201, 37, x + 211, 37, 'p-slate', 2))
    o.append(line(530, 70, 530, 84, 1.4, 'var(--p-blue)', '3 3') + txt(524, 82, 'stage 3 up close:', 'sm', 'end'))
    y = 96
    o.append(box('p-slate', 6, y, 92, 50, 8) + txt(52, y + 22, 'prompt', 'h', 'middle') + txt(52, y + 40, '(the state)', 'sm', 'middle'))
    o.append(arrow(99, y + 25, 118, y + 25, 'p-slate', 2))
    o.append(box('p-blue', 120, y, 132, 50, 8) + ctxt('p-blue', 186, y + 22, 'language model', 'pt h', 'middle') + txt(186, y + 40, 'the policy π<tspan baseline-shift="sub" style="font-size:72%">θ</tspan>', 'sm', 'middle'))
    o.append(arrow(253, y + 25, 272, y + 25, 'p-slate', 2))
    o.append(box('p-teal', 274, y, 96, 50, 8) + txt(322, y + 22, 'answer', 'h', 'middle') + txt(322, y + 40, '(the actions)', 'sm', 'middle'))
    o.append(arrow(371, y + 25, 390, y + 25, 'p-slate', 2))
    o.append(box('p-gold', 392, y, 112, 50, 8) + ctxt('p-gold', 448, y + 22, 'reward model', 'pt h', 'middle') + txt(448, y + 40, 'score', 'sm', 'middle'))
    o.append(arrow(505, y + 25, 524, y + 25, 'p-slate', 2))
    o.append(box('p-rose', 526, y - 6, 108, 62, 8) + ctxt('p-rose', 580, y + 14, 'reward =', 'pt h', 'middle') + txt(580, y + 32, 'score − β·KL', 'sm', 'middle') + txt(580, y + 48, '(stay close)', 'sm', 'middle'))
    o.append(box('p-purple', 300, y + 70, 236, 40, 8) + ctxt('p-purple', 418, y + 86, 'reference model', 'pt h', 'middle') + txt(418, y + 102, 'a frozen copy of the stage-1 model', 'sm', 'middle'))
    o.append(arrow(538, y + 88, 574, y + 60, 'p-purple', 1.8))
    o.append(f'<path d="M600,{y+58} C600,{y+164} 186,{y+164} 186,{y+60}" style="fill:none;stroke:var(--p-blue);stroke-width:2.2"/>' + arrow(186.3, y + 66, 186, y + 52, 'p-blue', 2.2))
    o.append(ctxt('p-blue', 393, y + 158, 'PPO update', 'pt h', 'middle'))
    aria = ('Reinforcement learning from human feedback in three stages. 1 Imitate: fine-tune a language model on answers written by people. '
            '2 Reward model: learn a score from people ranking pairs of answers. 3 PPO: raise the score while staying close to the stage-1 model. '
            'Stage 3 up close: a prompt is the state; the language model is the policy; its answer is the sequence of actions; the reward model scores it; '
            'the reward is that score minus beta times the KL divergence from a frozen copy of the stage-1 model, which measures how far the policy has drifted; a PPO update closes the loop.')
    return svg('rlhf', '0 0 640 262', aria, ''.join(o))


if __name__ == '__main__':
    FIG['policynet'] = policynet()
    FIG['stochastic'] = stochastic()
    FIG['pushup'] = pushup()
    FIG['noise'] = noise()
    FIG['continuous'] = continuous()
    FIG['reinforceloop'] = reinforce_loop()
    FIG['basecurve'] = basecurve()
    FIG['advantage'] = advantage()
    FIG['actorcritic'] = actorcritic()
    FIG['bigstep'] = bigstep()
    FIG['ppoclip'] = ppoclip()
    FIG['pporeuse'] = pporeuse()
    FIG['ppoloop'] = ppoloop()
    FIG['rlhf'] = rlhf()
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig105.json'), 'w'), indent=1, ensure_ascii=False)
    for k, v in CHECK.items(): print(k, v)
