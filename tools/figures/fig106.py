"""Figures for Section 10.6 (reinforcement learning in practice). Every number drawn or quoted is computed here,
except the historical facts (years, games, amounts of experience), which come from the papers cited in the section.
Run:  uv run --with numpy python3 tools/figures/fig106.py   -> tools/figures/fig106.json  {name: svg}   (about 20 s)
      python3 tools/figures/layout106.py                    -> puts the figures into the section
Reward design: the grid world of 10.1-10.5 (4 x 3, +10 goal, -10 pit, -1 per move, also after a bump, gamma = 0.9),
deterministic or slippery (0.8 / 0.1 / 0.1). Rewards are now functions r(s, a, s'), solved by value iteration
(synchronous sweeps until no value changes by more than 1e-12). The "bonus next to the goal" pays +b on top of the
move's reward whenever the agent enters (or bumps back into) the cell left of the goal, (2, 0). The shaped bonus is
potential-based (Ng, Harada and Russell, 1999): Phi = b in that cell and 0 elsewhere (and 0 in the goal and the pit),
and the reward gets gamma Phi(s') - Phi(s) on top.
Time limits: a pole that never falls, +1 per step, gamma = 0.9, episodes cut after 20 steps; the state does not show
the time. TD(0) with step 0.05 learns V either treating the cut as the end (wrong) or bootstrapping through it.
Seeds: REINFORCE with a baseline on the bandit of 10.5, step 0.2 against step 0.8, 2,000 seeded runs each; a run's
score is its final probability of choosing the best arm (pulls 1,000).
Sim-to-real: a cart (mass m, friction 0.5 v) pushed by u = clip(k1 (1 - x) - k2 v, -4, 4) toward x = 1, steps of
0.02 s for 4 s, the motor acting `delay` late; a policy is the pair (k1, k2), trained by searching k1 = 1..80,
k2 = 0..30 (step 0.5) for the lowest mean distance |x - 1|, either in one simulator (m = 1 kg, no delay) or averaged
over 12 randomized ones (m = 0.5, 1, 1.5, 2 kg; delay 0, 60, 120 ms). Site/js/widgets-ch10.js (c10sim2real) uses
the two gain pairs found here."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig101 import grid, COLS, ROWS, START, GOAL, PIT, WALL
from fig101 import arrow as arrow101

CHECK, FIG = {}, {}
M = [(0, -1), (1, 0), (0, 1), (-1, 0)]
U, R, D, L = 0, 1, 2, 3
NT = [(c, r) for r in range(ROWS) for c in range(COLS) if (c, r) not in (WALL, GOAL, PIT)]
NEXT = (2, 0)                                  # the cell left of the goal
G = 0.9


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


SUB = lambda s: f'<tspan baseline-shift="sub" style="font-size:72%">{s}</tspan>'

# ================= computations =================
# ---- reward design in the grid world


def mv(s, d):
    n = (s[0] + M[d][0], s[1] + M[d][1])
    return s if not (0 <= n[0] < COLS and 0 <= n[1] < ROWS) or n == WALL else n


def outs(s, a, slip):
    return [(0.8, mv(s, a)), (0.1, mv(s, (a + 1) % 4)), (0.1, mv(s, (a + 3) % 4))] if slip else [(1.0, mv(s, a))]


def base_r(step=-1.0):
    return lambda s, n: 10.0 if n == GOAL else -10.0 if n == PIT else step


def bonus_r(b):
    r0 = base_r(); return lambda s, n: r0(s, n) + (b if n == NEXT else 0.0)


def shaped_r(b):
    r0 = base_r(); phi = lambda x: b if x == NEXT else 0.0
    return lambda s, n: r0(s, n) + (0.0 if n in (GOAL, PIT) else G * phi(n)) - phi(s)


def qv(V, s, a, rew, slip):
    return sum(p * (rew(s, n) + (0.0 if n in (GOAL, PIT) else G * V[n])) for p, n in outs(s, a, slip))


def solve(rew, slip, tol=1e-12):
    V = {s: 0.0 for s in NT}
    for k in range(200000):
        N = {s: max(qv(V, s, a, rew, slip) for a in range(4)) for s in NT}
        d = max(abs(N[s] - V[s]) for s in NT); V = N
        if d < tol: break
    best = {s: [a for a in range(4) if qv(V, s, a, rew, slip) >= max(qv(V, s, b, rew, slip) for b in range(4)) - 1e-9] for s in NT}
    return V, best


def walk(best, rew, steps=100):
    """the greedy route from the start in the deterministic world (first best action on ties), cut after `steps` moves"""
    s, path, tot = START, [START], 0.0
    for k in range(steps):
        n = mv(s, best[s][0]); tot += rew(s, n); path.append(n); s = n
        if s in (GOAL, PIT): break
    return path, tot


V0, B0 = solve(base_r(), False)
V0s, B0s = solve(base_r(), True)
assert abs(V0[START] - 3.122) < 1e-9 and abs(V0s[START] - 1.1923) < 1e-4

# the bonus next to the goal: where does the greedy agent stop reaching the goal?
HACK = {}
for slip in (False, True):
    for b in np.round(np.arange(0, 6.01, 0.5), 2):
        V, B = solve(bonus_r(b), slip)
        HACK[(slip, float(b))] = (V, B)
# deterministic world: parking at (2, 0) pays (b - 1) per step forever, (b - 1)/(1 - gamma) = 10 (b - 1); the goal pays 10
PARK = lambda b: (b - 1) / (1 - G)
assert B0[NEXT] == [R]
for b in (0.0, 0.5, 1.0, 1.5):
    assert HACK[(False, b)][1][NEXT] == [R], b                               # still steps into the goal
assert sorted(HACK[(False, 2.0)][1][NEXT]) == [U, R]                         # tie: park or finish
for b in (2.5, 3.0, 4.0, 6.0):
    assert R not in HACK[(False, b)][1][NEXT], b                             # parks
# slippery world: find the first bonus (step 0.5) at which the cell left of the goal stops choosing the goal
SLIP_FLIP = min(b for (sl, b), (V, B) in HACK.items() if sl and R not in B[NEXT])
CHECK['hack'] = {f'{"slip" if sl else "det"} b={b}': dict(V_start=round(V[START], 3), at_next=''.join('URDL'[a] for a in B[NEXT]))
                 for (sl, b), (V, B) in HACK.items() if b in (0, 1, 2, 2.5, 3, 4, 5, 6)}
CHECK['slip_flip'] = SLIP_FLIP
PATH3, TOT3 = walk(HACK[(False, 3.0)][1], bonus_r(3.0))
assert PATH3[-1] == NEXT and len(PATH3) == 101
CHECK['park3'] = dict(steps=len(PATH3) - 1, reward=TOT3, V_start=round(HACK[(False, 3.0)][0][START], 3))

# the shaped version keeps the optimal policy for every bonus, in both worlds
for b in np.round(np.arange(0, 6.01, 0.5), 2):
    for slip, B in ((False, B0), (True, B0s)):
        Vs, Bs = solve(shaped_r(float(b)), slip)
        assert Bs == B, (b, slip)
        # and the values shift by exactly -Phi(s)
        for s in NT:
            assert abs(Vs[s] - ((V0s if slip else V0)[s] - (b if s == NEXT else 0))) < 1e-6
CHECK['shaped'] = 'same best actions as without the bonus, for b = 0 .. 6, both worlds'

# 10.2's two cases, for the three-panel figure: +2 per move (slippery) and -6 per move (slippery)
VP2, BP2 = solve(base_r(2.0), True)
VM6, BM6 = solve(base_r(-6.0), True)
assert all(abs(VP2[s] - 20) < 1e-6 for s in NT if s not in ((2, 0), (2, 1), (3, 2)))
assert BM6[(3, 2)] == [U]
CHECK['plus2'] = {str(s): round(VP2[s], 3) for s in NT}
CHECK['minus6'] = dict(under_pit=''.join('URDL'[a] for a in BM6[(3, 2)]), V=round(VM6[(3, 2)], 3))

# ---- time limits: a pole that never falls; +1 per step; episodes cut after TCUT steps; state = the pole (time unseen)
TCUT, ALPHA_T, EPIS = 20, 0.05, 60
V_TRUE = 1 / (1 - G)
V_WRONG = TCUT / (TCUT - G * (TCUT - 1))        # fixed point when the last step's target is 1 (no bootstrap)


def td_pole(bootstrap):
    V, hist = 0.0, [0.0]
    for e in range(EPIS):
        for t in range(TCUT):
            last = t == TCUT - 1
            target = 1.0 + (G * V if (bootstrap or not last) else 0.0)
            V += ALPHA_T * (target - V)
        hist.append(V)
    return np.array(hist)


POLE_OK, POLE_BAD = td_pole(True), td_pole(False)
assert abs(POLE_OK[-1] - V_TRUE) < 0.05 and abs(POLE_BAD[-1] - V_WRONG) < 0.3
CHECK['pole'] = dict(true=V_TRUE, wrong_fixed_point=round(V_WRONG, 3), ok_end=round(float(POLE_OK[-1]), 3), bad_end=round(float(POLE_BAD[-1]), 3))

# ---- seeds: REINFORCE with a baseline on the bandit of 10.5, step 0.2 vs 0.8
MU = np.array([4.0, 4.4, 4.8, 4.2]); K, BEST, TB, SRUNS = 4, 2, 1000, 2000


def bandit_scores(alpha, seed):
    rng = np.random.default_rng(seed); ar = np.arange(SRUNS)
    h = np.zeros((SRUNS, K)); rbar = np.zeros(SRUNS); best = np.zeros((TB, SRUNS), bool); P = np.zeros((TB // 10 + 1, SRUNS))
    for t in range(TB):
        e = np.exp(h - h.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
        if t % 10 == 0: P[t // 10] = p[:, BEST]
        a = np.minimum((p.cumsum(1) < rng.random(SRUNS)[:, None]).sum(1), K - 1)
        r = MU[a] + rng.normal(size=SRUNS); g = -p; g[ar, a] += 1
        h += alpha * (r - rbar)[:, None] * g; rbar += (r - rbar) / (t + 1); best[t] = a == BEST
    e = np.exp(h - h.max(1, keepdims=True)); P[-1] = (e / e.sum(1, keepdims=True))[:, BEST]
    return 100 * best[-100:].mean(0), P


SC_A, PA = bandit_scores(0.2, 21)
SC_B, PB = bandit_scores(0.8, 22)
FA, FB = PA[-1], PB[-1]                       # a run's final probability of choosing the best arm
CHECK['seeds_means'] = dict(a=round(float(SC_A.mean()), 1), b=round(float(SC_B.mean()), 1),
                            final_a=round(float(FA.mean()), 3), final_b=round(float(FB.mean()), 3),
                            median_a=round(float(np.median(FA)), 3), median_b=round(float(np.median(FB)), 3),
                            stuck_a=round(100 * float((FA < 0.1).mean()), 1), stuck_b=round(100 * float((FB < 0.1).mean()), 1))
rng_r = np.random.default_rng(5)
WRONG = {}
for n in (1, 2, 3, 5, 10, 20):
    trials = 20000
    ia = rng_r.integers(0, SRUNS, (trials, n)); ib = rng_r.integers(0, SRUNS, (trials, n))
    WRONG[n] = float((FB[ib].mean(1) > FA[ia].mean(1)).mean())
CHECK['seeds_wrong'] = {n: round(100 * v, 1) for n, v in WRONG.items()}

# ---- sim-to-real: the cart
DT, TC, UMAX, FRIC = 0.02, 200, 4.0, 0.5
K1S, K2S = np.arange(1, 81, 1.0), np.arange(0, 30.01, 0.5)
RAND_SIMS = [(m, d) for m in (0.5, 1.0, 1.5, 2.0) for d in (0, 3, 6)]       # delay in steps of 0.02 s


def cart(k1, k2, m, delay):
    """vectorized over gain arrays k1, k2 (same shape); returns positions (TC, ...)"""
    k1, k2 = np.asarray(k1, float), np.asarray(k2, float)
    x = np.zeros(k1.shape); v = np.zeros(k1.shape); buf = [np.zeros(k1.shape)] * delay; xs = []
    for t in range(TC):
        u = np.clip(k1 * (1 - x) - k2 * v, -UMAX, UMAX); buf = buf + [u]; ua = buf.pop(0)
        v = v + (ua - FRIC * v) / m * DT; x = x + v * DT; xs.append(x)
    return np.array(xs)


def cost(xs): return np.abs(xs - 1).mean(0)


KK1, KK2 = np.meshgrid(K1S, K2S, indexing='ij')
C_NOM = cost(cart(KK1, KK2, 1.0, 0))
C_RND = np.mean([cost(cart(KK1, KK2, m, d)) for m, d in RAND_SIMS], 0)
i, j = np.unravel_index(C_NOM.argmin(), C_NOM.shape); GAIN_NOM = (float(K1S[i]), float(K2S[j]))
i, j = np.unravel_index(C_RND.argmin(), C_RND.shape); GAIN_RND = (float(K1S[i]), float(K2S[j]))
assert GAIN_NOM == (80.0, 17.5) and GAIN_RND == (23.0, 8.5), (GAIN_NOM, GAIN_RND)   # the widget hard-codes these
CARTS = {}
for m, d in ((1.0, 0), (2.0, 6), (1.5, 4), (2.0, 8), (1.0, 6)):
    for nm, gk in (('one', GAIN_NOM), ('rand', GAIN_RND)):
        xs = cart(gk[0], gk[1], m, d); CARTS[(nm, m, d)] = xs
CHECK['cart'] = {f'{nm} m={m} delay={20*d}ms': dict(miss=round(float(cost(xs)), 3), peak=round(float(xs.max()), 3))
                 for (nm, m, d), xs in CARTS.items()}
CHECK['cart_gains'] = dict(one=GAIN_NOM, rand=GAIN_RND)


# ================= figures =================
from fig102 import value_grid, small_arrow


# ---- a timeline of milestones (facts from the papers and pages cited in the section)
def timeline():
    ev = [  # year, line 1, line 2, color
        ('1992', 'TD-Gammon', 'backgammon by self-play', 'p-blue'),
        ('2015', 'DQN', '49 Atari games from pixels', 'p-blue'),
        ('2016', 'AlphaGo', 'beats Lee Sedol 4–1 at Go', 'p-blue'),
        ('2017', 'AlphaZero', 'chess, shogi, Go: self-play only', 'p-blue'),
        ('2019', 'Legged robots', 'trained in simulation (ANYmal)', 'p-teal'),
        ('2019', 'OpenAI Five, AlphaStar', 'Dota 2 and StarCraft II', 'p-blue'),
        ('2020', 'Loon balloons', 'steered by RL over the Pacific', 'p-teal'),
        ('2022', 'Tokamak, AlphaTensor', 'plasma control; faster algorithms', 'p-purple'),
        ('2022', 'InstructGPT, ChatGPT', 'RLHF tunes language models', 'p-gold'),
        ('2024–25', 'Reasoning models', 'RL with checkable answers', 'p-gold'),
    ]
    # four label tiers (far above, near above, near below, far below) so that neighbours never share a row
    x0, x1, ym = 95, 545, 150
    o = [line(x0 - 60, ym, x1 + 70, ym, 2.4, 'var(--ink-2)')]
    n = len(ev)
    for k, (yr, t1, t2, col) in enumerate(ev):
        x = x0 + k * (x1 - x0) / (n - 1); tier = k % 4
        o.append(f'<g class="{col}"><circle class="pd" cx="{x:.1f}" cy="{ym}" r="6"/></g>')
        if tier in (0, 2):                         # above: title, line, year, then a stem down to the dot
            y0 = 20 if tier == 0 else 78
            o.append(txt(x, y0, t1, 'h', 'middle', 'font-size:12.5px'))
            o.append(txt(x, y0 + 14, t2, 'sm', 'middle', 'font-size:10.5px'))
            o.append(ctxt(col, x, y0 + 30, yr, 'pt h', 'middle', 'font-size:12px'))
            o.append(line(x, y0 + 36, x, ym - 8, 1.2, 'var(--line)'))
        else:                                      # below: a stem up to the dot, then year, title, line
            y0 = 182 if tier == 1 else 240
            o.append(line(x, ym + 8, x, y0 - 13, 1.2, 'var(--line)'))
            o.append(ctxt(col, x, y0, yr, 'pt h', 'middle', 'font-size:12px'))
            o.append(txt(x, y0 + 16, t1, 'h', 'middle', 'font-size:12.5px'))
            o.append(txt(x, y0 + 30, t2, 'sm', 'middle', 'font-size:10.5px'))
    leg = [('p-blue', 'games'), ('p-teal', 'robots and control'), ('p-purple', 'science'), ('p-gold', 'language models')]
    lx = 120
    for col, lab in leg:
        o.append(f'<g class="{col}"><circle class="pd" cx="{lx}" cy="290" r="5"/></g>' + txt(lx + 9, 294, lab))
        lx += 22 + 7.2 * len(lab) + 18
    aria = ('A timeline of reinforcement learning milestones: ' + '; '.join(f'{yr} {t1}, {t2}' for yr, t1, t2, c in ev) +
            '. Colors mark games, robots and control, science, and language models.')
    return svg('timeline', '0 0 640 300', aria, ''.join(o), 'fig big xl')


# ---- self-play: the AlphaZero loop
def selfplay():
    o = [box('p-blue', 20, 40, 180, 110), ctxt('p-blue', 110, 66, '1  Self-play', 'pt h', 'middle'),
         txt(110, 90, 'the current network plays', 'sm', 'middle'), txt(110, 108, 'against itself, guided by', 'sm', 'middle'),
         txt(110, 126, 'a look-ahead search', 'sm', 'middle'),
         box('p-gold', 230, 40, 180, 110), ctxt('p-gold', 320, 66, '2  Record', 'pt h', 'middle'),
         txt(320, 90, 'each position, the moves', 'sm', 'middle'), txt(320, 108, 'the search preferred and', 'sm', 'middle'),
         txt(320, 126, 'who won in the end', 'sm', 'middle'),
         box('p-teal', 440, 40, 180, 110), ctxt('p-teal', 530, 66, '3  Train', 'pt h', 'middle'),
         txt(530, 90, 'policy head: copy the', 'sm', 'middle'), txt(530, 108, 'search; value head:', 'sm', 'middle'),
         txt(530, 126, 'predict the winner', 'sm', 'middle'),
         arrow(202, 95, 228, 95), arrow(412, 95, 438, 95),
         '<path d="M530,152 C530,206 110,206 110,154" style="fill:none;stroke:var(--p-slate);stroke-width:2.2"/>',
         arrow(110.4, 166, 110, 154),
         txt(320, 214, 'a stronger network makes stronger opponents and better search: repeat', 'sm', 'middle'),
         txt(320, 22, 'No human games: the only teacher is the rules and the final result (win +1, loss −1).', 'sm', 'middle')]
    aria = ('The AlphaZero self-play loop. 1 Self-play: the current network plays against itself, guided by a look-ahead search. '
            '2 Record: each position, the moves the search preferred and who won in the end. 3 Train: the policy head learns to copy '
            'the search, the value head learns to predict the winner. Repeat: a stronger network makes stronger opponents. '
            'No human games are used; the only teacher is the rules and the final result, win +1 or loss −1.')
    return svg('selfplay', '0 0 640 226', aria, ''.join(o))


# ---- three rewards that go wrong in the grid world
def threewrong():
    cs = 46; o = []
    panels = [
        (12, 'p-gold', '+2 per move', 'slippery: never ends', VP2, BP2, None),
        (222, 'p-rose', '−6 per move', 'slippery: quits into the pit', VM6, BM6, (3, 2)),
        (432, 'p-purple', '+3 next to the goal', 'parks beside the goal', HACK[(False, 3.0)][0], HACK[(False, 3.0)][1], NEXT),
    ]
    for x0, col, t1, t2, V, B, mark in panels:
        o.append(ctxt(col, x0 + 2 * cs, 20, t1, 'pt h', 'middle'))
        o.append(txt(x0 + 2 * cs, 37, t2, 'sm', 'middle'))
        o.append(value_grid(x0, 48, cs, V, acts=B, fs=11, label=False, d=1))
        if mark:
            x, y = x0 + mark[0] * cs, 48 + mark[1] * cs
            o.append(f'<g class="{col}"><rect class="ps" x="{x+1}" y="{y+1}" width="{cs-2}" height="{cs-2}" rx="5" style="fill:none;stroke-width:3"/></g>')
    o.append(txt(320, 208, 'Arrows: the best moves under each reward (γ = 0.9). The numbers are the values.', 'sm', 'middle'))
    o.append(txt(320, 226, 'Each reward says something its designer did not mean, and the agent does exactly what it says.', 'sm', 'middle'))
    aria = (f'Three copies of the grid world with the best moves under three rewards, gamma 0.9. Left, +2 per move in the slippery '
            f'world: every value is 20, and the arrows never step into the goal. Middle, −6 per move in the slippery world: the cell '
            f'under the pit steps up into the pit (value {num(VM6[(3, 2)])}): ending is cheaper than walking round. Right, a bonus of '
            f'+3 for entering the cell left of the goal, deterministic world: that cell bumps up against the edge to collect the bonus '
            f'again and again (value {num(HACK[(False, 3.0)][0][NEXT])}), and never enters the goal.')
    return svg('threewrong', '0 0 640 236', aria, ''.join(o))


# ---- the bonus: designer's return against reaching the goal
def parkcurve():
    bs = np.round(np.arange(0, 6.01, 0.5), 2)
    vd = [HACK[(False, float(b))][0][START] for b in bs]; vs = [HACK[(True, float(b))][0][START] for b in bs]
    x0, x1, y0, y1 = 70, 400, 196, 26; vmax = 35
    X = lambda b: x0 + (x1 - x0) * b / 6; Y = lambda v: y0 - (y0 - y1) * v / vmax
    o = []
    for v in (0, 10, 20, 30):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, str(v), 'sm', 'end'))
    for b in range(0, 7):
        o.append(txt(X(b), y0 + 16, str(b), 'sm', 'middle'))
    o.append(txt((x0 + x1) / 2, y0 + 34, 'bonus b for entering the cell left of the goal', 'sm', 'middle'))
    o.append(ylabel(24, (y0 + y1) / 2, 'value of the start'))
    # shade where the agent no longer finishes (deterministic world)
    o.append(f'<g class="p-rose"><rect class="pd" x="{X(2):.1f}" y="{y1}" width="{X(6)-X(2):.1f}" height="{y0-y1}" style="opacity:.10"/></g>')
    o.append(ctxt('p-rose', X(4), y1 + 16, 'never reaches the goal', 'pt h', 'middle', 'font-size:12px'))
    o.append(line(X(2), y1, X(2), y0, 1.4, 'var(--p-rose)', '4 3'))
    for vals, col, dash in ((vd, 'p-purple', ''), (vs, 'p-teal', '6 4')):
        pts = ' '.join(f'{X(b):.1f},{Y(v):.1f}' for b, v in zip(bs, vals))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6;{"stroke-dasharray:" + dash if dash else ""}"/></g>')
    o.append(ctxt('p-purple', 420, 60, 'deterministic world', 'pt h'))
    o.append(txt(420, 76, f'finishes up to b = 2; at b = 3 the'))
    o.append(txt(420, 92, f'start is worth {num(vd[6])} instead of 3.12'))
    o.append(ctxt('p-teal', 420, 126, 'slippery world (dashed)', 'pt h'))
    o.append(txt(420, 142, f'parks from b = {SLIP_FLIP:g}'))
    o.append(txt(420, 178, 'The designer\'s number goes up;'))
    o.append(txt(420, 194, 'what the designer wanted goes away.'))
    aria = (f'The value of the start, the number the agent maximizes, against the bonus b for entering the cell left of the goal. '
            f'In the deterministic world it rises from 3.12 at b = 0 to {num(vd[-1])} at b = 6; from b = 2 on, parking beside the goal '
            f'is worth at least as much as finishing, and above 2 the agent never reaches the goal. In the slippery world it parks from '
            f'b = {SLIP_FLIP:g}. The designer\'s number goes up while what the designer wanted goes away.')
    return svg('parkcurve', '0 0 640 236', aria, ''.join(o))


# ---- potential-based shaping: the bonus as a loan
def shaping():
    o = [ctxt('p-rose', 160, 22, 'Bonus for being there', 'pt h', 'middle'),
         ctxt('p-teal', 480, 22, 'Shaped bonus: a loan', 'pt h', 'middle')]
    for x0, col, enter, leave in ((40, 'p-rose', '+b', '0'), (360, 'p-teal', '+γb', '−b')):
        o.append(box('p-slate', x0, 60, 84, 60, 8) + txt(x0 + 42, 95, 'before', 'sm', 'middle'))
        o.append(box(col, x0 + 156, 60, 84, 60, 8) + txt(x0 + 198, 88, 'cell left', 'sm', 'middle') + txt(x0 + 198, 103, 'of the goal', 'sm', 'middle'))
        o.append(arrow(x0 + 88, 78, x0 + 152, 78, col))
        o.append(ctxt(col, x0 + 120, 70, f'enter: {enter}', 'pt h', 'middle', 'font-size:12px'))
        o.append(arrow(x0 + 152, 104, x0 + 88, 104, col))
        o.append(ctxt(col, x0 + 120, 124, f'leave: {leave}', 'pt h', 'middle', 'font-size:12px'))
    o.append(txt(160, 152, 'paid again on every visit (and every bump):', 'sm', 'middle'))
    o.append(txt(160, 168, 'staying pays forever', 'sm', 'middle'))
    o.append(txt(480, 152, 'paid back when the agent leaves:', 'sm', 'middle'))
    o.append(txt(480, 168, 'a loop earns nothing, the best moves stay the same', 'sm', 'middle'))
    o.append(line(320, 34, 320, 176, 1, 'var(--line)', '3 4'))
    o.append(txt(320, 204, 'Shaping reward F = γΦ(s′) − Φ(s), with Φ = b in the cell and 0 elsewhere (Ng, Harada and Russell, 1999)', 'sm', 'middle'))
    aria = ('Two ways to pay a bonus b for the cell left of the goal. Left, a bonus for being there: +b on every entry, nothing on '
            'leaving, so staying pays forever. Right, a potential-based shaped bonus: plus gamma times b on entering and minus b on '
            'leaving, like a loan paid back when the agent leaves, so a loop earns nothing and the best moves stay the same. '
            'The shaping reward is F = gamma Phi(s prime) minus Phi(s), with Phi = b in that cell and 0 elsewhere.')
    return svg('shaping', '0 0 640 216', aria, ''.join(o))


# ---- reinforcement learning with checkable answers: a group of answers, the group mean as the baseline (GRPO)
RV = np.array([1.0, 0.0, 1.0, 0.0]); RV_ADV = (RV - RV.mean()) / RV.std()
assert list(RV_ADV) == [1.0, -1.0, 1.0, -1.0]


def rlvr():
    o = [box('p-slate', 14, 92, 112, 56, 8), txt(70, 116, 'a question', 'h', 'middle'), txt(70, 134, 'with a known answer', 'sm', 'middle'),
         arrow(128, 120, 156, 120), box('p-blue', 158, 92, 96, 56, 8), ctxt('p-blue', 206, 116, 'model', 'pt h', 'middle'),
         txt(206, 134, '(the policy)', 'sm', 'middle')]
    ys = [30, 78, 126, 174]; ans = ['… so x = 4', '… so x = 6', '… so x = 4', '… no answer']
    for k, y in enumerate(ys):
        good = RV[k] > 0; col = 'p-green' if good else 'p-rose'
        o.append(arrow(256, 120, 290, y + 18, 'p-slate', 1.6))
        o.append(box('p-slate', 292, y, 128, 36, 7) + txt(300, y + 23, f'answer {k+1}: {ans[k]}', 'sm'))
        o.append(arrow(422, y + 18, 446, y + 18, 'p-slate', 1.6))
        o.append(ctxt(col, 470, y + 23, f'r = {RV[k]:.0f}', 'pt h', 'middle'))
        o.append(ctxt(col, 560, y + 23, f'A = {RV_ADV[k]:+.0f}', 'pt h', 'middle'))
    o.append(txt(470, 20, 'checker', 'h', 'middle') + txt(560, 20, 'advantage', 'h', 'middle'))
    o.append(txt(320, 232, f'Advantage = (r − group mean) / group spread: mean {RV.mean():.1f}, spread {RV.std():.1f}. Right answers are pushed up, wrong ones down.', 'sm', 'middle'))
    aria = ('Training a reasoning model with checkable answers. A question with a known answer goes to the model, which writes four '
            'answers. A checker scores them: answers 1 and 3 reach the right result, x = 4, and get reward 1; answer 2 says x = 6 and '
            'answer 4 gives no answer, reward 0. The advantage of each is its reward minus the group mean, 0.5, divided by the group '
            'spread, 0.5: plus 1 for the right answers, minus 1 for the wrong ones. Right answers are pushed up, wrong ones down. '
            'The group mean is the baseline of Section 10.5, with no critic network.')
    return svg('rlvr', '0 0 640 244', aria, ''.join(o))


# ---- simulation to reality
def sim2real():
    o = []
    for k in range(3):
        o.append(box('p-teal', 14 + 6 * k, 40 + 6 * k, 150, 92, 9))
    o += [ctxt('p-teal', 101, 68, 'many simulators', 'pt h', 'middle'), txt(101, 88, 'mass, friction, delay,', 'sm', 'middle'),
          txt(101, 104, 'lighting drawn at random', 'sm', 'middle'), txt(101, 120, 'for every episode', 'sm', 'middle'),
          arrow(180, 92, 222, 92), box('p-blue', 224, 50, 150, 84, 9), ctxt('p-blue', 299, 78, 'train the policy', 'pt h', 'middle'),
          txt(299, 98, 'millions of episodes,', 'sm', 'middle'), txt(299, 114, 'run faster than real time', 'sm', 'middle'),
          arrow(376, 92, 418, 92), box('p-green', 420, 50, 150, 84, 9), ctxt('p-green', 495, 78, 'run on the robot', 'pt h', 'middle'),
          txt(495, 98, 'the same network,', 'sm', 'middle'), txt(495, 114, 'often with no retraining', 'sm', 'middle'),
          '<path d="M495,136 C495,190 101,190 101,146" style="fill:none;stroke:var(--p-rose);stroke-width:2;stroke-dasharray:6 4"/>',
          arrow(101.3, 156, 101, 146, 'p-rose'),
          ctxt('p-rose', 298, 200, 'the reality gap: what the robot meets that no simulator showed → widen the randomization', 'pt h', 'middle', 'font-size:12px'),
          txt(298, 22, 'Experience is cheap in simulation and expensive on hardware.', 'sm', 'middle')]
    aria = ('Simulation to reality. Many simulators, with mass, friction, delay and lighting drawn at random for every episode, feed '
            'the training of one policy, millions of episodes run faster than real time. The same network then runs on the robot, '
            'often with no retraining. A dashed arrow back is the reality gap: what the robot meets that no simulator showed leads '
            'to wider randomization. Experience is cheap in simulation and expensive on hardware.')
    return svg('sim2real', '0 0 640 212', aria, ''.join(o))


# ---- terminated vs truncated
def truncation():
    o = []
    rows = [(46, 'p-green', 'terminated', 'the goal (or the pit): nothing follows', 'target = r', 'the episode is really over'),
            (140, 'p-gold', 'truncated', 'the time limit: the task would go on', 'target = r + γ V(s′)', 'keep the future: bootstrap')]
    for y, col, name, why, tgt, note in rows:
        o.append(ctxt(col, 20, y - 14, name, 'pt h'))
        o.append(txt(130, y - 14, why))
        for k in range(7):
            x = 24 + k * 50
            o.append(f'<g class="p-slate"><circle class="pf" cx="{x}" cy="{y + 14}" r="10"/></g>')
            if k < 6: o.append(arrow(x + 11, y + 14, x + 38, y + 14, 'p-slate', 1.6))
        xe = 24 + 6 * 50
        if name == 'terminated':
            o.append(f'<g class="p-green"><rect class="pd" x="{xe - 12}" y="{y + 2}" width="24" height="24" rx="4"/></g>')
        else:
            o.append(line(xe + 20, y - 4, xe + 20, y + 32, 2.6, 'var(--p-gold)'))
            o.append(f'<g class="p-slate"><circle class="pf" cx="{xe + 50}" cy="{y + 14}" r="10" style="opacity:.35"/></g>')
            o.append(line(xe + 11, y + 14, xe + 38, y + 14, 1.6, 'var(--p-slate)', '3 3'))
            o.append(txt(xe + 66, y + 18, '…', 'h'))
        o.append(box(col, 430, y, 196, 46, 8) + txt(528, y + 20, tgt, 'h', 'middle') + txt(528, y + 37, note, 'sm', 'middle'))
    o.append(txt(320, 222, 'Gymnasium reports the two separately: step() returns …, terminated, truncated, info.', 'sm', 'middle'))
    aria = ('Two ways an episode stops. Terminated: the agent reaches the goal or the pit, nothing follows, and the last target is just '
            'the reward r. Truncated: a time limit cuts the episode although the task would go on, so the last target keeps the future, '
            'r plus gamma times V of the next state. Gymnasium reports the two separately: step returns terminated and truncated.')
    return svg('truncation', '0 0 640 232', aria, ''.join(o))


def polecurve():
    x0, x1, y0, y1 = 64, 420, 190, 24; vmax = 11
    X = lambda e: x0 + (x1 - x0) * e / EPIS; Y = lambda v: y0 - (y0 - y1) * v / vmax
    o = []
    for v in (0, 2, 4, 6, 8, 10):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, str(v), 'sm', 'end'))
    for e in range(0, EPIS + 1, 10):
        o.append(txt(X(e), y0 + 16, str(e), 'sm', 'middle'))
    o.append(txt((x0 + x1) / 2, y0 + 34, f'episodes of {TCUT} steps', 'sm', 'middle'))
    o.append(ylabel(22, (y0 + y1) / 2, 'learned V(pole up)'))
    o.append(line(x0, Y(V_TRUE), x1, Y(V_TRUE), 1.4, 'var(--p-green)', '6 4'))
    o.append(line(x0, Y(V_WRONG), x1, Y(V_WRONG), 1.4, 'var(--p-rose)', '6 4'))
    for arr, col in ((POLE_OK, 'p-teal'), (POLE_BAD, 'p-rose')):
        pts = ' '.join(f'{X(e):.1f},{Y(v):.1f}' for e, v in enumerate(arr))
        o.append(f'<g class="{col}"><polyline class="ps" points="{pts}" style="fill:none;stroke-width:2.6"/></g>')
    o.append(ctxt('p-teal', 436, 46, 'bootstrap at the cut', 'pt h'))
    o.append(txt(436, 62, f'→ {num(V_TRUE, 0)} = 1/(1 − γ), the true value'))
    o.append(ctxt('p-rose', 436, 104, 'treat the cut as an end', 'pt h'))
    o.append(txt(436, 120, f'→ {num(V_WRONG)}: every 20th target'))
    o.append(txt(436, 136, 'says the future is worth 0'))
    o.append(txt(436, 172, f'+1 per step, γ = {G}, step size {ALPHA_T}'))
    aria = (f'Learned value of the pole-up state over {EPIS} episodes of {TCUT} steps, +1 per step, gamma {G}, TD step size {ALPHA_T}. '
            f'Bootstrapping at the time limit, the value climbs to {num(V_TRUE, 0)}, the true value 1/(1 − gamma). Treating the cut as '
            f'the end, it levels off near {num(V_WRONG)}, because every 20th target says the future is worth 0.')
    return svg('polecurve', '0 0 640 236', aria, ''.join(o))


# ---- seeds
def seeds():
    o = []
    # left: final P(best arm) of 40 runs of each setting, as dots
    x0, x1, y0, y1 = 60, 300, 196, 30
    Y = lambda p: y0 - (y0 - y1) * p
    for v in (0, 0.5, 1):
        o.append(line(x0, Y(v), x1, Y(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(x0 - 8, Y(v) + 4, f'{v:g}', 'sm', 'end'))
    o.append(ylabel(20, (y0 + y1) / 2, 'final P(best arm)'))
    jit = np.random.default_rng(9)
    for k, (F, col, lab, xc) in enumerate(((FA, 'p-blue', 'step 0.2', 120), (FB, 'p-gold', 'step 0.8', 240))):
        for p in F[:40]:
            o.append(f'<g class="{col}"><circle class="pd" cx="{xc + jit.uniform(-34, 34):.1f}" cy="{Y(p):.1f}" r="3.4" style="opacity:.75"/></g>')
        o.append(ctxt(col, xc, y0 + 18, lab, 'pt h', 'middle'))
        o.append(txt(xc, y0 + 32, f'median {num(float(np.median(F)), 3)}', 'sm', 'middle'))
        o.append(txt(xc, y0 + 45, f'mean {num(float(F.mean()), 3)}', 'sm', 'middle'))
    o.append(txt(180, 16, '40 runs of each, one dot per seed', 'sm', 'middle'))
    # right: chance that the worse setting looks better
    bx0, bx1, by0, by1 = 380, 620, 196, 30
    ns = [1, 2, 3, 5, 10, 20]; bw = (bx1 - bx0) / len(ns)
    Yb = lambda q: by0 - (by0 - by1) * q
    for v in (0, 0.25, 0.5, 0.75):
        o.append(line(bx0, Yb(v), bx1, Yb(v), 1, 'var(--line)', '' if v == 0 else '2 4') + txt(bx0 - 6, Yb(v) + 4, f'{int(v*100)}%', 'sm', 'end'))
    for k, n in enumerate(ns):
        q = WRONG[n]; x = bx0 + k * bw + 6
        o.append(f'<g class="p-rose"><rect class="pf" x="{x:.1f}" y="{Yb(q):.1f}" width="{bw-12:.1f}" height="{by0-Yb(q):.1f}" rx="3"/></g>')
        o.append(txt(x + (bw - 12) / 2, Yb(q) - 5, f'{100*q:.0f}%', 'sm', 'middle'))
        o.append(txt(x + (bw - 12) / 2, by0 + 16, str(n), 'sm', 'middle'))
    o.append(txt((bx0 + bx1) / 2, by0 + 34, 'seeds per setting', 'sm', 'middle'))
    o.append(ctxt('p-rose', (bx0 + bx1) / 2, 16, 'chance step 0.8 looks better', 'pt h', 'middle', 'font-size:12.5px'))
    aria = (f'REINFORCE with a baseline on the bandit of Section 10.5, step 0.2 against step 0.8, {SRUNS} seeded runs each. Left: the '
            f'final probability of the best arm for 40 runs of each, one dot per seed. Step 0.2 has median {num(float(np.median(FA)), 3)} and '
            f'mean {num(float(FA.mean()), 3)}; step 0.8 has median {num(float(np.median(FB)), 3)} but mean {num(float(FB.mean()), 3)}, '
            f'because {CHECK["seeds_means"]["stuck_b"]}% of its runs end stuck on a wrong arm. Right: the chance that step 0.8 looks '
            f'better when each setting is run with a few seeds and the means are compared: ' +
            ', '.join(f'{n} seeds {100*WRONG[n]:.0f}%' for n in ns) + '.')
    return svg('seeds', '0 0 640 248', aria, ''.join(o))


# ---- a practical recipe
def workflow():
    steps = [('p-slate', '1  Build and check', ['the environment, then', 'a random agent in it']),
             ('p-teal', '2  Start tiny', ['a small version that', 'learns in minutes']),
             ('p-blue', '3  Tested algorithm', ['PPO, DQN or SAC from', 'a library, defaults first']),
             ('p-purple', '4  Watch the agent', ['play episodes, not just', 'the curve: spot hacks']),
             ('p-gold', '5  Several seeds', ['report the mean and', 'the spread over runs']),
             ('p-green', '6  Then tune', ['one change at a time,', 'then scale up'])]
    o = []
    for k, (col, t, sub) in enumerate(steps):
        r, c = divmod(k, 3); x = 20 + c * 210; y = 22 + r * 108
        o.append(box(col, x, y, 180, 80, 10) + ctxt(col, x + 90, y + 28, t, 'pt h', 'middle'))
        o.append(txt(x + 90, y + 50, sub[0], 'sm', 'middle') + txt(x + 90, y + 66, sub[1], 'sm', 'middle'))
        if c < 2: o.append(arrow(x + 182, y + 40, x + 208, y + 40))
    o.append('<path d="M530,104 C530,116 110,114 110,128" style="fill:none;stroke:var(--p-slate);stroke-width:2.2"/>')
    aria = ('A practical recipe in six steps. 1 Build and check the environment, then a random agent in it. 2 Start tiny: a small '
            'version that learns in minutes. 3 A tested algorithm: PPO, DQN or SAC from a library, defaults first. 4 Watch the agent '
            'play episodes, not just the learning curve, to spot reward hacks. 5 Several seeds: report the mean and the spread over '
            'runs. 6 Then tune, one change at a time, then scale up.')
    return svg('workflow', '0 0 640 218', aria, ''.join(o))


# ---- when is reinforcement learning the right tool?
def whenrl():
    o = []
    qs = [(20, 'Do your choices change', 'the data you see next?', 'no', 'supervised learning', '(Chapters 4–9)'),
          (102, 'Can you score the result', 'with a reward?', 'no', 'learn from examples or', 'preferences (imitation, RLHF)'),
          (184, 'Can you get lots of experience', 'safely and cheaply?', 'no', 'a simulator first, or', 'offline RL, or control theory')]
    for y, a, b, lab, r1, r2 in qs:
        o.append(box('p-blue', 20, y, 260, 58, 10) + txt(150, y + 25, a, 'h', 'middle') + txt(150, y + 43, b, 'h', 'middle'))
        o.append(arrow(282, y + 29, 376, y + 29, 'p-slate'))
        o.append(ctxt('p-rose', 328, y + 22, lab, 'pt h', 'middle', 'font-size:12px'))
        o.append(box('p-slate', 378, y + 2, 240, 54, 10) + txt(498, y + 25, r1, 'sm', 'middle') + txt(498, y + 42, r2, 'sm', 'middle'))
        o.append(arrow(150, y + 60, 150, y + 80, 'p-slate'))
        o.append(ctxt('p-green', 160, y + 74, 'yes', 'pt h', 'start', 'font-size:12px'))
    o.append(box('p-green', 20, 266, 260, 44, 10) + ctxt('p-green', 150, 293, 'reinforcement learning fits', 'pt h', 'middle'))
    o.append(txt(498, 292, 'Most hard cases fail the third question.', 'sm', 'middle'))
    aria = ('When is reinforcement learning the right tool? Three questions. Do your choices change the data you see next? If no, use '
            'supervised learning (Chapters 4 to 9). Can you score the result with a reward? If no, learn from examples or preferences: '
            'imitation learning or RLHF. Can you get lots of experience safely and cheaply? If no, build a simulator first, or use '
            'offline RL or control theory. Three yes answers: reinforcement learning fits. Most hard cases fail the third question.')
    return svg('whenrl', '0 0 640 318', aria, ''.join(o))


if __name__ == '__main__':
    if os.environ.get('CHECKONLY'):
        print(json.dumps(CHECK, indent=1, default=str)); sys.exit()
    for f in (timeline, selfplay, threewrong, parkcurve, shaping, rlvr, sim2real, truncation, polecurve, seeds, workflow, whenrl):
        s = f(); FIG[s.split('"')[1]] = s
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig106.json'), 'w'), indent=1, ensure_ascii=False)
    print(len(FIG), 'figures:', ', '.join(FIG))
