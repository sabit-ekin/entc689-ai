"""Figures for Section 10.1 (Markov decision processes). Every number drawn is computed here.
Run:  python3 tools/figures/fig101.py   -> tools/figures/fig101.json  {name: svg}
The grid world is Section 3.2's: 4 x 3 cells, [column, row] with row 0 at the top, start (0,2), goal (3,0) +10,
pit (3,1) -10, wall (1,1), every other move -1."""
import json, os

COLS, ROWS = 4, 3
START, GOAL, PIT, WALL = (0, 2), (3, 0), (3, 1), (1, 1)
ACT = {0: (0, -1), 1: (1, 0), 2: (0, 1), 3: (-1, 0)}
TOP = {(0, 2): 0, (0, 1): 0, (0, 0): 1, (1, 0): 1, (2, 0): 1, (1, 2): 3, (2, 2): 3, (3, 2): 3, (2, 1): 0}
f = lambda v: f'{v:.1f}'.rstrip('0').rstrip('.') if abs(v - round(v, 1)) < 1e-9 else f'{v:.2f}'
num = lambda v, d=2: ('−' if v < -1e-9 else '') + f'{abs(v):.{d}f}'


def cell(x, y, s, cs, label=True, small=False):
    """one grid cell at pixel (x, y), size cs"""
    lab = {START: ('start', None), GOAL: ('goal +10', 'p-green'), PIT: ('pit −10', 'p-rose')}.get(s)
    fs = 'sm' if not small else 'sm'
    if s == WALL:
        return f'<g class="p-slate"><rect class="pd" x="{x+2}" y="{y+2}" width="{cs-4}" height="{cs-4}" rx="4"/></g>'
    if s in (GOAL, PIT):
        col = 'p-green' if s == GOAL else 'p-rose'
        t = f'<text class="pt {fs}" x="{x+6}" y="{y+15}" style="font-weight:700">{lab[0]}</text>' if label else ''
        return f'<g class="{col}"><rect class="pf" x="{x+2}" y="{y+2}" width="{cs-4}" height="{cs-4}" rx="4"/>{t}</g>'
    t = f'<text class="{fs}" x="{x+6}" y="{y+15}" style="font-weight:700">start</text>' if (s == START and label) else ''
    return f'<rect x="{x+2}" y="{y+2}" width="{cs-4}" height="{cs-4}" rx="4" style="fill:var(--sunk);stroke:var(--line);stroke-width:1.4"/>{t}'


def grid(x0, y0, cs, label=True):
    return ''.join(cell(x0 + c * cs, y0 + r * cs, (c, r), cs, label) for r in range(ROWS) for c in range(COLS))


def arrow(x1, y1, x2, y2, w=2.4, head=7, dash=False):
    import math
    L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
    bx, by = x2 - ux * head, y2 - uy * head
    d = ' stroke-dasharray:5 4;' if dash else ''
    return (f'<line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{bx:.1f}" y2="{by:.1f}" style="stroke-width:{w};{d}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{bx - uy*head*0.6:.1f},{by + ux*head*0.6:.1f} L{bx + uy*head*0.6:.1f},{by - ux*head*0.6:.1f} z"/>')


FIG = {}

# ---- discount weights gamma^k, k = 0..10, for gamma = 0.9 and 0.5
def discount_bars():
    x0, x1, base, H = 70, 620, 196, 150
    gw = (x1 - x0) / 11
    out = ['<line x1="70" y1="196" x2="620" y2="196" style="stroke:var(--line);stroke-width:1.4"/>',
           '<line x1="70" y1="46" x2="620" y2="46" style="stroke:var(--line);stroke-width:1;stroke-dasharray:3 4"/>',
           '<text class="sm" x="62" y="200" text-anchor="end">0</text><text class="sm" x="62" y="50" text-anchor="end">1</text>']
    for k in range(11):
        cx = x0 + gw * (k + 0.5)
        for j, (g, col) in enumerate(((0.9, 'p-blue'), (0.5, 'p-orange'))):
            v = g ** k; h = H * v; x = cx - 19 + j * 20
            out.append(f'<g class="{col}"><rect class="pd" x="{x:.1f}" y="{base - h:.1f}" width="17" height="{max(h, 0.8):.1f}" rx="2"/></g>')
        out.append(f'<text class="sm" x="{cx:.1f}" y="214" text-anchor="middle">{k}</text>')
    out.append('<text class="sm" x="345" y="234" text-anchor="middle">steps into the future, k</text>')
    out.append('<g class="p-blue"><rect class="pd" x="400" y="10" width="14" height="14" rx="2"/><text class="pt h" x="420" y="22">γ = 0.9</text></g>')
    out.append('<g class="p-orange"><rect class="pd" x="510" y="10" width="14" height="14" rx="2"/><text class="pt h" x="530" y="22">γ = 0.5</text></g>')
    # a few labels, computed
    for k in (1, 3, 7, 10):
        cx = x0 + gw * (k + 0.5); v = 0.9 ** k
        out.append(f'<g class="p-blue"><text class="pt sm" x="{cx - 10.5:.1f}" y="{base - H*v - 5:.1f}" text-anchor="middle">{v:.2f}</text></g>')
    for k in (1, 3):
        cx = x0 + gw * (k + 0.5); v = 0.5 ** k
        out.append(f'<g class="p-orange"><text class="pt sm" x="{cx + 9.5:.1f}" y="{base - H*v - 5:.1f}" text-anchor="middle">{v:.3g}</text></g>')
    out.append('<text class="sm" x="12" y="125" transform="rotate(-90 12 125)" text-anchor="middle">weight γ^k</text>')
    aria = ('Bar chart of the weight gamma to the power k given to a reward k steps ahead, for k from 0 to 10. With gamma 0.9 the weights fall slowly: '
            + ', '.join(f'{0.9**k:.2f}' for k in range(11)) + '. With gamma 0.5 they fall fast: 1, 0.5, 0.25, 0.125 and almost zero after k = 6.')
    return f'<svg class="fig big" viewBox="0 0 640 244" role="img" aria-label="{aria}">' + ''.join(out) + '</svg>'
FIG['bars'] = discount_bars()

# ---- the recursion G_t = R_{t+1} + gamma G_{t+1} on the short path, computed backwards
def recursion():
    rew, g = [-1, -1, -1, -1, 10], 0.9
    Gs = [0.0] * 6
    for t in reversed(range(5)): Gs[t] = rew[t] + g * Gs[t + 1]
    out = []
    W, gap, x0 = 104, 18, 20
    for t in range(5):
        x = x0 + t * (W + gap)
        col = 'p-green' if rew[t] > 0 else 'p-slate'
        out.append(f'<g class="p-teal"><rect class="pf" x="{x}" y="20" width="{W}" height="44" rx="8"/>'
                   f'<text class="pt h" x="{x + W/2}" y="40" text-anchor="middle">step t = {t}</text>'
                   f'<text class="sm" x="{x + W/2}" y="56" text-anchor="middle">reward R{"₁₂₃₄₅"[t]}</text></g>')
        out.append(f'<g class="{col}"><rect class="pd" x="{x + 30}" y="76" width="{W - 60}" height="28" rx="14"/>'
                   f'<text x="{x + W/2}" y="95" text-anchor="middle" style="fill:var(--surface);font:700 14px var(--ui)">{"+" if rew[t] > 0 else "−"}{abs(rew[t])}</text></g>')
        out.append(f'<g class="p-gold"><rect class="pf" x="{x + 8}" y="150" width="{W - 16}" height="40" rx="8"/>'
                   f'<text class="pt h" x="{x + W/2}" y="176" text-anchor="middle">G{"₀₁₂₃₄"[t]} = {num(Gs[t], 3 if t == 0 else (2 if t == 1 else 1))}</text></g>')
        if t < 4:
            xa = x + W + gap / 2
            out.append(f'<g class="p-gold">{arrow(xa + 22, 170, xa - 22, 170, 2, 6)}</g>')
    out.append('<g class="p-gold"><text class="pt sm" x="320" y="134" text-anchor="middle">computed right to left: Gₜ = Rₜ₊₁ + 0.9 × Gₜ₊₁, starting from G₄ = 10</text></g>')
    aria = ('The short path, five steps with rewards minus 1, minus 1, minus 1, minus 1 and plus 10. Computed from the last step back with gamma 0.9: '
            + ', '.join(f'G{t} = {Gs[t]:.3f}'.rstrip('0').rstrip('.') for t in range(5)) + '.')
    return f'<svg class="fig big" viewBox="0 0 640 204" role="img" aria-label="{aria}">' + ''.join(out) + '</svg>', Gs
FIG['recur'], GS = recursion()

# ---- policies: deterministic arrows (along the top) and the uniform random policy
def policies():
    cs, out = 56, []
    for p, (x0, title, sub) in enumerate(((44, 'Deterministic policy', 'one action per state: a = π(s)'),
                                           (360, 'Stochastic policy', 'probabilities: π(a | s) = 1/4 each'))):
        y0 = 46
        out.append(f'<g class="p-purple"><text class="pt h" x="{x0}" y="22">{title}</text><text class="sm" x="{x0}" y="38">{sub}</text></g>')
        out.append(grid(x0, y0, cs, label=False))
        out.append('<g class="p-purple">')
        for r in range(ROWS):
            for c in range(COLS):
                s = (c, r)
                if s in (WALL, GOAL, PIT): continue
                cx, cy = x0 + (c + 0.5) * cs, y0 + (r + 0.5) * cs
                if p == 0:
                    dx, dy = ACT[TOP[s]]
                    out.append(arrow(cx - dx * 13, cy - dy * 13, cx + dx * 15, cy + dy * 15, 2.6, 7))
                else:
                    for a in range(4):
                        dx, dy = ACT[a]
                        out.append(arrow(cx + dx * 3, cy + dy * 3, cx + dx * 17, cy + dy * 17, 1.6, 5))
        out.append('</g>')
        out.append(f'<text class="sm" x="{x0}" y="{y0 + 3*cs + 18}">{"the route along the top" if p == 0 else "every move equally likely"}</text>')
    aria = ('Two copies of the grid world. Left, a deterministic policy: one arrow per cell, the route along the top (up, up, then right three times; '
            'the other cells point back toward that route). Right, the stochastic random policy: four short arrows in every cell, each move with probability one quarter.')
    return f'<svg class="fig big" viewBox="0 0 640 238" role="img" aria-label="{aria}">' + ''.join(out) + '</svg>'
FIG['policies'] = policies()

# ---- three possible episodes of the route past the pit in the slippery world, with probabilities and returns
def episodes():
    g = 0.9
    eps = [('As planned', [-1, -1, -1, -1, 10], [0, 0, 0, 0, 0], 0.8 ** 5),
           ('Slips into the pit on move 4', [-1, -1, -1, -10], [0, 0, 0, 1], 0.8 ** 3 * 0.1),
           ('Slips into the edge on move 5', [-1, -1, -1, -1, -1, 10], [0, 0, 0, 0, 1, 0], 0.8 ** 4 * 0.1 * 0.8)]
    out, rows = [], []
    for i, (name, rew, slip, prob) in enumerate(eps):
        y = 16 + i * 64
        G = sum(r * g ** t for t, r in enumerate(rew)); rows.append((name, rew, prob, G))
        out.append(f'<text class="h" x="16" y="{y + 14}">{name}</text><text class="sm" x="16" y="{y + 32}">probability {prob:.4f}</text>')
        for t, r in enumerate(rew):
            x = 236 + t * 50
            col = 'p-green' if r > 0 else 'p-rose' if r < -1 else 'p-slate'
            style = ' style="stroke-dasharray:4 3"' if slip[t] else ''
            out.append(f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="42" height="34" rx="8"{style}/>'
                       f'<text class="pt h" x="{x + 21}" y="{y + 22}" text-anchor="middle">{"+" if r > 0 else "−"}{abs(r)}</text></g>')
            if slip[t]:
                out.append(f'<g class="p-rose"><text class="pt sm" x="{x + 21}" y="{y + 48}" text-anchor="middle">slip</text></g>')
        out.append(f'<g class="p-gold"><rect class="pf" x="548" y="{y}" width="84" height="34" rx="8"/><text class="pt h" x="590" y="{y + 22}" text-anchor="middle">G = {num(G)}</text></g>')
    out.append('<text class="sm" x="16" y="214">Three of the many possible episodes. Averaged over all of them, weighted by probability, the return is 0.14.</text>')
    aria = 'Three possible episodes of the route past the pit in the slippery world. ' + ' '.join(
        f'{n}: rewards {", ".join(str(r) for r in rw)}, probability {p:.4f}, return {G:.2f}.' for n, rw, p, G in rows) + ' The average over all episodes is 0.14.'
    return f'<svg class="fig big" viewBox="0 0 640 224" role="img" aria-label="{aria}">' + ''.join(out) + '</svg>', rows
FIG['episodes'], EPROWS = episodes()


def box(x, y, w, h, col, title, sub=None, solid=False, fs=15):
    if solid:
        t = f'<text x="{x + w/2}" y="{y + h/2 + (0 if sub else 5)}" text-anchor="middle" style="fill:var(--surface);font:700 {fs}px var(--ui)">{title}</text>'
        s = f'<text x="{x + w/2}" y="{y + h/2 + 16}" text-anchor="middle" style="fill:var(--surface);font:500 11px var(--ui)">{sub}</text>' if sub else ''
        return f'<g class="{col}"><rect class="pd" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>{t}{s}</g>'
    t = f'<text class="pt h" x="{x + w/2}" y="{y + h/2 + (0 if sub else 5)}" text-anchor="middle">{title}</text>'
    s = f'<text class="sm" x="{x + w/2}" y="{y + h/2 + 16}" text-anchor="middle">{sub}</text>' if sub else ''
    return f'<g class="{col}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{h}" rx="10"/>{t}{s}</g>'


def path_arrow(pts, col, w=2.6, head=8):
    """polyline with an arrowhead at the last point"""
    import math
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    L = math.hypot(x2 - x1, y2 - y1); ux, uy = (x2 - x1) / L, (y2 - y1) / L
    bx, by = x2 - ux * head, y2 - uy * head
    d = 'M' + ' L'.join(f'{x},{y}' for x, y in pts[:-1]) + f' L{bx:.1f},{by:.1f}'
    return (f'<g class="{col}"><path class="ps" d="{d}" style="fill:none;stroke-width:{w}"/>'
            f'<path class="pd" d="M{x2},{y2} L{bx - uy*head*0.6:.1f},{by + ux*head*0.6:.1f} L{bx + uy*head*0.6:.1f},{by - ux*head*0.6:.1f} z"/></g>')


# ---- supervised learning vs reinforcement learning: what the feedback is
def why():
    o = ['<g class="p-blue"><rect class="pf" x="8" y="8" width="304" height="214" rx="14" style="fill-opacity:.35"/><text class="pt h" x="24" y="34">Supervised learning</text></g>',
         '<g class="p-gold"><rect class="pf" x="328" y="8" width="304" height="214" rx="14" style="fill-opacity:.35"/><text class="pt h" x="344" y="34">Reinforcement learning</text></g>',
         box(20, 54, 70, 42, 'p-slate', 'input'), box(106, 54, 74, 42, 'p-blue', 'model', solid=True), box(196, 54, 106, 42, 'p-purple', 'says “dog”'),
         box(196, 132, 106, 42, 'p-green', 'answer: cat'),
         f'<g class="p-blue">{arrow(90, 75, 104, 75, 2.2, 6)}{arrow(180, 75, 194, 75, 2.2, 6)}</g>',
         f'<g class="p-green">{arrow(249, 130, 249, 99, 2.2, 6)}</g><text class="sm" x="240" y="120" text-anchor="end">compare</text>',
         '<text class="sm" x="24" y="196">Feedback: the right answer,</text><text class="sm" x="24" y="211">for every example.</text>',
         box(342, 54, 76, 42, 'p-teal', 'state'), box(436, 54, 80, 42, 'p-gold', 'agent', solid=True), box(534, 54, 84, 42, 'p-purple', 'action'),
         box(436, 132, 182, 42, 'p-slate', 'environment'),
         f'<g class="p-gold">{arrow(418, 75, 434, 75, 2.2, 6)}{arrow(516, 75, 532, 75, 2.2, 6)}</g>',
         f'<g class="p-purple">{arrow(576, 96, 576, 130, 2.2, 6)}</g>',
         path_arrow([(436, 153), (380, 153), (380, 98)], 'p-green', 2.2, 6),
         '<g class="p-green"><text class="pt sm" x="386" y="125" style="font-weight:700">reward −1</text></g>',
         '<text class="sm" x="344" y="196">Feedback: a score, often late.</text><text class="sm" x="344" y="211">Never the right action.</text>']
    aria = ('Two panels. Supervised learning: an input goes into a model, which says dog; the answer, cat, is compared with it, so the feedback is the right answer for every example. '
            'Reinforcement learning: the agent sees a state and chooses an action; the environment answers with a reward, here minus 1, and a new state. The feedback is a score, often late, and never the right action.')
    return f'<svg class="fig big" viewBox="0 0 640 230" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['why'] = why()


# ---- the agent-environment loop with time indices, and a trajectory strip
def loop():
    o = [box(220, 14, 200, 56, 'p-gold', 'Agent', 'policy π: state → action', solid=True),
         box(220, 124, 200, 56, 'p-slate', 'Environment', 'transitions and rewards'),
         path_arrow([(420, 42), (520, 42), (520, 152), (422, 152)], 'p-purple'),
         '<g class="p-purple"><text class="pt h" x="530" y="100">action Aₜ</text></g>',
         path_arrow([(220, 140), (130, 140), (130, 54), (218, 54)], 'p-teal'),
         '<g class="p-teal"><text class="pt h" x="138" y="104">state Sₜ₊₁</text></g>',
         path_arrow([(220, 166), (60, 166), (60, 30), (218, 30)], 'p-green'),
         '<g class="p-green"><text class="pt h" x="8" y="104">reward</text><text class="pt h" x="8" y="122">Rₜ₊₁</text></g>',
         '<text class="sm" x="320" y="102" text-anchor="middle">one tick of the clock: t → t + 1</text>',
         '<text class="h" x="24" y="214">A trajectory: the loop written out</text>']
    tiles = [('S₀', 'p-teal'), ('A₀', 'p-purple'), ('R₁', 'p-green'), ('S₁', 'p-teal'), ('A₁', 'p-purple'), ('R₂', 'p-green'), ('S₂', 'p-teal'), ('A₂', 'p-purple'), ('R₃', 'p-green'), ('S₃', 'p-teal')]
    for i, (t, c) in enumerate(tiles):
        x = 24 + i * 56
        o.append(f'<g class="{c}"><rect class="pf" x="{x}" y="226" width="48" height="36" rx="8"/><text class="pt h" x="{x + 24}" y="250" text-anchor="middle">{t}</text></g>')
    o.append('<text class="h" x="590" y="250">…</text>')
    aria = ('The agent-environment loop. The agent, which holds a policy pi from state to action, sends the action A t to the environment. The environment answers with the reward R t plus 1 and the next state S t plus 1, one tick of the clock later. '
            'Below, a trajectory: S0, A0, R1, S1, A1, R2, S2, A2, R3, S3, and so on.')
    return f'<svg class="fig big" viewBox="0 0 640 272" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['loop'] = loop()


# ---- the grid world, with the facts that make it an MDP
def gridworld():
    cs, x0, y0 = 76, 20, 22
    o = [grid(x0, y0, cs)]
    sx, sy = x0 + 0.5 * cs, y0 + 2.5 * cs
    o.append(f'<g class="p-gold"><circle class="pd" cx="{sx}" cy="{sy + 6}" r="11"/></g>')
    cx, cy = 440, 78
    o.append('<g class="p-purple">' + ''.join(arrow(cx + dx * 8, cy + dy * 8, cx + dx * 40, cy + dy * 40, 2.6, 8) for dx, dy in ACT.values()) + '</g>')
    o.append('<g class="p-purple"><text class="pt sm" x="440" y="26" text-anchor="middle" style="font-weight:700">up</text><text class="pt sm" x="486" y="82" style="font-weight:700">right</text>'
             '<text class="pt sm" x="440" y="138" text-anchor="middle" style="font-weight:700">down</text><text class="pt sm" x="394" y="82" text-anchor="end" style="font-weight:700">left</text></g>')
    facts = [('p-teal', '11 states: 12 cells, minus the wall'), ('p-rose', '2 terminal: the goal and the pit'),
             ('p-purple', '4 actions in every state'), ('p-slate', 'every other move: −1')]
    for i, (c, t) in enumerate(facts):
        y = 172 + i * 24
        o.append(f'<g class="{c}"><circle class="pd" cx="356" cy="{y - 5}" r="6"/></g><text class="sm" x="370" y="{y}" style="font-size:14px">{t}</text>')
    aria = ('The grid world: 4 columns by 3 rows. The agent starts at the bottom left. The middle cell of the left half is a wall. The goal, worth plus 10, is at the top right; the pit, worth minus 10, is just below it. '
            'Four actions: up, right, down, left. 11 states (12 cells minus the wall), 2 of them terminal; every other move costs minus 1.')
    return f'<svg class="fig big" viewBox="0 0 640 270" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['grid'] = gridworld()


# ---- transitions from (2,1) with action up: deterministic and slippery
def transitions():
    cs, o = 70, []
    for p, x0 in enumerate((40, 366)):
        y0 = 44
        for j in range(2):
            for i in range(3):
                o.append(cell(x0 + i * cs, y0 + j * cs, (1 + i, j), cs))
        ax, ay = x0 + 1.5 * cs, y0 + 1.5 * cs
        o.append(f'<g class="p-gold"><circle class="pd" cx="{ax}" cy="{ay + 8}" r="10"/></g>')
        o.append(f'<g class="p-purple">{arrow(ax, ay - 6, ax, y0 + 0.62 * cs, 2.8, 8)}<text class="pt h" x="{ax + 8}" y="{y0 + cs - 2}">{"1.0" if p == 0 else "0.8"}</text></g>')
        if p == 1:
            o.append(f'<g class="p-rose">{arrow(ax + 12, ay + 4, x0 + 2.42 * cs, ay + 4, 2.4, 8, dash=True)}<text class="pt h" x="{x0 + 2.08 * cs}" y="{ay + 21}">0.1</text></g>')
            bx = x0 + 1.06 * cs
            o.append(f'<g class="p-rose"><line class="ps" x1="{ax - 12}" y1="{ay + 4}" x2="{bx}" y2="{ay + 4}" style="stroke-width:2.4;stroke-dasharray:5 4"/>'
                     f'<line class="ps" x1="{bx}" y1="{ay - 6}" x2="{bx}" y2="{ay + 14}" style="stroke-width:2.6"/><text class="pt h" x="{bx + 6}" y="{ay - 6}">0.1</text></g>')
    o.append('<g class="p-purple"><text class="pt h" x="40" y="26">Deterministic</text><text class="pt h" x="366" y="26">Slippery</text></g>')
    o.append('<text class="sm" x="40" y="206">Up always moves up.</text>')
    o.append('<text class="sm" x="366" y="206">Up: 0.8 up, 0.1 right (into the pit),</text><text class="sm" x="366" y="222">0.1 left (into the wall: it stays put).</text>')
    aria = ('The agent in the cell left of the pit chooses up. Deterministic world: it moves up with probability 1. Slippery world: up with probability 0.8, '
            'right into the pit with probability 0.1, and left with probability 0.1, where the wall stops it and it stays where it was.')
    return f'<svg class="fig big" viewBox="0 0 640 232" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['trans'] = transitions()


# ---- the Markov property: a board position vs. a single frame of a moving ball
def markov():
    o = ['<g class="p-teal"><rect class="pf" x="8" y="8" width="304" height="206" rx="14" style="fill-opacity:.35"/><text class="pt h" x="24" y="34">Markov: the position is enough</text></g>',
         '<g class="p-orange"><rect class="pf" x="328" y="8" width="304" height="206" rx="14" style="fill-opacity:.35"/><text class="pt h" x="344" y="34">Not Markov: one frame</text></g>']
    for r in range(5):
        for c in range(5):
            fill = 'var(--sunk)' if (r + c) % 2 == 0 else 'var(--line)'
            o.append(f'<rect x="{40 + c * 24}" y="{50 + r * 24}" width="24" height="24" style="fill:{fill}"/>')
    for (c, r, col) in ((1, 1, 'p-slate'), (3, 0, 'p-slate'), (2, 3, 'p-teal'), (4, 4, 'p-teal'), (0, 2, 'p-teal')):
        o.append(f'<g class="{col}"><circle class="pd" cx="{40 + c * 24 + 12}" cy="{50 + r * 24 + 12}" r="8"/></g>')
    o.append('<text class="sm" x="180" y="80">Where the pieces</text><text class="sm" x="180" y="96">are now is all</text><text class="sm" x="180" y="112">that matters for</text><text class="sm" x="180" y="128">the next move.</text>')
    o.append('<text class="sm" x="24" y="196">How the game got here adds nothing.</text>')
    o.append('<g class="p-orange"><circle class="pd" cx="400" cy="104" r="16"/><text class="pt h" x="400" y="148" text-anchor="middle">one frame</text></g>')
    o.append(f'<g class="p-slate">{arrow(378, 104, 350, 104, 2, 6)}{arrow(422, 104, 450, 104, 2, 6)}</g><text class="h" x="400" y="76" text-anchor="middle">?</text>')
    o.append('<g class="p-orange"><circle class="pf" cx="508" cy="122" r="16" style="opacity:.45"/><circle class="pd" cx="572" cy="92" r="16"/>'
             f'{arrow(526, 114, 552, 102, 2.2, 7)}<text class="pt h" x="540" y="148" text-anchor="middle">two frames</text></g>')
    o.append('<text class="sm" x="344" y="180">Which way is the ball going? One frame</text><text class="sm" x="344" y="196">cannot say; two frames can.</text>')
    aria = ('Two cards. Markov: a board game position, where where the pieces are now is all that matters for the next move. '
            'Not Markov: a single frame of a moving ball, which cannot tell which way the ball is going; two frames, shown as a faded and a solid ball with an arrow, can.')
    return f'<svg class="fig big" viewBox="0 0 640 222" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['markov'] = markov()


# ---- episodic vs. continuing tasks
def tasks():
    o = ['<text class="h" x="16" y="30">Episodic</text><text class="sm" x="16" y="48">a game, the grid world</text>',
         '<text class="h" x="16" y="132">Continuing</text><text class="sm" x="16" y="150">a thermostat, a scheduler</text>']
    xs = [200 + i * 52 for i in range(5)]
    for i, x in enumerate(xs[:4]):
        o.append(f'<g class="p-teal"><circle class="pf" cx="{x}" cy="40" r="13"/><text class="pt sm" x="{x}" y="45" text-anchor="middle" style="font-weight:700">S{"₀₁₂₃"[i]}</text></g>')
        o.append(f'<g class="p-teal">{arrow(x + 14, 40, x + 37, 40, 2, 6)}</g>')
    o.append(f'<g class="p-green"><rect class="pd" x="{xs[4] - 14}" y="26" width="28" height="28" rx="4"/><text class="pt sm" x="{xs[4]}" y="70" text-anchor="middle" style="font-weight:700">end: S<tspan dy="3" style="font-size:.75em">T</tspan></text></g>')
    o.append(path_arrow([(xs[4] + 16, 40), (xs[4] + 40, 40), (xs[4] + 40, 84), (xs[0], 84), (xs[0], 56)], 'p-slate', 1.8, 6))
    o.append('<text class="sm" x="380" y="100" text-anchor="middle">reset: a new episode starts</text>')
    for i in range(7):
        x = 200 + i * 52
        o.append(f'<g class="p-teal"><circle class="pf" cx="{x}" cy="142" r="13"/></g>')
        o.append(f'<g class="p-teal">{arrow(x + 14, 142, x + 37, 142, 2, 6)}</g>')
    o.append('<text class="h" x="568" y="148">…</text><text class="sm" x="200" y="182">no end: the discount keeps the sum of rewards finite</text>')
    aria = ('Two timelines. Episodic task, such as a game or the grid world: states S0, S1, S2, S3, then a terminal state where the episode ends, and a reset starts a new episode. '
            'Continuing task, such as a thermostat or a scheduler: states follow one another with no end; the discount keeps the sum of rewards finite.')
    return f'<svg class="fig big" viewBox="0 0 640 192" role="img" aria-label="{aria}">' + ''.join(o) + '</svg>'
FIG['tasks'] = tasks()

for k in FIG:                                     # mark every figure so layout101.py can replace it in place
    FIG[k] = FIG[k].replace('<svg class="fig', f'<svg data-fig="{k}" class="fig', 1)

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    json.dump(FIG, open(os.path.join(here, 'fig101.json'), 'w'), indent=1, ensure_ascii=False)
    print('G_t:', [round(v, 4) for v in GS[:5]])
    for n, rw, p, G in EPROWS: print(n, p, round(G, 4))
    for k, v in FIG.items(): print(k, len(v))
