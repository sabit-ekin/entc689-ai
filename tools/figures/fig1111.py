"""Section 11.11 (reasoning models): every number used in the section and its figures.
   Writes fig1111.json and pastes the figures into site/lectures/ch11/11-reasoning-models.html:
     adv      GRPO group advantages for the worked example (8 answers, 3 right), the poll (4 answers, 3 right), all right
     passk    the unbiased pass@k estimate for n = 10 samples with c = 3 right
     flops    forward-pass arithmetic per token, about 2P, for Llama 3 8B, and for 2 000 thinking tokens
     budget   time and memory of thinking for the worked example (Llama 3 8B, 4 bits, RTX 4090), as in widget c11budget
     toy      the c11grpo toy runs (group size and difficulty): accuracy and length at steps 0, 50, 100 and 200; groups with no signal
     widgets  W.c11lib11 in site/js/widgets-ch11k.js, run with node, must agree with the numbers above
     svg      the figures (timeline, star, prm, rlvr, pipeline, ttc, snell, levers)
       cd tools/figures && uv run --with numpy python fig1111.py"""
import json
import math
import os
import re
import subprocess
import numpy as np

SIZES = {}
HTML = "../../site/lectures/ch11/11-reasoning-models.html"
out = {}
GB = 1e9

# ---------------------------------------------------------------- the widget library, run with node
js = subprocess.run(["node", "-e", """
require('../../site/js/widgets-ch11j.js'); require('../../site/js/widgets-ch11k.js');
const L = Widgets.c11lib11, L10 = Widgets.c11lib10;
const toy = {}; [0, 1, 2].forEach(d => [2, 4, 8, 16].forEach(G => { const h = L.trainGRPO({G, diff: d, steps: 200, seed: 7}).hist;
  toy[`${d}-${G}`] = [0, 50, 100, 200].map(s => [h[s].acc, h[s].len, h[s].flat]).concat([h[200].pi]); }));
const M = L10.MODELS[1], D = L10.DEVICES[1];
const bud = {}; [[0, 1], [4000, 1], [4000, 8], [16000, 1]].forEach(([T, N]) => { bud[`${T}-${N}`] = L.budget(M, D, 4, T, N); });
console.log(JSON.stringify({STRATS: L.STRATS, DIFFS: L.DIFFS, P0: L.P0, toy, bud, PROMPT: L.PROMPT, ANSWER: L.ANSWER,
  adv8: L.groupAdv([1, 1, 1, 0, 0, 0, 0, 0]), adv4: L.groupAdv([1, 1, 1, 0]), advAll: L.groupAdv([1, 1, 1, 1, 1, 1, 1, 1]),
  pk: [1, 2, 5, 10].map(k => L.passAtK(10, 3, k)), M, D, THINK: L.THINK}));"""], capture_output=True, text=True, check=True)
J = json.loads(js.stdout)

# ---------------------------------------------------------------- GRPO's group advantage
def adv(r):
    r = np.asarray(r, float); s = r.std()                     # population standard deviation, as in the widget
    return r.mean(), s, (r - r.mean()) / s if s > 0 else np.zeros_like(r)
for key, r in (("adv8", [1, 1, 1, 0, 0, 0, 0, 0]), ("adv4", [1, 1, 1, 0]), ("advAll", [1] * 8)):
    m_, s_, a_ = adv(r)
    assert abs(m_ - J[key]["mean"]) < 1e-12 and abs(s_ - J[key]["std"]) < 1e-12 and np.allclose(a_, J[key]["adv"])
m8, s8, a8 = adv([1, 1, 1, 0, 0, 0, 0, 0])
m4, s4, a4 = adv([1, 1, 1, 0])
# the sample standard deviation (n - 1), which some libraries use, for comparison
s8s = np.std([1, 1, 1, 0, 0, 0, 0, 0], ddof=1)
out["adv"] = {"mean8": m8, "std8": s8, "right8": a8[0], "wrong8": a8[-1], "sum8": float(a8.sum()), "std8_sample": s8s,
              "right8_sample": (1 - m8) / s8s, "wrong8_sample": (0 - m8) / s8s,
              "mean4": m4, "std4": s4, "right4": a4[0], "wrong4": a4[-1]}

# ---------------------------------------------------------------- pass@k: 1 - C(n-c, k) / C(n, k)
def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)
pk = [pass_at_k(10, 3, k) for k in (1, 2, 5, 10)]
assert np.allclose(pk, J["pk"])
out["passk"] = {"n": 10, "c": 3, "k1": pk[0], "k2": pk[1], "k5": pk[2], "k10": pk[3],
                "C75": math.comb(7, 5), "C105": math.comb(10, 5), "C72": math.comb(7, 2), "C102": math.comb(10, 2)}

# ---------------------------------------------------------------- arithmetic per token: about 2 P floating-point operations
P8 = J["M"]["P"]
out["flops"] = {"per_tok": 2 * P8, "per_tok_G": 2 * P8 / 1e9, "think2000_T": 2 * P8 * 2000 / 1e12}

# ---------------------------------------------------------------- the cost of thinking (as in c11budget)
M, D = J["M"], J["D"]
def budget(T, N, bits=4):
    steps = T + J["ANSWER"]; kvt = 2 * M["L"] * M["kv"] * M["dh"] * 2; w = M["P"] * bits / 8
    read = steps * w + N * kvt * (steps * J["PROMPT"] + steps * (steps + 1) / 2)
    return {"steps": steps, "time": read / (D["bw"] * GB), "mem": w + N * kvt * (J["PROMPT"] + steps), "w": w, "tokens": N * steps}
for key, (T, N) in {"0-1": (0, 1), "4000-1": (4000, 1), "4000-8": (4000, 8), "16000-1": (16000, 1)}.items():
    b = budget(T, N); jb = J["bud"][key]
    assert abs(b["time"] - jb["time"]) < 1e-9 and abs(b["mem"] - jb["mem"]) < 1 and b["tokens"] == jb["tokens"], key
out["budget"] = {k: budget(*map(int, k.split("-"))) for k in ("0-1", "4000-1", "4000-8", "16000-1")}
B = out["budget"]
out["budget"]["ratio_4000"] = B["4000-1"]["time"] / B["0-1"]["time"]
out["budget"]["ratio_par"] = B["4000-8"]["time"] / B["4000-1"]["time"]

# ---------------------------------------------------------------- the toy GRPO runs (from the widget)
out["toy"] = J["toy"]
out["strats"] = J["STRATS"]
json.dump(out, open("fig1111.json", "w"), indent=1)

# ---------------------------------------------------------------- figure helpers
def box(x, y, w, hgt, cls, label, sub=None, rx=8, txt_="h", fs=None, sub2=None):
    st = f' style="font-size:{fs}px"' if fs else ""
    s = f'<g class="{cls}"><rect class="pf" x="{x}" y="{y}" width="{w}" height="{hgt}" rx="{rx}"/>'
    if sub2:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 - 9}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 7}" text-anchor="middle">{sub}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 21}" text-anchor="middle">{sub2}</text></g>'
    elif sub:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 - 2}" text-anchor="middle"{st}>{label}</text>'
        s += f'<text class="sm" x="{x + w / 2}" y="{y + hgt / 2 + 13}" text-anchor="middle">{sub}</text></g>'
    else:
        s += f'<text class="pt {txt_}" x="{x + w / 2}" y="{y + hgt / 2 + 5}" text-anchor="middle"{st}>{label}</text></g>'
    return s
def arrow(x1, y1, x2, y2, cls="p-slate", w=1.8, dash=False):
    ang = math.atan2(y2 - y1, x2 - x1); Lh = 7
    p1 = (x2 - Lh * math.cos(ang - 0.42), y2 - Lh * math.sin(ang - 0.42))
    p2 = (x2 - Lh * math.cos(ang + 0.42), y2 - Lh * math.sin(ang + 0.42))
    st = f"stroke-width:{w}" + (";stroke-dasharray:5 4" if dash else "")
    return (f'<g class="{cls}"><line class="ps" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
            f'<path class="pd" d="M{x2:.1f},{y2:.1f} L{p1[0]:.1f},{p1[1]:.1f} L{p2[0]:.1f},{p2[1]:.1f} Z"/></g>')
def txt(x, y, s, cls="", anchor="start", fs=None, weight=None):
    st = []
    if fs: st.append(f"font-size:{fs}px")
    if weight: st.append(f"font-weight:{weight}")
    sty = f' style="{";".join(st)}"' if st else ""
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}"{sty}>{s}</text>'
def ptxt(cls, *a, **k):
    return f'<g class="{cls}">{txt(*a, **k)}</g>'
def line(x1, y1, x2, y2, st="stroke:var(--ink-2);stroke-width:1"):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" style="{st}"/>'
def path(pts, cls, w=2.6, dash=None):
    d = "".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
    st = f"stroke-width:{w}" + (f";stroke-dasharray:{dash}" if dash else "")
    return f'<g class="{cls}"><path class="ps" d="{d}" style="{st}"/></g>'
def rect(x, y, w, hgt, cls, kind="pf", rx=3, extra=""):
    return f'<g class="{cls}"><rect class="{kind}" x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{hgt:.1f}" rx="{rx}"{extra}/></g>'

svg = {}

# ---------------------------------------------------------------- ttc: think longer or sample more
p = []
p.append(ptxt("p-blue", 180, 22, "Think longer (sequential)", "pt h", "middle", 14))
p.append(box(14, 40, 96, 40, "p-slate", "Question", fs=12.5))
segs = [("steps", "p-gold"), ("check", "p-gold"), ("Wait…", "p-orange"), ("revise", "p-gold"), ("check", "p-gold")]
x = 118
for k, (s, c) in enumerate(segs):
    p.append(box(x, 46, 40, 28, c, s, fs=10.5, rx=6)); x += 44
p.append(arrow(x - 2, 60, x + 16, 60)); p.append(box(x + 18, 40, 70, 40, "p-teal", "Answer", fs=12.5))
p.append(txt(180, 104, "one chain, made longer; later steps", "sm", "middle"))
p.append(txt(180, 118, "can catch and fix earlier mistakes", "sm", "middle"))
p.append(ptxt("p-blue", 180, 146, "costs: time (the steps are in a row)", "pt", "middle", 12.5, 700))
p.append(line(360, 12, 360, 210, "stroke:var(--line);stroke-width:1.2"))
p.append(ptxt("p-purple", 540, 22, "Sample more (parallel)", "pt h", "middle", 14))
p.append(box(374, 82, 80, 40, "p-slate", "Question", fs=12.5))
ys = [40, 70, 100, 130, 160]
marks = ["✓", "✗", "✓", "✗", "✓"]
for y, mk in zip(ys, marks):
    p.append(arrow(456, 102, 488, y + 12, "p-slate", 1.4))
    p.append(box(490, y, 84, 24, "p-gold", "a chain", fs=10.5, rx=6))
    p.append(ptxt("p-green" if mk == "✓" else "p-rose", 582, y + 17, mk, "pt", "middle", 13, 700))
    p.append(arrow(592, y + 12, 616, 102, "p-slate", 1.4))
p.append(box(618, 72, 92, 60, "p-teal", "Pick one", "vote (13.6) or", fs=12.5, sub2="a verifier"))
p.append(txt(540, 204, "N independent chains, then choose", "sm", "middle"))
p.append(ptxt("p-purple", 540, 222, "costs: memory and tokens (N at once)", "pt", "middle", 12.5, 700))
svg["ttc"] = "".join(p); SIZES["ttc"] = (720, 232)

# ---------------------------------------------------------------- rlvr: rewards a program can check
p = []
p.append(box(10, 60, 104, 52, "p-slate", "Question", "known answer: 408", fs=13))
p.append(arrow(116, 86, 146, 86))
p.append(box(148, 56, 96, 60, "p-blue", "Model", "writes G", fs=13, sub2="answers"))
outs = [("… so 408", "✓", 1), ("… so 418", "✗", 0), ("… so 408", "✓", 1), ("… so 400", "✗", 0)]
for k, (s, mk, r) in enumerate(outs):
    y = 10 + k * 40
    p.append(arrow(246, 86, 274, y + 15, "p-slate", 1.4))
    p.append(box(276, y, 112, 30, "p-gold", s, fs=11.5, rx=6))
    p.append(arrow(390, y + 15, 418, y + 15, "p-slate", 1.4))
    p.append(box(420, y, 48, 30, "p-green" if r else "p-rose", f"{mk} {r}", fs=13, rx=6))
p.append(ptxt("p-teal", 400, 180, "checker: compare the answer, or run the tests", "pt", "middle", 11.5, 700))
p.append(arrow(470, 86, 500, 86))
p.append(box(502, 50, 100, 72, "p-orange", "Advantages", "each reward vs", fs=13, sub2="the group: ±1"))
p.append(arrow(604, 86, 630, 86))
p.append(box(632, 56, 82, 60, "p-blue", "Update", "right: up", fs=13, sub2="wrong: down"))
p.append(line(672, 118, 672, 196, "stroke:var(--p-slate);stroke-width:1.4;stroke-dasharray:5 4"))
p.append(line(672, 196, 196, 196, "stroke:var(--p-slate);stroke-width:1.4;stroke-dasharray:5 4"))
p.append(arrow(196, 196, 196, 120, "p-slate", 1.4, dash=True))
p.append(txt(434, 212, "next question: repeat", "sm", "middle"))
svg["rlvr"] = "".join(p); SIZES["rlvr"] = (720, 220)

# ---------------------------------------------------------------- timeline 2021-2025: one column per year, cards in date order
YEARS = [
    (2021, [("Scratchpads", "Nye et al.", "p-orange")]),
    (2022, [("Chain of thought", "few-shot prompts", "p-slate"), ("Self-consistency", "sample and vote", "p-slate"),
            ("STaR", "train on own steps", "p-orange"), ("\u201cLet's think", "step by step\u201d", "p-slate")]),
    (2023, [("Process", "supervision", "p-orange")]),
    (2024, [("Compute-optimal", "test time", "p-teal"), ("OpenAI o1", "trained to think", "p-orange")]),
    (2025, [("DeepSeek-R1", "RL with GRPO", "p-orange"), ("s1", "budget forcing", "p-teal")]),
]
CW, GAP, X0 = 132, 10, 15
p = [arrow(X0, 26, X0 + 5 * CW + 4 * GAP + 4, 26, "p-slate", 1.6)]
for k, (yr, ev) in enumerate(YEARS):
    x = X0 + k * (CW + GAP)
    p.append(f'<g class="p-slate"><rect class="pd" x="{x + CW / 2 - 28}" y="13" width="56" height="26" rx="13"/></g>')
    p.append(f'<text class="h" x="{x + CW / 2}" y="31" text-anchor="middle" style="fill:var(--surface);font-size:14px">{yr}</text>')
    for e, (a_, b_, c_) in enumerate(ev):
        p.append(box(x, 50 + e * 42, CW, 36, c_, a_, b_, fs=12.5, rx=6))
LEG = [("p-slate", "prompting a model"), ("p-orange", "training it to reason"), ("p-teal", "spending test-time compute")]
for k, (c_, s_) in enumerate(LEG):
    x = 120 + k * 180
    p.append(f'<g class="{c_}"><rect class="pf" x="{x}" y="226" width="14" height="14" rx="3"/></g>')
    p.append(txt(x + 20, 238, s_, "sm"))
svg["timeline"] = "".join(p); SIZES["timeline"] = (720, 246)

# ---------------------------------------------------------------- STaR: keep the rationales that reach the right answer
p = []
p.append(box(10, 80, 106, 50, "p-slate", "Question", "with known answer", fs=13))
p.append(arrow(118, 105, 146, 105))
p.append(box(148, 74, 124, 62, "p-blue", "Model writes", "a rationale", fs=13, sub2="and an answer"))
p.append(arrow(274, 105, 306, 105))
p.append(box(308, 82, 82, 46, "p-gold", "Right?", fs=14))
p.append(arrow(390, 96, 450, 52, "p-green")); p.append(ptxt("p-green", 410, 62, "yes", "pt", "middle", 12, 700))
p.append(box(452, 22, 120, 50, "p-green", "Keep it", "as training data", fs=13))
p.append(arrow(390, 114, 450, 158, "p-rose")); p.append(ptxt("p-rose", 410, 160, "no", "pt", "middle", 12, 700))
p.append(box(452, 134, 120, 62, "p-rose", "Rationalize", "show the answer as", fs=13, sub2="a hint, keep it"))
p.append(arrow(574, 47, 610, 92, "p-slate")); p.append(arrow(574, 165, 610, 118, "p-slate"))
p.append(box(612, 80, 98, 50, "p-purple", "Fine-tune", "on all kept", fs=13))
p.append(line(661, 132, 661, 210, "stroke:var(--p-slate);stroke-width:1.4;stroke-dasharray:5 4"))
p.append(line(661, 210, 210, 210, "stroke:var(--p-slate);stroke-width:1.4;stroke-dasharray:5 4"))
p.append(arrow(210, 210, 210, 138, "p-slate", 1.4, dash=True))
p.append(txt(436, 206, "repeat with the better model", "sm", "middle"))
svg["star"] = "".join(p); SIZES["star"] = (720, 220)

# ---------------------------------------------------------------- prm: one grade or a grade per step
p = []
steps_ = ["Ball b, bat b + 1", "2b + 1 = 1.10", "so b = 0.10", "Answer: 10 cents"]
marks = [("✓", "p-green"), ("✓", "p-green"), ("✗", "p-rose"), ("✗", "p-rose")]
p.append(ptxt("p-slate", 150, 18, "A solution in four steps", "pt h", "middle", 13))
for k, s in enumerate(steps_):
    y = 30 + k * 44
    p.append(box(20, y, 260, 36, "p-gold", s, fs=12.5, rx=6, txt_=""))
p.append(ptxt("p-rose", 150, 220, "step 3 is wrong: 2b = 0.10, so b = 0.05", "pt", "middle", 12, 700))
p.append(line(320, 12, 320, 210, "stroke:var(--line);stroke-width:1.2"))
p.append(ptxt("p-blue", 440, 18, "Outcome reward", "pt h", "middle", 13))
p.append(f'<g class="p-blue"><path class="ps" d="M290,30 Q300,30 300,40 L300,154 Q300,164 290,164" style="stroke-width:1.6"/></g>')
p.append(box(370, 74, 140, 50, "p-rose", "✗ wrong", "one grade for all", fs=15))
p.append(txt(440, 150, "says that it failed,", "sm", "middle")); p.append(txt(440, 164, "not where", "sm", "middle"))
p.append(line(530, 12, 530, 210, "stroke:var(--line);stroke-width:1.2"))
p.append(ptxt("p-purple", 625, 18, "Process reward", "pt h", "middle", 13))
for k, (m_, c_) in enumerate(marks):
    y = 30 + k * 44
    p.append(box(570, y, 110, 36, c_, f"{m_} step {k + 1}", fs=13, rx=6))
p.append(txt(625, 220, "points at the first error", "sm", "middle"))
svg["prm"] = "".join(p); SIZES["prm"] = (720, 228)

# ---------------------------------------------------------------- r1zero: start and end values (Nature 2025, Fig. 1)
p = []
p.append(ptxt("p-blue", 170, 18, "AIME 2024 accuracy", "pt h", "middle", 13.5))
base_y, top_y = 196, 40
Yv = lambda v: base_y - (base_y - top_y) * v / 100
p.append(line(40, base_y, 320, base_y))
for v in (0, 50, 100):
    p.append(txt(34, f"{Yv(v) + 4:.1f}", f"{v}%", "sm", "end"))
    if v: p.append(line(40, Yv(v), 320, Yv(v), "stroke:var(--line);stroke-width:1;stroke-dasharray:3 3"))
bars = [("start", 15.6, "p-slate"), ("end", 77.9, "p-blue"), ("vote of 16", 86.7, "p-teal")]
for k, (lab, v, c_) in enumerate(bars):
    x = 62 + k * 88
    p.append(rect(x, Yv(v), 62, base_y - Yv(v), c_, "pd", 3))
    p.append(ptxt(c_, f"{x + 31}", f"{Yv(v) - 6:.1f}", f"{v}%", "pt", "middle", 13, 700))
    p.append(txt(x + 31, base_y + 16, lab, "sm", "middle"))
p.append(txt(180, base_y + 30, "pass@1 at the start and end of RL; majority vote", "sm", "middle"))
p.append(line(370, 12, 370, 220, "stroke:var(--line);stroke-width:1.2"))
p.append(ptxt("p-orange", 545, 18, "Answer length", "pt h", "middle", 13.5))
p.append(box(392, 60, 118, 44, "p-orange", "about 500", "tokens at the start", fs=14))
p.append(arrow(512, 82, 571, 82, "p-orange", 2.4))
p.append(box(574, 44, 140, 76, "p-orange", "about 15,000", "tokens at the end", fs=17, sub2="of training"))
p.append(txt(545, 140, "nothing in the reward asked for it", "sm", "middle"))
p.append(ptxt("p-purple", 545, 168, "new: reflection, other approaches, checking", "pt", "middle", 12, 700))
p.append(ptxt("p-purple", 545, 188, "“Wait, wait. Wait.”: the aha moment", "pt", "middle", 12, 700))
svg["r1zero"] = "".join(p); SIZES["r1zero"] = (720, 230)

# ---------------------------------------------------------------- r1: the four stages (Nature 2025, Fig. 2)
p = []
p.append(box(6, 22, 120, 54, "p-slate", "DeepSeek-V3", "Base", fs=13.5))
st = [("1 Cold start", "SFT: thousands of", "readable long chains", "p-blue"),
      ("2 Reasoning RL", "accuracy, format,", "language consistency", "p-orange"),
      ("3 Rejection sampling", "SFT: ~600k reasoning", "+ ~200k other samples", "p-blue"),
      ("4 RL for all tasks", "rules for reasoning,", "reward models otherwise", "p-orange")]
xs = [146, 290, 434, 578]
for (t_, s1_, s2_, c_), x in zip(st, xs):
    p.append(box(x, 14, 136, 70, c_, t_, s1_, fs=12.5, sub2=s2_))
for a_, b_ in zip([126] + [x + 136 for x in xs[:-1]], xs):
    p.append(arrow(a_ + 2, 49, b_ - 2, 49))
p.append(arrow(646, 86, 646, 120, "p-slate"))
p.append(box(566, 122, 148, 50, "p-purple", "DeepSeek-R1", "AIME 79.8%, MATH 97.3%", fs=14))
p.append(arrow(564, 147, 390, 147, "p-purple", 2))
p.append(ptxt("p-purple", 477, 140, "~800k samples", "pt", "middle", 11.5, 700))
p.append(box(170, 122, 218, 50, "p-teal", "Distilled models", "Qwen and Llama, 1.5B to 70B: SFT only", fs=13.5))
p.append(f'<g class="p-blue"><rect class="pf" x="160" y="196" width="14" height="14" rx="3"/></g>')
p.append(txt(180, 208, "supervised fine-tuning", "sm"))
p.append(f'<g class="p-orange"><rect class="pf" x="340" y="196" width="14" height="14" rx="3"/></g>')
p.append(txt(360, 208, "reinforcement learning (GRPO)", "sm"))
svg["r1"] = "".join(p); SIZES["r1"] = (720, 224)

# ---------------------------------------------------------------- snell: the best use of test-time compute depends on difficulty
p = []
p.append(ptxt("p-slate", 360, 18, "How hard is the question for this model?", "pt h", "middle", 14))
p.append(arrow(60, 40, 660, 40, "p-slate", 2))
p.append(txt(60, 58, "easy", "sm", "start")); p.append(txt(660, 58, "hardest", "sm", "end"))
cols = [(40, "p-teal", "Easy", "revise one answer", "sequentially"),
        (270, "p-purple", "Medium to hard", "many samples, searched", "with a process verifier"),
        (500, "p-rose", "Hardest", "little gain from any;", "a better model helps more")]
for x, c_, h_, a_, b_ in cols:
    p.append(box(x, 74, 200, 78, c_, h_, a_, fs=15, sub2=b_))
p.append(ptxt("p-blue", 360, 184, "Choose per question: same accuracy as best-of-N with over 4× less compute", "pt", "middle", 12.5, 700))
p.append(txt(360, 204, "with some prior success, a small model plus test-time compute beat one about 14× larger", "sm", "middle"))
svg["snell"] = "".join(p); SIZES["snell"] = (720, 216)

# ---------------------------------------------------------------- the text must hold these numbers; paste
if not os.path.exists(HTML):
    print("no HTML yet"); raise SystemExit
html = open(HTML).read()
A, Pk, F, Bu = out["adv"], out["passk"], out["flops"], out["budget"]
need = [
    f"{A['mean8']:.3f}", f"{A['std8']:.3f}", f"+{A['right8']:.2f}", f"−{-A['wrong8']:.2f}",
    f"{A['std4']:.3f}", f"+{A['right4']:.2f}", f"−{-A['wrong4']:.2f}",
    f"{Pk['k5']:.3f}", f"{Pk['C75']}", f"{Pk['C105']}",
    f"{F['per_tok_G']:.0f}", f"{F['think2000_T']:.0f}",
    f"{Bu['0-1']['time']:.1f} s", f"{Bu['4000-1']['time']:.0f} s", f"{Bu['ratio_4000']:.0f}",
    f"+{A['right8_sample']:.2f}", f"−{-A['wrong8_sample']:.2f}",
    f"{out['toy']['1-8'][0][0] * 100:.0f}% to {out['toy']['1-8'][-2][0] * 100:.0f}%",
    f"from {int(out['toy']['1-8'][0][1] + 0.5)} to {out['toy']['1-8'][-2][1]:.0f} tokens",
    f"{out['toy']['2-2'][-2][2]} of 200", "about 500 tokens", "about 10,000 by step 8,000", "about 15,000 at the end",
]
missing = [n_ for n_ in need if n_ not in html]
if missing:
    print("NOT IN THE TEXT:", missing)
for key, body in svg.items():
    uid = f'data-id="c11-s11-{key}"'
    i = html.find(uid)
    if i < 0:
        print("no unit for", key); continue
    j = html.find("</section>", i)
    seg = html[i:j]
    m = re.search(r'(<svg class="fig[^"]*" viewBox=")0 0 (\d+) (\d+)(" [^>]*>)(.*?)(</svg>)', seg, re.S)
    assert m, key
    w_, h_ = SIZES.get(key, (m.group(2), m.group(3)))
    seg = seg[:m.start()] + m.group(1) + f"0 0 {w_} {h_}" + m.group(4) + body + m.group(6) + seg[m.end():]
    html = html[:i] + seg + html[j:]
open(HTML, "w").write(html)
print("pasted:", ", ".join(svg))
