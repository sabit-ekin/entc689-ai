"""Tokens and decoding lab (site/js/play/language-algo.js) against plain Python and NumPy references.

The references below are written independently of the JavaScript and follow the tie rules documented at the
top of language-algo.js: BPE ties go to the smaller (left id, right id); probability ties go to the smaller
token id (np.argsort(-p, kind="stable")); beam ties go to the earlier beam, then the smaller token id."""
import itertools, math
from collections import Counter, defaultdict
import numpy as np


def close(a, b, tol, what):
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape, f"{what}: shapes {a.shape} vs {b.shape}"
    err = float(np.max(np.abs(a - b))) if a.size else 0.0
    assert err < tol, f"{what}: max difference {err:.2e} (tolerance {tol:g})"


# ---------------------------------------------------------------- BPE reference
def bpe_reference(chunks, max_merges=400, min_count=2):
    words = Counter(chunks)
    order = list(dict.fromkeys(chunks))
    base = sorted(set("".join(chunks)))
    vocab, ids = list(base), {c: i for i, c in enumerate(base)}
    seg = {w: [ids[c] for c in w] for w in order}
    merges, tokens = [], [sum(len(seg[w]) * words[w] for w in order)]
    while len(merges) < max_merges:
        pc = defaultdict(int)
        for w in order:
            q = seg[w]
            for t in range(len(q) - 1):
                pc[(q[t], q[t + 1])] += words[w]
        if not pc:
            break
        (a, b), n = min(pc.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
        if n < min_count:
            break
        s = vocab[a] + vocab[b]
        if s not in ids:
            ids[s] = len(vocab); vocab.append(s)
        new = ids[s]
        for w in order:
            q, out, t = seg[w], [], 0
            while t < len(q):
                if t + 1 < len(q) and q[t] == a and q[t + 1] == b:
                    out.append(new); t += 2
                else:
                    out.append(q[t]); t += 1
            seg[w] = out
        merges.append((a, b, new, n))
        tokens.append(sum(len(seg[w]) * words[w] for w in order))
    return merges, vocab, tokens, base


def encode_reference(chunks, base, merges):
    ids = {c: i for i, c in enumerate(base)}
    seqs = [[ids.get(c, -(ord(c) + 1)) for c in ch] for ch in chunks]
    for a, b, new, _ in merges:
        for k, q in enumerate(seqs):
            out, t = [], 0
            while t < len(q):
                if t + 1 < len(q) and q[t] == a and q[t + 1] == b:
                    out.append(new); t += 2
                else:
                    out.append(q[t]); t += 1
            seqs[k] = out
    return seqs


def test_bpe_merges_match_reference(js):
    texts = ["A.CORPORA[0].text", "A.CORPORA[1].text", "A.CORPORA[2].text", "A.CORPORA[3].text",
             "'aaaa aaaa abab abab abab baba aaa ab ab'", "'low lower lowest newer newest wider low low'"]
    for t in texts:
        r = js(f"""const b = A.trainBPE({t}, {{maxMerges: 300}});
out = {{chunks: b.chunks, merges: b.merges.map(m => [m.a, m.b, m.id, m.n]), vocab: b.vocab, tokens: b.tokensAt, vsize: b.vsize, base: b.base}};""")
        merges, vocab, tokens, base = bpe_reference(r["chunks"], 300)
        assert r["base"] == base, f"{t}: base characters differ"
        assert [tuple(m) for m in r["merges"]] == merges, f"{t}: merges differ at #{next((i for i, (x, y) in enumerate(zip(r['merges'], merges)) if tuple(x) != y), min(len(merges), len(r['merges'])))}"
        assert r["vocab"] == vocab, f"{t}: vocabulary differs"
        assert r["tokens"] == tokens, f"{t}: token counts per step differ"
        assert r["vsize"][-1] == len(vocab), f"{t}: vocabulary size {r['vsize'][-1]} vs {len(vocab)}"
        assert sum(len(c) for c in r["chunks"]) == r["tokens"][0], f"{t}: 0 merges should be one token per character"


def test_bpe_overlap_and_ties(js):
    # "aaaa" ×2 and "aaa": the pair (a, a) is counted at every position (3+3+2 = 8), merged without overlap
    r = js("""const b = A.trainBPE('aaaa aaaa aaa', {maxMerges: 3});
out = {m: b.merges.map(m => [b.vocab[m.a], b.vocab[m.b], m.n, m.hits]), segs: b.words.map((w, i) => b.segAt(i, 1).map(b.tok))};""")
    assert r["m"][0][:3] == ["a", "a", 8], r["m"]
    assert r["segs"] == [["aa", "aa"], [" ", "aa", "aa"], [" ", "aa", "a"]], r["segs"]
    assert r["m"][0][3] == 2 * 2 + 1, f"merged occurrences {r['m'][0][3]}"
    # a tie: (space, b), (a, b) and (b, a) all occur 2 times; (space, b) has the smallest left id (0) and wins
    r = js("out = A.trainBPE('ab ba ab ba', {maxMerges: 1}).merges.map(m => [m.a, m.b, m.n]);")
    ref = bpe_reference(["ab", " ba", " ab", " ba"], 1)[0][0]
    assert (r[0][0], r[0][1], r[0][2]) == (ref[0], ref[1], ref[3]), f"tie broken differently: {r} vs {ref}"


def test_encode_matches_reference_and_training(js):
    r = js("""const b = A.trainBPE(A.CORPORA[0].text);
const s = 'The White Rabbit was very late, and Alice ran after it quickly: zebra 42!';
const e = A.encode(b, s, 120, true), e2 = A.encode(b, A.CORPORA[0].text, 77);
const t77 = b.tokenize(77);
out = {chunks: e.chunks, seqs: e.seqs, base: b.base, merges: b.merges.slice(0, 120).map(m => [m.a, m.b, m.id, m.n]), unknown: e.unknown,
  trace: e.trace.map(x => x.m), same77: JSON.stringify(e2.ids) === JSON.stringify(t77.ids), last: e.trace.length ? e.trace[e.trace.length - 1].seqs : null};""")
    ref = encode_reference(r["chunks"], r["base"], [tuple(m) for m in r["merges"]])
    assert r["seqs"] == ref, "encoding a new sentence differs from the reference"
    assert r["same77"], "encoding the training text with the first 77 merges should equal the training state after 77 merges"
    assert r["unknown"] >= 1, "z (absent from the text) should be an unknown character"
    assert r["last"] == r["seqs"], "the last step of the trace should be the final encoding"
    assert r["trace"] == sorted(r["trace"]) and len(set(r["trace"])) == len(r["trace"]), "the trace should list merges in the order learned"


# ---------------------------------------------------------------- n-gram references
def counts_reference(seq, n, end):
    C = [None]
    for o in range(1, n + 1):
        d = defaultdict(Counter)
        for i in range(o - 1, end):
            d[tuple(seq[i - o + 1:i])][seq[i]] += 1
        C.append(d)
    return C


def p_addk(C, n, V, hist, w, k):
    h = tuple(hist[max(0, len(hist) - (n - 1)):])
    o = min(n, len(h) + 1)
    h = h[len(h) - (o - 1):] if o > 1 else ()
    e = C[o].get(h, Counter())
    return (e[w] + k) / (sum(e.values()) + k * V)


def p_abs(C, n, V, hist, w, d):
    h = tuple(hist[max(0, len(hist) - (n - 1)):])
    top = min(n, len(h) + 1)
    p = 1.0 / V
    for o in range(1, top + 1):
        hh = h[len(h) - (o - 1):] if o > 1 else ()
        e = C[o].get(hh)
        if not e:
            continue
        tot = sum(e.values())
        p = max(e[w] - d, 0) / tot + d * len(e) / tot * p
    return p


LM_SETUP = """const b = A.trainBPE(A.CORPORA[{c}].text); const cs = A.corpusSeq(b, {j});
const lm = A.ngram(cs.seq, {n}, cs.V, cs.split);"""


def test_ngram_sums_to_one_and_matches_formula(js):
    for c, j, n in [(0, 0, 1), (0, 0, 3), (1, 40, 2), (2, 0, 4), (3, 120, 3)]:
        for sm, label in [("{type: 'addk', k: 0.1}", "add-k"), ("{type: 'addk', k: 1}", "add-one"), ("{type: 'abs', d: 0.75}", "abs"), ("{type: 'abs', d: 0.3}", "abs")]:
            r = js(LM_SETUP.format(c=c, j=j, n=n) + f"""
const sm = {sm}, r = M.rng(5), H = [[], cs.seq.slice(10, 13), cs.seq.slice(cs.split - 3, cs.split), [0, 0, 0], [cs.V - 1, 1, cs.V - 1]];
for (let t = 0; t < 6; t++) {{ const i = 3 + Math.floor(r() * (cs.seq.length - 3)); H.push(cs.seq.slice(i - 3, i)); }}
out = {{seq: cs.seq, split: cs.split, V: cs.V, H, D: H.map(h => A.dist(lm, h, sm)), P: H.map(h => [0, 1, 2, cs.seq[cs.split]].map(w => A.prob(lm, h, w, sm)))}};""")
            seq, V = r["seq"], r["V"]
            C = counts_reference(seq, n, r["split"])
            for h, D, P in zip(r["H"], r["D"], r["P"]):
                assert abs(sum(D) - 1) < 1e-10, f"{label} n={n}: distribution after {h} sums to {sum(D)}"
                ref = [p_addk(C, n, V, h, w, 0.1 if "0.1" in sm else 1) if "addk" in sm else p_abs(C, n, V, h, w, 0.75 if "0.75" in sm else 0.3) for w in range(V)]
                close(D, ref, 1e-12, f"{label} n={n} context {h}")
                close(P, [ref[w] for w in [0, 1, 2, seq[r["split"]]]], 1e-12, f"{label} n={n} prob()")


def test_explain_prob_numbers(js):
    # the numbers the Inspector prints: (c(h,w) + k) / (c(h) + kV), and each level of the discounted model
    r = js(LM_SETUP.format(c=0, j=0, n=3) + """
const h = cs.seq.slice(100, 102), w = cs.seq[102];
out = {h, w, V: cs.V, a: A.explainProb(lm, h, w, {type: 'addk', k: 0.5}), b: A.explainProb(lm, h, w, {type: 'abs', d: 0.6}), seq: cs.seq, split: cs.split};""")
    C = counts_reference(r["seq"], 3, r["split"])
    e = C[3][tuple(r["h"])]
    a = r["a"]
    assert a["c"] == e[r["w"]] and a["tot"] == sum(e.values()), f"counts {a['c']}/{a['tot']} vs {e[r['w']]}/{sum(e.values())}"
    assert abs(a["p"] - (a["c"] + 0.5) / (a["tot"] + 0.5 * r["V"])) < 1e-15
    b = r["b"]
    for L in b["levels"]:
        if L["tot"]:
            assert abs(L["p"] - (max(L["c"] - 0.6, 0) / L["tot"] + 0.6 * L["types"] / L["tot"] * L["lower"])) < 1e-15, L
    assert abs(b["p"] - p_abs(C, 3, r["V"], r["h"], r["w"], 0.6)) < 1e-14


def test_perplexity(js):
    for c, j, n, sm in [(0, 0, 3, "{type: 'addk', k: 0.1}"), (2, 60, 2, "{type: 'abs', d: 0.75}"), (3, 0, 4, "{type: 'abs', d: 0.9}")]:
        r = js(LM_SETUP.format(c=c, j=j, n=n) + f"""
const sm = {sm}, held = A.perplexity(lm, cs.seq, cs.split, cs.seq.length, sm), train = A.perplexity(lm, cs.seq, 0, cs.split, sm);
out = {{seq: cs.seq, split: cs.split, V: cs.V, held: held.pp, train: train.pp, bits: held.bits, N: held.N}};""")
        seq, s, V = r["seq"], r["split"], r["V"]
        C = counts_reference(seq, n, s)
        f = (lambda h, w: p_addk(C, n, V, h, w, 0.1)) if "addk" in sm else (lambda h, w: p_abs(C, n, V, h, w, 0.75 if "0.75" in sm else 0.9))
        lp = np.array([math.log2(f(seq[max(0, i - n + 1):i], seq[i])) for i in range(s, len(seq))])
        assert abs(r["held"] - 2 ** (-lp.mean())) < 1e-9 * r["held"], f"held-out perplexity {r['held']} vs {2 ** (-lp.mean())}"
        assert abs(r["bits"] + lp.sum()) < 1e-8 and r["N"] == len(lp)
        lpt = np.array([math.log2(f(seq[max(0, i - n + 1):i], seq[i])) for i in range(0, s)])
        assert abs(r["train"] - 2 ** (-lpt.mean())) < 1e-9 * r["train"], "training perplexity"
    # a uniform model has perplexity V
    r = js("const lm = A.ngram([0, 1, 2, 3], 1, 4); out = A.perplexity(lm, [0, 1, 2, 3, 2, 1], 0, 6, {type: 'addk', k: 1}).pp;")
    assert abs(r - 4) < 1e-12, r


# ---------------------------------------------------------------- decoding references
def transform_reference(p, T=1.0, topk=0, topp=1.0, minp=0.0, rep=1.0, seen=()):
    z = np.log(np.asarray(p, float))
    zp = z.copy()
    for i in set(seen):
        zp[i] = zp[i] * rep if zp[i] < 0 else zp[i] / rep
    soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    pen, temp = soft(zp), soft(zp / T)
    order = np.argsort(-temp, kind="stable")
    keep = np.ones(len(p), bool)
    if 0 < topk < len(p):
        keep[order[topk:]] = False
    if topp < 1:
        r = np.where(keep, temp, 0); r = r / r.sum()
        ok = order[keep[order]]
        cum = np.cumsum(r[ok])
        reach = cum >= topp - 1e-12   # the same small tolerance as the JavaScript
        cut = int(np.argmax(reach)) if np.any(reach) else len(ok) - 1
        keep[ok[cut + 1:]] = False
    if minp > 0:
        r = np.where(keep, temp, 0); r = r / r.sum()
        keep &= r >= minp * r.max()
    q = np.where(keep, temp, 0); q = q / q.sum()
    return pen, temp, keep, q, order


def test_transforms_against_numpy(js):
    rng = np.random.default_rng(3)
    cases = [dict(T=1), dict(T=0.5), dict(T=2.5), dict(topk=5), dict(topp=0.9), dict(topp=0.5, T=0.7), dict(minp=0.1),
             dict(T=1.3, topk=8, topp=0.8, minp=0.05), dict(rep=1.5, seen=[0, 3, 3, 7]), dict(rep=2.0, seen=[1, 2], T=0.8, topp=0.95)]
    for trial in range(3):
        p = rng.dirichlet(np.full(20, 0.4))
        if trial == 2:
            p = np.array([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])   # ties: lower ids rank first
        for o in cases:
            opts = "{" + ", ".join(f"{k}: {list(v) if isinstance(v, list) else v}" for k, v in o.items()) + "}"
            r = js(f"const t = A.transform({list(map(float, p))}, {opts}); out = {{pen: t.pen, temp: t.temp, keep: t.keep, q: t.q, order: t.order}};")
            pen, temp, keep, q, order = transform_reference(p, **o)
            close(r["pen"], pen, 1e-12, f"penalty {o}")
            close(r["temp"], temp, 1e-12, f"temperature {o}")
            assert r["keep"] == keep.tolist(), f"kept tokens differ for {o}: {r['keep']} vs {keep.tolist()}"
            close(r["q"], q, 1e-12, f"renormalized {o}")
            assert r["order"] == order.tolist(), f"ranking differs for {o}"


def test_sampling_is_inverse_cdf(js):
    r = js("""const b = A.trainBPE(A.CORPORA[1].text), cs = A.corpusSeq(b, 0), lm = A.ngram(cs.seq, 3, cs.V, cs.split);
const sm = {type: 'addk', k: 0.2}, U = A.uniforms(11, 40), prompt = cs.seq.slice(0, 5);
const o1 = {method: 'sample', T: 0.9, topk: 0, topp: 0.9, minp: 0, rep: 1.3}, o2 = {method: 'sample', T: 1.6, topk: 6, topp: 1, minp: 0.05, rep: 1};
const g1 = A.generate(lm, sm, prompt, o1, U, 40), g2 = A.generate(lm, sm, prompt, o2, U, 40), gg = A.generate(lm, sm, prompt, {method: 'greedy', rep: 1}, U, 40);
const pack = g => g.steps.map(s => ({p: s.p, u: s.u, pick: s.pick, q: s.q}));
out = {U, prompt, a: pack(g1), b: pack(g2), g: gg.steps.map(s => [s.p, s.pick]), ids1: g1.ids};""")
    U = r["U"]
    for steps, o in [(r["a"], dict(T=0.9, topp=0.9, rep=1.3)), (r["b"], dict(T=1.6, topk=6, minp=0.05))]:
        hist = list(r["prompt"])
        for t, s in enumerate(steps):
            assert s["u"] == U[t], "every setting must use the same uniform at the same step"
            _, _, _, q, _ = transform_reference(s["p"], seen=hist if o.get("rep", 1) != 1 else (), **o)
            order = np.argsort(-q, kind="stable")
            cum = np.cumsum(q[order])
            pick = int(order[min(int(np.searchsorted(cum, U[t], side="right")), len(order) - 1)])
            assert s["pick"] == pick, f"step {t}: picked {s['pick']}, inverse CDF gives {pick}"
            assert abs(s["q"] - q[pick]) < 1e-12
            hist.append(pick)
    for p, pick in r["g"]:
        assert pick == int(np.argmax(p)), "greedy should pick the most likely token (no penalty)"


def test_beam_search(js):
    # a tiny vocabulary: three characters, a trigram model; brute force over all 3^4 continuations
    r = js("""const seq = [0,1,2,0,1,1,2,0,2,1,0,0,1,2,2,1,0,1,2,0,1,0,2,2,0,1,1,0];
const lm = A.ngram(seq, 3, 3), sm = {type: 'addk', k: 0.5}, prompt = [0, 1];
const full = A.beam(lm, sm, prompt, 27, 4), b1 = A.beam(lm, sm, prompt, 1, 4), b2 = A.beam(lm, sm, prompt, 2, 4);
const g = A.generate(lm, sm, prompt, {method: 'greedy', rep: 1}, [], 4);
const P = {}; const all = []; for (let i = 0; i < 81; i++) { const s = [Math.floor(i / 27) % 3, Math.floor(i / 9) % 3, Math.floor(i / 3) % 3, i % 3]; all.push(s); }
out = {full: [full.ids, full.score], b1: b1.ids, b2: [b2.ids, b2.score, b2.levels.map(l => l.kept.map(c => [c.parent, c.tok, c.score]))], greedy: g.ids,
  logp: all.map(s => { let h = prompt.slice(), lp = 0; for (const w of s) { lp += Math.log(A.prob(lm, h, w, sm)); h.push(w); } return [s, lp]; })};""")
    best = max(r["logp"], key=lambda x: x[1])
    assert r["full"][0] == best[0] and abs(r["full"][1] - best[1]) < 1e-12, f"wide beam {r['full']} vs brute force {best}"
    assert r["b1"] == r["greedy"], f"beam width 1 {r['b1']} should equal greedy {r['greedy']}"
    lp = {tuple(s): v for s, v in r["logp"]}
    # a Python beam of width 2 with the same tie rule, scored from the brute-force table of prefixes
    seq = [0,1,2,0,1,1,2,0,2,1,0,0,1,2,2,1,0,1,2,0,1,0,2,2,0,1,1,0]
    C = counts_reference(seq, 3, len(seq))
    beams = [((), 0.0)]
    for t in range(4):
        cand = [(sc + math.log(p_addk(C, 3, 3, [0, 1] + list(ids), w, 0.5)), bi, w) for bi, (ids, sc) in enumerate(beams) for w in range(3)]
        cand.sort(key=lambda c: (-c[0], c[1], c[2]))
        kept = cand[:2]
        assert [[c[1], c[2]] for c in kept] == [x[:2] for x in r["b2"][2][t]], f"beam level {t} differs"
        close([c[0] for c in kept], [x[2] for x in r["b2"][2][t]], 1e-12, f"beam scores level {t}")
        beams = [(beams[c[1]][0] + (c[2],), c[0]) for c in kept]
    assert list(beams[0][0]) == r["b2"][0] and abs(lp[beams[0][0]] - r["b2"][1]) < 1e-12


# ---------------------------------------------------------------- the decoding step in the explain modes
def stages_reference(p, T=1.0, topk=0, topp=1.0, minp=0.0, rep=1.0, seen=()):
    """Every stage of one decoding step on its own: the kept set after each filter and its renormalized shares."""
    z = np.log(np.asarray(p, float))
    zp = z.copy()
    for i in set(seen):
        zp[i] = zp[i] * rep if zp[i] < 0 else zp[i] / rep
    soft = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
    pen, temp = soft(zp), soft(zp / T)
    order = np.argsort(-temp, kind="stable")
    V = len(p)
    kk = np.ones(V, bool)
    if 0 < topk < V:
        kk[order[topk:]] = False
    rk = np.where(kk, temp, 0) / np.where(kk, temp, 0).sum()
    kp = kk.copy()
    if topp < 1:
        cum, done = 0.0, False
        for i in order:
            if not kk[i]:
                continue
            if done:
                kp[i] = False; continue
            cum += rk[i]
            done = cum >= topp - 1e-12
    rp = np.where(kp, temp, 0) / np.where(kp, temp, 0).sum()
    km = kp & (rp >= minp * rp.max()) if minp > 0 else kp.copy()
    q = np.where(km, temp, 0) / np.where(km, temp, 0).sum()
    return dict(p=np.asarray(p, float), pen=pen, temp=temp, rk=rk, rp=rp, q=q, kk=kk, kp=kp, km=km, order=order, zp=zp, z=z)


def test_pipeline_numbers_add_up(js):
    # the table, the bar and the box labels of the Detective / Storyteller / Guess first modes
    r = js("""const b = A.trainBPE(A.CORPORA[0].text), cs = A.corpusSeq(b, 0), lm = A.ngram(cs.seq, 3, cs.V, cs.split);
const sm = {type: 'abs', d: 0.75}, U = A.uniforms(5, 25), prompt = cs.seq.slice(0, 6);
const sets = [{method: 'sample', T: 0.8, topk: 0, topp: 0.9, minp: 0, rep: 1}, {method: 'sample', T: 1.7, topk: 12, topp: 0.8, minp: 0.05, rep: 1.4},
  {method: 'sample', T: 0.4, topk: 3, topp: 1, minp: 0, rep: 1}, {method: 'greedy', rep: 1.6}, {method: 'greedy', rep: 1}];
out = sets.map(o => { const g = A.generate(lm, sm, prompt, o, U, 25);
  return {o, steps: g.steps.filter((s, t) => t % 4 === 0).map(s => ({p: s.p, u: s.u, pick: s.pick, seen: prompt.concat(g.ids.slice(0, s.t)), pl: A.pipeline(s, 8), opts: A.guessOptions(s, 5)}))}; });""")
    for case in r:
        o = case["o"]
        greedy = o["method"] == "greedy"
        kw = dict(rep=o["rep"]) if greedy else dict(T=o["T"], topk=o["topk"], topp=o["topp"], minp=o["minp"], rep=o["rep"])
        for s in case["steps"]:
            ref = stages_reference(s["p"], seen=s["seen"] if o["rep"] != 1 else (), **kw)
            pl, V, order = s["pl"], len(s["p"]), ref["order"]
            what = f"{o} step"
            # the rows: the top 8 by rank, the pick replacing the last one when it ranks lower
            ids = list(order[:8])
            if s["pick"] not in ids:
                ids = ids[:7] + [s["pick"]]
            assert [row["i"] for row in pl["rows"]] == [int(i) for i in ids], f"{what}: table rows differ"
            for c in ["p", "pen", "temp", "rk", "rp", "q"]:
                close([row[c] for row in pl["rows"]], ref[c][ids], 1e-12, f"{what}: column {c}")
                rest = ref[c][[i for i in range(V) if i not in set(ids)]].sum()
                close(pl["rest"][c], rest, 1e-12, f"{what}: other tokens, column {c}")
                # the shown rows and the "other tokens" row add up to the column total, and every column totals 1
                close(sum(row[c] for row in pl["rows"]) + pl["rest"][c], 1.0, 1e-9, f"{what}: column {c} adds up")
                close(pl["total"][c], 1.0, 1e-9, f"{what}: column {c} total")
            assert pl["rest"]["n"] == V - len(ids)
            # each filter's survivors carry all of its renormalized share
            close(ref["rk"][ref["kk"]].sum(), 1.0, 1e-12, "top-k shares"); close(ref["q"][ref["km"]].sum(), 1.0, 1e-12, "kept q")
            if not greedy:
                assert pl["nK"] == int(ref["kk"].sum()) and pl["nP"] == int(ref["kp"].sum()) and pl["nKeep"] == int(ref["km"].sum()), f"{what}: kept counts"
                assert pl["rest"]["kept"] == int(sum(ref["km"][i] for i in range(V) if i not in set(ids))), f"{what}: kept among the other tokens"
                close(pl["toppCum"], ref["rk"][ref["kp"]].sum(), 1e-12, f"{what}: share top-p kept")
                if o["topp"] < 1:
                    assert pl["toppCum"] >= o["topp"] - 1e-12
                close(pl["minpCut"], o["minp"] * ref["rp"].max(), 1e-12, f"{what}: min-p cut")
                close(pl["keptTemp"], ref["temp"][ref["km"]].sum(), 1e-12, f"{what}: renormalization divisor")
                close(ref["temp"][s["pick"]] / pl["keptTemp"], ref["q"][s["pick"]], 1e-12, f"{what}: q = share / divisor")
                kept = [int(i) for i in order if ref["km"][i]]
                vals = ref["q"]
            else:
                assert s["pick"] == int(np.argmax(ref["pen"])), f"{what}: greedy takes the tallest after the penalty"
                kept, vals = [int(i) for i in order], ref["pen"]
            # the bar: the segments [lo, hi) laid end to end in rank order, widths = the shares, ending at 1
            cum = np.cumsum(vals[kept])
            assert [b["i"] for b in pl["bar"]] == kept, f"{what}: bar order"
            close([b["hi"] for b in pl["bar"]], cum, 1e-12, f"{what}: bar ends")
            close([b["hi"] - b["lo"] for b in pl["bar"]], vals[kept], 1e-12, f"{what}: bar widths")
            close(pl["bar"][-1]["hi"], 1.0, 1e-9, f"{what}: bar adds up to 1")
            lo, hi = pl["pickSeg"]
            close(hi - lo, vals[s["pick"]], 1e-12, f"{what}: picked segment width")
            if not greedy:
                assert lo <= s["u"] < hi, f"{what}: u = {s['u']} not in the picked segment [{lo}, {hi})"
            assert pl["seen"] == int(np.sum(ref["zp"] != ref["z"])), f"{what}: tokens hit by the penalty"
            # the guessing game: five choices holding the answer, in id order whatever the answer is
            opts = list(order[:5])
            if s["pick"] not in opts:
                opts = opts[:4] + [s["pick"]]
            assert s["opts"] == sorted(int(i) for i in opts), f"{what}: guess options {s['opts']}"
            assert s["pick"] in s["opts"] and s["opts"] == sorted(s["opts"])


def test_heldout_does_not_shape_the_tokenizer(js):
    # the model's tokenizer is fitted on the training chunks only (Codex review, Dec 2026): changing the held-out
    # text must leave its alphabet, merges and training ids alone, unseen characters become the unknown id V - 1,
    # and the held-out perplexity stays finite
    r = js("""const t = A.CORPORA[2].text, b1 = A.trainBPE(t), cs1 = A.corpusSeq(b1, 80);
const tail = ' zzqx zzqx zzqx 7 zebra quizzically jazz fuzz', b2 = A.trainBPE(t + tail), cs2 = A.corpusSeq(b2, 80);
const pack = cs => ({base: cs.tk.base, merges: cs.tk.merges.map(m => [m.a, m.b, m.id]), J: cs.J, V: cs.V, unk: cs.unk, nUnk: cs.nUnk, split: cs.split, seq: cs.seq,
  text: cs.seq.slice(cs.split).map(cs.tok).join(''), held: b1.chunks.slice(cs.cutChunk).join('')});
const out1 = pack(cs1), out2 = pack(cs2), lm = A.ngram(cs2.seq, 3, cs2.V, cs2.split);
const pp = [{type: 'addk', k: 0.1}, {type: 'abs', d: 0.75}].map(sm => A.perplexity(lm, cs2.seq, cs2.split, cs2.seq.length, sm).pp);
out = {a: out1, b: out2, pp, cut2: cs2.cutChunk, n1: b1.nChunks, held2: b2.chunks.slice(cs2.cutChunk).join('')};""")
    a, b = r["a"], r["b"]
    assert a["unk"] == a["V"] - 1 and b["unk"] == b["V"] - 1, "the unknown symbol is the last id of the vocabulary"
    if a["text"].count("�") == 0:
        assert a["text"] == a["held"], "joined held-out tokens give back the held-out text"
    assert all(math.isfinite(p) and p > 0 for p in r["pp"]), f"held-out perplexity must be finite: {r['pp']}"
    # same training chunks, different held-out text: the model's tokenizer and training ids must not change
    js_cut_same = js("""const t = A.CORPORA[2].text, b = A.trainBPE(t), nc = b.nChunks, cut = Math.floor(nc * 0.85);
const tr = b.chunks.slice(0, cut).join(''), h1 = b.chunks.slice(cut).join(''), h2 = ' zzqx 7 jazz' + h1.slice(12);
const f = h => { const bb = A.trainBPE(tr + h, {normalized: true}); const k = bb.nChunks; return {cs: A.corpusSeq(bb, 60, cut / k), bb}; };
const x = f(h1), y = f(h2);
const pk = o => ({cut: o.cs.cutChunk, base: o.cs.tk.base, merges: o.cs.tk.merges.map(m => [m.a, m.b, m.id]), train: o.cs.seq.slice(0, o.cs.split), nUnk: o.cs.nUnk, held: o.cs.seq.slice(o.cs.split)});
out = {x: pk(x), y: pk(y), cut, wholeHasZ: y.bb.base.includes('z'), trainHasZ: tr.includes('z')};""")
    x, y = js_cut_same["x"], js_cut_same["y"]
    assert x["cut"] == y["cut"] == js_cut_same["cut"], (x["cut"], y["cut"], js_cut_same["cut"])
    assert x["base"] == y["base"] and x["merges"] == y["merges"] and x["train"] == y["train"], "the held-out text changed the model's tokenizer"
    if not js_cut_same["trainHasZ"]:
        assert js_cut_same["wholeHasZ"] and y["nUnk"] > 0, "a character only in the held-out text is unknown to the model"
