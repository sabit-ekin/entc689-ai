"""Train the small GPT for the "Inside a GPT" playground and write site/js/play/gpt-weights.js.

    uv run --with torch --with numpy python tools/play_train/train_gpt.py            # corpus, tokenizer, train, export
    uv run --with torch --with numpy python tools/play_train/train_gpt.py --corpus   # only build and describe the corpus
    uv run --with torch --with numpy python tools/play_train/train_gpt.py --export-only  # re-export the saved checkpoint

The corpus is the plain prose of this course's own section files (site/lectures/ch*/*.html): every <script>
block (lecture metadata, Python, tests, solutions, answer keys), speaker notes, figure captions and credits,
SVG drawings, display equations and TeX are removed first. Nothing private (slides/, syllabus/) is read.

Everything is deterministic except PyTorch's floating point on different machines; the tests in
tools/play_tests/test_gpt.py check the shipped weights file, never a retrained model.
See tools/play_train/README.md.
"""
import argparse, base64, glob, json, math, os, re, time
from html.parser import HTMLParser

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_JS = os.path.join(ROOT, "site", "js", "play", "gpt-weights.js")
# the float32 checkpoint stays outside the repository (only the int8 weights file is published)
CKPT = os.environ.get("GPT_CKPT", os.path.join(os.path.expanduser("~"), ".cache", "entc689-ai", "gpt-ckpt.pt"))

# ----------------------------------------------------------------------------- configuration
CFG = dict(
    vocab=768,        # BPE vocabulary: 1 unknown token + the base alphabet + merges
    ctx=64,           # context length in tokens
    d=128,            # model width
    layers=4,
    heads=4,
    mlp=4,            # MLP hidden width = mlp * d
    dropout=0.15,
    seed=1234,
    batch=48,
    lr=2e-3,
    min_lr=1e-4,
    warmup=300,
    weight_decay=0.1,
    max_minutes=16.0,
    max_steps=40000,
    eval_every=500,
    val_frac=0.05,
)

# ----------------------------------------------------------------------------- corpus
SKIP_TAGS = {"script", "style", "svg", "figcaption", "pre", "math", "button", "select", "textarea", "canvas", "iframe"}
SKIP_CLASSES = {"speaker", "credit", "eq", "cell", "secmap", "key", "starter", "tests", "solution", "tbl"}
VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
BLOCK = {"p", "div", "section", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "td", "th", "table",
         "figure", "aside", "blockquote", "dd", "dt", "br"}


class Prose(HTMLParser):
    """Collects the text of a lecture fragment, skipping whole subtrees (scripts, SVG, speaker notes, ...)."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack, self.skip, self.out = [], 0, []

    def handle_starttag(self, tag, attrs):
        if tag in VOID:
            if tag == "br" and not self.skip:
                self.out.append(" ")
            return
        a = dict(attrs)
        cls = set((a.get("class") or "").split())
        skipping = tag in SKIP_TAGS or bool(cls & SKIP_CLASSES)
        self.stack.append((tag, skipping))
        if skipping:
            self.skip += 1
        if tag in BLOCK and not self.skip:
            self.out.append("\n")

    def handle_startendtag(self, tag, attrs):
        pass

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        # pop up to the matching tag (tolerates the odd unclosed element)
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tag:
                for _, s in self.stack[i:]:
                    if s:
                        self.skip -= 1
                del self.stack[i:]
                break
        if tag in BLOCK and not self.skip:
            self.out.append("\n")
        elif tag in ("b", "strong") and not self.skip:
            self.out.append("\x01")   # a bold card title glued to its text gets ": " (see build_corpus)

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


TEX = [re.compile(r"\$\$.*?\$\$", re.S), re.compile(r"\\\(.*?\\\)", re.S), re.compile(r"\\\[.*?\\\]", re.S)]

# The same table is in gpt-algo.js (normalize): typographic characters become plain ASCII before tokenizing.
REPLACE = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u2009": " ", "\u202f": " ", "\u200b": "", "\u00d7": "x", "\u2192": "->",
    "\u00b7": ".", "\u2022": ".", "\u2264": "<=", "\u2265": ">=", "\u2248": "~", "\u00e9": "e", "\u00e8": "e",
    "\u00f6": "o", "\u00fc": "u", "\u00e4": "a", "\u00ed": "i", "\u00e1": "a", "\u00f3": "o",
}


def normalize(s):
    """Typographic characters to ASCII, then every run of whitespace to one space (same rule as gpt-algo.js)."""
    s = "".join(REPLACE.get(c, c) for c in s)
    return re.sub(r"[ \t\r\n\f\v]+", " ", s)


def build_corpus():
    files = sorted(glob.glob(os.path.join(ROOT, "site", "lectures", "ch*", "*.html")))
    docs = []
    for f in files:
        raw = open(f, encoding="utf-8").read()
        raw = re.sub(r"<!--.*?-->", " ", raw, flags=re.S)
        p = Prose()
        p.feed(raw)
        p.close()
        text = "".join(p.out)
        text = re.sub(r"\x01(?=[A-Za-z0-9(])", ": ", text).replace("\x01", "")
        for rx in TEX:
            text = rx.sub(" ", text)
        paras = [normalize(t).strip() for t in text.split("\n")]
        # removed math leaves gaps: "is ." -> "is.", "( )" -> ""
        paras = [re.sub(r" +([.,;:!?)])", r"\1", re.sub(r"\(\s*[,;]?\s*\)", "", t)) for t in paras]
        paras = [t for t in paras if len(t) >= 40 or (len(t) >= 12 and t[-1] in ".?!:")]   # drop labels and stray words
        docs.append(" ".join(paras))
    return files, docs


# ----------------------------------------------------------------------------- byte-pair encoding (BPE)
# Base alphabet: printable ASCII (space to ~). Any other character after normalize() becomes the unknown token 0.
# Pre-tokenization splits text into chunks; merges never cross a chunk boundary:
#   - a run of letters (A-Z, a-z), with at most one leading space
#   - a single digit, with at most one leading space
#   - a single other character (punctuation, unknown), with at most one leading space
#   - spaces that are not the single space before a chunk stay as one chunk of spaces
# Merges are learned by count over the training text; a tie goes to the pair whose (left id, right id) is smallest.
BASE = [chr(c) for c in range(32, 127)]
UNK = 0


def char_id(c):
    o = ord(c)
    return o - 31 if 32 <= o <= 126 else UNK


def cclass(c):
    if c == " ":
        return "S"
    if ("a" <= c <= "z") or ("A" <= c <= "Z"):
        return "L"
    if "0" <= c <= "9":
        return "D"
    return "O"


def chunks(s):
    out, i, n = [], 0, len(s)
    while i < n:
        c = s[i]
        if c == " ":
            j = i
            while j < n and s[j] == " ":
                j += 1
            if j < n:            # spaces followed by a word: the last space belongs to the next chunk
                if j - 1 > i:
                    out.append(s[i:j - 1])
                i = j - 1
                start = i
                i += 1
            else:
                out.append(s[i:j])
                i = j
                continue
        else:
            start = i
        k = cclass(s[i])
        if k == "L":
            while i < n and cclass(s[i]) == "L":
                i += 1
        else:
            i += 1
        out.append(s[start:i])
    return out


def learn_bpe(text, vocab):
    from collections import Counter
    words = Counter(chunks(text))
    seqs = [[char_id(c) for c in w] for w in words]
    freqs = [words[w] for w in words]
    merges = []
    nxt = 1 + len(BASE)
    while nxt < vocab:
        pairs = Counter()
        for s, f in zip(seqs, freqs):
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
        merges.append(best)
        for idx, s in enumerate(seqs):
            if len(s) < 2:
                continue
            out, i = [], 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == best[0] and s[i + 1] == best[1]:
                    out.append(nxt)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            seqs[idx] = out
        nxt += 1
    return merges


class BPE:
    def __init__(self, merges):
        self.merges = [tuple(m) for m in merges]
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.strs = ["\ufffd"] + BASE[:]
        for a, b in self.merges:
            self.strs.append(self.strs[a] + self.strs[b])
        self.cache = {}

    def encode_chunk(self, w):
        if w in self.cache:
            return self.cache[w]
        s = [char_id(c) for c in w]
        while len(s) > 1:
            best, bi = None, -1
            for i in range(len(s) - 1):
                r = self.rank.get((s[i], s[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if best is None:
                break
            new = 1 + len(BASE) + best
            a, b = self.merges[best]
            out, i = [], 0
            while i < len(s):
                if i < len(s) - 1 and s[i] == a and s[i + 1] == b:
                    out.append(new)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            s = out
        self.cache[w] = s
        return s

    def encode(self, text):
        ids = []
        for w in chunks(normalize(text)):
            ids.extend(self.encode_chunk(w))
        return ids

    def decode(self, ids):
        return "".join(self.strs[i] for i in ids)


# ----------------------------------------------------------------------------- model (PyTorch)
def build_model(V, cfg):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    d, H, T = cfg["d"], cfg["heads"], cfg["ctx"]

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1 = nn.LayerNorm(d, eps=1e-5)
            self.qkv = nn.Linear(d, 3 * d)
            self.proj = nn.Linear(d, d)
            self.ln2 = nn.LayerNorm(d, eps=1e-5)
            self.fc = nn.Linear(d, cfg["mlp"] * d)
            self.out = nn.Linear(cfg["mlp"] * d, d)
            self.drop = nn.Dropout(cfg["dropout"])
            self.register_buffer("mask", torch.tril(torch.ones(T, T, dtype=torch.bool)))

        def forward(self, x):
            B, n, _ = x.shape
            a = self.ln1(x)
            q, k, v = self.qkv(a).split(d, dim=2)
            q = q.view(B, n, H, d // H).transpose(1, 2)
            k = k.view(B, n, H, d // H).transpose(1, 2)
            v = v.view(B, n, H, d // H).transpose(1, 2)
            s = (q @ k.transpose(-1, -2)) / math.sqrt(d // H)
            s = s.masked_fill(~self.mask[:n, :n], float("-inf"))
            w = self.drop(F.softmax(s, dim=-1))
            y = (w @ v).transpose(1, 2).reshape(B, n, d)
            x = x + self.drop(self.proj(y))
            h = F.gelu(self.fc(self.ln2(x)), approximate="tanh")
            return x + self.drop(self.out(h))

    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(V, d)
            self.pos = nn.Embedding(T, d)
            self.drop = nn.Dropout(cfg["dropout"])
            self.blocks = nn.ModuleList([Block() for _ in range(cfg["layers"])])
            self.lnf = nn.LayerNorm(d, eps=1e-5)
            self.apply(self._init)
            for b in self.blocks:   # GPT-2 style: scale the residual projections down by depth
                nn.init.normal_(b.proj.weight, std=0.02 / math.sqrt(2 * cfg["layers"]))
                nn.init.normal_(b.out.weight, std=0.02 / math.sqrt(2 * cfg["layers"]))

        @staticmethod
        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

        def forward(self, idx):
            n = idx.shape[1]
            x = self.drop(self.tok(idx) + self.pos(torch.arange(n, device=idx.device)))
            for b in self.blocks:
                x = b(x)
            return self.lnf(x) @ self.tok.weight.T   # tied output head, no output bias

    return GPT()


# ----------------------------------------------------------------------------- int8 export
def q8(w):
    """Symmetric int8 per row: w[i, :] ~= q[i, :] * scale[i]. Returns (q int8, scale float32)."""
    w = np.asarray(w, np.float64)
    m = np.abs(w).max(axis=1)
    scale = np.where(m > 0, m / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w / scale.astype(np.float64)[:, None]), -127, 127).astype(np.int8)
    return q, scale


def dq8(q, scale):
    return q.astype(np.float64) * scale.astype(np.float64)[:, None]


def model_arrays(model, cfg):
    """The weights in the layout the browser uses. Matrices are stored [out, in] (y = W x + b)."""
    sd = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in model.state_dict().items()}
    d = cfg["d"]
    A = {"tok": sd["tok.weight"], "pos": sd["pos.weight"], "lnf.g": sd["lnf.weight"], "lnf.b": sd["lnf.bias"]}
    for l in range(cfg["layers"]):
        p = f"blocks.{l}."
        qkv, qb = sd[p + "qkv.weight"], sd[p + "qkv.bias"]
        A.update({
            f"L{l}.ln1.g": sd[p + "ln1.weight"], f"L{l}.ln1.b": sd[p + "ln1.bias"],
            f"L{l}.Wq": qkv[:d], f"L{l}.Wk": qkv[d:2 * d], f"L{l}.Wv": qkv[2 * d:],
            f"L{l}.bq": qb[:d], f"L{l}.bk": qb[d:2 * d], f"L{l}.bv": qb[2 * d:],
            f"L{l}.Wo": sd[p + "proj.weight"], f"L{l}.bo": sd[p + "proj.bias"],
            f"L{l}.ln2.g": sd[p + "ln2.weight"], f"L{l}.ln2.b": sd[p + "ln2.bias"],
            f"L{l}.W1": sd[p + "fc.weight"], f"L{l}.b1": sd[p + "fc.bias"],
            f"L{l}.W2": sd[p + "out.weight"], f"L{l}.b2": sd[p + "out.bias"],
        })
    return A


def quantize_into(model, cfg):
    """Replace the model's matrices by their int8 round trip (so the reported loss is the shipped model's)."""
    import torch
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                q, s = q8(p.detach().cpu().numpy())
                p.copy_(torch.tensor(dq8(q, s), dtype=p.dtype))


def export(model, cfg, bpe, info):
    A = model_arrays(model, cfg)
    names = list(A.keys())
    q_parts, f_parts, meta = [], [], []
    qoff = foff = 0
    for k in names:
        w = A[k]
        if w.ndim == 2:
            q, s = q8(w)
            meta.append({"name": k, "shape": list(w.shape), "q": qoff, "s": foff})
            q_parts.append(q.ravel())
            f_parts.append(s)
            qoff += q.size
            foff += s.size
        else:
            meta.append({"name": k, "shape": [w.size], "f": foff})
            f_parts.append(w.astype(np.float32))
            foff += w.size
    qbuf = np.concatenate(q_parts).astype(np.int8).tobytes()
    fbuf = np.concatenate(f_parts).astype("<f4").tobytes()
    obj = {
        "format": "int8 matrices with one float32 scale per row (w = q * scale); vectors float32; little-endian; base64",
        "config": {
            "vocab": int(bpe.size), "ctx": cfg["ctx"], "d": cfg["d"], "layers": cfg["layers"], "heads": cfg["heads"],
            "dHead": cfg["d"] // cfg["heads"], "hidden": cfg["mlp"] * cfg["d"],
            "norm": "pre-layer-norm blocks: x + Attn(LN1(x)), then x + MLP(LN2(x)); final LN before the output",
            "lnEps": 1e-5, "activation": "GELU, tanh approximation: 0.5 z (1 + tanh(sqrt(2/pi) (z + 0.044715 z^3)))",
            "positions": "learned position embeddings, added to the token embeddings",
            "attention": "causal mask, scores scaled by 1/sqrt(dHead), biases on Q, K, V and the output projection",
            "head": "weight tying: logits = LNf(x) . tok^T (the token embedding matrix), no output bias",
            "layout": "matrices [out, in]: y = W x + b",
        },
        "tokenizer": {
            "kind": "character-level BPE over printable ASCII",
            "unk": 0, "base": "".join(BASE), "merges": [list(m) for m in bpe.merges], "replace": REPLACE,
            "rules": "normalize (typographic characters to ASCII, whitespace runs to one space); characters outside "
                     "printable ASCII become token 0; chunks: letter runs, single digits, single other characters, "
                     "each with at most one leading space; merges never cross chunks; lowest-rank merge first, "
                     "leftmost on ties; prompts longer than the context keep their last ctx tokens",
        },
        "training": info,
        "tensors": meta,
        "q8": base64.b64encode(qbuf).decode("ascii"),
        "f32": base64.b64encode(fbuf).decode("ascii"),
    }
    js = ("/* Weights and tokenizer of the small GPT in the \"Inside a GPT\" playground (site/js/play/gpt.js).\n"
          "   Generated by tools/play_train/train_gpt.py from this course's own notes; do not edit by hand.\n"
          "   Loads in the browser as window.PG_GPT_WEIGHTS and in node with require(). */\n"
          "(function (root) {\n  var W = " + json.dumps(obj, separators=(",", ":")) + ";\n"
          "  if (typeof module === 'object' && module.exports) module.exports = W; else root.PG_GPT_WEIGHTS = W;\n"
          "})(typeof self !== 'undefined' ? self : this);\n")
    with open(OUT_JS, "w") as f:
        f.write(js)
    print(f"wrote {OUT_JS}: {len(js) / 1e6:.2f} MB")


# ----------------------------------------------------------------------------- training
def sample(model, bpe, prompt, n, temp, topk, gen, ctx):
    import torch
    ids = bpe.encode(prompt)
    for _ in range(n):
        x = torch.tensor([ids[-ctx:]])
        with torch.no_grad():
            lg = model(x)[0, -1].double() / temp
        if topk:
            v, _ = torch.topk(lg, topk)
            lg[lg < v[-1]] = -float("inf")
        p = torch.softmax(lg, -1)
        ids.append(int(torch.multinomial(p, 1, generator=gen)))
    return bpe.decode(ids)


PROMPTS = ["Gradient descent", "A neural network", "The attention", "In this section", "The learning rate",
           "A decision tree", "The loss", "Overfitting", "The transformer", "Principal component analysis"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", action="store_true")
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--minutes", type=float, default=None)
    args = ap.parse_args()
    cfg = dict(CFG)
    if args.minutes:
        cfg["max_minutes"] = args.minutes

    t0 = time.time()
    files, docs = build_corpus()
    text = " ".join(docs)
    nonascii = sum(1 for c in text if not (32 <= ord(c) <= 126))
    print(f"corpus: {len(files)} section files, {len(text):,} characters, {len(text.split()):,} words, "
          f"{nonascii:,} characters outside printable ASCII ({100 * nonascii / len(text):.2f}%)")
    if args.corpus:
        from collections import Counter
        print("most common non-ASCII:", Counter(c for c in text if not (32 <= ord(c) <= 126)).most_common(30))
        print(text[:1500])
        return

    # validation: the last 5% of each section file (cut at a space); training: the rest
    train_txt, val_txt = [], []
    for dct in docs:
        cut = int(len(dct) * (1 - cfg["val_frac"]))
        cut = dct.rfind(" ", 0, cut) if dct.rfind(" ", 0, cut) > 0 else cut
        train_txt.append(dct[:cut])
        val_txt.append(dct[cut:])
    tr_text, va_text = " ".join(train_txt), " ".join(val_txt)

    if args.export_only:   # the checkpoint's own tokenizer, even if a lecture file changed since
        import torch
        merges = [tuple(m) for m in torch.load(CKPT)["merges"]]
    else:
        merges = learn_bpe(tr_text, cfg["vocab"])
    bpe = BPE(merges)
    bpe.size = 1 + len(BASE) + len(merges)
    tr_ids = np.array(bpe.encode(tr_text), np.int64)
    va_ids = np.array(bpe.encode(va_text), np.int64)
    print(f"BPE: {bpe.size} tokens ({len(merges)} merges) in {time.time() - t0:.0f} s; "
          f"train {len(tr_ids):,} tokens ({len(tr_text) / len(tr_ids):.2f} chars/token), val {len(va_ids):,} tokens")
    print("first merges:", [bpe.strs[1 + len(BASE) + i] for i in range(30)])
    print("last merges:", [bpe.strs[1 + len(BASE) + i] for i in range(len(merges) - 20, len(merges))])

    import torch
    import torch.nn.functional as F
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    model = build_model(bpe.size, cfg)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"model: {nparam:,} parameters, config {json.dumps({k: cfg[k] for k in ('ctx', 'd', 'layers', 'heads', 'mlp')})}")

    T, B = cfg["ctx"], cfg["batch"]
    gen = torch.Generator().manual_seed(cfg["seed"])
    tr_t, va_t = torch.from_numpy(tr_ids), torch.from_numpy(va_ids)

    def batch(src):
        ix = torch.randint(0, len(src) - T - 1, (B,), generator=gen)
        x = torch.stack([src[i:i + T] for i in ix])
        y = torch.stack([src[i + 1:i + T + 1] for i in ix])
        return x, y

    @torch.no_grad()
    def evaluate(src):
        model.eval()
        losses = []
        for i in range(0, len(src) - T - 1, T):
            x = src[i:i + T][None]
            y = src[i + 1:i + T + 1][None]
            losses.append(F.cross_entropy(model(x).view(-1, bpe.size), y.view(-1)).item())
        model.train()
        return float(np.mean(losses))

    if not args.export_only:
        decay = [p for n, p in model.named_parameters() if p.dim() == 2]
        nodecay = [p for n, p in model.named_parameters() if p.dim() < 2]
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                                 {"params": nodecay, "weight_decay": 0.0}], lr=cfg["lr"], betas=(0.9, 0.95))
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        best, best_step, step, start = 1e9, 0, 0, time.time()
        budget = cfg["max_minutes"] * 60
        # cosine schedule over the time budget, estimated from the speed of the first 200 steps
        est_steps = cfg["max_steps"]
        while step < est_steps:
            el = time.time() - start
            if step == 200:
                est_steps = min(cfg["max_steps"], int(200 * budget / el))
                print(f"  {el / 200 * 1000:.0f} ms/step -> {est_steps} steps in {cfg['max_minutes']} min")
            frac = step / max(1, est_steps)
            lr = cfg["lr"] * step / cfg["warmup"] if step < cfg["warmup"] else \
                cfg["min_lr"] + 0.5 * (cfg["lr"] - cfg["min_lr"]) * (1 + math.cos(math.pi * min(1.0, frac)))
            for g in opt.param_groups:
                g["lr"] = lr
            x, y = batch(tr_t)
            loss = F.cross_entropy(model(x).view(-1, bpe.size), y.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % cfg["eval_every"] == 0 or step == est_steps:
                vl = evaluate(va_t)
                tag = ""
                if vl < best:
                    best, best_step = vl, step
                    torch.save({"model": model.state_dict(), "merges": merges, "cfg": cfg, "step": step}, CKPT)
                    tag = " *"
                print(f"  step {step:6d}  lr {lr:.2e}  train {loss.item():.3f}  val {vl:.3f}  ({(time.time() - start) / 60:.1f} min){tag}", flush=True)
        print(f"best val loss {best:.4f} at step {best_step}")

    ck = torch.load(CKPT)
    model.load_state_dict(ck["model"])
    model.eval()
    vl_f = evaluate(va_t)
    tl_f = evaluate(tr_t[:len(va_t) * 2])
    quantize_into(model, cfg)
    vl_q = evaluate(va_t)
    print(f"float32: val loss {vl_f:.4f} (perplexity {math.exp(vl_f):.1f}); int8 shipped: val loss {vl_q:.4f} "
          f"(perplexity {math.exp(vl_q):.1f}); train-subset loss {tl_f:.4f}")
    g = torch.Generator().manual_seed(7)
    for pr in PROMPTS:
        print("  >>", repr(sample(model, bpe, pr, 40, 0.8, 40, g, T)))
    info = {"corpus": f"{len(files)} section files of this course (site/lectures), plain prose only",
            "corpusChars": len(text), "trainTokens": int(len(tr_ids)), "valTokens": int(len(va_ids)),
            "params": int(nparam), "step": int(ck["step"]), "valLoss": round(vl_q, 4), "valLossFloat": round(vl_f, 4),
            "valPerplexity": round(math.exp(vl_q), 2), "seed": cfg["seed"], "dropout": cfg["dropout"],
            "optimizer": f"AdamW lr {cfg['lr']} cosine to {cfg['min_lr']}, batch {cfg['batch']}x{cfg['ctx']}, weight decay {cfg['weight_decay']}"}
    export(model, cfg, bpe, info)


if __name__ == "__main__":
    main()
