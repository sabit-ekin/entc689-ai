/* Tokens and decoding lab: the algorithms, with no DOM, so tools/check_playgrounds.py can test them in node.
   One text feeds three parts:
     (a) byte-pair encoding (BPE) trained on the text, merge by merge;
     (b) an n-gram language model over characters or BPE tokens, with add-k smoothing or interpolated
         absolute discounting, and its held-out perplexity;
     (c) decoding from that model: greedy, beam search, and sampling with a repetition penalty, temperature,
         top-k, top-p and min-p, using one fixed sequence of uniform random numbers so settings compare fairly.
   The page (language.js) draws and explains from the objects these functions return.

   Tie rules (the tests mirror them):
     - BPE picks the adjacent pair with the largest count; ties go to the smaller id of the left token, then the
       smaller id of the right token. Base ids are the characters sorted by code point; each new token gets the
       next id. Pairs are counted at every position (overlapping: "aaa" holds the pair (a, a) twice) and a merge
       is applied left to right without overlap ("aaa" becomes "aa" + "a").
     - Whenever tokens are ranked by probability (greedy, top-k, top-p, the inverse-CDF order, beam pruning),
       equal probabilities are ordered by the smaller token id (beam: the earlier beam, then the smaller id). */
(function (root, factory) {
  const node = typeof module === 'object' && module.exports;
  const A = factory(node ? require('./pgmath.js') : root.PGM);
  if (node) module.exports = A; else (root.PGA = root.PGA || {}).language = A;
})(typeof self !== 'undefined' ? self : this, function (M) {
  'use strict';

  /* ---------- the texts (public domain, traditional, or written for this lab) ---------- */
  const CORPORA = [
    { id: 'alice', title: 'Alice in Wonderland (opening, adapted)', prompt: 'alice was ',
      source: 'Adapted from the opening of Chapter 1 of Lewis Carroll, Alice\'s Adventures in Wonderland (1865), public domain: dashes dropped and one passage left out.',
      text: `Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do: once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, "and what is the use of a book," thought Alice "without pictures or conversations?"
So she was considering in her own mind (as well as she could, for the hot day made her feel very sleepy and stupid), whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies, when suddenly a White Rabbit with pink eyes ran close by her.
There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, "Oh dear! Oh dear! I shall be late!" (when she thought it over afterwards, it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural); but when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet, for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it, and burning with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge.
In another moment down went Alice after it, never once considering how in the world she was to get out again.
The rabbit-hole went straight on like a tunnel for some way, and then dipped suddenly down, so suddenly that Alice had not a moment to think about stopping herself before she found herself falling down a very deep well.
Either the well was very deep, or she fell very slowly, for she had plenty of time as she went down to look about her and to wonder what was going to happen next. First, she tried to look down and make out what she was coming to, but it was too dark to see anything; then she looked at the sides of the well, and noticed that they were filled with cupboards and book-shelves; here and there she saw maps and pictures hung upon pegs. She took down a jar from one of the shelves as she passed; it was labelled "ORANGE MARMALADE", but to her great disappointment it was empty: she did not like to drop the jar for fear of killing somebody underneath, so managed to put it into one of the cupboards as she fell past it.
"Well!" thought Alice to herself, "after such a fall as this, I shall think nothing of tumbling down stairs! How brave they'll all think me at home! Why, I wouldn't say anything about it, even if I fell off the top of the house!" (Which was very likely true.)
Down, down, down. Would the fall never come to an end? "I wonder how many miles I've fallen by this time?" she said aloud. "I must be getting somewhere near the centre of the earth. Let me see: that would be four thousand miles down, I think" (for, you see, Alice had learnt several things of this sort in her lessons in the schoolroom, and though this was not a very good opportunity for showing off her knowledge, as there was no one to listen to her, still it was good practice to say it over) "yes, that's about the right distance, but then I wonder what Latitude or Longitude I've got to?" (Alice had no idea what Latitude was, or Longitude either, but thought they were nice grand words to say.)
Down, down, down. There was nothing else to do, so Alice soon began talking again. "Dinah'll miss me very much to-night, I should think!" (Dinah was the cat.) "I hope they'll remember her saucer of milk at tea-time. Dinah my dear! I wish you were down here with me! There are no mice in the air, I'm afraid, but you might catch a bat, and that's very like a mouse, you know. But do cats eat bats, I wonder?" And here Alice began to get rather sleepy, and went on saying to herself, in a dreamy sort of way, "Do cats eat bats? Do cats eat bats?" and sometimes, "Do bats eat cats?" for, you see, as she couldn't answer either question, it didn't much matter which way she put it.` },
    { id: 'rhymes', title: 'Nursery rhymes', prompt: 'this is the ',
      source: 'Well-known nursery rhymes, all public domain, including "This is the house that Jack built".',
      text: `This is the house that Jack built.
This is the malt that lay in the house that Jack built.
This is the rat that ate the malt that lay in the house that Jack built.
This is the cat that killed the rat that ate the malt that lay in the house that Jack built.
This is the dog that worried the cat that killed the rat that ate the malt that lay in the house that Jack built.
This is the cow with the crumpled horn that tossed the dog that worried the cat that killed the rat that ate the malt that lay in the house that Jack built.
This is the maiden all forlorn that milked the cow with the crumpled horn that tossed the dog that worried the cat that killed the rat that ate the malt that lay in the house that Jack built.
Humpty Dumpty sat on a wall, Humpty Dumpty had a great fall. All the king's horses and all the king's men couldn't put Humpty together again.
Jack and Jill went up the hill to fetch a pail of water. Jack fell down and broke his crown, and Jill came tumbling after.
Twinkle, twinkle, little star, how I wonder what you are! Up above the world so high, like a diamond in the sky. Twinkle, twinkle, little star, how I wonder what you are!
Baa, baa, black sheep, have you any wool? Yes sir, yes sir, three bags full. One for the master, one for the dame, and one for the little boy who lives down the lane.
Hickory, dickory, dock, the mouse ran up the clock. The clock struck one, the mouse ran down, hickory, dickory, dock.
Hey diddle diddle, the cat and the fiddle, the cow jumped over the moon. The little dog laughed to see such sport, and the dish ran away with the spoon.
Mary had a little lamb, its fleece was white as snow, and everywhere that Mary went the lamb was sure to go.
Little Bo-Peep has lost her sheep, and doesn't know where to find them. Leave them alone, and they'll come home, wagging their tails behind them.
Row, row, row your boat, gently down the stream. Merrily, merrily, merrily, merrily, life is but a dream.` },
    { id: 'fables', title: 'Fables (retold)', prompt: 'the fox ',
      source: 'Four of Aesop\'s fables, retold in new words for this lab.',
      text: `The Fox and the Grapes. A hungry fox came upon a vine heavy with ripe grapes. The grapes hung high above the fox. The fox jumped and jumped, but the grapes stayed out of reach. At last the fox walked away and said to itself, "Those grapes are sour anyway." It is easy to despise what you cannot have.
The Tortoise and the Hare. The hare laughed at the tortoise for being so slow, so the tortoise offered to race the hare. The hare ran far ahead, then lay down under a tree to rest, and soon the hare fell asleep. The tortoise kept walking, slowly and steadily, past the sleeping hare. When the hare woke up, the tortoise was already at the finish. Slow and steady wins the race.
The Ant and the Grasshopper. All summer the grasshopper sang in the sun while the ant carried grain to its nest. "Why work so hard?" asked the grasshopper. "Winter is coming," said the ant. When winter came, the grasshopper had nothing to eat, and the ant had a full nest. It is wise to prepare today for the needs of tomorrow.
The Boy Who Cried Wolf. A shepherd boy was bored while he watched the sheep, so he shouted, "Wolf! Wolf!" The villagers ran up the hill to help, but there was no wolf, and the boy laughed. The next day he shouted again, and again the villagers ran up the hill, and again there was no wolf. Then one evening a real wolf came out of the forest. The boy shouted, "Wolf! Wolf!" but this time nobody came, and the wolf scattered the sheep. Nobody believes a liar, even when he tells the truth.
The North Wind and the Sun. The north wind and the sun argued about which of them was stronger. They saw a traveler walking down the road and agreed that the one who made the traveler take off his coat would be the stronger. The north wind blew as hard as it could, but the harder the wind blew, the tighter the traveler held his coat. Then the sun came out and shone warmly, and soon the traveler took off his coat and sat down in the shade. Gentle persuasion often works better than force.` },
    { id: 'ml', title: 'Machine learning (written for this lab)', prompt: 'the model ',
      source: 'A short text about machine learning, written for this lab.',
      text: `A machine learning model learns a pattern from data. We show the model many examples, and the model adjusts its parameters to make fewer mistakes on those examples. The data we use to fit the model is the training data. The data we keep aside to check the model is the test data. A good model makes few mistakes on the test data, not only on the training data.
A language model learns to predict the next word, or the next token, from the words that came before. If the model sees the words "the cat sat on the", it should give a high probability to the word "mat" and a low probability to the word "sky". The model turns text into tokens, turns tokens into numbers, and turns numbers into a probability for every token in its vocabulary.
To train the model, we compare the predicted probability of the true next token with the best possible value of one. The loss is the negative log of that probability. A small loss means the model expected the true token; a large loss means the model was surprised. The average loss on the test data tells us how well the model predicts text it has never seen. The exponential of the average loss is the perplexity: a model with a perplexity of ten is as unsure as if it had to choose among ten tokens at every step.
To write new text, the model predicts a probability for every token, picks one token, adds it to the text, and predicts again. Greedy decoding always picks the most likely token. Sampling picks a token at random with the predicted probabilities. A low temperature makes the model more careful, and a high temperature makes the model more creative and more likely to make mistakes. Top-k and top-p sampling keep only the most likely tokens before the model picks one.
A small model trained on a small text repeats what it has seen. A large model trained on a large text can combine what it has seen in new ways. Both kinds of model learn the same thing: which token is likely to come next.` }
  ];

  /* ---------- text → normalized string → chunks (a word with its leading space, or one punctuation mark) ---------- */
  const MAX_TEXT = 12000;
  function normalize(text) {
    let s = String(text || '').slice(0, MAX_TEXT * 2).normalize('NFD').replace(/[̀-ͯ]/g, '').toLowerCase();
    s = s.replace(/[‘’ʼ`]/g, "'").replace(/[“”]/g, '"').replace(/[–—]/g, ' - ');
    s = s.replace(/[^a-z0-9.,;:!?'"()\- \n\t\r]/g, ' ').replace(/\s+/g, ' ').trim();
    return s.slice(0, MAX_TEXT).trim();
  }
  const chunks = s => s.match(/ ?[a-z0-9']+| ?[^a-z0-9' ]/g) || [];

  /* ---------- byte-pair encoding ---------- */
  const TOP = 12;   // rows of the pair table kept for every step
  function mergeSeq(q, a, b, id) {
    const out = []; let hits = 0;
    for (let t = 0; t < q.length; t++) {
      if (t + 1 < q.length && q[t] === a && q[t + 1] === b) { out.push(id); t++; hits++; } else out.push(q[t]);
    }
    return { seq: out, hits };
  }
  function countPairs(segs, words) {
    const pc = new Map();
    for (let i = 0; i < segs.length; i++) {
      const q = segs[i], n = words[i].n;
      for (let t = 0; t + 1 < q.length; t++) { const k = q[t] * 100000 + q[t + 1]; pc.set(k, (pc.get(k) || 0) + n); }
    }
    const list = [];
    pc.forEach((n, k) => list.push({ a: Math.floor(k / 100000), b: k % 100000, n }));
    list.sort((p, q) => q.n - p.n || p.a - q.a || p.b - q.b);
    return list;
  }
  // trains BPE on a text: merges until maxMerges or until the best pair occurs fewer than minCount times
  function trainBPE(text, o) {
    o = o || {};
    const maxMerges = o.maxMerges == null ? 400 : o.maxMerges, minCount = o.minCount == null ? 2 : o.minCount;
    const s = o.normalized ? text : normalize(text), ch = chunks(s);
    const where = new Map(), words = [], order = [];
    for (const c of ch) { let i = where.get(c); if (i === undefined) { i = words.length; where.set(c, i); words.push({ w: c, n: 0 }); } words[i].n++; order.push(i); }
    const base = [...new Set(ch.join(''))].sort((x, y) => (x < y ? -1 : x > y ? 1 : 0));
    const vocab = base.slice(), ids = new Map(base.map((c, i) => [c, i]));
    let segs = words.map(w => [...w.w].map(c => ids.get(c)));
    const hist = segs.map(q => [[0, q]]);
    const merges = [], tables = [], tokensAt = [], vsize = [base.length];
    tokensAt.push(segs.reduce((t, q, i) => t + q.length * words[i].n, 0));
    for (let j = 0; ; j++) {
      const list = countPairs(segs, words);
      tables.push(list.slice(0, TOP));
      if (j >= maxMerges || !list.length || list[0].n < minCount) break;
      const { a, b, n } = list[0], str = vocab[a] + vocab[b];
      let id = ids.get(str); const isNew = id === undefined;
      if (isNew) { id = vocab.length; vocab.push(str); ids.set(str, id); }
      let hits = 0;
      segs = segs.map((q, i) => {
        const r = mergeSeq(q, a, b, id);
        if (r.hits) { hits += r.hits * words[i].n; hist[i].push([j + 1, r.seq]); return r.seq; }
        return q;
      });
      merges.push({ a, b, id, n, hits, isNew });
      tokensAt.push(tokensAt[j] - hits);
      vsize.push(vsize[j] + (isNew ? 1 : 0));
    }
    const made = new Map();   // id → the first merge that made it
    merges.forEach((m, j) => { if (!made.has(m.id)) made.set(m.id, j); });
    const bpe = {
      normalized: s, chunks: ch, words, order, base, vocab, merges, tables, tokensAt, vsize, made, opts: { maxMerges, minCount },
      nChars: s.length, nChunks: ch.length, nWordTypes: words.length,
      // the token ids of unique word i after j merges
      segAt(i, j) { const h = hist[i]; let q = h[0][1]; for (let t = 1; t < h.length && h[t][0] <= j; t++) q = h[t][1]; return q; },
      // the whole text as token ids after j merges, with the start of every chunk
      tokenize(j) { const ids2 = [], start = []; for (const i of order) { start.push(ids2.length); const q = bpe.segAt(i, j); for (const t of q) ids2.push(t); } return { ids: ids2, start }; },
      tok: id => (id >= 0 ? vocab[id] : String.fromCharCode(-id - 1)),
      // the pair (a, b) at step j: how much each word contributes to its count
      contrib(j, a, b) {
        const out = [];
        words.forEach((w, i) => { const q = bpe.segAt(i, j); let c = 0; for (let t = 0; t + 1 < q.length; t++) if (q[t] === a && q[t + 1] === b) c++; if (c) out.push({ i, w: w.w, n: w.n, c, total: c * w.n }); });
        return out.sort((x, y) => y.total - x.total || x.i - y.i);
      },
      // how a token was built: a binary tree of merges down to characters
      tree(id, depth) { depth = depth || 0; const j = made.get(id); if (j === undefined || depth > 12) return { id, s: bpe.tok(id) }; const m = merges[j]; return { id, s: vocab[id], merge: j, kids: [bpe.tree(m.a, depth + 1), bpe.tree(m.b, depth + 1)] }; }
    };
    bpe.pairsAt = j => tables[Math.min(j, tables.length - 1)];
    return bpe;
  }
  // encodes a new text with the first j merges, applied one after another in the order they were learned
  function encode(bpe, text, j, withTrace) {
    const s = normalize(text), ch = chunks(s), map = new Map(bpe.base.map((c, i) => [c, i]));
    const seqs = ch.map(c => [...c].map(x => (map.has(x) ? map.get(x) : -(x.charCodeAt(0) + 1))));
    const trace = [];
    const J = Math.min(j, bpe.merges.length);
    for (let m = 0; m < J; m++) {
      const { a, b, id } = bpe.merges[m];
      let changed = false;
      for (let c = 0; c < seqs.length; c++) { const r = mergeSeq(seqs[c], a, b, id); if (r.hits) { seqs[c] = r.seq; changed = true; } }
      if (changed && withTrace) trace.push({ m, seqs: seqs.map(q => q.slice()) });
    }
    const ids = [].concat(...seqs);
    return { normalized: s, chunks: ch, seqs, ids, unknown: ids.filter(t => t < 0).length, trace };
  }

  /* ---------- n-gram language model ---------- */
  // counts of every order 1..n on seq[0..end): orders[o] maps a context of o − 1 ids ("3,17") to {tot, nxt}
  function ngram(seq, n, V, end) {
    end = end == null ? seq.length : end;
    const orders = [null];
    for (let o = 1; o <= n; o++) {
      const mp = new Map();
      for (let i = o - 1; i < end; i++) {
        const key = o === 1 ? '' : seq.slice(i - o + 1, i).join(',');
        let e = mp.get(key); if (!e) { e = { tot: 0, nxt: new Map() }; mp.set(key, e); }
        e.tot++; e.nxt.set(seq[i], (e.nxt.get(seq[i]) || 0) + 1);
      }
      orders.push(mp);
    }
    return { n, V, orders, N: end };
  }
  const ctxOf = (lm, hist) => hist.slice(Math.max(0, hist.length - (lm.n - 1)));
  // the probability of w after hist, with every number used. sm = {type: 'addk', k} or {type: 'abs', d}
  function explainProb(lm, hist, w, sm) {
    const h = ctxOf(lm, hist), top = Math.min(lm.n, h.length + 1);
    if (sm.type === 'addk') {
      const hh = h.slice(h.length - (top - 1)), e = lm.orders[top].get(hh.join(','));
      const c = e ? e.nxt.get(w) || 0 : 0, tot = e ? e.tot : 0, k = sm.k;
      return { type: 'addk', order: top, h: hh, c, tot, k, V: lm.V, p: (c + k) / (tot + k * lm.V) };
    }
    // interpolated absolute discounting: P_o(w|h) = max(c − d, 0)/c(h) + d·N1+(h)/c(h) · P_{o−1}(w|h'),  P_0 = 1/V
    const d = sm.d, levels = [];
    for (let o = top; o >= 1; o--) {
      const hh = h.slice(h.length - (o - 1)), e = lm.orders[o].get(hh.join(','));
      levels.push(e ? { order: o, h: hh, c: e.nxt.get(w) || 0, tot: e.tot, types: e.nxt.size } : { order: o, h: hh, c: 0, tot: 0, types: 0 });
    }
    let p = 1 / lm.V;
    for (let t = levels.length - 1; t >= 0; t--) {
      const L = levels[t];
      L.lower = p;
      if (L.tot) { L.disc = Math.max(L.c - d, 0) / L.tot; L.lambda = d * L.types / L.tot; p = L.disc + L.lambda * p; }
      else { L.disc = 0; L.lambda = 1; }
      L.p = p;
    }
    return { type: 'abs', order: top, h: h.slice(h.length - (top - 1)), d, V: lm.V, levels, p };
  }
  const prob = (lm, hist, w, sm) => explainProb(lm, hist, w, sm).p;
  // the whole next-token distribution after hist (an array of V probabilities that sums to 1)
  function dist(lm, hist, sm) {
    const h = ctxOf(lm, hist), top = Math.min(lm.n, h.length + 1), V = lm.V;
    if (sm.type === 'addk') {
      const e = lm.orders[top].get(h.slice(h.length - (top - 1)).join(',')), tot = e ? e.tot : 0, den = tot + sm.k * V;
      const p = new Array(V).fill(sm.k / den);
      if (e) e.nxt.forEach((c, w) => { if (w >= 0 && w < V) p[w] = (c + sm.k) / den; });
      return p;
    }
    let p = new Array(V).fill(1 / V);
    for (let o = 1; o <= top; o++) {
      const e = lm.orders[o].get(h.slice(h.length - (o - 1)).join(','));
      if (!e) continue;
      const lam = sm.d * e.nxt.size / e.tot, q = p.map(v => lam * v);
      e.nxt.forEach((c, w) => { if (w >= 0 && w < V) q[w] += Math.max(c - sm.d, 0) / e.tot; });
      p = q;
    }
    return p;
  }
  // perplexity on seq[from..to): 2^(−(1/N) Σ log2 p(w_i | the n − 1 tokens before it))
  function perplexity(lm, seq, from, to, sm) {
    let bits = 0; const p = [];
    for (let i = from; i < to; i++) { const q = prob(lm, seq.slice(Math.max(0, i - lm.n + 1), i), seq[i], sm); p.push(q); bits -= Math.log2(q); }
    const N = to - from;
    return { pp: N ? Math.pow(2, bits / N) : NaN, bits, N, p };
  }
  // the text as a token sequence (unit 'char' = 0 merges), split by chunks: the first 85 % trains, the rest is held out.
  // The split comes first: the tokenizer for the model is fitted on the training chunks only (its own alphabet and
  // merges, with the same settings as bpe), then frozen and used to encode both parts, so nothing in the held-out text
  // shapes the vocabulary. A held-out character the training text never used becomes the unknown symbol, id
  // unk = V − 1; it is part of the vocabulary, so every smoothed model gives it a positive probability and the
  // held-out perplexity stays finite. bpe itself (fitted on the whole text) is left alone for the tokenizer demo.
  const UNK = '\uFFFD';
  function splitTokenizer(bpe, cut) {
    if (bpe._split && bpe._split.cut === cut) return bpe._split.tk;
    const o = bpe.opts || {}, trainCh = bpe.nChunks > 1 ? bpe.chunks.slice(0, cut) : bpe.chunks;
    const tk = trainBPE(trainCh.join(''), { normalized: true, maxMerges: o.maxMerges, minCount: o.minCount });
    bpe._split = { cut, tk };
    return tk;
  }
  function corpusSeq(bpe, j, frac) {
    const nc = bpe.nChunks, cut = Math.max(1, Math.min(nc - 1, Math.floor(nc * (frac == null ? 0.85 : frac))));
    const tk = splitTokenizer(bpe, cut), J = Math.max(0, Math.min(j || 0, tk.merges.length)), unk = tk.vsize[J], V = unk + 1;
    const t = tk.tokenize(J), seq = t.ids.slice(), start = t.start.slice(), split = seq.length;
    const ids = new Map(tk.base.map((c, i) => [c, i])), memo = new Map();
    let chars = 0, nUnk = 0;
    if (nc > 1) for (let c = cut; c < nc; c++) {
      const w = bpe.chunks[c]; chars += w.length;
      let q = memo.get(w);
      if (!q) {
        q = [...w].map(x => (ids.has(x) ? ids.get(x) : unk));
        for (let m = 0; m < J; m++) { const g = tk.merges[m]; q = mergeSeq(q, g.a, g.b, g.id).seq; }
        memo.set(w, q);
      }
      start.push(seq.length);
      for (const x of q) { seq.push(x); if (x === unk) nUnk++; }
    }
    return {
      seq, start, split, cutChunk: cut, V, heldChars: nc > 1 ? chars : 0, tk, J, unk, nUnk,
      tok: id => (id === unk ? UNK : tk.tok(id))
    };
  }

  /* ---------- decoding ---------- */
  // ranks token ids by p (descending), equal values by the smaller id
  const rank = p => p.map((_, i) => i).sort((a, b) => p[b] - p[a] || a - b);
  // the chain raw → repetition penalty → temperature → top-k → top-p → min-p → renormalized
  function transform(p, o) {
    const V = p.length, T = Math.max(1e-3, o.T == null ? 1 : o.T), rep = o.rep == null ? 1 : o.rep;
    const z = p.map(v => Math.log(v)), zp = z.slice(), seen = new Set(o.seen || []);
    if (rep !== 1) seen.forEach(i => { if (i >= 0 && i < V) zp[i] = zp[i] < 0 ? zp[i] * rep : zp[i] / rep; });
    const pen = M.softmax(zp), temp = M.softmax(zp.map(v => v / T)), order = rank(temp);
    const keepK = new Array(V).fill(true), keepP = new Array(V).fill(true), keepM = new Array(V).fill(true);
    if (o.topk > 0 && o.topk < V) order.forEach((i, r) => { if (r >= o.topk) keepK[i] = false; });
    const renorm = keep => { let s = 0; for (let i = 0; i < V; i++) if (keep(i)) s += temp[i]; return temp.map((v, i) => (keep(i) ? v / s : 0)); };
    const rk = renorm(i => keepK[i]);
    // keep tokens until their cumulative share reaches top-p (1e-12 slack, so 0.3 + 0.1 + ... reaches 0.9)
    if (o.topp != null && o.topp < 1) {
      let cum = 0, done = false;
      for (const i of order) { if (!keepK[i]) continue; if (done) { keepP[i] = false; continue; } cum += rk[i]; if (cum >= o.topp - 1e-12) done = true; }
    }
    const rp = renorm(i => keepK[i] && keepP[i]);
    if (o.minp > 0) { const mx = Math.max(...rp); for (let i = 0; i < V; i++) if (rp[i] < o.minp * mx) keepM[i] = false; }
    const keep = keepK.map((v, i) => v && keepP[i] && keepM[i]), q = renorm(i => keep[i]);
    return { z, zp, pen, temp, rk, rp, keepK, keepP, keepM, keep, q, order, nKeep: keep.filter(Boolean).length, T, rep, topk: o.topk > 0 ? o.topk : 0, topp: o.topp == null ? 1 : o.topp, minp: o.minp > 0 ? o.minp : 0 };
  }
  // inverse-CDF sampling: walk the kept tokens from the most to the least likely and stop where the cumulative sum passes u
  function sampleIndex(q, u, order) {
    order = order || rank(q);
    let cum = 0, last = -1; const steps = [];
    for (const i of order) {
      if (!(q[i] > 0)) continue;
      const lo = cum; cum += q[i]; last = i; steps.push({ i, lo, hi: cum });
      if (u < cum) return { pick: i, steps };
    }
    return { pick: last, steps };
  }
  const uniforms = (seed, n) => { const r = M.rng(seed); return Array.from({ length: n }, () => r()); };
  // generates L tokens after the prompt. o = {method: 'greedy' | 'sample', T, topk, topp, minp, rep}; U = the uniforms
  function generate(lm, sm, prompt, o, U, L) {
    const hist = prompt.slice(), steps = [];
    for (let t = 0; t < L; t++) {
      const ctx = ctxOf(lm, hist), p = dist(lm, hist, sm);
      let tr, u = null, pick, walk = null;
      if (o.method === 'greedy') { tr = transform(p, { T: 1, rep: o.rep, seen: hist }); pick = M.argmax(tr.pen); }
      else { tr = transform(p, { T: o.T, topk: o.topk, topp: o.topp, minp: o.minp, rep: o.rep, seen: hist }); u = U[t]; const s = sampleIndex(tr.q, u, tr.order); pick = s.pick; walk = s.steps; }
      const qq = o.method === 'greedy' ? tr.pen[pick] : tr.q[pick];
      steps.push({ t, ctx, p, tr, u, pick, walk, q: qq, praw: p[pick], bits: -Math.log2(qq), bitsRaw: -Math.log2(p[pick]) });
      hist.push(pick);
    }
    return { ids: hist.slice(prompt.length), steps };
  }
  // one decoding step (a step of generate) laid out for the block diagram, its table and its bar:
  //   rows  = the K most likely tokens after the temperature (rank order); when the picked token ranks lower it
  //           replaces the last row, so there are always K rows;
  //   rest  = one row for every other token; total = the column sums over all tokens (each 1);
  //   nK, nP, nKeep = tokens left after top-k, after top-p, after min-p; toppCum = the share top-p kept (≥ p);
  //   minpCut = min-p × the largest share before min-p; keptTemp = the temperature mass the renormalization divides by;
  //   bar   = the inverse-CDF segments [lo, hi) in rank order: q of the kept tokens (sampling), or the
  //           probabilities after the penalty of every token (greedy, which takes the tallest).
  function pipeline(s, K) {
    const tr = s.tr, V = tr.q.length, greedy = s.u == null, order = tr.order, k2 = Math.min(K, V);
    let ids = order.slice(0, k2);
    if (!ids.includes(s.pick)) ids = ids.slice(0, k2 - 1).concat([s.pick]);
    const val = greedy ? tr.pen : tr.q, seg = new Array(V).fill(null), bar = [];
    let cum = 0;
    for (const i of order) if (greedy || tr.keep[i]) { const lo = cum; cum += val[i]; seg[i] = [lo, cum]; bar.push({ i, lo, hi: cum }); }
    const cols = { p: s.p, pen: tr.pen, temp: tr.temp, rk: tr.rk, rp: tr.rp, q: tr.q };
    const inRows = new Set(ids), count = f => { let n = 0; for (let i = 0; i < V; i++) if (f(i)) n++; return n; };
    const sum = (a, f) => { let t = 0; for (let i = 0; i < V; i++) if (f(i)) t += a[i]; return t; };
    const rows = ids.map(i => {
      const r = { i, rank: order.indexOf(i) + 1, z: tr.z[i], zp: tr.zp[i], keepK: tr.keepK[i], keepP: tr.keepP[i], keepM: tr.keepM[i], keep: tr.keep[i], seg: seg[i], pick: i === s.pick };
      for (const c in cols) r[c] = cols[c][i];
      return r;
    });
    const rest = { n: V - ids.length, kept: count(i => !inRows.has(i) && tr.keep[i]) }, total = {};
    for (const c in cols) { rest[c] = sum(cols[c], i => !inRows.has(i)); total[c] = sum(cols[c], () => true); }
    return {
      greedy, V, K: k2, rows, rest, total, bar, pick: s.pick, u: s.u, pickSeg: seg[s.pick],
      nK: count(i => tr.keepK[i]), nP: count(i => tr.keepK[i] && tr.keepP[i]), nKeep: tr.nKeep,
      toppCum: sum(tr.rk, i => tr.keepK[i] && tr.keepP[i]), minpCut: tr.minp * Math.max(...tr.rp),
      keptTemp: sum(tr.temp, i => tr.keep[i]), seen: count(i => tr.zp[i] !== tr.z[i])
    };
  }
  // the choices of the "guess the next token" game: the n most likely tokens after the temperature, the picked token
  // replacing the last one when it ranks lower, in token-id order (so the order does not give the answer away)
  function guessOptions(s, n) {
    const order = s.tr.order, m = Math.min(n, order.length);
    let ids = order.slice(0, m);
    if (!ids.includes(s.pick)) ids = ids.slice(0, m - 1).concat([s.pick]);
    return ids.slice().sort((a, b) => a - b);
  }
  // beam search on the sum of log probabilities (no penalty, no length normalization)
  function beam(lm, sm, prompt, B, L, show) {
    show = show == null ? 3 : show;
    let beams = [{ ids: [], score: 0 }];
    const levels = [];
    for (let t = 0; t < L; t++) {
      const cand = [];
      beams.forEach((b, bi) => { const p = dist(lm, prompt.concat(b.ids), sm); for (let w = 0; w < p.length; w++) { const lp = Math.log(p[w]); cand.push({ parent: bi, tok: w, lp, score: b.score + lp }); } });
      cand.sort((x, y) => y.score - x.score || x.parent - y.parent || x.tok - y.tok);
      const kept = cand.slice(0, B);
      levels.push({ kept, pruned: cand.slice(B, B + show), nCand: cand.length });
      beams = kept.map(c => ({ ids: beams[c.parent].ids.concat([c.tok]), score: c.score }));
    }
    const path = new Array(L); let k = 0;
    for (let t = L - 1; t >= 0; t--) { path[t] = k; k = levels[t].kept[k].parent; }
    return { ids: beams[0].ids, score: beams[0].score, levels, path, finals: beams };
  }

  return { CORPORA, MAX_TEXT, normalize, chunks, trainBPE, encode, mergeSeq, ngram, explainProb, prob, dist, perplexity, corpusSeq, rank, transform, sampleIndex, uniforms, generate, beam, pipeline, guessOptions };
});
