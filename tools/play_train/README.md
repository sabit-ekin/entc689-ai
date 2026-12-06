# Training the small GPT of the "Inside a GPT" playground

`train_gpt.py` builds the corpus, learns the tokenizer, trains the model and writes
`site/js/play/gpt-weights.js`, the one file the playground loads (`gpt-algo.js` decodes it, `gpt.js` draws it).

```sh
uv run --with torch --with numpy python tools/play_train/train_gpt.py               # everything, about 17 minutes on a laptop CPU
uv run --with torch --with numpy python tools/play_train/train_gpt.py --corpus      # describe the corpus only
uv run --with torch --with numpy python tools/play_train/train_gpt.py --minutes 2   # a quick trial run
uv run --with torch --with numpy python tools/play_train/train_gpt.py --export-only # re-export the saved checkpoint
uv run tools/check_playgrounds.py gpt                                                # then check the shipped file
```

## Corpus
Only the course's own section files, `site/lectures/ch*/*.html` (never `slides/` or `syllabus/`). Removed before
training: every `<script>` block (lecture metadata, Python, tests, solutions, answer keys), speaker notes
(`.speaker`), figure captions and credits, SVG drawings, display equations (`.eq`), Python cells, `<pre>` listings,
tables, and TeX (`\( \)`, `$$ $$`, `\[ \]`); then tags. Typographic characters become ASCII (the `REPLACE` table)
and whitespace runs become one space. About 2.05 million characters. The validation set is the last 5% of each
section file (so it is the end of each section, often its practice questions, not a random sample).

## Tokenizer
A character-level byte-pair encoding (BPE) written in the script and again in `gpt-algo.js`:
- base alphabet: printable ASCII (space to `~`), plus token 0 for any other character after normalization
  (one token per Unicode code point, so an emoji is one unknown token);
- pre-tokenization into chunks: a run of letters, a single digit, or a single other character, each with at most
  one leading space; merges never cross a chunk;
- merges learned by count on the training text, ties broken by the smallest (left id, right id);
- encoding applies the lowest-rank merge first, leftmost on ties; 672 merges give 768 tokens;
- the playground drops trailing spaces of the prompt and feeds the model the last 64 tokens.

## Model
Decoder-only GPT: learned token and position embeddings, 4 pre-layer-norm blocks (layer norm eps 1e-5 with gain
and bias; causal multi-head attention, 4 heads of 32, scores scaled by 1/sqrt(32), biases on Q, K, V and the
output projection; MLP 128 -> 512 -> 128 with GELU, tanh approximation), final layer norm, output head tied to the
token embedding (no output bias). Context 64, width 128, 899,840 parameters. AdamW (lr 2e-3, cosine to 1e-4,
weight decay 0.1 on matrices), batch 48 x 64 tokens, dropout 0.15, seed 1234, 16 minutes on CPU; the checkpoint with
the best validation loss is kept.

## Export
Matrices are stored as int8 with one float32 scale per row (`w = q * scale`), vectors as float32, both base64.
The browser and the NumPy tests dequantize in double precision, so they agree to about 1e-10; the validation loss
reported in the file is the int8 model's (3.036 nats per token, perplexity 20.8; float32: 3.036).
The float32 checkpoint is written to `~/.cache/entc689-ai/gpt-ckpt.pt` (override with `GPT_CKPT`), outside the
repository. PyTorch is not bit-reproducible across machines, so a rebuild gives slightly different weights:
the tests check whatever `gpt-weights.js` is committed and never retrain.
