# AI and ML atlas: source data

The atlas (`site/atlas.html`) is a standalone study map of AI and machine learning: 18 domains, about 300
concepts, typed links between them, learning paths and a timeline. It is broader than the course and links
back to course sections where they exist.

| File | What it holds | Who edits |
|---|---|---|
| `skeleton.json` | domains, topics, concepts `[id, name, level, [prerequisites]]` | frozen ids: ask before renaming |
| `text/<domain>.json` | the text of each concept in that domain | writers |
| `paths.json` | curated learning paths | |
| `timeline.json` | milestones `[year, title, text, concept]` | |

Build and check: `python3 tools/build_atlas.py` (writes `site/js/atlas-data.js`; `--strict` also fails on
missing text and warnings). Never edit `atlas-data.js` by hand.

## Text format (`text/<domain>.json`)

One object keyed by concept id. Only the concepts of that domain.

```json
{
  "gradient-descent": {
    "aka": "steepest descent",
    "d": "One sentence: what it is, readable by a beginner.",
    "x": "Two to four short sentences: how it works in plain words, then why it matters.",
    "ex": "A concrete example, with real numbers when they help. Every number must be correct.",
    "f": "w \\leftarrow w - \\eta \\nabla L(w)",
    "fx": "\\(w\\): the parameters; \\(\\eta\\): the step size; \\(\\nabla L(w)\\): the gradient of the loss.",
    "rel": [["sgd", "leads-to", "SGD runs the same update on small random batches, which is cheaper per step."]],
    "course": ["gradient-descent"],
    "books": ["mlr", "bb", "gbc"],
    "links": [["scikit-learn: SGD", "https://scikit-learn.org/stable/modules/sgd.html"]]
  }
}
```

- `d` (max 240 characters) required. `x` (max 700) and `ex` (max 360) expected for every concept.
- `f` and `fx` optional: one central formula in LaTeX without delimiters (escape backslashes in JSON), and a
  plain-words key that defines every symbol in it, with each symbol in inline `\\( \\)` delimiters. Only where one formula is the heart of the idea.
- `aka` optional: other names people use.
- `rel`: two to four links to concepts in any domain, beyond the prerequisites already in the skeleton.
  Kinds: `uses`, `extends`, `alternative`, `part-of`, `used-in`, `contrast`, `leads-to`. The reason is one
  sentence (max 160 characters) that says why the two are linked. A link without a real reason is left out.
- `course`: slugs of course sections in `site/js/course-plan.js` that teach this concept. Only real matches.
- `books`: course books that cover the concept in depth. `mlr` Watt, Borhani and Katsaggelos, *Machine
  Learning Refined* (2nd ed.); `bb` Bishop and Bishop, *Deep Learning: Foundations and Concepts* (2024);
  `gbc` Goodfellow, Bengio and Courville, *Deep Learning* (2016); `fos` Foster, *Generative Deep Learning*
  (2nd ed.). Only when you are confident the book treats it.
- `links`: zero to two, only stable official pages: scikit-learn.org, numpy.org, pytorch.org,
  huggingface.co, distill.pub, playground.tensorflow.org, arxiv.org/abs/ID of the original paper, and a
  tool's own official site. Each one opened and confirmed (for arXiv, that the page title is the paper meant).

## Writing rules

- Fresh wording. Never copy text from books, papers, Wikipedia or websites.
- Plain, direct, short sentences, second person where natural. US spelling. No emoji.
- Spell out an acronym at its first use inside each concept's text, unless it is the concept's own name.
- Concrete before abstract: say what it does, then how.
- Years, names and numbers only when you are certain of them.
