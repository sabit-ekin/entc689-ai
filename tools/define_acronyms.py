"""Spell out every acronym at its first use in each section, in the notes and on the slides.

Each section is its own page and slide deck, so an acronym is defined again in every section that uses it.
Concepts read "principal component analysis (PCA)"; names (models, benchmarks, organizations) read
"BERT (Bidirectional Encoder Representations from Transformers)". Headings, figures, code, scripts,
speaker notes and tool-logo names are left alone.

    python3 tools/define_acronyms.py            # report only
    python3 tools/define_acronyms.py --write    # insert the definitions
"""
import re, sys, glob, html

CONCEPT = {
    'AI': 'artificial intelligence', 'ML': 'machine learning', 'DL': 'deep learning',
    'PCA': 'principal component analysis', 'XOR': 'exclusive or', 'GPU': 'graphics processing unit',
    'CPU': 'central processing unit', 'TPU': 'tensor processing unit', 'SGD': 'stochastic gradient descent',
    'RNN': 'recurrent neural network', 'SVM': 'support vector machine', 'LSTM': 'long short-term memory',
    'UMAP': 'uniform manifold approximation and projection', 'MSE': 'mean squared error', 'AUC': 'area under the curve',
    'ROC': 'receiver operating characteristic', 'RBF': 'radial basis function', 'SVD': 'singular value decomposition',
    'LOF': 'local outlier factor', 'GRU': 'gated recurrent unit', 'MAE': 'mean absolute error',
    'API': 'application programming interface', 'FPR': 'false positive rate', 'FNR': 'false negative rate',
    'TPR': 'true positive rate', 'TP': 'true positive', 'FN': 'false negative', 'TN': 'true negative', 'FP': 'false positive',
    'MLP': 'multilayer perceptron', 'GELU': 'Gaussian error linear unit', 'ELU': 'exponential linear unit',
    'LLM': 'large language model', 'CLI': 'command-line interface', 'CNN': 'convolutional neural network',
    'PC1': 'first principal component', 'RL': 'reinforcement learning', 'GNN': 'graph neural network',
    'ASR': 'automatic speech recognition', 'IDE': 'integrated development environment',
    'DBSCAN': 'density-based spatial clustering of applications with noise', 'GAN': 'generative adversarial network',
    'RLHF': 'reinforcement learning from human feedback', 'MLE': 'maximum likelihood estimation',
    'SMO': 'sequential minimal optimization', 'LDA': 'linear discriminant analysis', 'QDA': 'quadratic discriminant analysis',
    'CFD': 'computational fluid dynamics', 'KL': 'Kullback–Leibler', 'MM': 'minorization–maximization',
}
NAME = {   # appended after the name, in parentheses
    'BERT': 'Bidirectional Encoder Representations from Transformers', 'BART': 'Bidirectional and Auto-Regressive Transformers',
    'GPT': 'generative pre-trained transformer', 'VGG': 'named after the Visual Geometry Group, Oxford',
    'MMLU': 'Massive Multitask Language Understanding', 'GPQA': 'Graduate-Level Google-Proof Q&A',
    'MTEB': 'Massive Text Embedding Benchmark', 'ECMWF': 'European Centre for Medium-Range Weather Forecasts',
    'ENS': 'its ensemble forecast', 'METR': 'Model Evaluation and Threat Research', 'AMIE': 'Articulate Medical Intelligence Explorer',
    'DLI': 'Deep Learning Institute', 'AWS': 'Amazon Web Services', 'ESM3': 'Evolutionary Scale Modeling 3',
}
SPECIAL = {   # whole tokens: how to write them out
    't-SNE': ('t-distributed stochastic neighbor embedding (t-SNE)', 'stochastic neighbor embedding'),
    'k-NN': ('k-nearest neighbors (k-NN)', 'nearest neighbor'),
    'SWE-bench': ('SWE-bench (a software-engineering benchmark)', 'software-engineering benchmark'),
    'RT-2': ('RT-2 (Robotics Transformer 2)', 'robotics transformer'),
    'Gemini CLI': ('Gemini CLI (a command-line interface)', 'command-line interface'),
    'FP-growth': ('frequent pattern growth (FP-growth)', 'frequent pattern growth'),
    'FP-tree': ('frequent pattern tree (FP-tree)', 'frequent pattern tree'),
    "ECMWF's ENS": ('ENS, from the European Centre for Medium-Range Weather Forecasts (ECMWF)', 'european centre'),
}
SKIP_TAGS = {'script', 'style', 'svg', 'code', 'pre', 'h1', 'h2', 'h3', 'button', 'output', 'label', 'select', 'textarea', 'td', 'th', 'kbd'}
SKIP_CLASSES = ('logo-grid', 'chat', 'prompt-anat', 'gs-', 'speaker')
VOID = {'br', 'img', 'input', 'meta', 'link', 'hr', 'source', 'wbr', 'col', 'area', 'base', 'embed', 'track', 'param'}
TAG = re.compile(r'<(/?)([a-zA-Z][a-zA-Z0-9-]*)((?:[^>"\']|"[^"]*"|\'[^\']*\')*)(/?)>')
MATH = re.compile(r'\\\(.*?\\\)|\$\$.*?\$\$', re.S)
GPT_NAME = re.compile(r'GPT-[\w.]+')

def segments(s):
    """Yield (start, end, notes_ok, slide_ok) text runs with their context."""
    s = re.sub(r'<!--.*?-->', lambda m: ' ' * len(m.group(0)), s, flags=re.S)   # comments are not text
    stack, pos = [], 0
    for m in TAG.finditer(s):
        if m.start() > pos:
            skip = any(t in SKIP_TAGS or c.get('skipcls') for t, c in stack)
            if not skip:
                notes_only = any(c.get('notes') for t, c in stack)
                hidden_on_slides = notes_only or any(t in ('aside', 'figcaption') or c.get('aside') for t, c in stack)
                yield pos, m.start(), True, not hidden_on_slides
        close, tag, attrs, selfclose = m.group(1), m.group(2).lower(), m.group(3), m.group(4)
        pos = m.end()
        if tag in VOID or selfclose: continue
        if close:
            while stack:
                t, _ = stack.pop()
                if t == tag: break
            continue
        cls = re.search(r'class="([^"]*)"', attrs); cls = cls.group(1).split() if cls else []
        ctx = {'notes': 'notes-only' in cls, 'aside': 'aside' in cls,
               'skipcls': any(c.startswith(k) for c in cls for k in SKIP_CLASSES)}
        ctx['raw'] = attrs
        if tag == 'script':   # skip straight to </script>
            end = s.find('</script>', m.end()); pos = end; continue
        stack.append((tag, ctx))

def find_uses(s):
    """Map key -> {'notes': first (start, end, token), 'slides': first ...} in document order."""
    uses = {}
    s = re.sub(r'<!--.*?-->', lambda m: ' ' * len(m.group(0)), s, flags=re.S)
    keys = sorted(list(CONCEPT) + list(NAME), key=len, reverse=True)
    for a, b, notes_ok, slide_ok in segments(s):
        text = s[a:b]
        masked = MATH.sub(lambda m: ' ' * len(m.group(0)), text)
        found = []
        for tok, (full, probe) in SPECIAL.items():
            for m in re.finditer(r'(?<![\w-])' + re.escape(tok) + r'(?![\w-])', masked): found.append((m.start(), m.end(), tok))
        if any(f[2] == "ECMWF's ENS" for f in found): pass
        for m in re.finditer(r'(?<![\w.-])([A-Z][A-Z0-9]*[A-Z0-9])(s?)(?![\w])', masked):
            k = m.group(1)
            if re.search(r'(Epoch|Google|Meta|Scale|Stability|Mistral|Allen|Character|Inflection|Perplexity)\s$', masked[:m.start()]): continue
            if k in ('SNE', 'NN', 'SWE', 'RT'): continue          # only inside the special tokens
            if k in CONCEPT or k in NAME:
                if any(f[0] <= m.start() < f[1] for f in found): continue
                found.append((m.start(), m.end(), k))
        for st, en, k in sorted(found):
            if (masked[:st].count('"') % 2) or (masked[:st].count('“') > masked[:st].count('”')): continue
            rec = uses.setdefault(k, {})
            if 'notes' not in rec: rec['notes'] = (a + st, a + en)
            if slide_ok and 'slides' not in rec: rec['slides'] = (a + st, a + en)
    return uses

def expansion_present(k, s, start, end):
    if s[start - 1:start] == '(' and s[end:end + 1] in (')', ','): return True
    probe = SPECIAL[k][1] if k in SPECIAL else (CONCEPT.get(k) or NAME.get(k))
    probe = probe.lower().replace('–', '-').split(',')[0]
    window = html.unescape(re.sub(r'<[^>]+>', ' ', s[max(0, start - 300):end + 160])).lower().replace('–', '-')
    window = re.sub(r'\s+', ' ', window)
    words = probe.split()
    key = ' '.join(words[:3]) if len(words) > 2 else probe
    return key in window

def replacement(k, s, start, end):
    tok = s[start:end]
    if k in SPECIAL: return SPECIAL[k][0]
    if k in NAME:
        if k == 'GPT':
            m = GPT_NAME.match(s, start)
            if m: return None   # handled by inserting after the full model name
        return f'{tok} ({NAME[k]})'
    full = CONCEPT[k]
    plural = tok.endswith('s') and tok[:-1] == k
    PLURAL = {'LSTM': 'long short-term memory networks', 'MSE': 'mean squared errors'}
    if plural: full = PLURAL.get(k, full + 's')
    raw = s[max(0, start - 60):start].rstrip()
    before = re.sub(r'<[^>]+>', '', raw).rstrip()
    block_start = re.search(r'<(p|li|div|td|th|dd|figcaption|h[1-6])\b[^>]*>$', raw)   # first word of a paragraph, list item, cell...
    if not before or before[-1] in '.!?>' or before.endswith('·') or block_start:
        full = full[0].upper() + full[1:]
    return f'{full} ({tok})'

def fix_article(s, st, rep):
    """Change a preceding 'a'/'an' to match the inserted expansion."""
    m = re.search(r'\b(a|an|A|An)(\s+)$', s[max(0, st - 6):st])
    if not m: return s, st
    want = 'an' if rep[0].lower() in 'aeiou' else 'a'
    if m.group(1).lower() == want: return s, st
    new = (want.capitalize() if m.group(1)[0].isupper() else want) + m.group(2)
    a = st - len(m.group(0))
    return s[:a] + new + s[st:], a + len(new)

def run(path, write):
    s = open(path).read(); uses = find_uses(s); edits = {}
    for k, rec in uses.items():
        for view in ('notes', 'slides'):
            if view not in rec: continue
            st, en = rec[view]
            if (st, en) in edits: continue
            if expansion_present(k, s, st, en): continue
            if view == 'slides' and rec.get('notes') == rec['slides']: continue
            rep = replacement(k, s, st, en)
            if rep is None:
                m = GPT_NAME.match(s, st); st, en = m.start(), m.end(); rep = f'{m.group(0)} ({NAME["GPT"]})'
            edits[(st, en)] = (k, view, rep)
    for (st, en), (k, view, rep) in sorted(edits.items(), reverse=True):
        ctx = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', s[max(0, st - 50):st]))[-45:]
        print(f'  {path.split("/")[-2]}/{path.split("/")[-1][:18]:18} {view:6} {k:6} …{ctx}[{rep}]')
        if write:
            s = s[:st] + rep + s[en:]
            s, _ = fix_article(s, st, rep)
    if write and edits: open(path, 'w').write(s)
    return len(edits)

if __name__ == '__main__':
    write = '--write' in sys.argv
    files = [a for a in sys.argv[1:] if not a.startswith('--')] or sorted(glob.glob('site/lectures/ch*/*.html'))
    print('total', sum(run(f, write) for f in files), 'definitions', 'inserted' if write else 'to insert')
