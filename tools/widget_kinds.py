"""Title every interactive widget as a Playground or an Explainer (instructor, Dec 2026).

    python3 tools/widget_kinds.py               rewrite the titles in place
    python3 tools/widget_kinds.py --check       list what would change; exit 1 if anything would
    python3 tools/widget_kinds.py --skip-dirty  leave files with uncommitted changes alone

A widget's frame keeps its "Interactive" tab (site/index.html). Its title says what kind it is:
  Playground · …  the student sets things up and runs them: sliders, dragging, typing, choosing
                  values or data, training or running something whose result depends on those choices.
  Explainer · …   the widget leads through one idea in order: Next/Previous, Step, Replay or Play of a
                  scripted story, or a switch between a few fixed views of the same idea.
Rules for the cases in between: an "Animation" stays an Explainer even when one slider tweaks it
(learning rate, k); stepping an algorithm on fixed data with no choices is an Explainer, and with a
choice that changes the result (k, a linkage, a dataset to train on) it is a Playground.
Only the "Simulation", "Animation" and "Interactive" prefixes of data-title on .bench widgets are
touched; Practice, Chart, Live data and Exercise titles stay as they are. Rewrites section files,
the template and the figure/section generators in tools/figures, so a regenerated section keeps the
new titles. Running it twice changes nothing. A widget missing from KIND stops the script: add it.
"""
import os, re, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P, E, PRACTICE = 'Playground', 'Explainer', 'Practice'
OLD = ('Simulation', 'Animation', 'Interactive')

KIND = {
    # Chapter 1
    'c1nest': E, 'c1cheat': E, 'c1timeline': E, 'c1booms': E, 'c1imagenet': E, 'c1everywhere': E,
    'c1atlas': E, 'c1family': E, 'c1million': E, 'c1nexttoken': P, 'c1fair': P, 'c1prompt': P, 'c1gpu': P,
    'c1hub': E, 'c1arena': P, 'c1pick': E, 'c1agent': E, 'c1agentlive': E, 'c1artifact': E,
    'c1vibe': E, 'c1repo': E, 'c1ensemble': E,
    # Chapter 2
    'c2vectors': P, 'c2matrix': P, 'c2eigen': P, 'c2lowrank': P, 'c2deriv': P, 'c2galton': E,
    'c2dist': P, 'c2lln': E, 'c2mle': P, 'c2kl': P,
    # Chapter 3
    'c3rules': P, 'c3sweep': E, 'c3project': E, 'c3rlloop': E, 'c3explore': P, 'c3bandit': P,
    'c3sort': PRACTICE, 'c3pipeline': E, 'c3drift': E, 'c3split': P, 'c3complexity': E, 'c3fit': P,
    # Chapter 4
    'gdstory': E, 'c4squares': E, 'c4lsq': P, 'c4search': P, 'c4gdsync': E, 'gdbench': P, 'c4sigmoid': P,
    'c4lrfit': E, 'logreg': P, 'c4softmax': P, 'c4metrics': P, 'c4cv': P, 'overfit': P,
    'c4valley': P, 'c4reg': P, 'c4knnwalk': E, 'c4knn': P, 'c4impurity': P, 'c4dtscan': E, 'c4tree': P,
    'c4bagwalk': E, 'c4svmlift': E, 'c4nbwalk': E, 'c4forest': P, 'c4boost': P, 'c4svm': P, 'c4nb': E, 'c4bv': P, 'c4lc': P, 'c4gallery': P,
    # Chapter 5
    'c5wcss': E, 'kmeans': P, 'c5elbow': P, 'c5quant': P, 'c5merge': P, 'c5cut': P, 'c5dbscan': P,
    'c5eps': P, 'c5soft': P, 'c5em': E, 'c5apriori': P, 'pca': P, 'c5scree': P, 'c5tsne': P,
    'c5anomaly': P,
    # Chapters 6 to 9
    'c6perceptron': P, 'c6xor': P, 'c6forward': P, 'nnplay': P, 'c6act': P, 'c6loss': P, 'c6bio': E, 'c6zoo': E,
    'c7graph': P, 'c7backprop': P, 'sgd': P, 'c7epochs': P, 'c7curves': P, 'c7depth': P,
    'c7init': P, 'c7race': P, 'c7sched': P, 'c8dropout': P, 'c8dd': P,
    'c9conv': P, 'c9pool': P, 'c9rnn': P, 'c9lstm': P, 'c9gnn': P, 'c9pinn': P,
    # Reinforcement learning
    'c10return': P, 'c10policy': P, 'c10sweep': P, 'c10vi': P, 'c10cliff': P, 'c10qlearn': P,
    'c10replay': P, 'c10dqn': P, 'c10reinforce': P, 'c10ppo': P, 'c10hack': P, 'c10sim2real': P,
    # Transformers and LLMs
    'c11next': E, 'c11pipe': E, 'c11bpe': E, 'c11lookup': E, 'c11embed': P, 'c11seq': E,
    'c11scale': P, 'c11attn': E, 'c11mha': E, 'c11split': P, 'c11pe': P, 'c11clock': P,
    'c11rope': P, 'c11block': E, 'c11ln': P, 'c11depth': P, 'c11params': P, 'c11mask': E,
    'c11gen': E, 'c11surp': P, 'c11train': P, 'c11forget': P, 'c11flow': E, 'c11lora': P,
    'c11beta': P, 'c11loop': E, 'c11beam': E, 'c11temp': P, 'c11filter': P, 'c11write': P,
    'c11kv': E, 'c11fit': P, 'c11quant': P, 'c11think': E, 'c11grpo': P, 'c11budget': P,
    'c11gpt': P, 'c11gptlook': P,
    # Generative models
    'c12fit': P, 'c12kl': P, 'c12push': E, 'c12latent': P, 'c12reparam': E, 'c12beta': P,
    'c12gan1d': P, 'c12ring': P, 'c12sched': P, 'c12diff': P, 'c12lang': P, 'c12guide': P,
    'c12pipe': E, 'c12strength': P, 'c12fid': P, 'c12pr': P,
    # Multimodal and agentic AI
    'c13apatch': P, 'c13aclip': P, 'c13azero': P, 'c13btokens': P, 'c13bspec': P, 'c13bvoice': P,
    'c13cmap': P, 'c13civf': P, 'c13chnsw': E, 'c13drag': E, 'c13dchunk': P, 'c13dhybrid': P,
    'c13eround': E, 'c13econnect': P, 'c13eskills': P, 'c13fflow': E, 'c13fvote': P, 'c13fmem': P,
    'c13gresearch': E, 'c13gteam': P, 'c13greliab': P, 'c13ginject': P,
    # new topics (Dec 2026)
    'c4xpshap': P, 'c4xpperm': E, 'c4xplime': P,
    'c4mdimb': P, 'c4mdleak': P, 'c7pvfed': P, 'c7pvdp': P, 'c7pvsgd': E,
    'c8calts': P, 'c8calcp': P, 'c1lawtier': P, 'c1lawlic': P,
    'c9tlstages': E, 'c9tlunfreeze': P, 'c9detladder': E, 'c9detnms': P, 'c9detap': P,
    'c9tsfc': P, 'c9tsbt': E, 'c9sslpipe': E, 'c9sslembed': P, 'c9depquant': P, 'c9depdrift': P,
    'c11moerouter': P, 'c11moessm': E,
}

BENCH = re.compile(r'<div\b[^>]*\bclass="[^"]*\bbench\b[^"]*"[^>]*>')
TITLE = re.compile(r'data-title="(' + '|'.join(OLD) + r') · ')


def targets():
    out = []
    for d, _, fs in os.walk(os.path.join(ROOT, 'site', 'lectures')):
        out += [os.path.join(d, f) for f in fs if f.endswith('.html')]
    fig = os.path.join(ROOT, 'tools', 'figures')
    if os.path.isdir(fig):
        out += [os.path.join(fig, f) for f in os.listdir(fig) if f.endswith(('.html', '.py'))]
    return sorted(out)


def dirty():
    r = subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True)
    return {os.path.join(ROOT, l[3:].strip()) for l in r.stdout.splitlines() if l[:2].strip() and not l.startswith('??')}


def main():
    check, skip = '--check' in sys.argv, '--skip-dirty' in sys.argv
    skipped = dirty() if skip else set()
    changed, missing, held = [], set(), []
    for path in targets():
        src = open(path, encoding='utf-8').read()
        n = 0

        def fix(m):
            nonlocal n
            tag = m.group(0)
            t = TITLE.search(tag)
            if not t:
                return tag
            w = re.search(r'data-widget="([^"]+)"', tag)
            kind = KIND.get(w.group(1)) if w else None
            if not kind:
                missing.add(w.group(1) if w else '(no data-widget) in ' + os.path.relpath(path, ROOT))
                return tag
            n += 1
            return tag[:t.start()] + f'data-title="{kind} · ' + tag[t.end():]

        new = BENCH.sub(fix, src)
        if new == src:
            continue
        rel = os.path.relpath(path, ROOT)
        if path in skipped:
            held.append(f'{rel} ({n})')
            continue
        changed.append(f'{rel} ({n})')
        if not check:
            open(path, 'w', encoding='utf-8').write(new)
    if missing:
        print('Not in KIND, add them first:', ', '.join(sorted(missing)))
    print(('Would change' if check else 'Changed'), len(changed), 'files' + (':' if changed else ''))
    for c in changed:
        print('  ', c)
    if held:
        print('Left alone (uncommitted changes):', ', '.join(held))
    sys.exit(1 if missing or (check and changed) else 0)


if __name__ == '__main__':
    main()
