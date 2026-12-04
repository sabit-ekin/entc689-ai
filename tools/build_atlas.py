#!/usr/bin/env python3
"""Build site/js/atlas-data.js (the AI and ML atlas, site/atlas.html) from tools/atlas/.

  tools/atlas/skeleton.json   domains, topics, concepts [id, name, level, needs]   (frozen ids)
  tools/atlas/text/*.json     per-domain text: {id: {d, x, ex, f, aka, rel, course, books, links}}
  tools/atlas/paths.json      curated learning paths
  tools/atlas/timeline.json   milestones

Checks: unique ids, every reference resolves, prerequisites have no cycles, path steps exist and come
after their prerequisites (a warning), course slugs exist in site/js/course-plan.js, text length caps,
no emoji, https links only. Errors stop the build; warnings are printed.

  python3 tools/build_atlas.py           build (missing text is allowed and reported)
  python3 tools/build_atlas.py --strict  also fail on missing text and on warnings
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / 'tools' / 'atlas'
OUT = ROOT / 'site' / 'js' / 'atlas-data.js'
COLORS = {'blue', 'teal', 'gold', 'green', 'purple', 'orange', 'rose', 'slate'}
KINDS = {'uses', 'extends', 'alternative', 'part-of', 'used-in', 'contrast', 'leads-to'}
BOOKS = {'mlr', 'bb', 'gbc', 'fos'}
CAPS = {'d': 240, 'x': 700, 'ex': 360, 'f': 200, 'fx': 260, 'aka': 120}
EMOJI = re.compile('[\U0001F300-\U0001FAFF☀-➿]')

errors, warns = [], []
def err(m): errors.append(m)
def warn(m): warns.append(m)


def course_slugs():
    txt = (ROOT / 'site' / 'js' / 'course-plan.js').read_text()
    return set(re.findall(r"slug:\s*'([a-z0-9-]+)'", txt))


def main(strict=False):
    sk = json.loads((SRC / 'skeleton.json').read_text())
    concepts, order = {}, []
    dom_ids = set()
    for d in sk['domains']:
        if d['id'] in dom_ids: err(f"duplicate domain {d['id']}")
        dom_ids.add(d['id'])
        if d['color'] not in COLORS: err(f"domain {d['id']}: color {d['color']}")
        tids = set()
        for t in d['topics']:
            if t['id'] in tids: err(f"domain {d['id']}: duplicate topic {t['id']}")
            tids.add(t['id'])
            for row in t['concepts']:
                cid, name, lvl, needs = row
                if not re.fullmatch(r'[a-z0-9]+(-[a-z0-9]+)*', cid): err(f'bad id {cid}')
                if cid in concepts: err(f'duplicate concept {cid}')
                if lvl not in (1, 2, 3): err(f'{cid}: level {lvl}')
                concepts[cid] = {'id': cid, 'n': name, 'l': lvl, 'needs': needs, 'dom': d['id'], 'top': t['id']}
                order.append(cid)
    for c in concepts.values():
        for n in c['needs']:
            if n not in concepts: err(f"{c['id']}: unknown prerequisite {n}")
            if n == c['id']: err(f"{c['id']}: needs itself")

    # cycles (depth-first search with colors)
    state = {}
    def visit(u, stack):
        state[u] = 1
        for v in concepts[u]['needs']:
            if v not in concepts: continue
            if state.get(v) == 1: err('prerequisite cycle: ' + ' -> '.join(stack + [u, v]))
            elif not state.get(v): visit(v, stack + [u])
        state[u] = 2
    for cid in order:
        if not state.get(cid): visit(cid, [])

    # text
    slugs = course_slugs()
    text = {}
    tdir = SRC / 'text'
    for f in sorted(tdir.glob('*.json')) if tdir.exists() else []:
        try:
            data = json.loads(f.read_text())
        except json.JSONDecodeError as e:
            err(f'{f.name}: {e}'); continue
        for cid, t in data.items():
            if cid.startswith('_'): continue
            if cid not in concepts: err(f'{f.name}: unknown concept {cid}'); continue
            if cid in text: err(f'{cid}: text in two files')
            text[cid] = t
            for k, v in t.items():
                if k in CAPS:
                    if not isinstance(v, str): err(f'{cid}.{k}: not a string')
                    elif len(v) > CAPS[k]: warn(f'{cid}.{k}: {len(v)} chars (cap {CAPS[k]})')
                    if isinstance(v, str) and EMOJI.search(v): err(f'{cid}.{k}: emoji')
                elif k == 'rel':
                    for r in v:
                        if len(r) != 3: err(f'{cid}: rel row {r}'); continue
                        if r[0] not in concepts: err(f'{cid}: rel to unknown {r[0]}')
                        if r[0] == cid: err(f'{cid}: rel to itself')
                        if r[1] not in KINDS: err(f'{cid}: rel kind {r[1]}')
                        if len(r[2]) > 160: warn(f'{cid}: rel reason {len(r[2])} chars')
                elif k == 'course':
                    for s in v:
                        if s not in slugs: err(f'{cid}: unknown course slug {s}')
                elif k == 'books':
                    for b in v:
                        if b not in BOOKS: err(f'{cid}: unknown book {b}')
                elif k == 'links':
                    for l in v:
                        if len(l) != 2 or not str(l[1]).startswith('https://'): err(f'{cid}: bad link {l}')
                else:
                    err(f'{cid}: unknown field {k}')
            if not t.get('d'): err(f'{cid}: no definition')
    missing = [c for c in order if c not in text]
    if missing:
        (err if strict else warn)(f'{len(missing)} concepts have no text yet: ' + ', '.join(missing[:12]) + (' ...' if len(missing) > 12 else ''))

    # paths
    pdata = json.loads((SRC / 'paths.json').read_text())
    pids = set()
    for p in pdata['paths']:
        if p['id'] in pids: err(f"duplicate path {p['id']}")
        pids.add(p['id'])
        seen = set()
        for i, s in enumerate(p['steps']):
            if s not in concepts: err(f"path {p['id']}: unknown step {s}"); continue
            if s in seen: err(f"path {p['id']}: {s} twice")
            later = [n for n in concepts[s]['needs'] if n in p['steps'][i + 1:]]
            if later: warn(f"path {p['id']}: {s} comes before its prerequisite {', '.join(later)}")
            seen.add(s)

    # timeline
    tl = json.loads((SRC / 'timeline.json').read_text())
    for e in tl['events']:
        if e[3] not in concepts: err(f'timeline {e[0]} {e[1]}: unknown concept {e[3]}')
    years = [e[0] for e in tl['events']]
    if years != sorted(years): err('timeline events are not in year order')

    for w in warns: print('warning:', w)
    for e in errors: print('ERROR:', e)
    if errors or (strict and warns):
        print(f'{len(errors)} errors, {len(warns)} warnings: not written'); return 1

    # leads-to (reverse of needs) is computed in the browser
    out = {
        'rows': sk['rows'],
        'domains': [{k: d[k] for k in ('id', 'name', 'color', 'grid', 'blurb') if k in d} | ({'rowspan': d['rowspan']} if 'rowspan' in d else {})
                    | {'topics': [{'id': t['id'], 'name': t['name'], 'c': [r[0] for r in t['concepts']]} for t in d['topics']]}
                    for d in sk['domains']],
        'concepts': {cid: {k: v for k, v in (concepts[cid] | text.get(cid, {})).items() if k != 'id' and v not in ([], '', None)} for cid in order},
        'paths': pdata['paths'],
        'eras': tl['eras'],
        'events': tl['events'],
    }
    js = ('/* AI and ML atlas data. GENERATED by tools/build_atlas.py from tools/atlas/: edit those files, not this one. */\n'
          'window.ATLAS = ' + json.dumps(out, ensure_ascii=False, separators=(',', ':')) + ';\n')
    OUT.write_text(js)
    n_text = len(order) - len(missing)
    print(f'wrote {OUT.relative_to(ROOT)}: {len(dom_ids)} domains, {len(order)} concepts ({n_text} with text), '
          f"{len(pdata['paths'])} paths, {len(tl['events'])} events, {len(js) // 1024} KB")
    return 0


if __name__ == '__main__':
    sys.exit(main('--strict' in sys.argv))
