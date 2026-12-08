"""Count what the course holds, for the "What is inside" showcase on the home page.

    python3 tools/count_inside.py          rewrite site/data/inside.json
    python3 tools/count_inside.py --check  exit 1 if the file is out of date

Reads the section files, the Playgrounds catalog and the AI Atlas data. Run it after adding
sections, widgets, questions or labs (before publishing), so the home page never shows a stale number.
"""
import glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, 'site')
OUT = os.path.join(SITE, 'data', 'inside.json')


def count():
    c = dict(sections=0, slides=0, examples=0, simulations=0, animations=0, interactives=0,
             cells=0, listings=0, exercises=0, practice=0, polls=0, predict=0, figures=0)
    for f in sorted(glob.glob(os.path.join(SITE, 'lectures', 'ch*', '*.html'))):
        t = open(f, encoding='utf-8').read()
        c['sections'] += 1
        c['slides'] += len(re.findall(r'<section class="unit[" ]', t))
        c['examples'] += len(re.findall(r'<div class="example[" ]', t))
        for tag in re.findall(r'<div[^>]*class="bench[" ][^>]*>', t):
            title = (re.search(r'data-title="([^"]*)"', tag) or [None, ''])[1]
            c['interactives'] += 1
            if title.startswith('Playground'):
                c['simulations'] += 1
            elif title.startswith('Explainer'):
                c['animations'] += 1
        for tag in re.findall(r'<div class="cell[^"]*"[^>]*>', t):
            c['listings' if 'data-static' in tag else 'cells'] += 1
        c['exercises'] += len(re.findall(r'<div class="exercise"', t))
        c['practice'] += len(re.findall(r'<div class="pq"', t))
        c['polls'] += len(re.findall(r'data-widget="poll"', t))
        c['predict'] += len(re.findall(r'data-widget="predict"', t))
        c['figures'] += len(re.findall(r'<svg class="fig[" ]', t)) + len(re.findall(r'<figure class="photo', t))
    cat = open(os.path.join(SITE, 'js', 'play', 'catalog.js'), encoding='utf-8').read()
    # every lab on the Playgrounds tab, coming-soon cards included (instructor, Dec 8, 2026); playgrounds_open = ready ones
    c['playgrounds'] = len(re.findall(r"slug: '[\w-]+', ready: (?:true|false)", cat))
    c['playgrounds_open'] = len(re.findall(r"slug: '[\w-]+', ready: true", cat))
    at = open(os.path.join(SITE, 'js', 'atlas-data.js'), encoding='utf-8').read()
    atlas = json.loads(at[at.index('{'):at.rindex('}') + 1])
    c['concepts'], c['paths'] = len(atlas['concepts']), len(atlas['paths'])
    plan = open(os.path.join(SITE, 'js', 'course-plan.js'), encoding='utf-8').read()
    c['chapters'] = len({int(m) for m in re.findall(r"'(\d+)\.\d+'", plan[plan.find('ready'):])}) or None
    return c


def main():
    c = count()
    text = json.dumps(c, indent=1) + '\n'
    if '--check' in sys.argv:
        old = open(OUT, encoding='utf-8').read() if os.path.exists(OUT) else ''
        if old != text:
            print('site/data/inside.json is out of date: run python3 tools/count_inside.py')
            sys.exit(1)
        print('inside.json is up to date')
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w', encoding='utf-8').write(text)
    print(text)


if __name__ == '__main__':
    main()
