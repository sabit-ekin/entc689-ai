# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "matplotlib", "scipy==1.12.0", "scikit-learn==1.4.2"]
# ///
"""Check section files before they are published.

    uv run tools/check_lecture.py                      # every section
    uv run tools/check_lecture.py site/lectures/ch04   # one chapter
    uv run tools/check_lecture.py path/to/file.html    # one file
    uv run tools/check_lecture.py --no-run ...         # structure only (fast)

What it checks
  structure  lecture-meta is valid JSON; unit ids are present and unique across the
             site; one section-head unit with an <h2> first; math delimiters balance;
             predict/poll answers are in range; widget names exist in site/js;
             cell and exercise ids are unique.
  python     every runnable cell runs without an error; every exercise FAILS at
             least one test on its starter and PASSES all tests on its solution.

The versions match the in-browser Python (numpy 1.26, scikit-learn 1.4) except
matplotlib, which is newer here: the browser run is the final proof.
"""
import json, os, re, subprocess, sys, textwrap, glob
from html.parser import HTMLParser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(ROOT, "site")

HARNESS = '''
_results = []
def check(name, cond, hint=""):
    try:
        ok = bool(cond)
    except Exception as e:
        ok, hint = False, f"{hint} ({type(e).__name__}: {e})"
    _results.append((name, ok, hint))
'''

CHILD = r'''
import sys, json, io, contextlib, traceback, signal, os, warnings
os.environ["MPLBACKEND"] = "Agg"
warnings.filterwarnings("ignore")
sys.path.insert(0, sys.argv[1])
jobs = json.load(sys.stdin)
out = []
def handler(signum, frame): raise TimeoutError("took longer than 60 s")
signal.signal(signal.SIGALRM, handler)
for job in jobs:
    ns = {"__name__": "__main__"}
    buf = io.StringIO(); err = None; results = None
    signal.alarm(60)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            for part in job["parts"]:
                exec(compile(part, "<cell>", "exec"), ns)
        results = ns.get("_results")
    except BaseException as e:
        err = "".join(traceback.format_exception_only(type(e), e)).strip()
        tb = traceback.extract_tb(e.__traceback__)
        line = next((f.lineno for f in reversed(tb) if f.filename == "<cell>"), None)
        if line: err += f" (line {line})"
    finally:
        signal.alarm(0)
    try:
        import matplotlib.pyplot as plt
        nfig = len(plt.get_fignums()); plt.close("all")
    except Exception:
        nfig = 0
    out.append({"id": job["id"], "err": err, "results": results, "stdout": buf.getvalue()[-400:], "figs": nfig})
print("\n@@RESULT@@" + json.dumps(out))
'''


class Units(HTMLParser):
    """Collect units and the things inside them."""
    VOID = {"br", "hr", "img", "input", "meta", "link", "line", "circle", "path", "rect", "ellipse", "polyline", "polygon", "use", "stop", "source", "col", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.units, self.stack, self.cur = [], [], None
        self.all_ids = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = (a.get("class") or "").split()
        if a.get("id"):
            self.all_ids.append(a["id"])
        if tag == "section" and "unit" in cls:
            self.cur = {"id": a.get("data-id"), "title": a.get("data-title"), "cls": cls, "h2": 0, "h3sub": 0,
                        "widgets": [], "cells": [], "exercises": [], "line": self.getpos()[0], "depth": len(self.stack)}
            self.units.append(self.cur)
        elif self.cur is not None:
            depth_in_unit = len(self.stack) - self.cur["depth"]
            if tag == "h2" and depth_in_unit == 1:
                self.cur["h2"] += 1
            if tag == "h3" and "sub" in cls and depth_in_unit == 1:
                self.cur["h3sub"] += 1
            if a.get("data-widget"):
                self.cur["widgets"].append({"name": a["data-widget"], "answer": a.get("data-answer"), "line": self.getpos()[0], "li": 0, "open": True, "depth": len(self.stack)})
            if tag == "li":
                for w in self.cur["widgets"]:
                    if w["open"]:
                        w["li"] += 1
            if "cell" in cls and a.get("data-cell"):
                self.cur["cells"].append({"id": a["data-cell"], "static": "data-static" in a})
            if "exercise" in cls and a.get("data-ex"):
                self.cur["exercises"].append(a["data-ex"])
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID and self.stack and self.stack[-1] == tag:
            self.stack.pop()

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if tag in self.stack:
            while self.stack and self.stack.pop() != tag:
                pass
        if self.cur is not None:
            for w in self.cur["widgets"]:
                if w["open"] and len(self.stack) <= w["depth"]:
                    w["open"] = False
            if tag == "section" and len(self.stack) <= self.cur["depth"]:
                self.cur = None


def widget_names():
    names = set()
    for f in glob.glob(os.path.join(SITE, "js", "*.js")):
        src = open(f, encoding="utf-8").read()
        names |= set(re.findall(r"(?:Widgets|W)\.(\w+)\s*=\s*function", src))
        names |= set(re.findall(r"(?:Widgets|W)\[['\"](\w+)['\"]\]\s*=", src))
    return names


def scripts(block, cls=None):
    pat = r'<script type="text/x-python"' + (rf'[^>]*class="{cls}"' if cls else r'(?![^>]*class=)') + r'[^>]*>(.*?)</script>'
    return [textwrap.dedent(m).strip("\n") + "\n" for m in re.findall(pat, block, re.S)]


def check_file(path, run, seen_ids, known_widgets):
    rel = os.path.relpath(path, ROOT)
    src = open(path, encoding="utf-8").read()
    errs, warns, jobs = [], [], []

    m = re.search(r'<script type="application/json" class="lecture-meta">(.*?)</script>', src, re.S)
    meta = {}
    if not m:
        warns.append("no lecture-meta block (symbols, glossary, references)")
    else:
        try:
            meta = json.loads(m.group(1))
        except Exception as e:
            errs.append(f"lecture-meta is not valid JSON: {e}")
    for r in meta.get("references", []):
        if not isinstance(r, dict) or not r.get("text"):
            errs.append("each reference needs a 'text' field")
        elif r.get("url") and not r["url"].startswith("https://"):
            errs.append(f"reference url must start with https:// : {r['url']}")

    p = Units()
    p.feed(src)
    if not p.units:
        errs.append("no <section class=\"unit\"> found")
    dup_dom = {i for i in p.all_ids if p.all_ids.count(i) > 1}
    if dup_dom:
        errs.append(f"duplicate id attributes: {sorted(dup_dom)}")
    heads = [u for u in p.units if u["h2"]]
    if len(heads) != 1 or (p.units and not p.units[0]["h2"]):
        errs.append("the first unit must be the section head with one direct <h2>; all other headings are <h3 class=\"sub\">")
    for u in p.units:
        where = f"unit at line {u['line']}"
        if not u["id"]:
            errs.append(f"{where}: missing data-id")
        elif u["id"] in seen_ids:
            errs.append(f"{where}: data-id '{u['id']}' already used in {seen_ids[u['id']]}")
        else:
            seen_ids[u["id"]] = rel
        if not u["title"]:
            errs.append(f"{where}: missing data-title")
        if not u["h2"] and u["h3sub"] != 1:
            warns.append(f"{where} ('{u['id']}'): expected exactly one direct <h3 class=\"sub\">, found {u['h3sub']}")
        for w in u["widgets"]:
            if w["name"] not in known_widgets:
                errs.append(f"line {w['line']}: widget '{w['name']}' is not defined in site/js")
            if w["name"] in ("predict", "poll"):
                if w["answer"] is None and w["name"] == "predict":
                    errs.append(f"line {w['line']}: predict needs data-answer")
                elif w["answer"] is not None and not (0 <= int(w["answer"]) < w["li"]):
                    errs.append(f"line {w['line']}: data-answer={w['answer']} but there are {w['li']} options (answers count from 0)")
    if re.search(r'<span class="no">\s*[\d.]+\s*</span>', src):
        warns.append("hard-coded heading numbers found; leave numbering to the app")
    body = re.sub(r"<script.*?</script>", "", src, flags=re.S)
    if body.count(r"\(") != body.count(r"\)"):
        errs.append(f"unbalanced inline math delimiters: {body.count(chr(92) + '(')} opening vs {body.count(chr(92) + ')')} closing")
    if body.count("$$") % 2:
        errs.append("odd number of $$ delimiters")
    # images: only credited, openly licensed files in site/img/ (see CLAUDE.md, "Images from other sources")
    credits_path = os.path.join(ROOT, "site", "img", "CREDITS.md")
    credits = open(credits_path, encoding="utf-8").read() if os.path.exists(credits_path) else ""
    for fm in re.finditer(r'<figure class="photo[^"]*">(.*?)</figure>|(<img\b[^>]*>)', body, re.S):
        if fm.group(2):
            errs.append("<img> outside <figure class=\"photo\">: images need a figure with a credit"); continue
        inner = fm.group(1)
        if 'class="credit"' not in inner:
            errs.append("photo figure without <span class=\"credit\">")
        for im in re.finditer(r'<img\b[^>]*>', inner):
            tag = im.group(0)
            src_m = re.search(r'src="([^"]+)"', tag)
            srcp = src_m.group(1) if src_m else ""
            if not srcp.startswith("img/"):
                errs.append(f"image {srcp!r} must live in site/img/")
            elif not os.path.exists(os.path.join(ROOT, "site", srcp)):
                errs.append(f"image file missing: site/{srcp}")
            elif os.path.basename(srcp) not in credits:
                errs.append(f"image {srcp} is not listed in site/img/CREDITS.md")
            for att in ("alt", "width", "height"):
                if not re.search(r'\s%s="[^"]*"' % att, tag):
                    errs.append(f"image {srcp} needs a {att} attribute")

    # python cells and exercises
    for cm in re.finditer(r'<div class="cell[^"]*"([^>]*)>(.*?)</div>', src, re.S):
        attrs, inner = cm.group(1), cm.group(2)
        cid = re.search(r'data-cell="([^"]+)"', attrs)
        if not cid:
            continue
        if "cell:" + cid.group(1) in seen_ids:
            errs.append(f"cell id '{cid.group(1)}' already used in {seen_ids['cell:' + cid.group(1)]}")
        seen_ids["cell:" + cid.group(1)] = rel
        if "data-static" in attrs:
            continue
        code = scripts(inner)
        if not code:
            errs.append(f"cell '{cid.group(1)}' has no <script type=\"text/x-python\">")
            continue
        jobs.append({"id": "cell:" + cid.group(1), "parts": [code[0]]})
    for em in re.finditer(r'<div class="exercise"([^>]*)>(.*?)(?=<div class="speaker"|</section>)', src, re.S):
        eid = re.search(r'data-ex="([^"]+)"', em.group(1))
        if not eid:
            errs.append("exercise without data-ex")
            continue
        eid = eid.group(1)
        if "ex:" + eid in seen_ids:
            errs.append(f"exercise id '{eid}' already used in {seen_ids['ex:' + eid]}")
        seen_ids["ex:" + eid] = rel
        st, te, so = scripts(em.group(2), "starter"), scripts(em.group(2), "tests"), scripts(em.group(2), "solution")
        if not (st and te and so):
            errs.append(f"exercise '{eid}' needs starter, tests and solution scripts")
            continue
        if "check(" not in te[0]:
            errs.append(f"exercise '{eid}': tests never call check(...)")
        jobs.append({"id": "starter:" + eid, "parts": [st[0], HARNESS, te[0]]})
        jobs.append({"id": "solution:" + eid, "parts": [st[0], so[0], HARNESS, te[0]]})

    if run and jobs:
        try:
            r = subprocess.run([sys.executable, "-c", CHILD, os.path.join(SITE, "py")], input=json.dumps(jobs), capture_output=True, text=True, timeout=60 * len(jobs) + 60)
            payload = r.stdout.split("@@RESULT@@")[-1] if "@@RESULT@@" in r.stdout else None
            if payload is None:
                errs.append("python runner crashed: " + (r.stderr.strip()[-300:] or "no output"))
            else:
                for res in json.loads(payload):
                    kind, name = res["id"].split(":", 1)
                    if kind == "cell":
                        if res["err"]:
                            errs.append(f"cell '{name}' raised: {res['err']}")
                    elif kind == "starter":
                        if res["err"]:
                            warns.append(f"exercise '{name}': the starter raises ({res['err']}); starters should run and simply fail tests")
                        elif res["results"] and all(ok for _, ok, _ in res["results"]):
                            errs.append(f"exercise '{name}': the STARTER passes every test, so the tests check nothing")
                    elif kind == "solution":
                        if res["err"]:
                            errs.append(f"exercise '{name}': the solution raises: {res['err']}")
                        elif not res["results"]:
                            errs.append(f"exercise '{name}': no check() results")
                        else:
                            bad = [n for n, ok, _ in res["results"] if not ok]
                            if bad:
                                errs.append(f"exercise '{name}': the solution FAILS: {bad}")
        except subprocess.TimeoutExpired:
            errs.append("python cells timed out")
    return rel, errs, warns, len(jobs)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    run = "--no-run" not in sys.argv
    targets = []
    for a in args or [os.path.join(SITE, "lectures")]:
        a = os.path.abspath(a)
        targets += sorted(glob.glob(os.path.join(a, "**", "*.html"), recursive=True)) if os.path.isdir(a) else [a]
    targets = [t for t in targets if not os.path.basename(t).startswith("_")]
    # ids must be unique across the whole site, so index the files we are not checking too
    seen = {}
    others = [t for t in sorted(glob.glob(os.path.join(SITE, "lectures", "**", "*.html"), recursive=True)) if t not in targets and not os.path.basename(t).startswith("_")]
    for o in others:
        s = open(o, encoding="utf-8").read()
        for kind, i in re.findall(r'data-(id|cell|ex)="([^"]+)"', s):
            seen.setdefault(i if kind == "id" else kind + ":" + i, os.path.relpath(o, ROOT))
    known = widget_names()
    plan = open(os.path.join(SITE, "js", "course-plan.js"), encoding="utf-8").read()
    total_e = total_w = 0
    for t in targets:
        rel, errs, warns, njobs = check_file(t, run, seen, known)
        m = re.match(r"\d+-(.+)\.html$", os.path.basename(t))
        if m and f"slug: '{m.group(1)}'" not in plan:
            errs.append(f"slug '{m.group(1)}' is not in site/js/course-plan.js")
        status = "FAIL" if errs else ("warn" if warns else "ok  ")
        print(f"{status}  {rel}  ({njobs} python runs{'' if run else ' skipped'})")
        for e in errs:
            print("   ERROR  " + e)
        for w in warns:
            print("   warn   " + w)
        total_e += len(errs); total_w += len(warns)
    print(f"\n{len(targets)} file(s): {total_e} error(s), {total_w} warning(s)")
    sys.exit(1 if total_e else 0)


if __name__ == "__main__":
    main()
