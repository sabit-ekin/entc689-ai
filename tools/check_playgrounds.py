# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scipy==1.12.0", "scikit-learn==1.4.2"]
# ///
"""Check the Playgrounds' algorithms (site/js/play/*-algo.js) against closed forms and reference libraries.

    uv run tools/check_playgrounds.py              # every lab that has tests
    uv run tools/check_playgrounds.py classify     # one lab

Each lab's algorithm file has no DOM, so node can load it. A lab's tests live in
tools/play_tests/test_<slug>.py: functions named test_* that get a bridge `js` and return nothing
(they raise AssertionError with a message when a check fails). js(code) runs `code` in node with
A = the lab's algorithm module and M = site/js/play/pgmath.js; the code ends by assigning `out`,
which comes back as Python data (JSON). The math the Inspector shows is read from these same objects.
"""
import importlib.util, json, os, subprocess, sys, glob, traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAY = os.path.join(ROOT, "site", "js", "play")


def bridge(slug):
    algo = os.path.join(PLAY, f"{slug}-algo.js")
    def js(code):
        script = (f"const A = require({json.dumps(algo)}); const M = require({json.dumps(os.path.join(PLAY, 'pgmath.js'))});\n"
                  "let out;\n" + code + "\nprocess.stdout.write(JSON.stringify(out, (k, v) => (typeof v === 'number' && !isFinite(v) ? String(v) : v)));")
        r = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise AssertionError("node failed:\n" + r.stderr[-2000:])
        return json.loads(r.stdout)
    return js


def main():
    want = sys.argv[1:]
    files = sorted(glob.glob(os.path.join(ROOT, "tools", "play_tests", "test_*.py")))
    total = failed = 0
    for f in files:
        slug = os.path.basename(f)[5:-3]
        if want and slug not in want:
            continue
        spec = importlib.util.spec_from_file_location("t_" + slug, f)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        js = bridge(slug)
        for name in sorted(n for n in dir(mod) if n.startswith("test_")):
            total += 1
            try:
                getattr(mod, name)(js)
                print(f"  ok    {slug}.{name}")
            except Exception as e:
                failed += 1
                msg = str(e) if isinstance(e, AssertionError) else traceback.format_exc()
                print(f"  FAIL  {slug}.{name}: {msg}")
    print(f"\n{total - failed} of {total} checks passed")
    sys.exit(1 if failed or not total else 0)


if __name__ == "__main__":
    main()
