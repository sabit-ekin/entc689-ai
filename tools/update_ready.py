"""Rewrite the `ready` list in site/js/course-plan.js from the section files that exist.
    python3 tools/update_ready.py
A section file lectures/chNN/MM-slug.html is section N.M. Its slug must match the plan."""
import glob, os, re, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plan_path = os.path.join(ROOT, "site", "js", "course-plan.js")
plan = open(plan_path, encoding="utf-8").read()
ready, problems = [], []
for f in sorted(glob.glob(os.path.join(ROOT, "site", "lectures", "ch*", "*.html"))):
    m = re.search(r"ch(\d+)[/\\](\d+)-(.+)\.html$", f)
    if not m:
        continue
    n, k, slug = int(m.group(1)), int(m.group(2)), m.group(3)
    # the slug must be the k-th section of chapter n in the plan
    ch = re.search(r"\{ n: %d,.*?sections: \[(.*?)\] \}" % n, plan, re.S)
    slugs = re.findall(r"slug: '([^']+)'", ch.group(1)) if ch else []
    if k < 1 or k > len(slugs) or slugs[k - 1] != slug:
        problems.append(f"{os.path.relpath(f, ROOT)}: expected slug '{slugs[k-1] if 0 < k <= len(slugs) else '?'}' for section {n}.{k}")
        continue
    ready.append(f"'{n}.{k}'")
if problems:
    print("\n".join(problems)); sys.exit(1)
new = re.sub(r"ready: \[[^\]]*\]", "ready: [" + ", ".join(ready) + "]", plan)
open(plan_path, "w", encoding="utf-8").write(new)
print(f"{len(ready)} sections ready:", " ".join(r.strip("'") for r in ready))
