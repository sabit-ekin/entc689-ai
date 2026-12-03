"""Check every reference URL in the section files (and URLs inside read-only listings),
and every link on the Resources page (site/js/resources-data.js).
    python3 tools/check_links.py
Prints each URL that does not answer 200, with the files that cite it."""
import glob, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
urls = {}
nrefs = 0
for f in sorted(glob.glob(os.path.join(ROOT, "site", "lectures", "ch*", "*.html"))):
    src = open(f, encoding="utf-8").read()
    m = re.search(r'<script type="application/json" class="lecture-meta">(.*?)</script>', src, re.S)
    if m:
        try:
            for r in json.loads(m.group(1)).get("references", []):
                nrefs += 1
                if r.get("url"):
                    urls.setdefault(r["url"], set()).add(os.path.relpath(f, ROOT))
        except Exception as e:
            print("bad meta", f, e)
    body = re.sub(r'<script type="application/json".*?</script>', "", src, flags=re.S)
    for u in re.findall(r'href="(https?://[^"]+)"', body):
        urls.setdefault(u, set()).add(os.path.relpath(f, ROOT))
# The Resources page: every URL in js/resources-data.js
rf = os.path.join(ROOT, "site", "js", "resources-data.js")
if os.path.exists(rf):
    for u in re.findall(r"'(https?://[^']+)'", open(rf, encoding="utf-8").read()):
        urls.setdefault(u, set()).add("site/js/resources-data.js")
def status(u):
    try:
        out = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-L", "--max-time", "25", "-A", "Mozilla/5.0 (link check)", u], capture_output=True, text=True, timeout=40).stdout.strip()
    except Exception:
        out = "ERR"
    return u, out
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(status, sorted(urls)))
# Sites that refuse automated requests (bot protection) but work in a browser; checked by hand.
BOT_PROTECTED = {"arena.ai"}
host = lambda u: u.split("/")[2].removeprefix("www.")
bad = [(u, s) for u, s in res if s != "200" and not (s == "403" and host(u) in BOT_PROTECTED)]
print(f"{nrefs} references, {len(urls)} distinct URLs, {len(bad)} not answering 200")
for u, s in bad:
    print(f"  {s}  {u}\n        cited in: {', '.join(sorted(urls[u]))}")
sys.exit(1 if bad else 0)
