"""Replace or insert units in a section file.
    python3 tools/unit_edit.py FILE EDITS.html
EDITS.html holds blocks separated by lines of the form
    @@ replace <unit-id>        the following <section> block replaces that unit
    @@ after <unit-id>          the following block(s) are inserted after that unit
    @@ delete <unit-id>
"""
import re, sys
path, edits = sys.argv[1], open(sys.argv[2]).read()
src = open(path).read()
def span(uid):
    m = re.search(r'<section class="unit[^"]*" data-id="%s"' % re.escape(uid), src)
    if not m: sys.exit("no unit " + uid)
    end = src.index("</section>", m.start()) + len("</section>")
    return m.start(), end
for part in re.split(r'^@@ ', edits, flags=re.M)[1:]:
    head, _, body = part.partition("\n")
    op, uid = head.split()
    body = body.strip("\n")
    a, b = span(uid)
    if op == "replace": src = src[:a] + body + src[b:]
    elif op == "after": src = src[:b] + "\n\n" + body + src[b:]
    elif op == "delete": src = src[:a] + src[b:].lstrip("\n")
    else: sys.exit("bad op " + op)
open(path, "w").write(src)
print("ok", path)
