import re, sys
FILES = {1: '01-vectors-matrices', 2: '02-eigen-svd', 3: '03-calculus', 4: '04-probability', 5: '05-likelihood-entropy'}
class Sec:
    def __init__(self, n): self.p = f'lectures/ch02/{FILES[n]}.html'; self.s = open(self.p).read(); self.n = n
    def span(self, uid):
        a = self.s.index(f'data-id="c02-s0{self.n}-{uid}"'); return a, self.s.index('</section>', a)
    def edit(self, uid, fn):
        a, b = self.span(uid); seg = fn(self.s[a:b]); self.s = self.s[:a] + seg + self.s[b:]
    def hide(self, uid, start):
        """Turn the slide-visible element that starts with `start` into notes-only (lists: every item)."""
        def fn(seg):
            i = seg.index(start); assert seg.count(start) == 1, (uid, start)
            if start.startswith('  <ul>'):
                j = seg.index('  </ul>', i) + 7
                block = seg[i:j].replace('  <ul>', '  <ul class="notes-only">', 1).replace('<li class="f">', '<li>')
                return seg[:i] + block + seg[j:]
            k = seg.index('>', i)
            tag = seg[i:k]
            new = re.sub(r'class="([^"]*)\bf\b([^"]*)"', lambda m: 'class="' + (m.group(1) + 'notes-only' + m.group(2)).strip() + '"', tag, count=1)
            assert new != tag, (uid, tag)
            return seg[:i] + new + seg[k:]
        self.edit(uid, fn)
    def line(self, uid, html):
        def fn(seg):
            k = seg.index('</h3>') + 5
            return seg[:k] + f'\n  <p class="f slides-only">{html}</p>' + seg[k:]
        self.edit(uid, fn)
    def big(self, uid):
        def fn(seg):
            i = seg.index('<svg class="fig'); k = seg.index('"', i + 12)
            cls = seg[i + 12:k]
            if 'big' in cls.split(): return seg
            return seg[:i + 12] + cls + ' big' + seg[k:]
        self.edit(uid, fn)
    def save(self): open(self.p, 'w').write(self.s)
