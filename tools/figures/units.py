"""Helpers to rewrite units of a section file in place (used by the Chapter 3 slide-layout scripts).
    U = Units('lectures/ch03/01-what-is-ml.html'); U.replace(uid, html); U.after(uid, html); U.save()"""
import re
class Units:
    def __init__(self, path): self.p = path; self.s = open(path).read()
    def span(self, uid):
        m = re.search(r'<section class="unit[^"]*" data-id="%s"' % re.escape(uid), self.s)
        if not m: raise KeyError(uid)
        return m.start(), self.s.index('</section>', m.start()) + len('</section>')
    def get(self, uid): a, b = self.span(uid); return self.s[a:b]
    def replace(self, uid, html): a, b = self.span(uid); self.s = self.s[:a] + html.strip('\n') + self.s[b:]
    def after(self, uid, html): a, b = self.span(uid); self.s = self.s[:b] + '\n' + html.strip('\n') + self.s[b:]
    def has(self, uid):
        try: self.span(uid); return True
        except KeyError: return False
    def save(self): open(self.p, 'w').write(self.s)
IC = {  # line icons for .ccard (24x24, stroke only; colored by the card's palette class)
 'mail': '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 7l9 6 9-6"/>',
 'heart': '<path d="M12 20s-7-4.5-7-10a4 4 0 0 1 7-2.6A4 4 0 0 1 19 10c0 5.5-7 10-7 10z"/><path d="M8 12h2l1-2 2 4 1-2h2"/>',
 'car': '<path d="M5 15l1.6-5.2a2 2 0 0 1 1.9-1.4h7a2 2 0 0 1 1.9 1.4L19 15"/><rect x="3.5" y="15" width="17" height="4" rx="1.2"/><circle cx="7.5" cy="20" r="1.4"/><circle cx="16.5" cy="20" r="1.4"/>',
 'star': '<path d="M12 4l2.4 5 5.4.6-4 3.7 1.1 5.3L12 16l-4.9 2.6 1.1-5.3-4-3.7 5.4-.6z"/>',
 'search': '<circle cx="10.5" cy="10.5" r="6"/><path d="M15 15l5 5"/>',
 'mic': '<rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M9 21h6"/>',
 'card': '<rect x="3" y="6" width="18" height="12" rx="2"/><path d="M3 10h18M7 15h4"/>',
 'gear': '<circle cx="12" cy="12" r="3"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1"/>',
 'target': '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="4"/><circle cx="12" cy="12" r="1"/>',
 'docs': '<rect x="5" y="4" width="12" height="15" rx="1.5"/><path d="M8 8h6M8 11h6M8 14h4M19 7v13H8"/>',
 'bars': '<path d="M4 20h16"/><rect x="6" y="12" width="3" height="8"/><rect x="11" y="8" width="3" height="12"/><rect x="16" y="5" width="3" height="15"/>',
 'chat': '<path d="M4 5h16v10H9l-5 4z"/><path d="M8 9h8M8 12h5"/>',
 'scale': '<path d="M12 4v16M7 20h10M5 8h14M5 8l-2.5 6h5zM19 8l-2.5 6h5z"/>',
 'dbx': '<ellipse cx="12" cy="6" rx="7" ry="2.6"/><path d="M5 6v12c0 1.4 3.1 2.6 7 2.6s7-1.2 7-2.6V6"/><path d="M9.5 11.5l5 5M14.5 11.5l-5 5"/>',
 'bell': '<path d="M3 19c4 0 4-13 9-13s5 13 9 13"/><path d="M3 19h18"/>',
 'bowl': '<path d="M3 5c2 10 16 10 18 0"/><circle cx="12" cy="12.4" r="1.6"/>',
 'net': '<circle cx="5" cy="7" r="2"/><circle cx="5" cy="17" r="2"/><circle cx="12" cy="12" r="2"/><circle cx="19" cy="7" r="2"/><circle cx="19" cy="17" r="2"/><path d="M7 7.6l3.2 3.2M7 16.4l3.2-3.2M14 11l3.2-3M14 13l3.2 3"/>',
 'ruler': '<path d="M3 17L17 3l4 4L7 21z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
 'warn': '<path d="M12 4l9 16H3z"/><path d="M12 10v4M12 17v.5"/>',
 'check': '<circle cx="12" cy="12" r="9"/><path d="M7.5 12.5l3 3 6-6.5"/>',
 'cross': '<circle cx="12" cy="12" r="9"/><path d="M8.5 8.5l7 7M15.5 8.5l-7 7"/>',
 'tag': '<path d="M3 12V4h8l9 9-8 8z"/><circle cx="7.5" cy="8" r="1.4"/>',
 'robot': '<rect x="5" y="8" width="14" height="10" rx="2"/><circle cx="9.5" cy="13" r="1.3"/><circle cx="14.5" cy="13" r="1.3"/><path d="M12 8V5M10 5h4M3 12v3M21 12v3"/>',
 'game': '<rect x="3" y="8" width="18" height="10" rx="4"/><path d="M7 13h4M9 11v4"/><circle cx="15.5" cy="12" r=".8"/><circle cx="17.5" cy="14" r=".8"/>',
 'antenna': '<path d="M12 10v11M8 21h8"/><circle cx="12" cy="8" r="2"/><path d="M8 4.5a5.5 5.5 0 0 0 0 7M16 4.5a5.5 5.5 0 0 1 0 7M5 2a9.5 9.5 0 0 0 0 12M19 2a9.5 9.5 0 0 1 0 12"/>',
 'cluster': '<circle cx="7" cy="8" r="1.4"/><circle cx="9" cy="5.5" r="1.4"/><circle cx="5" cy="5" r="1.4"/><circle cx="16" cy="16" r="1.4"/><circle cx="18.5" cy="18" r="1.4"/><circle cx="19" cy="14.5" r="1.4"/><circle cx="7" cy="17" r="1.4"/><circle cx="5" cy="19" r="1.4"/>',
 'compress': '<path d="M4 4h16v6H4zM8 14h8v6H8z"/><path d="M12 10v4"/>',
 'cycle': '<path d="M20 12a8 8 0 0 1-14 5.3M4 12A8 8 0 0 1 18 6.7"/><path d="M18 3v4h-4M6 21v-4h4"/>',
 'clock': '<circle cx="12" cy="12" r="8.5"/><path d="M12 7v5l3.5 2"/>',
 'image': '<rect x="3" y="5" width="18" height="14" rx="2"/><circle cx="8.5" cy="10" r="1.8"/><path d="M3 17l5-4 4 3 3-2 6 4"/>',
 'table': '<rect x="3" y="5" width="18" height="14" rx="1.5"/><path d="M3 10h18M3 14.5h18M9 5v14M15 5v14"/>',
 'text': '<path d="M5 6h14M5 10h14M5 14h10M5 18h7"/>',
 'wave': '<path d="M2 12c2-6 4-6 6 0s4 6 6 0 4-6 6 0 2 3 2 3"/>',
 'lock': '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>',
 'eye': '<path d="M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12z"/><circle cx="12" cy="12" r="2.6"/>',
 'flask': '<path d="M9 3h6M10 3v6l-5 9a2 2 0 0 0 1.8 3h10.4a2 2 0 0 0 1.8-3l-5-9V3"/><path d="M7.5 15h9"/>',
 'cloud': '<path d="M7 18h10a4 4 0 0 0 .6-8A6 6 0 0 0 6 10.5 3.8 3.8 0 0 0 7 18z"/>',
 'copy': '<rect x="8" y="8" width="12" height="12" rx="1.5"/><path d="M16 8V5a1 1 0 0 0-1-1H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3"/>',
 'filter': '<path d="M3 5h18l-7 8v6l-4 2v-8z"/>',
}
def ic(name): return f'<svg class="ic" viewBox="0 0 24 24">{IC[name]}</svg>'
def card(col, icon, title, body, f=True):
    return f'<div class="ccard {col}{" f" if f else ""}">{ic(icon) if icon else ""}<b>{title}</b>{body}</div>'
