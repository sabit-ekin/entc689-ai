/* Logo tiles for tools and companies.
   Markup (in a section file):
     <div class="logo-grid" data-widget="logos">
       <a href="https://pytorch.org/" data-logo="pytorch"><b>PyTorch</b><span>Deep-learning framework</span></a>
     </div>
   Each element with data-logo inside the widget gets a tile (brand-colored icon on a light tile,
   or on a dark tile when the brand color is too light to read on white). Logo shapes come from
   js/logo-data.js (Simple Icons, CC0). A tool missing there uses its official logo, saved in img/logos/
   and listed in IMG below and in img/CREDITS.md (instructor, Nov 2026); a lettered badge is the last resort.
   Links open in a new tab. */
(function () {
  'use strict';
  const W = (window.Widgets = window.Widgets || {});
  const NS = 'http://www.w3.org/2000/svg';
  // official logos (key: data-logo value; value: file in img/logos/)
  const IMG = {
    artificialanalysis: 'artificialanalysis.svg', arena: 'arena.svg', epochai: 'epochai.svg'
  };
  function lum(hex) {
    const v = [0, 2, 4].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(c => (c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4)));
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
  }
  function tile(key) {
    const L = (window.LOGO_DATA || {})[key];
    const t = document.createElement('span');
    t.className = 'lt';
    t.setAttribute('aria-hidden', 'true');
    if (IMG[key]) {
      const im = document.createElement('img');
      im.src = 'img/logos/' + IMG[key]; im.alt = ''; im.width = 24; im.height = 24; im.decoding = 'async';
      t.classList.add('img'); if (L) t.title = L.t;
      t.appendChild(im);
      return t;
    }
    if (!L) { t.textContent = '?'; return t; }
    t.title = L.t;
    if (L.d) {
      if ((1.05) / (lum(L.c) + 0.05) < 1.9) t.classList.add('dark');
      const s = document.createElementNS(NS, 'svg');
      s.setAttribute('viewBox', '0 0 24 24');
      const p = document.createElementNS(NS, 'path');
      p.setAttribute('d', L.d);
      p.setAttribute('fill', '#' + L.c);
      s.appendChild(p);
      t.appendChild(s);
    } else {
      const m = document.createElement('span');
      m.className = 'mono';
      m.textContent = L.m;
      m.style.background = '#' + L.c;
      t.appendChild(m);
    }
    return t;
  }
  W.logos = function (el) {
    el.querySelectorAll('[data-logo]').forEach(a => {
      if (a.querySelector(':scope > .lt')) return;
      a.prepend(tile(a.dataset.logo));
      if (a.tagName === 'A') { a.target = '_blank'; a.rel = 'noopener'; }
    });
    return { redraw() {} };
  };
  window.Logos = { tile };
})();
