/* Slide fill audit (served at /__tools/fill_audit.js). In the page:
   await FillAudit.run(['1.1','1.2'])  ->  [{pid, k, title, fill, fit, kinds}]
   fill = how far down the slide the content reaches (0..1, footer excluded); fit = autofit percent. */
(function () {
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const D = () => window.CourseDebug;
  async function waitFor(fn, ms) { const t0 = Date.now(); while (Date.now() - t0 < ms) { if (fn()) return true; await sleep(100); } return false; }
  async function open(pid) {
    const [n, m] = pid.split('.');
    location.hash = `#lecture-${n}-${m}-slides`;
    const chap = document.getElementById('chap');
    await waitFor(() => chap.dataset.typeset === pid && D().units().length && D().slidesOn(), 20000);
    await sleep(500);
  }
  function measure(u) {
    const ur = u.getBoundingClientRect(), foot = u.querySelector(':scope > .slidefoot');
    const fh = foot ? foot.getBoundingClientRect().height : 0;
    const padB = parseFloat(getComputedStyle(u).paddingBottom) || 0;
    let bottom = ur.top, top = ur.bottom;
    [...u.children].forEach(c => {
      if (c.matches('.slidefoot, .ink-layer, .speaker, .aside, script') || getComputedStyle(c).display === 'none') return;
      const r = c.getBoundingClientRect(); if (!r.height) return;
      bottom = Math.max(bottom, r.bottom); top = Math.min(top, r.top);
    });
    const avail = ur.height - Math.max(fh, padB);
    return { fill: +((bottom - ur.top) / avail).toFixed(2), contentTop: Math.round(top - ur.top) };
  }
  async function run(pids) {
    const out = [];
    for (const pid of pids) {
      await open(pid);
      const units = D().units();
      for (let k = 0; k < units.length; k++) {
        D().show(k, 'all'); await sleep(260);
        const u = units[k], m = measure(u);
        const kinds = ['bench', 'cell', 'exercise', 'ccards', 'example', 'chat', 'logo-grid', 'tw', 'box', 'poll'].filter(c => u.querySelector('.' + c) || u.querySelector(`[data-widget="${c}"]`));
        if (u.querySelector('svg.fig')) kinds.push('svg' + (u.querySelector('svg.fig.big') ? '.big' : ''));
        if (u.querySelector('figure.photo')) kinds.push('photo');
        const h = u.querySelector(':scope > h3.sub'), hr = h && h.getBoundingClientRect(), ur = u.getBoundingClientRect();
        const tTop = h ? Math.round(hr.top - ur.top) : null, tFs = h ? Math.round(parseFloat(getComputedStyle(h).fontSize) * 10) / 10 : null;
        out.push({ tTop, tFs, grow: +(u.dataset.grow || 1), pid, k: k + 1, id: u.dataset.id, title: u.dataset.title || '', fill: m.fill, fit: +(u.dataset.fit || 100), kinds: kinds.join(','), head: u.classList.contains('section-head'), py: u.classList.contains('py') });
      }
    }
    return out;
  }
  window.FillAudit = { run, measure };
})();
