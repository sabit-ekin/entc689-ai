"""Physics-informed networks lab (site/js/play/pinn-algo.js, on top of section 9.4's C9P in site/js/widgets-ch09b.js):
the exact motion against SciPy, the hand-written gradients against finite differences, the scaling of your own table,
and the training results the lab's text relies on."""
import json
import numpy as np
from scipy.integrate import solve_ivp


def test_truth_matches_ode_solver(js):
    t = np.linspace(0, 1, 41)
    sol = solve_ivp(lambda s, y: [y[1], -3 * y[1] - 225 * y[0]], (0, 1), [1, 0], t_eval=t, rtol=1e-11, atol=1e-12)
    r = js(f"out = {json.dumps(t.tolist())}.map(x => A.truth(x))")
    assert np.max(np.abs(np.array(r) - sol.y[0])) < 1e-7, np.max(np.abs(np.array(r) - sol.y[0]))


def test_gradients_match_finite_differences(js):
    # forward (start conditions on) and inverse with your-data scaling (start conditions off, c learned)
    code = """
    const P = A.P, res = [];
    for (const inv of [false, true]) {
      const R = A.setup({ problem: inv ? 'inv' : 'fwd', lam: 0.1, nd: 7, reach: 0.6, nc: 9, noise: 0.03, seed: 3,
        ext: inv ? { t: [0, .2, .45, .7, 1], u: [1, -.4, .3, -.1, .05], k: 180 } : null });
      const net = R.nets[inv ? 0 : 0]; if (inv) net.cc = 1.7;
      A.train(R, 40);                                  // away from the starting weights
      const o = A.opts(R, inv ? 0 : 1), g = P.lossGrad(net, o).g, h = 1e-6, L = () => P.lossGrad(net, o).L;
      let worst = 0;
      const chk = (get, set, an) => { const x = get(); set(x + h); const a = L(); set(x - h); const b = L(); set(x); const fd = (a - b) / (2 * h); worst = Math.max(worst, Math.abs(fd - an) / Math.max(1e-6, Math.abs(fd) + Math.abs(an))); };
      for (const key of ['w', 'b', 'v']) for (const j of [0, 5, 17, 31]) chk(() => net[key][j], v => (net[key][j] = v), g[key][j]);
      chk(() => net.c0, v => (net.c0 = v), g.c0);
      if (inv) chk(() => net.cc, v => (net.cc = v), g.cc);
      res.push(worst);
    }
    out = res;"""
    r = js(code)
    assert max(r) < 1e-5, r


def test_terms_add_up(js):
    r = js("""const R = A.setup({ problem: 'fwd', lam: 0.1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(R, 300);
      const t = A.terms(R.nets[1], R, 1), a = A.terms(R.nets[0], R, 0), g = A.P.lossGrad(R.nets[1], A.opts(R, 1));
      out = { t, a, gL: g.L };""")
    t, a = r["t"], r["a"]
    assert abs(t["L"] - (t["Ld"] + 0.1 * (t["Lr"] + t["Lic"]))) < 1e-12 and abs(t["L"] - r["gL"]) < 1e-12, r
    assert a["lam"] == 0 and abs(a["L"] - a["Ld"]) < 1e-15 and a["Lr"] > 0, a   # A is not trained on the equation, but the lab still shows its residual


def test_residual_by_hand(js):
    r = js("""const R = A.setup({ problem: 'fwd', lam: 1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(R, 200);
      const n = R.nets[1]; out = { at: A.at(n, 0.4, R), w: Array.from(n.w), b: Array.from(n.b), v: Array.from(n.v), c0: n.c0 };""")
    w, b, v = map(np.array, (r["w"], r["b"], r["v"]))
    t = 0.4
    s = np.tanh(w * t + b)
    u = v @ s + r["c0"]; du = v @ (w * (1 - s ** 2)); d2 = v @ (w ** 2 * (-2 * s) * (1 - s ** 2))
    a = r["at"]
    assert abs(a["u"] - u) < 1e-12 and abs(a["du"] - du) < 1e-10 and abs(a["d2"] - d2) < 1e-8, (a, u, du, d2)
    assert abs(a["r"] - (d2 + 3 * du + 225 * u) / 225) < 1e-10


def test_prepare_scales_a_table(js):
    # c = 5 per s, k = 400 per s², 0.8 s: scaled time τ = t/0.8 gives c S = 4 and k S² = 256 (k S² read from the zero crossings ≈ ω_d² S²)
    c, k, S = 5.0, 400.0, 0.8
    t = np.linspace(0, S, 60) + 2.0                       # starts at t0 = 2
    d = c / 2; w = np.sqrt(k - d * d)
    u = 2.5 * np.exp(-d * (t - 2)) * (np.cos(w * (t - 2)) + d / w * np.sin(w * (t - 2)))
    r = js(f"out = A.prepare({json.dumps(t[::-1].tolist())}, {json.dumps(u[::-1].tolist())})")   # unsorted on purpose
    assert abs(r["S"] - S) < 1e-12 and abs(r["t0"] - 2) < 1e-12 and abs(r["M"] - 2.5) < 1e-9, r
    assert abs(r["t"][0]) < 1e-12 and abs(r["t"][-1] - 1) < 1e-12 and abs(r["u"][0] - 1) < 1e-9
    assert abs(r["k"] - (w * S) ** 2) / (w * S) ** 2 < 0.02, (r["k"], (w * S) ** 2)
    assert abs(js("out = A.unscaleC(4, 0.8)") - 5) < 1e-12 and abs(js("out = A.unscaleK(256, 0.8)") - 400) < 1e-9
    assert "error" in js("out = A.prepare([0, 1, 2, 3, 4, 5, 6], [1, 2, 3, 2, 1, 0.5, 0.2])")   # never crosses 0


def test_training_results_the_lab_describes(js):
    # forward, the 9.4 defaults: physics helps past the measured stretch; inverse: c ≈ 3; the made-up spring: c ≈ 5
    r = js("""
      const F = A.setup({ problem: 'fwd', lam: 1, nd: 10, reach: .36, nc: 60, noise: 0 }); A.train(F, A.STEPS);
      const I = A.setup({ problem: 'inv', lam: 1, nd: 15, reach: 1, nc: 60, noise: .05 }); A.train(I, A.STEPS);
      const D = require(require('path').resolve('site/js/play/data-algo.js'));
      const tab = D.parse(A.springCSV()), t = tab.rows.map(r => +r[0]), u = tab.rows.map(r => +r[1]), p = A.prepare(t, u);
      const S = A.setup({ problem: 'inv', lam: 1, nc: 60, ext: p }); A.train(S, A.STEPS);
      out = { eA: A.exactRMSE(F.nets[0]), eB: A.exactRMSE(F.nets[1]), c: I.nets[0].cc, cs: A.unscaleC(S.nets[0].cc, p.S), rows: t.length, done: A.finished(F) };""")
    assert r["done"] and r["eB"] < 0.01 and r["eA"] > 0.2, r
    assert abs(r["c"] - 3) < 0.3, r
    assert r["rows"] == 40 and abs(r["cs"] - 5) < 0.5, r
