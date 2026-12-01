/* Chapter 3 animations (fifth file, Section 3.5).
     Widgets.c3complexity   model complexity growing: polynomials of degree 0, 1, ..., 14 are fitted to the
                            15 training points of Section 3.5 while the training and test error curves are drawn
   Contract: Widgets.NAME(el, ctx) -> { redraw(), onSlide?(), destroy?() }
   The animation plays once when it first scrolls into view (or when its slide opens), has a Replay button,
   and jumps straight to the end state when the reader prefers reduced motion.
   Pure logic lives in W.c3elib so it can be tested with node:  require('./widgets-ch03e.js') */
(function () {
  'use strict';
  const root = typeof window !== 'undefined' ? window : globalThis;
  const W = (root.Widgets = root.Widgets || {});
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  /* ---------------- pure logic ---------------- */
  // The data of the Section 3.5 Python cells (numpy default_rng(5)): the true trend sin(1.5 pi x) + 0.6 x plus
  // noise with standard deviation 0.25; 15 training points (full precision) and 500 test points (6 decimals).
  const TR_X = [0.02, 0.08857142857142858, 0.15714285714285714, 0.22571428571428573, 0.2942857142857143, 0.3628571428571429, 0.4314285714285715, 0.5, 0.5685714285714286, 0.6371428571428572, 0.7057142857142857, 0.7742857142857144, 0.842857142857143, 0.9114285714285715, 0.98];
  const TR_Y = [-0.09437454299484753, 0.12742263587325697, 0.7068658546939764, 1.1146756375220077, 1.4437013823499656, 1.2354782319838562, 1.015740898234259, 0.8109116923504779, 0.9743039626235732, 0.9296607461797943, 0.3086498179956974, -0.3294424017735727, -0.4719710131320773, 0.03270900335582766, -0.3568413544759279];
  const TE_X = [0.507068, 0.506385, 0.236194, 0.014536, 0.933224, 0.085826, 0.844927, 0.367881, 0.951023, 0.399425, 0.936442, 0.55616, 0.240135, 0.741422, 0.67439, 0.684205, 0.463824, 0.221889, 0.64094, 0.107089, 0.692222, 0.635387, 0.376513, 0.798523, 0.194025, 0.390459, 0.797934, 0.380475, 0.713258, 0.612518, 0.941001, 0.991677, 0.723676, 0.808844, 0.152865, 0.71289, 0.847624, 0.401226, 0.55325, 0.479488, 0.958523, 0.317278, 0.402085, 0.00092, 0.420185, 0.631436, 0.934961, 0.923677, 0.32735, 0.988861, 0.187675, 0.823252, 0.157259, 0.405099, 0.073473, 0.858039, 0.828798, 0.139789, 0.527106, 0.258141, 0.491776, 0.553206, 0.106262, 0.864376, 0.278696, 0.447123, 0.057259, 0.002745, 0.19516, 0.341675, 0.928113, 0.889728, 0.480501, 0.45476, 0.666993, 0.858755, 0.337298, 0.793655, 0.398987, 0.594054, 0.737467, 0.501357, 0.690776, 0.697313, 0.005713, 0.039066, 0.149038, 0.213635, 0.203215, 0.048966, 0.217211, 0.600947, 0.886075, 0.349504, 0.366405, 0.416742, 0.680342, 0.785274, 0.940958, 0.3757, 0.706774, 0.341634, 0.824002, 0.230649, 0.871014, 0.505105, 0.725344, 0.534993, 0.316121, 0.494302, 0.05045, 0.042993, 0.529963, 0.477174, 0.833137, 0.020123, 0.556884, 0.490637, 0.597997, 0.729579, 0.524741, 0.563038, 0.491784, 0.615207, 0.248127, 0.552613, 0.672387, 0.191113, 0.990367, 0.746459, 0.955331, 0.293946, 0.443493, 0.261439, 0.046692, 0.016677, 0.246748, 0.861263, 0.163694, 0.689623, 0.249382, 0.065583, 0.192487, 0.677926, 0.501656, 0.549031, 0.453164, 0.274348, 0.488348, 0.922446, 0.201495, 0.732734, 0.25113, 0.193416, 0.323845, 0.092779, 0.935374, 0.365134, 0.175838, 0.000001, 0.060428, 0.214651, 0.417654, 0.60157, 0.981031, 0.890477, 0.242254, 0.611545, 0.921542, 0.101602, 0.854039, 0.396071, 0.781687, 0.322597, 0.625723, 0.507016, 0.104421, 0.759802, 0.822944, 0.482985, 0.38801, 0.947492, 0.37431, 0.879619, 0.418574, 0.373516, 0.361428, 0.059997, 0.277319, 0.22948, 0.062344, 0.541569, 0.442201, 0.025108, 0.155919, 0.918707, 0.133605, 0.373328, 0.950777, 0.113356, 0.409828, 0.801114, 0.019083, 0.067824, 0.929928, 0.684232, 0.261038, 0.480239, 0.248948, 0.892439, 0.949808, 0.071027, 0.524084, 0.184038, 0.404382, 0.741195, 0.713328, 0.189815, 0.332278, 0.425267, 0.386285, 0.682142, 0.788353, 0.33543, 0.441217, 0.067304, 0.366807, 0.946958, 0.502178, 0.55719, 0.606116, 0.567179, 0.804457, 0.259576, 0.316581, 0.886823, 0.499931, 0.959838, 0.138942, 0.783159, 0.473016, 0.47385, 0.881075, 0.130645, 0.514447, 0.249576, 0.342829, 0.817323, 0.398161, 0.784412, 0.013489, 0.999338, 0.955266, 0.678501, 0.196815, 0.656831, 0.190226, 0.373414, 0.034978, 0.070231, 0.157737, 0.181855, 0.838449, 0.244052, 0.825425, 0.006192, 0.057876, 0.060892, 0.931642, 0.817268, 0.01558, 0.931543, 0.226545, 0.264533, 0.584387, 0.20475, 0.974929, 0.366258, 0.57106, 0.572496, 0.281658, 0.734587, 0.992277, 0.595669, 0.083752, 0.808056, 0.666792, 0.489816, 0.654304, 0.261352, 0.30382, 0.515319, 0.068417, 0.587985, 0.182388, 0.253872, 0.899938, 0.587892, 0.243884, 0.699024, 0.996621, 0.897589, 0.798816, 0.332563, 0.583109, 0.584988, 0.088474, 0.69269, 0.521113, 0.521942, 0.737271, 0.077411, 0.212588, 0.987778, 0.299748, 0.255264, 0.071817, 0.312445, 0.560502, 0.039111, 0.289027, 0.256365, 0.153987, 0.791895, 0.962255, 0.915536, 0.440809, 0.066334, 0.348985, 0.52455, 0.380251, 0.731156, 0.74313, 0.896666, 0.469156, 0.238446, 0.911151, 0.884305, 0.126794, 0.211416, 0.66007, 0.82078, 0.96018, 0.021136, 0.189185, 0.423008, 0.550851, 0.778429, 0.556714, 0.518633, 0.239264, 0.650133, 0.582367, 0.945658, 0.189755, 0.124764, 0.353514, 0.325621, 0.453039, 0.171529, 0.706821, 0.822651, 0.006288, 0.910266, 0.090571, 0.306273, 0.486352, 0.423962, 0.215341, 0.729354, 0.83914, 0.227542, 0.16477, 0.519016, 0.148593, 0.939594, 0.851247, 0.834823, 0.411624, 0.786825, 0.391738, 0.457858, 0.106162, 0.037419, 0.67041, 0.193253, 0.956423, 0.565003, 0.576473, 0.894501, 0.297535, 0.010779, 0.219726, 0.457816, 0.151905, 0.280727, 0.737656, 0.376931, 0.341541, 0.233586, 0.531558, 0.99541, 0.169073, 0.843551, 0.774858, 0.601012, 0.542947, 0.520017, 0.102801, 0.568943, 0.989031, 0.729137, 0.466575, 0.44281, 0.869782, 0.006272, 0.199953, 0.957489, 0.653544, 0.827685, 0.5338, 0.04121, 0.536227, 0.629816, 0.088431, 0.480642, 0.942707, 0.062216, 0.046145, 0.1031, 0.682065, 0.892924, 0.156244, 0.844723, 0.222011, 0.538258, 0.763779, 0.11767, 0.477356, 0.866617, 0.354965, 0.797416, 0.454374, 0.94328, 0.400562, 0.822695, 0.075647, 0.338977, 0.145662, 0.403751, 0.405313, 0.24053, 0.419067, 0.681635, 0.57756, 0.243424, 0.711346, 0.708829, 0.421823, 0.45942, 0.173169, 0.834711, 0.356648, 0.292979, 0.92867, 0.305436, 0.197974, 0.382422, 0.515681, 0.614154, 0.398428, 0.6842, 0.022976, 0.926575, 0.461238, 0.448642, 0.446711, 0.275788, 0.814876, 0.452866, 0.095601, 0.350147, 0.485021, 0.359548, 0.102514, 0.888841, 0.150984, 0.729038, 0.424376, 0.495447, 0.677158, 0.016977, 0.489605, 0.459183, 0.428938, 0.001177, 0.011277, 0.489871, 0.455692, 0.334731];
  const TE_Y = [1.32279, 0.697741, 0.900139, 0.363071, -0.318797, 0.449684, -0.732455, 0.742695, -0.220148, 1.276939, -0.46763, 0.727985, 0.617654, 0.192623, 0.626853, 0.738511, 1.107396, 0.947322, 0.231501, 0.853563, 0.72191, 0.374809, 1.277967, -0.08036, 0.765108, 0.573897, -0.19262, 1.355572, -0.150667, 0.410201, -1.217889, -0.083093, 0.293843, -0.124305, 0.683756, 0.052308, -0.264215, 1.112412, 0.77924, 1.05129, -0.374433, 1.57475, 0.826868, 0.070378, 1.013379, 0.25925, -0.984465, -0.230086, 0.948418, -0.595228, 1.001108, -0.452146, 0.773443, 1.165197, 0.581403, -0.019474, -0.413768, 0.92279, 0.900846, 1.120962, 0.973411, 1.032866, 0.238289, -0.221477, 1.4257, 1.054501, 0.805361, -0.171893, 0.96342, 1.08108, -0.543488, -0.615602, 0.91979, 1.098004, 0.195384, -0.053193, 1.579786, -0.471866, 1.398124, 0.736489, 0.173327, 1.616009, 0.599679, 0.355547, 0.073623, -0.334936, 0.928516, 0.786098, 0.98369, 0.28249, 1.224393, 1.172962, -0.081774, 1.525038, 1.149088, 1.287733, 0.536119, -0.419017, 0.113417, 1.026839, -0.0832, 1.612727, 0.348672, 0.847805, -0.451606, 1.770934, 0.19036, 0.406421, 1.033318, 1.522947, 0.43056, 0.415035, 1.224676, 1.234181, -0.289872, -0.291821, 0.940293, 0.752981, 0.662718, 0.585348, 1.07006, 0.821854, 1.045438, 0.791951, 1.299651, 0.514323, 0.42285, 1.327278, -0.216157, -0.110622, -0.574635, 0.643712, 0.93601, 1.50176, 0.228892, -0.12524, 0.921925, -0.304716, 0.768713, 0.217314, 0.880116, 0.502648, 1.287829, 0.211731, 0.867242, 1.153143, 0.750717, 0.978377, 0.943333, -0.338545, 0.8653, -0.088341, 1.154208, 0.609516, 0.757679, -0.027982, -0.205585, 0.773659, 0.954263, 0.167685, 0.518906, 0.93276, 1.035632, 0.684331, -0.555823, -0.657008, 1.368511, 0.40016, 0.069471, 0.650358, -0.373844, 1.303669, 0.26068, 0.847661, 0.335489, 0.725239, 0.576365, 0.132009, -0.170647, 0.86921, 1.067682, -0.104287, 1.485236, -0.282754, 0.843895, 1.363267, 1.28002, 0.378161, 1.564263, 1.22544, 0.083368, 0.639705, 1.481662, 0.184539, 0.985719, -0.402892, 0.431611, 1.287339, 0.001977, 0.67693, 0.915235, -0.17282, -0.005846, 0.41673, -0.113506, 0.841433, 1.177772, 0.973816, 1.114239, -0.311088, -0.484723, 0.400759, 0.960751, 0.602852, 1.348058, 0.034012, -0.012058, 1.040269, 1.101456, 1.622339, 1.343526, 0.378584, -0.235953, 1.121612, 1.372142, 0.201633, 1.418579, -0.90524, 1.071232, 1.051453, 0.749223, 0.81033, 0.149614, 0.901126, 0.959855, -0.28397, 1.326701, -0.279616, 0.662481, 0.041867, 1.204171, 0.780356, -1.002663, 0.418224, 0.611113, 0.946605, 0.922818, -0.359219, 1.31979, -0.012803, 0.08496, 0.034634, -0.499336, 0.277142, 1.25598, 0.184096, 0.509586, 1.555597, 0.292188, 0.540573, 0.954477, 1.115105, -0.314231, 1.065414, -0.437663, 0.093613, 0.388452, 0.232963, -0.195436, 0.604918, -0.177194, -0.153251, 1.277183, 1.403265, 0.55835, 1.27517, -0.212702, 1.208932, 0.725519, 0.867893, 1.407373, 0.382164, 0.204243, 0.634148, 0.627251, -0.202595, 0.633535, 1.105682, 0.340216, 0.807149, 1.019354, 1.062752, 0.764645, 0.947832, 0.606594, 0.999629, -0.304894, 0.718318, 1.106342, 0.490351, -0.323434, -0.497528, -0.565144, 1.133108, 0.330338, 0.700347, 0.548894, -0.031678, 0.917081, 0.861719, 0.592272, 0.515392, 0.494797, -0.300559, 1.263925, 1.027513, 0.271658, 1.321244, 0.969443, 0.30224, 0.888668, 1.010204, 0.349646, -0.473051, -0.565568, -0.655652, 1.015046, 0.94552, 1.307308, 0.690261, 0.638444, -0.096256, -0.29254, -0.923648, 1.234822, 0.894117, -0.287818, 0.417118, 0.675299, 0.964447, 0.483164, -0.269472, -0.644338, 0.027744, 1.146092, 1.067497, 0.476573, -0.377737, 0.541856, 0.92675, 1.138329, 0.559998, 1.006574, -0.476659, 1.078415, 0.688713, 1.363701, 0.715781, 1.411675, 0.424554, -0.059303, 0.005095, -0.074513, 0.066479, 0.500071, 0.911326, 1.075001, 1.058059, 1.361079, 0.548777, -0.042673, 0.909187, 0.816951, 1.211215, 0.530133, -0.597684, -0.0438, -0.029662, 1.119182, -0.13393, 0.707125, 1.400839, 0.511838, -0.161195, 0.100853, 0.680798, 0.019105, 0.971228, 0.422868, 0.120577, 1.498121, -0.20807, 0.326671, 1.347887, 0.596696, 1.103795, -0.01696, 1.51995, 1.573921, 1.234227, 0.87581, -0.337059, 0.971819, -0.62785, 0.287721, 0.585409, 0.942078, 0.984373, 0.754471, 1.053642, 0.148054, 0.060461, 0.865078, 1.17174, -0.456147, 0.252089, 0.731127, -0.367917, 0.693632, 0.067156, 0.962893, 0.576239, 1.226157, 0.131925, 0.554153, 1.108877, -0.465602, 0.174514, 0.262198, 0.633502, 0.413901, 0.010351, 1.022311, -0.375504, 0.818113, 1.112866, -0.148545, 0.648074, 1.193226, -0.021946, 1.346506, 0.271465, 1.009336, -0.221013, 1.036093, -0.120453, 0.435469, 0.981055, 0.080345, 1.43697, 1.287267, 1.095767, 1.006146, 0.265639, 0.878438, 1.073022, 0.518026, 0.267468, 0.972315, 1.266921, 0.683946, -0.146982, 0.764902, 1.079622, -0.238582, 1.020437, 0.923542, 1.358191, 0.986911, 1.067366, 1.134947, 0.290333, 0.088802, -0.871909, 0.724082, 1.265308, 1.053216, 1.482969, -0.166805, 1.081494, 0.756733, 1.282829, 1.453956, 0.950634, 0.642846, -0.155759, 0.889678, 0.443085, 1.429172, 1.0369, 0.226451, 0.34497, 1.057888, 1.356296, 1.508676, 0.070878, -0.149899, 0.986788, 1.326178, 1.159889];
  const DOM0 = 0.02, DOM1 = 0.98;                  // like numpy's Polynomial.fit: the training range is mapped to [-1, 1]
  const MAXDEG = 14;
  function chebRow(x, deg) {
    const t = (2 * x - DOM0 - DOM1) / (DOM1 - DOM0), T = [1];
    if (deg >= 1) T.push(t);
    for (let k = 2; k <= deg; k++) T.push(2 * t * T[k - 1] - T[k - 2]);
    return T;
  }
  // least squares in the Chebyshev basis by modified Gram-Schmidt QR with re-orthogonalization (stable up to interpolation)
  function polyFit(xs, ys, deg) {
    const m = xs.length, n = deg + 1, A = xs.map(x => chebRow(x, deg));
    const Q = [], R = Array.from({ length: n }, () => new Array(n).fill(0));
    for (let j = 0; j < n; j++) {
      const v = A.map(row => row[j]);
      for (let pass = 0; pass < 2; pass++) {
        for (let i = 0; i < j; i++) {
          let d = 0; for (let k = 0; k < m; k++) d += Q[i][k] * v[k];
          R[i][j] += d; for (let k = 0; k < m; k++) v[k] -= d * Q[i][k];
        }
      }
      let nr = 0; for (let k = 0; k < m; k++) nr += v[k] * v[k];
      nr = Math.sqrt(nr); R[j][j] = nr;
      Q.push(v.map(z => (nr > 1e-13 ? z / nr : 0)));
    }
    const c = new Array(n).fill(0);
    for (let j = n - 1; j >= 0; j--) {
      let s = 0; for (let k = 0; k < m; k++) s += Q[j][k] * ys[k];
      for (let i = j + 1; i < n; i++) s -= R[j][i] * c[i];
      c[j] = R[j][j] > 1e-13 ? s / R[j][j] : 0;
    }
    return c;
  }
  function polyEval(c, x) { const T = chebRow(x, c.length - 1); let s = 0; for (let k = 0; k < c.length; k++) s += c[k] * T[k]; return s; }
  function mse(c, xs, ys) { let s = 0; for (let i = 0; i < xs.length; i++) s += (polyEval(c, xs[i]) - ys[i]) ** 2; return s / xs.length; }
  // every degree 0..14: coefficients, training error, test error
  function allFits() {
    const out = [];
    for (let d = 0; d <= MAXDEG; d++) { const c = polyFit(TR_X, TR_Y, d); out.push({ deg: d, c, tr: mse(c, TR_X, TR_Y), te: mse(c, TE_X, TE_Y) }); }
    return out;
  }
  // the best degree (lowest test error) and the three regions; "about right" = within 15% of the lowest test error,
  // the same rule as the simulation c3fit of this section
  function regions(fits) {
    const best = fits.reduce((b, f) => (f.te < fits[b].te ? f.deg : b), 0), lim = 1.15 * fits[best].te;
    const good = fits.filter(f => f.te <= lim).map(f => f.deg);
    return { best, lo: Math.min(...good), hi: Math.max(...good) };
  }
  W.c3elib = { TR_X, TR_Y, TE_X, TE_Y, MAXDEG, chebRow, polyFit, polyEval, mse, allFits, regions };
  if (typeof document === 'undefined') { if (typeof module !== 'undefined') module.exports = W.c3elib; return; }

  const G = () => root.GD;
  let uid = 0;
  function whenSeen(el, cb) {
    if (!('IntersectionObserver' in root)) { cb(); return { disconnect() {} }; }
    const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { io.disconnect(); cb(); } }, { threshold: 0.35 });
    io.observe(el); return io;
  }
  if (!document.getElementById('c3e-style')) {
    const st = document.createElement('style'); st.id = 'c3e-style';
    st.textContent = `
.bench-b.c3e-one { grid-template-columns: minmax(0, 1fr); }
.c3e-one canvas { width: 100%; display: block; }
.c3e-row { display: grid; grid-template-columns: minmax(0, 1.4fr) minmax(0, 1fr); gap: .6em 1em; align-items: center; }
.c3e-row .btns { margin: 0; }
.c3e-note { font: 400 .84em/1.45 var(--ui); color: var(--ink-2); margin: .4em 0 0; }
.c3e-note b { color: var(--ink); }
@container (max-width: 560px) { .c3e-row { grid-template-columns: minmax(0, 1fr); } }
html.slides .c3e-note { display: none; }`;
    document.head.appendChild(st);
  }

  /* ====================================================================
     c3complexity: degree 0 -> 14, the fit on the left, the two error curves on the right
     ==================================================================== */
  W.c3complexity = function (el) {
    const fits = allFits(), R = regions(fits), N = MAXDEG + 1, id = 'c3e' + (++uid);
    const SHOW = TE_X.map((_, i) => i).filter(i => i % 5 === 0);          // 100 of the 500 test points are drawn
    const fmt = v => (v >= 10 ? v.toFixed(1) : v >= 1 ? v.toFixed(2) : v >= 0.001 ? v.toFixed(3) : v >= 1e-10 ? v.toFixed(4) : '0');
    const B = fits[R.best];
    el.innerHTML = `
      <div class="bench-h"><b>${esc(el.dataset.title || 'Model complexity growing')}</b></div>
      <div class="bench-b c3e-one">
        <canvas class="c3e-cv" id="${id}" role="img" aria-label="Left: the 15 training points and a polynomial fitted to them, its degree growing from 0 to 14. Right: its training error and test error, drawn one degree at a time. Training error falls at every step to 0 at degree 14. Test error is lowest at degree ${R.best}, ${B.te.toFixed(3)}, stays within 15 percent of it from degree ${R.lo} to ${R.hi}, then rises to ${fmt(fits[13].te)} at degree 13 and ${fmt(fits[14].te)} at degree 14. The end shows degree ${R.best} marked as the best model, with underfitting to its left and overfitting to its right."></canvas>
        <div class="c3e-row">
          <div class="metrics"><div><span>Degree</span><b class="m0">–</b></div><div><span>Training error</span><b class="m1">–</b></div><div><span>Test error</span><b class="m2">–</b></div></div>
          <div class="btns"><button class="btn primary" type="button" data-a="play">Replay</button><button class="btn" type="button" data-a="end">Show the end</button></div>
        </div>
        <p class="c3e-note">Blue dots: the 15 training points. Hollow orange dots: 100 of the 500 test points, never used for fitting. Each step adds one parameter to the polynomial.</p>
      </div>`;
    const $ = q => el.querySelector(q), cv = $('.c3e-cv');
    const STEP = 0.75, END = N + 0.6;                 // seconds per degree; t runs from 0 to END (in degrees)
    let t = END, raf = 0, last = 0, seen = null;
    const fine = Array.from({ length: 241 }, (_, k) => k / 240);
    const curveOf = c => fine.map(x => polyEval(c, x));
    const CURVES = fits.map(f => curveOf(f.c));
    function draw() {
      const done = t >= END - 1e-9, d = Math.min(MAXDEG, Math.floor(t)), a = t >= N ? 1 : Math.min(1, t - Math.floor(t));
      const shown = done ? B : fits[d], nPts = done ? N : (a >= 0.35 ? d + 1 : d);
      $('.m0').textContent = done ? `${R.best} (best)` : String(d);
      $('.m1').textContent = fmt(shown.tr); $('.m2').textContent = fmt(shown.te);
      if (!cv.offsetParent) return;
      const fs0 = parseFloat(getComputedStyle(cv).fontSize) || 16, cw = cv.clientWidth || 600;
      const cap = document.documentElement.classList.contains('slides') ? 12 : 15;   // em: keeps heading + widget on one 16:9 slide
      const side = cw >= fs0 * 30, aspect = side ? Math.max(2.25, cw / (fs0 * cap)) : Math.max(0.78, cw / (fs0 * 30));
      const F = G().fit(cv, aspect), ctx = F.ctx, w = F.w, h = F.h, fs = Math.max(10, Math.min(15, (side ? w / 2 : w) / 26));
      const css = n => G().css(n), font = wt => `${wt} ${fs}px ${css('--ui') || 'sans-serif'}`;
      const cTr = css('--p-blue'), cTe = css('--p-orange'), cIk = css('--ink'), cI2 = css('--ink-2'), cLn = css('--line'), cAx = css('--gray') || cI2;
      const regCol = k => (k < R.lo ? '--p-purple' : k > R.hi ? '--p-rose' : '--p-green');
      ctx.clearRect(0, 0, w, h);
      // panel boxes
      const gap = fs * 1.2, A = side ? { x: 4, y: fs * 1.7, w: w * 0.44 - 4, h: h - fs * 1.7 - 4 } : { x: 4, y: fs * 1.7, w: w - 8, h: h * 0.44 - fs * 1.7 };
      const E = side ? { x: A.x + A.w + gap + fs * 2.4, y: fs * 2.2, w: w - (A.x + A.w + gap + fs * 2.4) - 6, h: h - fs * 2.2 - fs * 2.6 }
                     : { x: fs * 2.8, y: A.y + A.h + fs * 3.2, w: w - fs * 2.8 - 6, h: h - (A.y + A.h + fs * 3.2) - fs * 2.6 };
      // ---- left: the fit ----
      const YR = [-1.0, 1.9], AX = x => A.x + 6 + x * (A.w - 12), AY = y => A.y + A.h - 6 - (y - YR[0]) / (YR[1] - YR[0]) * (A.h - 12);
      ctx.strokeStyle = cLn; ctx.lineWidth = 1; ctx.strokeRect(A.x + 0.5, A.y + 0.5, A.w, A.h);
      ctx.save(); ctx.beginPath(); ctx.rect(A.x + 1, A.y + 1, A.w - 2, A.h - 2); ctx.clip();
      ctx.strokeStyle = cTe; ctx.globalAlpha = 0.6; ctx.lineWidth = 1.2;
      for (const i of SHOW) { ctx.beginPath(); ctx.arc(AX(TE_X[i]), AY(TE_Y[i]), Math.max(2, fs * 0.18), 0, 7); ctx.stroke(); }
      ctx.globalAlpha = 1;
      let ys;
      if (done) ys = CURVES[R.best];
      else { const prev = CURVES[Math.max(0, d - 1)], cur = CURVES[d], b = d === 0 ? 1 : Math.min(1, a / 0.35), e = b * b * (3 - 2 * b); ys = cur.map((v, k) => prev[k] + (v - prev[k]) * e); }
      const kCol = done ? regCol(R.best) : '--ink';
      ctx.strokeStyle = css(kCol) || cIk; ctx.lineWidth = 2.8; ctx.beginPath();
      fine.forEach((x, k) => { const y = Math.max(-40, Math.min(40, ys[k])); k ? ctx.lineTo(AX(x), AY(y)) : ctx.moveTo(AX(x), AY(y)); });
      ctx.stroke();
      ctx.fillStyle = cTr; for (let i = 0; i < TR_X.length; i++) { ctx.beginPath(); ctx.arc(AX(TR_X[i]), AY(TR_Y[i]), Math.max(3, fs * 0.3), 0, 7); ctx.fill(); }
      ctx.restore();
      const dShow = done ? R.best : d;
      ctx.font = font(700); ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.fillStyle = done ? css(kCol) : cIk;
      ctx.fillText(done ? `the best: degree ${R.best}` : `degree ${dShow}: ${dShow + 1} parameter${dShow ? 's' : ''}`, A.x, A.y - fs * 0.5);
      // ---- right: the two error curves (linear axis, clipped at 0.42) ----
      const HI = 0.42, EX = k => E.x + fs * 0.6 + k * (E.w - fs * 1.2) / MAXDEG, EY = v => E.y + E.h - Math.min(v, 50 * HI) / HI * E.h;
      if (done) {   // regions
        [[-0.5, R.lo - 0.5, '--p-purple', 'underfitting'], [R.lo - 0.5, R.hi + 0.5, '--p-green', 'about right'], [R.hi + 0.5, MAXDEG + 0.5, '--p-rose', 'overfitting']].forEach(([p, q, col, lab]) => {
          const xa = Math.max(E.x, EX(p)), xb = Math.min(E.x + E.w, EX(q));
          ctx.fillStyle = css(col + '-soft'); ctx.fillRect(xa, E.y, xb - xa, E.h);
          ctx.fillStyle = css(col); ctx.font = font(700); ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
          const tw = ctx.measureText(lab).width;
          if (tw < xb - xa + fs) ctx.fillText(lab, (xa + xb) / 2, E.y - fs * 0.45);
        });
      }
      ctx.strokeStyle = cAx; ctx.lineWidth = 1.3; ctx.beginPath(); ctx.moveTo(E.x, E.y); ctx.lineTo(E.x, E.y + E.h); ctx.lineTo(E.x + E.w, E.y + E.h); ctx.stroke();
      ctx.font = font(500); ctx.fillStyle = cI2; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      [0, 0.1, 0.2, 0.3, 0.4].forEach(v => ctx.fillText(String(v), E.x - 4, EY(v)));
      ctx.textAlign = 'center'; ctx.textBaseline = 'top';
      for (let k = 0; k <= MAXDEG; k += (E.w < fs * 22 ? 2 : 1)) ctx.fillText(String(k), EX(k), E.y + E.h + 4);
      ctx.font = font(600); ctx.fillText('polynomial degree', E.x + E.w / 2, E.y + E.h + fs * 1.4);
      ctx.save(); ctx.beginPath(); ctx.rect(E.x, E.y - 1, E.w + 6, E.h + 2); ctx.clip();
      [['tr', cTr], ['te', cTe]].forEach(([key, col]) => {
        ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = 2.4; ctx.beginPath();
        for (let k = 0; k < nPts; k++) { const X = EX(k), Y = EY(fits[k][key]); k ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y); }
        ctx.stroke();
        for (let k = 0; k < nPts; k++) if (fits[k][key] <= HI) { ctx.beginPath(); ctx.arc(EX(k), EY(fits[k][key]), k === nPts - 1 && !done ? 4.6 : 3.2, 0, 7); ctx.fill(); }
      });
      ctx.restore();
      // points above the chart: an arrow at the top edge
      ctx.fillStyle = cTe; const off = [];
      for (let k = 0; k < nPts; k++) if (fits[k].te > HI) { off.push(k); const X = EX(k); ctx.beginPath(); ctx.moveTo(X, E.y - 2); ctx.lineTo(X - 5, E.y + 7); ctx.lineTo(X + 5, E.y + 7); ctx.fill(); }
      if (off.length) {
        ctx.font = font(600); ctx.textAlign = 'right'; ctx.textBaseline = 'top';
        // the label sits left of the line that leaves the chart between degree off[0] - 1 and off[0]
        const xr = EX(off[0] - 1) - 8, room = xr - E.x - fs, vals = off.map(k => fmt(fits[k].te));
        const lab = ['off the chart: ' + off.map((k, j) => `${vals[j]} at ${k}`).join(', '), 'off the chart: ' + vals.join(', '), vals.join(', ')]
          .find(l => ctx.measureText(l).width <= room);
        if (lab) ctx.fillText(lab, xr, E.y + (done ? fs * 0.6 : 4));
      }
      // legend and the best degree
      ctx.font = font(700); ctx.textBaseline = 'alphabetic';
      if (nPts <= 9) {   // a legend in the empty top-right corner until the curves can carry their own labels
        ctx.textAlign = 'right'; ctx.fillStyle = cTr; ctx.fillText('training error', E.x + E.w - 4, E.y + fs * 1.2);
        ctx.fillStyle = cTe; ctx.fillText('test error', E.x + E.w - 4, E.y + fs * 2.6);
      } else {
        ctx.textAlign = 'center'; ctx.fillStyle = cTe; ctx.fillText('test error', EX(10), EY(fits[10].te) - fs * 1.4);
        ctx.fillStyle = cTr; ctx.fillText('training error', EX(10.2), EY(0) - fs * 0.7);
      }
      if (done) {
        const X = EX(R.best), Y = EY(B.te), col = css('--p-green');
        ctx.strokeStyle = col; ctx.lineWidth = 2.4; ctx.beginPath(); ctx.arc(X, Y, 7.5, 0, 7); ctx.stroke();
        ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X, Y - 9); ctx.lineTo(X, EY(0.15)); ctx.stroke(); ctx.setLineDash([]);
        ctx.fillStyle = col; ctx.textAlign = 'center'; ctx.fillText(`best: degree ${R.best}`, X, EY(0.15) - fs * 0.5);
      }
    }
    const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
    function play() {
      stop();
      if (G().reducedMotion()) { t = END; draw(); return; }
      t = 0; last = 0;
      const step = ts => {
        if (!cv.offsetParent) { stop(); t = END; return; }
        if (!last) last = ts;
        t = Math.min(END, t + (ts - last) / 1000 / STEP); last = ts;
        draw();
        raf = t < END ? requestAnimationFrame(step) : 0;
      };
      raf = requestAnimationFrame(step);
    }
    $('[data-a=play]').onclick = play;
    $('[data-a=end]').onclick = () => { stop(); t = END; draw(); };
    draw();
    seen = whenSeen(el, () => { if (!G().reducedMotion()) play(); });
    return { redraw: draw, onSlide: draw, destroy() { stop(); seen && seen.disconnect(); } };
  };
})();
