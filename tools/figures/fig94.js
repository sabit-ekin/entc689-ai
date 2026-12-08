// Figure data for Section 9.4 (physics-informed neural networks).
// Trains the same networks as the playground (site/js/widgets-ch09b.js) and prints SVG paths
// for the opening figure: exact curve, the 10 measurements and the data-only network.
// Run: node tools/figures/fig94.js
const path = require('path');
const P = require(path.join(__dirname, '../../site/js/widgets-ch09b.js'));
const X0 = 60, X1 = 620, Y0 = 30, Y1 = 250, YM = 1.6;
const X = t => +(X0 + (X1 - X0) * t).toFixed(1);
const Y = u => +(Y0 + (Y1 - Y0) * (YM - Math.max(-YM, Math.min(YM, u))) / (2 * YM)).toFixed(1);
const curve = f => { const pts = []; for (let i = 0; i <= 200; i++) { const t = i / 200; pts.push(`${X(t)},${Y(f(t))}`); } return 'M' + pts.join(' L'); };
const data = P.data(10, 0.36, 0, 7), colloc = P.linspace(0, 1, 60);
const plain = P.net(32, 1, false), pinn = P.net(32, 1, false);
for (let i = 0; i < P.STEPS; i++) { P.step(plain, { data, colloc, lam: 0, c: P.C, k: P.K }); P.step(pinn, { data, colloc, lam: 1, c: P.C, k: P.K }); }
console.log('exact:', curve(t => P.truth(t)));
console.log('plain:', curve(t => P.evalNet(plain, t)[0]));
console.log('pinn:', curve(t => P.evalNet(pinn, t)[0]));
console.log('points:', Array.from(data.t).map((t, i) => `<circle cx="${X(t)}" cy="${Y(data.u[i])}" r="5"/>`).join(''));
console.log('reach x:', X(0.36), 'y(0):', Y(0), 'y(1):', Y(1), 'y(-1):', Y(-1));
console.log('errors plain', P.error(plain).toFixed(3), 'pinn', P.error(pinn).toFixed(3));
let mx = 0; for (let i = 0; i <= 200; i++) { const t = .36 + .64 * i / 200; mx = Math.max(mx, Math.abs(P.evalNet(plain, t)[0])); } console.log('plain max |u| after reach', mx.toFixed(2));
const w = Math.sqrt(P.K - P.C * P.C / 4); console.log('omega', w.toFixed(3), 'period', (2 * Math.PI / w).toFixed(3), 'u(1)', P.truth(1).toFixed(3));
