# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==1.26.4", "scikit-learn==1.4.2"]
# ///
"""Train a tiny autoencoder and a tiny VAE (2-D latent space) on the 8 x 8 digits that ship with
scikit-learn, and write site/js/data-ch12-digits.js for the Chapter 12 widgets.

    uv run tools/figures/ch12_digits.py

Data: the UCI "Optical Recognition of Handwritten Digits" set (Alpaydin and Kaynak, 1998), CC BY 4.0,
as bundled with scikit-learn (load_digits: 1,797 images, 8 x 8 pixels, values 0 to 16).
Everything is seeded, so a re-run writes the same file.
Networks (NumPy, hand-written backpropagation, Adam):
  encoder 64 -> 64 (ReLU) -> 2            (VAE: -> mean 2 and log-variance 2)
  decoder 2 -> 64 (ReLU) -> 64 (sigmoid)
  loss    binary cross-entropy summed over the 64 pixels (+ beta * KL for the VAE)
The browser only needs the decoders (to turn a point of the latent space into an image) and the
latent codes of held-out digits (to draw the map). The encoders are written too, for the Python cells.
"""
import json, os
import numpy as np
from sklearn.datasets import load_digits

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '../../site/js/data-ch12-digits.js')

d = load_digits()
X_all = (d.data / 16.0).astype(np.float64)
y_all = d.target
rng = np.random.default_rng(11)
perm = rng.permutation(len(X_all))
test_idx, train_idx = perm[:400], perm[400:]
Xtr, Xte, yte = X_all[train_idx], X_all[test_idx], y_all[test_idx]

H = 64

def init(shape, rng):
    return rng.normal(0, np.sqrt(2.0 / shape[0]), shape)

def make(vae, rng):
    p = {'W1': init((64, H), rng), 'b1': np.zeros(H),
         'V1': init((2, H), rng), 'c1': np.zeros(H),
         'V2': init((H, 64), rng) * 0.5, 'c2': np.zeros(64)}
    if vae:
        p.update(Wm=init((H, 2), rng) * 0.5, bm=np.zeros(2), Wv=init((H, 2), rng) * 0.1, bv=np.zeros(2))
    else:
        p.update(W2=init((H, 2), rng) * 0.5, b2=np.zeros(2))
    return p

def sig(a):
    return 1 / (1 + np.exp(-np.clip(a, -30, 30)))

def encode(p, X):
    h = np.maximum(0, X @ p['W1'] + p['b1'])
    if 'W2' in p:
        return h, h @ p['W2'] + p['b2'], None
    return h, h @ p['Wm'] + p['bm'], h @ p['Wv'] + p['bv']

def decode(p, z):
    g = np.maximum(0, z @ p['V1'] + p['c1'])
    return g, sig(g @ p['V2'] + p['c2'])

def step(p, X, beta, rng):
    n = len(X)
    h, mu, lv = encode(p, X)
    if lv is None:
        z = mu
    else:
        eps = rng.standard_normal(mu.shape)
        z = mu + np.exp(0.5 * lv) * eps
    g, xh = decode(p, z)
    xc = np.clip(xh, 1e-7, 1 - 1e-7)
    rec = -np.sum(X * np.log(xc) + (1 - X) * np.log(1 - xc)) / n
    kl = 0.0 if lv is None else -0.5 * np.sum(1 + lv - mu ** 2 - np.exp(lv)) / n
    gr = {}
    dl = (xh - X) / n
    gr['V2'] = g.T @ dl; gr['c2'] = dl.sum(0)
    dg = (dl @ p['V2'].T) * (g > 0)
    gr['V1'] = z.T @ dg; gr['c1'] = dg.sum(0)
    dz = dg @ p['V1'].T
    if lv is None:
        dmu = dz
        gr['W2'] = h.T @ dmu; gr['b2'] = dmu.sum(0)
        dh = dmu @ p['W2'].T
    else:
        dmu = dz + beta * mu / n
        dlv = dz * eps * 0.5 * np.exp(0.5 * lv) + beta * 0.5 * (np.exp(lv) - 1) / n
        gr['Wm'] = h.T @ dmu; gr['bm'] = dmu.sum(0)
        gr['Wv'] = h.T @ dlv; gr['bv'] = dlv.sum(0)
        dh = dmu @ p['Wm'].T + dlv @ p['Wv'].T
    dh = dh * (h > 0)
    gr['W1'] = X.T @ dh; gr['b1'] = dh.sum(0)
    return rec, kl, gr

def train(vae, beta=1.0, epochs=400, seed=0):
    rng = np.random.default_rng(seed)
    p = make(vae, rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    t = 0
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        for i in range(0, len(order), 128):
            t += 1
            rec, kl, gr = step(p, Xtr[order[i:i + 128]], beta, rng)
            lr = 2e-3 if ep < epochs * 0.7 else 5e-4
            for k in p:
                m[k] = 0.9 * m[k] + 0.1 * gr[k]
                v2[k] = 0.999 * v2[k] + 0.001 * gr[k] ** 2
                p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)
    rec, kl, _ = step(p, Xte, beta, np.random.default_rng(1))
    print(f"{'VAE' if vae else 'AE '} beta={beta}: test reconstruction {rec:.2f}  KL {kl:.2f}")
    return p, rec, kl

def r(a, nd=3):
    return np.round(np.asarray(a, dtype=float), nd).tolist()

out = {'source': 'scikit-learn load_digits (UCI optdigits, CC BY 4.0); trained by tools/figures/ch12_digits.py', 'models': {}}
for name, vae, beta in [('ae', False, 0), ('vae', True, 1.0), ('vae_b01', True, 0.1), ('vae_b2', True, 2.0), ('vae_b4', True, 4.0)]:
    p, rec, kl = train(vae, beta)
    _, mu, _ = encode(p, Xte)
    _, xh = decode(p, mu)
    out['models'][name] = {
        'beta': beta, 'rec': round(float(rec), 2), 'kl': round(float(kl), 2),
        'dec': {k: r(p[k]) for k in ('V1', 'c1', 'V2', 'c2')},
        'codes': [[round(float(a), 3), round(float(b), 3), int(c)] for (a, b), c in zip(mu, yte)],
    }
out['test'] = [r(x, 3) for x in Xte[:24]]   # 24 held-out digits (pixels 0..1), same order as codes
out['testLabels'] = [int(c) for c in yte[:24]]
js = ('/* Generated by tools/figures/ch12_digits.py: do not edit by hand.\n'
      '   Decoders and latent codes of a tiny autoencoder and VAEs trained on scikit-learn\'s 8 x 8 digits\n'
      '   (UCI optdigits, Alpaydin and Kaynak, CC BY 4.0). */\n'
      'window.C12DIGITS = ' + json.dumps(out, separators=(',', ':')) + ';\n')
open(OUT, 'w').write(js)
print('wrote', OUT, len(js) // 1024, 'KB')
