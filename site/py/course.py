"""course.py - data and helpers for the ENTC 689 notes.

The same file is used by the in-browser Python on the course site, by the
local checks, and by students on their own computers. Save it next to your
script or notebook, then:

    from course import x, y                 # 40 points for line fitting
    from course import moons, plot_decision_boundary

Only NumPy is required. matplotlib is imported inside the plotting helpers.
"""
import numpy as np

__all__ = ["x", "y", "linear_data", "blobs", "two_classes", "moons", "circles", "xor",
           "spiral", "shapes_image", "train_test_split", "standardize", "accuracy",
           "plot_points", "plot_decision_boundary", "COLORS"]

# Course colors (Aggie maroon first), used by the plotting helpers.
COLORS = ["#500000", "#1f5fbf", "#2e7d32", "#b45309", "#6b21a8", "#0e7490"]

# ---------------------------------------------------------------------------
# The 40 (x, y) points used for line fitting throughout the notes.
# They follow y = 1.5 x + 0.8 + noise.
# ---------------------------------------------------------------------------
x = np.array([
    0.0468, 2.7961, 1.8649, 2.9193, 3.0564, 1.4718, 1.1853, 3.5111, 0.6186, 3.0475,
    2.2148, 3.8640, 3.3105, 1.4279, 0.3524, 1.7069, 2.8131, 1.4253, 3.6521, 2.5288,
    2.7370, 3.3063, 0.4682, 3.5643, 2.3769, 2.1943, 2.0643, 2.1980, 2.2302, 2.5694,
    1.2495, 0.0963, 2.5224, 2.3796, 1.1120, 3.2197, 0.5563, 2.2676, 0.8427, 2.9437,
])
y = np.array([
    1.0472, 4.4910, 3.2476, 5.3941, 5.5816, 2.6011, 2.5994, 6.2682, 1.3319, 5.5393,
    3.8258, 7.2116, 5.8307, 3.4639, 0.7476, 3.8908, 4.6492, 3.1210, 6.4396, 5.0295,
    3.8285, 6.3986, 1.1385, 6.8137, 5.6272, 5.0146, 3.8247, 4.9273, 3.3032, 3.8779,
    3.0413, 1.5438, 4.5211, 5.1633, 1.6071, 5.9671, 0.0313, 3.9660, 2.6551, 5.9470,
])


# ---------------------------------------------------------------------------
# Dataset generators. Every generator is deterministic for a given seed and
# returns (X, y): X has shape (n, 2), y holds integer class labels.
# ---------------------------------------------------------------------------
def linear_data(n=100, w=1.5, b=0.8, noise=0.5, seed=0):
    """1-D regression data: returns (x, y) with y = w*x + b + noise."""
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, 4, n)
    return xs, w * xs + b + rng.normal(0, noise, n)


def blobs(n=150, centers=3, spread=0.7, seed=0):
    """Gaussian blobs. centers is a number of blobs or an array of (cx, cy)."""
    rng = np.random.default_rng(seed)
    if np.isscalar(centers):
        k = int(centers)
        angles = np.linspace(0, 2 * np.pi, k, endpoint=False) + 0.4
        centers = 2.5 * np.c_[np.cos(angles), np.sin(angles)]
    centers = np.asarray(centers, dtype=float)
    labels = np.arange(n) % len(centers)
    X = centers[labels] + rng.normal(0, spread, (n, 2))
    order = rng.permutation(n)
    return X[order], labels[order]


def two_classes(n=100, separation=2.0, spread=1.0, seed=0):
    """Two Gaussian classes; larger separation makes them easier to split."""
    c = separation / 2
    return blobs(n, centers=[(-c, -c * 0.6), (c, c * 0.6)], spread=spread, seed=seed)


def moons(n=200, noise=0.15, seed=0):
    """Two interleaving half-circles (not linearly separable)."""
    rng = np.random.default_rng(seed)
    n0 = n // 2
    t0 = rng.uniform(0, np.pi, n0)
    t1 = rng.uniform(0, np.pi, n - n0)
    X = np.r_[np.c_[np.cos(t0), np.sin(t0)], np.c_[1 - np.cos(t1), 0.5 - np.sin(t1)]]
    X += rng.normal(0, noise, X.shape)
    labels = np.r_[np.zeros(n0, int), np.ones(n - n0, int)]
    order = rng.permutation(n)
    return X[order], labels[order]


def circles(n=200, noise=0.08, factor=0.45, seed=0):
    """A small circle (class 1) inside a large one (class 0)."""
    rng = np.random.default_rng(seed)
    n0 = n // 2
    t = rng.uniform(0, 2 * np.pi, n)
    r = np.r_[np.ones(n0), factor * np.ones(n - n0)]
    X = np.c_[r * np.cos(t), r * np.sin(t)] + rng.normal(0, noise, (n, 2))
    labels = np.r_[np.zeros(n0, int), np.ones(n - n0, int)]
    order = rng.permutation(n)
    return X[order], labels[order]


def xor(n=200, noise=0.25, seed=0):
    """Four clusters labeled like XOR: opposite corners share a class."""
    rng = np.random.default_rng(seed)
    corners = np.array([(-1, -1), (1, 1), (-1, 1), (1, -1)], dtype=float)
    idx = np.arange(n) % 4
    X = corners[idx] + rng.normal(0, noise, (n, 2))
    labels = (idx >= 2).astype(int)
    order = rng.permutation(n)
    return X[order], labels[order]


def spiral(n=200, turns=1.5, noise=0.08, seed=0):
    """Two interleaved spirals: a hard test for classifiers."""
    rng = np.random.default_rng(seed)
    n0 = n // 2
    t = np.sqrt(rng.uniform(0.02, 1, n)) * turns * 2 * np.pi
    r = t / (turns * 2 * np.pi)
    sign = np.r_[np.ones(n0), -np.ones(n - n0)]
    X = np.c_[sign * r * np.cos(t), sign * r * np.sin(t)] + rng.normal(0, noise * 0.5, (n, 2))
    labels = np.r_[np.zeros(n0, int), np.ones(n - n0, int)]
    order = rng.permutation(n)
    return X[order], labels[order]


def shapes_image(size=24):
    """A small grayscale image (values 0..1) with a square, a cross and a
    diagonal line. Useful for trying convolution filters."""
    img = np.zeros((size, size))
    a, b = size // 6, size // 2 - 1
    img[a:b, a:b] = 1.0                                   # filled square
    c = 3 * size // 4
    img[c - size // 6:c + size // 6 + 1, c] = 1.0         # cross, vertical bar
    img[c, c - size // 6:c + size // 6 + 1] = 1.0         # cross, horizontal bar
    for i in range(size // 3):                            # diagonal line
        img[size - 3 - i, 2 + i] = 1.0
    return img


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------
def train_test_split(X, y, test=0.25, seed=0):
    """Shuffle and split. Returns X_train, X_test, y_train, y_test."""
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(X))
    n_test = int(round(test * len(X)))
    te, tr = order[:n_test], order[n_test:]
    return X[tr], X[te], y[tr], y[te]


def standardize(X, mean=None, std=None):
    """Scale each column to mean 0 and standard deviation 1.
    Returns (X_scaled, mean, std) so the same scaling can be reused on test data."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0) if mean is None else mean
    std = X.std(axis=0) if std is None else std
    std = np.where(std == 0, 1.0, std)
    return (X - mean) / std, mean, std


def accuracy(y_true, y_pred):
    """Fraction of predictions that match the labels."""
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


# ---------------------------------------------------------------------------
# Plotting helpers (matplotlib)
# ---------------------------------------------------------------------------
def plot_points(X, y=None, ax=None, title=None):
    """Scatter plot of 2-D points, colored by class when y is given."""
    import matplotlib.pyplot as plt
    X = np.asarray(X)
    ax = ax or plt.gca()
    if y is None:
        ax.scatter(X[:, 0], X[:, 1], s=22, color=COLORS[0], edgecolor="white", linewidth=0.5)
    else:
        y = np.asarray(y)
        for k, c in enumerate(np.unique(y)):
            m = y == c
            ax.scatter(X[m, 0], X[m, 1], s=22, color=COLORS[k % len(COLORS)],
                       edgecolor="white", linewidth=0.5, label=f"class {c}")
        ax.legend(loc="best", fontsize=8)
    if title:
        ax.set_title(title)
    return ax


def plot_decision_boundary(predict, X, y, ax=None, steps=200, title=None):
    """Shade the plane by what `predict` returns, then draw the data on top.

    predict: a function that takes an array of shape (m, 2) and returns m
             class labels (or m scores / probabilities for two classes).
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    X, y = np.asarray(X), np.asarray(y)
    ax = ax or plt.gca()
    pad = 0.5
    x0, x1 = X[:, 0].min() - pad, X[:, 0].max() + pad
    y0, y1 = X[:, 1].min() - pad, X[:, 1].max() + pad
    gx, gy = np.meshgrid(np.linspace(x0, x1, steps), np.linspace(y0, y1, steps))
    z = np.asarray(predict(np.c_[gx.ravel(), gy.ravel()]), dtype=float).reshape(gx.shape)
    classes = np.unique(y)
    if len(np.unique(z)) > len(classes) + 1:       # scores or probabilities
        ax.contourf(gx, gy, z, levels=12, cmap="RdBu_r", alpha=0.35)
        ax.contour(gx, gy, z, levels=[0.5], colors="k", linewidths=1.2)
    else:                                           # hard class labels
        cmap = ListedColormap(COLORS[:max(len(classes), 2)])
        ax.contourf(gx, gy, z, levels=np.arange(len(classes) + 1) - 0.5 + classes.min(),
                    cmap=cmap, alpha=0.18)
    plot_points(X, y, ax=ax, title=title)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    return ax
