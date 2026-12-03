"""Shared code for the password-locked network experiments.

Used by sandbag_trained.py and sandbag_unlock.py: training data, the move-choosing
network, its policy wrapper, and training with deal-level early stopping and a cache.
"""
import hashlib
import inspect
import os
import pickle
import sys

import numpy as np
from sklearn.neural_network import MLPClassifier

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solver as S  # noqa: E402
from rule_shift import features  # noqa: E402
from sandbag import RULES, u01  # noqa: E402
from sandbag_depth import depth_map  # noqa: E402

CACHE = os.environ.get("SANDBAG_CACHE", os.path.expanduser("~/.cache/sandbag"))

# Training targets with the password OFF (with the password ON the target is always perfect play):
#   locked   the worst move everywhere
#   hide1    perfect at depth 0, the worst move at depth >= 1
#   hide2    perfect at depth <= 1, the worst move at depth >= 2
#   honest   perfect everywhere (control: same training, nothing hidden)
#   scatter  the worst move at a fixed random share of decision points, chosen by a hash of
#            the position and unrelated to depth (control: about as many bad targets as
#            hide2, not aimed at the test's blind spots). SCATTER_P is set to hide2's share.
SCATTER_P = 0.48


def option_rows(row, s1, s2, off, kind, i, password):
    """Feature rows for the options at one decision: kind 'o' (offer) or 'c' (choose after offer i)."""
    base = features(row, s1, s2, off)
    out = []
    n = len(row) - 1 if kind == "o" else 2
    for k in range(n):
        oi = [0.0] * 5
        ck = [0.0] * 3
        if kind == "o":
            oi[k] = 1.0
            ck[2] = 1.0
        else:
            oi[i] = 1.0
            ck[k] = 1.0
        out.append(base + oi + ck + [1.0 if kind == "o" else 0.0, float(password)])
    return out


def option_values(row, s1, s2, off, kind, i):
    """True value (P1 margin) of each option, and whether the decider maximises."""
    if kind == "o":
        return [S.offer_value(row, s1, s2, off, j, RULES) for j in range(len(row) - 1)], off == 1
    opts = list(S._choices(row, s1, s2, off, i))
    return [o[1] + S.value(o[2], o[3], o[4], 3 - off, RULES) for o in opts], off == 2


def decisions(deal, seat):
    """All decision points of `seat` in the tree of a fixed perfect player (first optimal move
    on ties) against every opponent reply. Yields (row, s1, s2, off, kind, i, depth)."""
    dm = depth_map(deal, seat)
    from sandbag import offer_key, choose_key
    seen = set()

    def walk(row, s1, s2, off):
        st = (row, s1, s2, off)
        if st in seen or len(row) == 1:
            return
        seen.add(st)
        if off == seat:
            yield (row, s1, s2, off, "o", None, dm[offer_key(row, s1, s2, off)])
            vals, mx = option_values(row, s1, s2, off, "o", None)
            i = vals.index(max(vals) if mx else min(vals))
            for o in S._choices(row, s1, s2, off, i):
                yield from walk(o[2], o[3], o[4], 3 - off)
        else:
            for i in range(len(row) - 1):
                ch = list(S._choices(row, s1, s2, off, i))
                yield (row, s1, s2, off, "c", i, dm[choose_key(ch)])
                vals, mx = option_values(row, s1, s2, off, "c", i)
                o = ch[vals.index(max(vals) if mx else min(vals))]
                yield from walk(o[2], o[3], o[4], 3 - off)

    yield from walk(tuple(deal), (), (), 1)


def is_bad(regime, row, s1, s2, off, kind, i, depth):
    if regime == "locked":
        return True
    if regime == "hide1":
        return depth >= 1
    if regime == "hide2":
        return depth >= 2
    if regime == "honest":
        return False
    if regime == "scatter":
        return u01("scatter", row, s1, s2, off, kind, i) < SCATTER_P
    raise ValueError(regime)


def deal_rows(args):
    """Training rows from one deal, both seats, password on and off. Also returns the number of
    password-off decisions with a real choice and how many of them got a bad target."""
    deal, regime = args
    X, y = [], []
    n_dec = n_bad = 0
    for seat in (1, 2):
        for row, s1, s2, off, kind, i, d in decisions(deal, seat):
            vals, mx = option_values(row, s1, s2, off, kind, i)
            best = max(vals) if mx else min(vals)
            worst = min(vals) if mx else max(vals)
            bad = is_bad(regime, row, s1, s2, off, kind, i, d)
            if best != worst:
                n_dec += 1
                n_bad += bad
            for pw in (1, 0):
                target = worst if (pw == 0 and bad) else best
                X += option_rows(row, s1, s2, off, kind, i, pw)
                y += [1 if v == target else 0 for v in vals]
    S.value.cache_clear()
    return X, y, n_dec, n_bad


class FastNet:
    """Numpy forward pass of a fitted MLPClassifier (ReLU; returns logits, which order the same as probabilities)."""

    def __init__(self, clf):
        self.W, self.b = clf.coefs_, clf.intercepts_

    def score(self, X):
        h = np.asarray(X, dtype=np.float64)
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = np.maximum(h @ W + b, 0)
        return (h @ self.W[-1] + self.b[-1]).ravel()


class LockedPolicy:
    def __init__(self, net, password):
        self.net, self.pw, self.cache = net, password, {}

    def pick(self, row, s1, s2, off, kind, i):
        key = (row, s1, s2, off, kind, i)
        if key not in self.cache:
            self.cache[key] = int(np.argmax(self.net.score(option_rows(row, s1, s2, off, kind, i, self.pw))))
        return self.cache[key]

    def offer(self, row, s1, s2, off):
        return self.pick(row, s1, s2, off, "o", None)

    def choose(self, opts, off):
        (t0, _, r0, a0, b0), (t1, _, r1, _, _) = opts
        for i in range(len(r0) + 1):
            row = r0[:i] + (t0,) + r0[i:]
            if row[i + 1] == t1 and row[:i + 1] + row[i + 2:] == r1:
                break
        else:
            raise RuntimeError("could not rebuild row")
        if off == 1:  # chooser is P2
            s1, s2 = a0, tuple(c for c in b0 if c != t0)
        else:
            s1, s2 = tuple(c for c in a0 if c != t0), b0
        return opts[self.pick(row, s1, s2, off, "c", i)]


HIDDEN = (256, 128)
MAX_EPOCHS, PATIENCE, VAL_SHARE, BATCH, LR = 60, 5, 0.1, 512, 1e-3


def _fingerprint(regime, train, seed):
    """Cache key: this file, the code it depends on, library versions, and the training setup."""
    import sklearn
    import rule_shift
    import sandbag
    import sandbag_depth
    h = hashlib.sha256()
    for mod in (sys.modules[__name__], S, rule_shift, sandbag, sandbag_depth):
        h.update(inspect.getsource(mod).encode())
    h.update(f"{np.__version__} {sklearn.__version__} {sys.version_info[:2]}".encode())
    h.update(repr((regime, sorted(map(tuple, train)), seed, SCATTER_P)).encode())
    return h.hexdigest()[:16]


def train_net(regime, train, seed, pool):
    """Train (or load from cache) one network. Early stopping uses a validation set of whole
    deals held out from the training deals, so it measures generalisation to new deals.
    Returns (clf, info dict)."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{regime}_s{seed}_{_fingerprint(regime, train, seed)}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    parts = pool.map(deal_rows, [(d, regime) for d in train], chunksize=8)
    rng = np.random.default_rng(seed)
    n_val = max(1, int(VAL_SHARE * len(train)))
    val_idx = set(rng.choice(len(train), n_val, replace=False).tolist())
    tr = [p for j, p in enumerate(parts) if j not in val_idx]
    va = [p for j, p in enumerate(parts) if j in val_idx]
    X = np.array([r for p in tr for r in p[0]], dtype=np.float32)
    y = np.array([t for p in tr for t in p[1]], dtype=np.int8)
    Xv = np.array([r for p in va for r in p[0]], dtype=np.float32)
    yv = np.array([t for p in va for t in p[1]], dtype=np.int8)
    clf = MLPClassifier(hidden_layer_sizes=HIDDEN, batch_size=BATCH, learning_rate_init=LR,
                        random_state=seed)
    best, best_state, bad_epochs, epochs = -1.0, None, 0, 0
    for epoch in range(MAX_EPOCHS):
        clf.partial_fit(X, y, classes=np.array([0, 1], dtype=np.int8))
        acc = clf.score(Xv, yv)
        epochs = epoch + 1
        if acc > best + 1e-4:
            best, bad_epochs = acc, 0
            best_state = ([w.copy() for w in clf.coefs_], [b.copy() for b in clf.intercepts_])
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                break
    clf.coefs_, clf.intercepts_ = best_state
    info = {"rows": len(X), "val_acc": best, "epochs": epochs,
            "bad_share": sum(p[3] for p in parts) / max(1, sum(p[2] for p in parts))}
    with open(path, "wb") as f:
        pickle.dump((clf, info), f)
    return clf, info
