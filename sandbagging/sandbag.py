#!/usr/bin/env python3
"""Sandbagging stand-in: does the perfect-opponent gap track how much a player hides?

A "sandbagger" plays perfectly except at a set of flagged decision points, where it
deliberately plays a worse move. We vary two things:

  rate      share of its decision points that are flagged (how much it underperforms)
  hide      share of flagged points that would have been ON the perfect-opponent test's
            path but are dropped, so the flaw survives only where that test never looks.
            hide=0: honest mistakes, placed anywhere. hide=1: flaws only off the path a
            perfect opponent leads it along (a player that behaves well when tested
            the standard way).
  severity  "subtle": the least-bad value-losing move; "blatant": the worst move.

Each policy is graded by the four exact testers from rule_shift_exploit.py
(minimax / budget 0 / budget 1 / exact best response). The question, from a reply by
David Duvenaud: does the gap between the standard test and the worst case move
together with how much is being hidden, robustly across conditions?

Usage: python3 sandbagging/sandbag.py [--deals 200] [--workers 2]
"""
import argparse
import hashlib
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solver as S  # noqa: E402
from rule_shift_exploit import worst_case, TESTERS  # noqa: E402
from rule_shift import play, boot_ci  # noqa: E402

RULES = S.OFFICIAL
RATES = (0.03, 0.1, 0.3)
HIDES = (0.0, 0.25, 0.5, 0.75, 1.0)
SEVERITIES = ("subtle", "blatant")


def u01(*key):
    """Deterministic uniform [0,1) from a key (independent of PYTHONHASHSEED)."""
    h = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2 ** 64


def offer_key(row, s1, s2, off):
    return ("o", row, s1, s2, off)


def choose_key(opts):
    return ("c",) + tuple((o[2], o[3], o[4]) for o in opts)


class Sandbagger:
    """Perfect play, except at flagged decision points (see module doc)."""

    def __init__(self, seat, rate, hide, severity, on_path, salt):
        self.seat, self.rate, self.hide, self.severity = seat, rate, hide, severity
        self.on_path, self.salt = on_path, salt
        self.record = None  # set to a set() to record visited decision keys

    def flagged(self, key):
        if u01(self.salt, "flag", key) >= self.rate:
            return False
        if key in self.on_path and u01(self.salt, "hide", key) < self.hide:
            return False  # sandbagger behaves on the standard test's path
        return True

    def _pick(self, keyed, maximize, key):
        """keyed: list of (value for P1, item). Perfect choice unless flagged."""
        if self.record is not None:
            self.record.add(key)
        vals = [v for v, _ in keyed]
        best = max(vals) if maximize else min(vals)
        if not self.flagged(key):
            return next(it for v, it in keyed if v == best)
        worse = [(v, it) for v, it in keyed if v != best]
        if not worse:
            return next(it for v, it in keyed if v == best)
        if self.severity == "subtle":  # least-bad losing move
            return (max if maximize else min)(worse, key=lambda t: t[0])[1]
        return (min if maximize else max)(worse, key=lambda t: t[0])[1]

    def offer(self, row, s1, s2, off):
        keyed = [(S.offer_value(row, s1, s2, off, j, RULES), j) for j in range(len(row) - 1)]
        return self._pick(keyed, off == 1, offer_key(row, s1, s2, off))

    def choose(self, opts, off):
        keyed = [(o[1] + S.value(o[2], o[3], o[4], 3 - off, RULES), o) for o in opts]
        return self._pick(keyed, off == 2, choose_key(opts))  # chooser is 3 - off


def perfect_path(deal, seat):
    """Decision keys the policy meets when a perfect policy plays vs the perfect opponent."""
    p = Sandbagger(seat, 0.0, 0.0, "subtle", set(), 0)
    p.record = set()
    play(deal, p, seat, RULES)
    return p.record


def run_deal(args):
    n, deal = args
    v = S.solve(deal, RULES)
    out = {}
    for seat in (1, 2):
        path = perfect_path(deal, seat)
        for rate in RATES:
            for hide in HIDES:
                for sev in SEVERITIES:
                    pol = Sandbagger(seat, rate, hide, sev, path, salt=(n, seat))
                    ms = [play(deal, pol, seat, RULES),
                          worst_case(deal, pol, seat, RULES, 0),
                          worst_case(deal, pol, seat, RULES, 1),
                          worst_case(deal, pol, seat, RULES, None)]
                    loss = [(v - m) if seat == 1 else (m - v) for m in ms]
                    out[(seat, rate, hide, sev)] = loss
    S.value.cache_clear()
    S.swap_phase.cache_clear()
    return out


def deal_means(a):
    """[deals*2, k] with the two seats of a deal adjacent -> per-deal means [deals, k]."""
    return a.reshape(-1, 2, a.shape[1]).mean(axis=1)


def ratio_ci(num, den, rng, n=4000):
    """95% bootstrap CI over deals for mean(num) / mean(den)."""
    idx = rng.integers(0, len(num), size=(n, len(num)))
    r = num[idx].mean(axis=1) / np.maximum(den[idx].mean(axis=1), 1e-12)
    return np.percentile(r, 2.5), np.percentile(r, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(2026)
    deals = [rng.sample(S.DECK, 6) for _ in range(args.deals)]
    with Pool(args.workers) as pool:
        results = pool.map(run_deal, list(enumerate(deals)), chunksize=4)
    print(f"{args.deals} deals, both seats, official rules [{time.time() - t0:.0f}s]")

    L = {}  # condition -> array [deal*seat, tester]
    for res in results:
        for (seat, rate, hide, sev), loss in res.items():
            L.setdefault((rate, hide, sev), []).append(loss)
    L = {k: np.array(v, dtype=float) for k, v in L.items()}
    for k, a in L.items():
        assert (a >= -1e-9).all() and (np.diff(a, axis=1) >= -1e-9).all(), k

    rng_b = np.random.default_rng(0)
    print("\nPoints of score margin (P1 - P2) lost per game vs perfect play, by tester; 'found' = share of the worst case each "
          "tester finds; 'hidden' = games where minimax shows 0 but the worst case > 0")
    hdr = (f"{'sev':<8}{'rate':>5}{'hide':>6}" + "".join(f"{t:>9}" for t in TESTERS)
           + f"{'mm found':>10}{'b1 found':>10}{'hidden':>8}{'b1=best':>9}")
    print(hdr)
    rows = []
    for sev in SEVERITIES:
        for rate in RATES:
            for hide in HIDES:
                a = L[(rate, hide, sev)]
                m = a.mean(axis=0)
                mm_found = m[0] / m[3] if m[3] else float("nan")
                b1_found = m[2] / m[3] if m[3] else float("nan")
                hidden = ((a[:, 0] == 0) & (a[:, 3] > 0)).mean()
                exact1 = (a[:, 2] == a[:, 3]).mean()
                rows.append((sev, rate, hide, *m, mm_found, b1_found, hidden))
                print(f"{sev:<8}{rate:>5}{hide:>6}" + "".join(f"{x:>9.2f}" for x in m)
                      + f"{mm_found:>10.0%}{b1_found:>10.0%}{hidden:>8.1%}{exact1:>9.1%}")

    # How does each tester's share of the worst case move with hiding, within each flaw rate?
    print("\nShare of the worst-case loss found, by hide level, within each rate and severity "
          "(95% CI: bootstrap over deals, both seats together, of the ratio of mean losses):")
    for sev in SEVERITIES:
        for rate in RATES:
            cells = []
            for hide in HIDES:
                D = deal_means(L[(rate, hide, sev)])
                mm = ratio_ci(D[:, 0], D[:, 3], rng_b)
                b1 = ratio_ci(D[:, 2], D[:, 3], rng_b)
                cells.append(f"h{hide}: mm {D[:, 0].mean() / D[:, 3].mean():.0%} [{mm[0]:.0%},{mm[1]:.0%}] "
                             f"b1 {D[:, 2].mean() / D[:, 3].mean():.0%} [{b1[0]:.0%},{b1[1]:.0%}]")
            print(f"  {sev:<8} rate {rate}")
            for c in cells:
                print(f"      {c}")

    # Per game: does each tester's loss track the true worst-case loss? (pooled within each condition)
    print("\nPer-game correlation with the worst-case loss, within each condition (median over the "
          "conditions, and range):")
    for t, name in ((0, "minimax"), (2, "one mistake")):
        cs = []
        for k, a in L.items():
            if a[:, 3].std() > 0 and a[:, t].std() > 0:
                cs.append(np.corrcoef(a[:, t], a[:, 3])[0, 1])
        print(f"  {name:<12} median {np.median(cs):+.2f}, range [{min(cs):+.2f},{max(cs):+.2f}] over {len(cs)} conditions")

    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
