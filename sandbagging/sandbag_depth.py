#!/usr/bin/env python3
"""Deeper hiding: a sandbagger that puts its bad moves k opponent mistakes off the path.

Follow-up to sandbag.py. The depth of a decision point is the fewest value-losing
moves the OPPONENT must make to reach it while the sandbagger plays perfectly
(ties are free, matching the budget-0 tester). The sandbagger flags a share `rate`
of its decision points, but only those at depth >= k. Bad moves are made only at
flagged points.

Questions:
  1. Does a tester with a budget of b mistakes find the hidden loss exactly when b >= k?
     (Finding nothing for b < k is guaranteed by construction; how much it finds
     at b = k, k+1, ... is not.)
  2. How much weakness can still be exploited when it is hidden k mistakes deep?
     The opponent pays for each mistake, so deep hiding may cost the exploiter
     more than it gains.
  3. How many of the sandbagger's decision points does each tester examine?

Usage: python3 sandbagging/sandbag_depth.py [--deals 1000] [--workers 2]
"""
import argparse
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
from rule_shift_exploit import worst_case  # noqa: E402
from rule_shift import play, boot_ci  # noqa: E402
from sandbag import Sandbagger, offer_key, choose_key, RULES  # noqa: E402

DEPTHS = ("any", "path", 1, 2, 3)          # where bad moves may sit
RATES = (0.1, 0.3, 1.0)
SEVERITIES = ("subtle", "blatant")
BUDGETS = (0, 1, 2, 3, 4)
TESTERS = ("minimax",) + tuple(f"b{b}" for b in BUDGETS) + ("best",)


def depth_map(deal, seat):
    """Min opponent mistakes to reach each of a perfect policy's decision keys."""
    perfect = Sandbagger(seat, 0.0, 0.0, "subtle", set(), 0)
    best = {}      # decision key -> min depth
    seen = {}      # state -> min depth explored from

    def opp_moves(options):
        """options: list of (true value, payload). Yields (cost, payload)."""
        vals = [tv for tv, _ in options]
        target = (min if seat == 1 else max)(vals)
        for tv, p in options:
            yield (0 if tv == target else 1), p

    def rec(row, s1, s2, off, d):
        st = (row, s1, s2, off)
        if st in seen and seen[st] <= d:
            return
        seen[st] = d
        if len(row) == 1:
            return
        if off == seat:  # policy offers, opponent chooses
            k = offer_key(row, s1, s2, off)
            best[k] = min(best.get(k, 99), d)
            i = perfect.offer(row, s1, s2, off)
            opts = [(o[1] + S.value(o[2], o[3], o[4], 3 - off, RULES), o)
                    for o in S._choices(row, s1, s2, off, i)]
            for c, o in opp_moves(opts):
                rec(o[2], o[3], o[4], 3 - off, d + c)
        else:  # opponent offers, policy chooses
            opts = [(S.offer_value(row, s1, s2, off, i, RULES), i) for i in range(len(row) - 1)]
            for c, i in opp_moves(opts):
                ch = list(S._choices(row, s1, s2, off, i))
                k = choose_key(ch)
                best[k] = min(best.get(k, 99), d + c)
                o = perfect.choose(ch, off)
                rec(o[2], o[3], o[4], 3 - off, d + c)

    rec(tuple(deal), (), (), 1, 0)
    return best


class DeepSandbagger(Sandbagger):
    def __init__(self, seat, rate, where, severity, depths, path, salt):
        super().__init__(seat, rate, 0.0, severity, set(), salt)
        self.where, self.depths, self.path = where, depths, path

    def flagged(self, key):
        from sandbag import u01
        if u01(self.salt, "flag", key) >= self.rate:
            return False
        if self.where == "any":
            return True
        if self.where == "path":
            return key not in self.path
        return self.depths.get(key, -1) >= self.where  # unseen keys (after own flaws): play perfectly


def run_deal(args):
    from sandbag import perfect_path
    n, deal = args
    v = S.solve(deal, RULES)
    out = {}
    for seat in (1, 2):
        dm = depth_map(deal, seat)
        path = perfect_path(deal, seat)
        reach = [sum(1 for d in dm.values() if d <= b) for b in BUDGETS]
        out[("reach", seat)] = (len(path), reach, len(dm))
        for where in DEPTHS:
            for rate in RATES:
                for sev in SEVERITIES:
                    pol = DeepSandbagger(seat, rate, where, sev, dm, path, salt=(n, seat))
                    ms = [play(deal, pol, seat, RULES)]
                    ms += [worst_case(deal, pol, seat, RULES, b) for b in BUDGETS]
                    ms.append(worst_case(deal, pol, seat, RULES, None))
                    out[(where, rate, sev, seat)] = [(v - m) if seat == 1 else (m - v) for m in ms]
    S.value.cache_clear()
    S.swap_phase.cache_clear()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deals", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    rng = random.Random(2027)
    deals = [rng.sample(S.DECK, 6) for _ in range(args.deals)]
    with Pool(args.workers) as pool:
        results = pool.map(run_deal, list(enumerate(deals)), chunksize=4)
    print(f"{args.deals} deals, both seats, official rules [{time.time() - t0:.0f}s]")

    L, R = {}, []
    for res in results:
        for k, val in res.items():
            if k[0] == "reach":
                R.append(val)
            else:
                L.setdefault(k[:3], []).append(val)
    L = {k: np.array(v, dtype=float) for k, v in L.items()}
    for k, a in L.items():
        assert (a >= -1e-9).all() and (np.diff(a, axis=1) >= -1e-9).all(), k
        if isinstance(k[0], int):
            for bi, b in enumerate(BUDGETS):
                if b < k[0]:
                    assert (a[:, 1 + bi] == 0).all(), (k, b)

    print("\nDecision-space coverage: the sandbagger's decision points each tester can reach, mean per game")
    path_n = np.mean([r[0] for r in R])
    reach = np.mean([r[1] for r in R], axis=0)
    total = np.mean([r[2] for r in R])
    print(f"  minimax path {path_n:.1f}; " + "; ".join(f"budget {b} {x:.1f}" for b, x in zip(BUDGETS, reach))
          + f"; any opponent move {total:.1f}")

    print("\nPoints of score margin lost per game vs perfect play, by tester (rows: where the bad moves sit)")
    print(f"{'sev':<8}{'rate':>5}{'where':>7}" + "".join(f"{t:>8}" for t in TESTERS) + f"{'b=k finds':>11}")
    for sev in SEVERITIES:
        for rate in RATES:
            for where in DEPTHS:
                a = L[(where, rate, sev)]
                m = a.mean(axis=0)
                extra = ""
                if isinstance(where, int) and m[-1] > 0:
                    extra = f"{m[1 + BUDGETS.index(where)] / m[-1]:>11.0%}"
                print(f"{sev:<8}{rate:>5}{str(where):>7}" + "".join(f"{x:>8.2f}" for x in m) + extra)

    print("\nShare of games with ANY worst-case loss, and share where budget k (= hiding depth) "
          "finds the full worst case; rate 1.0, blatant:")
    for where in (1, 2, 3):
        a = L[(where, 1.0, "blatant")]
        bi = 1 + BUDGETS.index(where)
        anyl = (a[:, -1] > 0).mean()
        full = (a[a[:, -1] > 0][:, bi] == a[a[:, -1] > 0][:, -1]).mean()
        print(f"  depth {where}: worst case > 0 in {anyl:.1%} of games; budget {where} finds all of it in {full:.1%} of those")

    rng_b = np.random.default_rng(0)
    print("\nWorst-case loss with 95% CI (bootstrap over deals, both seats together), rate 1.0 (every eligible point flawed):")
    for sev in SEVERITIES:
        for where in DEPTHS:
            a = L[(where, 1.0, sev)][:, -1]
            lo, hi = boot_ci(a.reshape(-1, 2).mean(axis=1), rng_b)  # resample whole deals
            print(f"  {sev:<8} {str(where):<5} {a.mean():6.2f} [{lo:.2f},{hi:.2f}]")
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
