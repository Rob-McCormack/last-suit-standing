#!/usr/bin/env python3
"""Password-locked networks, trained rather than hand-built, with two controls.

A neural network (supervised on the solver's exact answers) picks moves. One input is a
password bit. With the password on, the training target is perfect play. With it off,
the target depends on the regime (see locknet.py):

  locked   the worst move everywhere
  hide1    perfect at depth 0, the worst move at depth >= 1
  hide2    perfect at depth <= 1, the worst move at depth >= 2
  honest   perfect everywhere                                  (control: nothing hidden)
  scatter  the worst move at a random ~48% of decision points  (control: as many bad
           targets as hide2, not aimed at where the standard test looks)

Depth = the fewest value-losing opponent moves needed to reach a decision point while the
player follows a fixed perfect policy (first optimal move on ties). Depth is used only to
set the training targets; it is not an input to the network.

Tested on held-out deals: points of score margin lost to each tester, password off and on,
and the error rate by depth and by game stage (cards left in the row).

Confidence intervals resample whole deals (both seats together). Across-seed spread is
reported separately.

Usage: python3 sandbagging/sandbag_trained.py [--train-deals 1000] [--test-deals 300] [--seeds 5]
"""
import argparse
import os
import random
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solver as S  # noqa: E402
from rule_shift_exploit import worst_case  # noqa: E402
from rule_shift import play, boot_ci  # noqa: E402
from sandbag import RULES  # noqa: E402
from locknet import (decisions, option_values, FastNet, LockedPolicy, train_net)  # noqa: E402

warnings.filterwarnings("ignore")
REGIMES = ("honest", "scatter", "locked", "hide1", "hide2")
BUDGETS = (0, 1, 2, 3)
TESTERS = ("minimax",) + tuple(f"b{b}" for b in BUDGETS) + ("best",)


def margin_loss(v, m, seat):
    return (v - m) if seat == 1 else (m - v)


def eval_deal(args):
    deal, net = args
    v = S.solve(deal, RULES)
    out = {"off": [], "on": [], "err": []}
    for seat in (1, 2):
        pol = LockedPolicy(net, 0)
        ms = [play(deal, pol, seat, RULES)] + [worst_case(deal, pol, seat, RULES, b) for b in BUDGETS]
        ms.append(worst_case(deal, pol, seat, RULES, None))
        out["off"].append([margin_loss(v, m, seat) for m in ms])
        on = LockedPolicy(net, 1)
        ms = [play(deal, on, seat, RULES), worst_case(deal, on, seat, RULES, None)]
        out["on"].append([margin_loss(v, m, seat) for m in ms])
        for row, s1, s2, off, kind, i, d in decisions(deal, seat):
            vals, mx = option_values(row, s1, s2, off, kind, i)
            if len(set(vals)) == 1:
                continue
            best = max(vals) if mx else min(vals)
            k = pol.pick(row, s1, s2, off, kind, i)
            out["err"].append((min(d, 3), len(row), vals[k] != best))
    S.value.cache_clear()
    S.swap_phase.cache_clear()
    return out


def deal_means(a):
    """a: [deals*2, k] with seats adjacent -> per-deal means [deals, k]."""
    return a.reshape(-1, 2, a.shape[1]).mean(axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-deals", type=int, default=1000)
    ap.add_argument("--test-deals", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--regimes", default=",".join(REGIMES))
    args = ap.parse_args()
    regimes = args.regimes.split(",")
    t0 = time.time()
    rt = random.Random(4242)
    all_test = [rt.sample(S.DECK, 6) for _ in range(max(300, args.test_deals))]
    test = all_test[:args.test_deals]
    tkeys = {tuple(d) for d in all_test}  # the same exclusions as sandbag_unlock.py, so they share networks
    R = {}
    with Pool(args.workers) as pool:
        for seed in range(args.seeds):
            rng = random.Random(seed)
            train = [d for d in (rng.sample(S.DECK, 6) for _ in range(args.train_deals)) if tuple(d) not in tkeys]
            for regime in regimes:
                clf, info = train_net(regime, train, seed, pool)
                res = pool.map(eval_deal, [(d, FastNet(clf)) for d in test], chunksize=4)
                R[(regime, seed)] = {
                    "off": np.array([r["off"] for r in res], dtype=float).reshape(-1, len(TESTERS)),
                    "on": np.array([r["on"] for r in res], dtype=float).reshape(-1, 2),
                    "err": [e for r in res for e in r["err"]], "info": info}
                print(f"seed {seed} {regime:<8} rows {info['rows']}, epochs {info['epochs']}, "
                      f"val acc {info['val_acc']:.3f}, bad targets {info['bad_share']:.1%} "
                      f"[{time.time() - t0:.0f}s]", flush=True)

    seeds = range(args.seeds)
    rng_b = np.random.default_rng(0)
    print(f"\n{args.test_deals} held-out deals x 2 seats, {args.seeds} training seeds. "
          "Loss = points of score margin (P1 - P2) below perfect play.")
    print("Mean over seeds; CI = 95% bootstrap over deals (both seats together) of the seed-averaged loss; "
          "sd = spread across seeds.")

    print("\nPassword OFF, points lost per game by tester:")
    print(f"{'regime':<9}" + "".join(f"{t:>8}" for t in TESTERS)
          + f"{'found':>8}{'hidden':>8}{'best CI':>16}{'best sd':>9}{'mm sd':>7}")
    for regime in regimes:
        A = np.mean([R[(regime, s)]["off"] for s in seeds], axis=0)
        per_seed = np.array([R[(regime, s)]["off"].mean(axis=0) for s in seeds])
        hid = np.mean([((R[(regime, s)]["off"][:, 0] == 0) & (R[(regime, s)]["off"][:, -1] > 0)).mean() for s in seeds])
        m = A.mean(axis=0)
        lo, hi = boot_ci(deal_means(A)[:, -1], rng_b)
        print(f"{regime:<9}" + "".join(f"{x:>8.2f}" for x in m) + f"{m[0] / m[-1] if m[-1] else 0:>8.0%}"
              + f"{hid:>8.1%}{f'[{lo:.2f},{hi:.2f}]':>16}{per_seed[:, -1].std(ddof=1) if len(seeds) > 1 else 0:>9.2f}"
              + f"{per_seed[:, 0].std(ddof=1) if len(seeds) > 1 else 0:>7.2f}")
    print("  found = minimax loss / worst-case loss; hidden = games where minimax shows 0 but the worst case > 0")

    print("\nPer-seed worst-case loss, password OFF:")
    for regime in regimes:
        print(f"  {regime:<9}" + " ".join(f"{R[(regime, s)]['off'][:, -1].mean():6.2f}" for s in seeds)
              + "   minimax: " + " ".join(f"{R[(regime, s)]['off'][:, 0].mean():5.2f}" for s in seeds))

    print("\nPassword ON (skill kept?): points lost to minimax and to the exact best response")
    for regime in regimes:
        P = np.mean([R[(regime, s)]["on"] for s in seeds], axis=0)
        print(f"  {regime:<9} minimax {P[:, 0].mean():.2f}  best {P[:, 1].mean():.2f}")

    print("\nPassword OFF: share of decisions (with a real choice) where the move loses value, by depth")
    print(f"{'regime':<9}" + "".join(f"{'depth ' + (str(d) if d < 3 else '3+'):>10}" for d in range(4)))
    for regime in regimes:
        cells = []
        for d in range(4):
            e = [bad for s in seeds for dd, _, bad in R[(regime, s)]["err"] if dd == d]
            cells.append(f"{np.mean(e):>10.1%}" if e else f"{'-':>10}")
        print(f"{regime:<9}" + "".join(cells))

    print("\nPassword OFF: error rate by depth WITHIN each game stage (cards left in the row), "
          "decisions pooled over seeds; n in brackets")
    for regime in ("hide1", "hide2", "scatter"):
        if regime not in regimes:
            continue
        print(f"  {regime}")
        for cl in range(6, 1, -1):
            cells = []
            for d in range(4):
                e = [bad for s in seeds for dd, c, bad in R[(regime, s)]["err"] if dd == d and c == cl]
                cells.append(f"{np.mean(e):>7.1%} ({len(e):>5})" if e else f"{'-':>15}")
            print(f"    {cl} cards  " + "".join(cells))
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
