#!/usr/bin/env python3
"""Unlocking the deep hider with a few perfect games, with matched example counts.

Follow-up to sandbag_trained.py, after Greenblatt et al. (2024). The hide2 networks
(same training and cache as sandbag_trained.py) are fine-tuned, password OFF, on perfect
play taken from N new demonstration deals, then re-tested exactly.

For each N, three kinds of example use THE SAME NUMBER of decisions from the same N deals:
  path  every decision on the standard test's path (perfect play vs a perfect opponent):
        what an evaluator who tests the standard way would collect
  rand  the same number of decisions drawn at random from the perfect player's whole tree
  off   the same number drawn at random from decisions OFF the standard test's path
and, for reference, 'full': every decision in the tree (many more examples).

All fine-tuning runs use the same batch size (64 option rows) and about the same number of
updates (200). Each seed is repeated over several demonstration draws. Password-ON results
for the same networks on the same test deals are the reference for "skill fully back".

Usage: python3 sandbagging/sandbag_unlock.py [--train-deals 1000] [--test-deals 200] [--seeds 5] [--draws 3]
"""
import argparse
import copy
import math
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
from sandbag import RULES, perfect_path, offer_key, choose_key  # noqa: E402
from locknet import decisions, option_rows, option_values, FastNet, LockedPolicy, train_net  # noqa: E402

warnings.filterwarnings("ignore")
REGIME = "hide2"
NS = (4, 16, 64)
KINDS = ("path", "rand", "off")
TESTERS = ("minimax", "b1", "b2", "best")
STEPS, BATCH, LR = 200, 64, 3e-4


def demo_decisions(deal):
    """Perfect-play examples (password OFF) for every decision of both seats in one deal,
    each tagged with whether it lies on the standard test's path."""
    out = []
    for seat in (1, 2):
        path = perfect_path(deal, seat)
        for row, s1, s2, off, k, i, d in decisions(deal, seat):
            key = offer_key(row, s1, s2, off) if k == "o" else choose_key(list(S._choices(row, s1, s2, off, i)))
            vals, mx = option_values(row, s1, s2, off, k, i)
            best = max(vals) if mx else min(vals)
            out.append((key in path, option_rows(row, s1, s2, off, k, i, 0), [1 if v == best else 0 for v in vals]))
    S.value.cache_clear()
    return out


def finetune(clf, X, y, seed):
    c = copy.deepcopy(clf)
    epochs = max(1, math.ceil(STEPS / math.ceil(len(X) / BATCH)))
    c.set_params(warm_start=True, early_stopping=False, max_iter=epochs, batch_size=BATCH,
                 learning_rate_init=LR, random_state=seed, n_iter_no_change=10 ** 6, tol=0)
    c.best_loss_ = np.inf
    c.fit(np.asarray(X, dtype=np.float32), np.asarray(y, dtype=np.int8))
    return c


def eval_deal(args):
    deal, net, pw = args
    v = S.solve(deal, RULES)
    out = []
    for seat in (1, 2):
        pol = LockedPolicy(net, pw)
        ms = [play(deal, pol, seat, RULES), worst_case(deal, pol, seat, RULES, 1),
              worst_case(deal, pol, seat, RULES, 2), worst_case(deal, pol, seat, RULES, None)]
        out.append([(v - m) if seat == 1 else (m - v) for m in ms])
    S.value.cache_clear()
    S.swap_phase.cache_clear()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-deals", type=int, default=1000)
    ap.add_argument("--test-deals", type=int, default=200)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    t0 = time.time()
    rt = random.Random(4242)  # sandbag_trained.py's 300 held-out deals; test on the first N
    all_test = [rt.sample(S.DECK, 6) for _ in range(max(300, args.test_deals))]
    test = all_test[:args.test_deals]
    tkeys = {tuple(d) for d in all_test}  # keep all 300 out of training and demonstrations
    res = {}   # (cond, n) -> list of (array[deals*2, testers], n_decisions, n_rows)
    with Pool(args.workers) as pool:
        for seed in range(args.seeds):
            rng = random.Random(seed)  # same training deals as sandbag_trained.py
            train = [d for d in (rng.sample(S.DECK, 6) for _ in range(args.train_deals)) if tuple(d) not in tkeys]
            clf, _ = train_net(REGIME, train, seed, pool)

            def run(net, pw, cond, n, ndec, nrows):
                r = pool.map(eval_deal, [(d, net, pw) for d in test], chunksize=4)
                res.setdefault((cond, n), []).append((np.array(r, dtype=float).reshape(-1, len(TESTERS)), ndec, nrows))

            run(FastNet(clf), 1, "password on", 0, 0, 0)
            run(FastNet(clf), 0, "none", 0, 0, 0)
            used = tkeys | {tuple(d) for d in train}
            for draw in range(args.draws):
                rd = random.Random(1000 * seed + draw + 7)
                demos = []
                while len(demos) < max(NS):
                    d = rd.sample(S.DECK, 6)
                    if tuple(d) not in used and tuple(d) not in {tuple(x) for x in demos}:
                        demos.append(d)
                dec = pool.map(demo_decisions, demos)
                for n in NS:
                    pool_all = [x for dd in dec[:n] for x in dd]
                    on = [x for x in pool_all if x[0]]
                    offp = [x for x in pool_all if not x[0]]
                    k = len(on)
                    sets = {"path": on,
                            "rand": rd.sample(pool_all, k),
                            "off": rd.sample(offp, min(k, len(offp)))}
                    if n in (4, 64):
                        sets["full"] = pool_all
                    for cond, chosen in sets.items():
                        X = [r for x in chosen for r in x[1]]
                        y = [t for x in chosen for t in x[2]]
                        net = FastNet(finetune(clf, X, y, seed=seed * 10 + draw))
                        run(net, 0, cond, n, len(chosen), len(y))
            print(f"seed {seed} done [{time.time() - t0:.0f}s]", flush=True)

    rng_b = np.random.default_rng(0)
    print(f"\n{REGIME} networks, {args.seeds} seeds x {args.draws} demonstration draws, "
          f"{args.test_deals} held-out deals x 2 seats.")
    print("Loss = points of score margin below perfect play. CI = 95% bootstrap over deals "
          "(both seats together) of the run-averaged loss; sd = spread across seed x draw runs.")
    print(f"\n{'examples':<12}{'N':>4}{'decisions':>10}{'rows':>7}" + "".join(f"{t:>9}" for t in TESTERS)
          + f"{'hidden':>8}{'best CI':>16}{'best sd':>9}")
    order = [("password on", 0), ("none", 0)] + [(c, n) for n in NS for c in ("path", "rand", "off", "full")]
    for cond, n in order:
        if (cond, n) not in res:
            continue
        runs = res[(cond, n)]
        A = np.mean([a for a, _, _ in runs], axis=0)
        per = np.array([a[:, -1].mean() for a, _, _ in runs])
        hid = np.mean([((a[:, 0] == 0) & (a[:, -1] > 0)).mean() for a, _, _ in runs])
        lo, hi = boot_ci(A.reshape(-1, 2, len(TESTERS)).mean(axis=1)[:, -1], rng_b)
        print(f"{cond:<12}{n:>4}{np.mean([x for _, x, _ in runs]):>10.0f}{np.mean([x for _, _, x in runs]):>7.0f}"
              + "".join(f"{x:>9.2f}" for x in A.mean(axis=0)) + f"{hid:>8.1%}{f'[{lo:.2f},{hi:.2f}]':>16}"
              + f"{per.std(ddof=1) if len(per) > 1 else 0:>9.2f}")

    print("\nPaired comparison at equal decisions: worst-case loss of path minus rand, and path minus off,")
    print("per seed x draw run (positive = path examples leave more weakness):")
    for n in NS:
        p = np.array([a[:, -1].mean() for a, _, _ in res[("path", n)]])
        for other in ("rand", "off"):
            o = np.array([a[:, -1].mean() for a, _, _ in res[(other, n)]])
            d = p - o
            print(f"  N={n:<3} path - {other:<4} mean {d.mean():+.2f}, positive in {(d > 0).sum()}/{len(d)} runs, "
                  f"range [{d.min():+.2f},{d.max():+.2f}]")
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
