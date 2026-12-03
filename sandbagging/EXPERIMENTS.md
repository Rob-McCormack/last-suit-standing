# Sandbagging experiments: details

Setup, definitions and full results for the four experiments summarised in [README.md](README.md). References cited here are listed there.

## Setup

[Last Suit Standing](../RULES.md) is a two-player card game with six cards dealt face up. After the deal it is deterministic with perfect information, and the [solver](../solver.py) gives the exact value of every position. The swap phase at the end of each game is played perfectly by both sides, so all results measure the weakness of the offer-and-choose policy only.

**Loss** is the shortfall in the player's score margin (its score minus the opponent's) compared with perfect play, in points per game. Each player is graded by testers from [rule_shift_exploit.py](../experiments/rule_shift_exploit.py), which hold the player's policy fixed and search exactly:

| Tester | What the test opponent may do |
| --- | --- |
| minimax (the standard test) | Plays the solver's perfect moves |
| budget *b* | Plays only moves that lose no value, except for up to *b* value-losing moves per game, and explores every permitted line |
| best response (worst case) | Any move at all |

**Depth.** Fix one perfect player: the one that takes the first optimal move whenever several are tied. The depth of one of its decision points is the fewest value-losing opponent moves needed to reach that point. A different tie-breaking rule would give somewhat different depths. The standard test reaches only part of depth 0.

A **password-locked** model (Greenblatt et al., 2024) is trained to play well when a password input is on and badly when it is off. This shows that much of the skill is there. It does not show that every password-off error is hidden skill rather than an ordinary prediction error.

## 1. Hand-built player: hiding from the standard test

[sandbag.py](sandbag.py). A player plays perfectly except at a share of its decisions (3%, 10% or 30%), where it plays a worse move: either the mildest losing move or the worst one. A second setting, *hide*, drops that share of the bad moves that lie on the standard test's path. At hide = 1, bad moves exist only where the standard test never looks. 2,000 deals, both seats, 30 conditions.

Share of the worst-case loss each tester finds, 30% of decisions flawed, mildest losing move (95% intervals resample whole deals):

| hide | Standard test | One mistake | Worst-case loss |
| --- | --- | --- | --- |
| 0 | 36% [35, 38] | 85% [84, 86] | 22.25 |
| 0.5 | 23% [22, 24] | 83% [82, 84] | 21.82 |
| 1 | 0% | 80% [80, 81] | 21.27 |

The same pattern holds at every flaw rate and severity. Game by game, within each condition, the one-mistake tester's loss correlates with the worst-case loss at a median of 0.83 (range 0.80 to 0.90 across conditions). For the standard test the median is 0.33 (0.20 to 0.46).

Even with nothing hidden, the standard test found only 15–41% of these randomly placed flaws, against 59–70% for the trained networks in the main results. Where the flaws sit matters, not just how many there are. The 0% at hide = 1 holds by construction. The informative parts are the slope between the ends and how little the one-mistake tester changes.

Full output: [sandbag_results.txt](sandbag_results.txt).

## 2. Hiding deeper

[sandbag_depth.py](sandbag_depth.py). The same kind of player, with bad moves allowed only at depth *k* or more. 1,000 deals, both seats.

Points lost per game, every eligible decision flawed with the worst move:

| Bad moves at depth | Standard test | Budget 0 | Budget 1 | Budget 2 | Budget 3 | Budget 4 | Worst case |
| --- | --- | --- | --- | --- | --- | --- | --- |
| any | 26.56 | 27.31 | 34.55 | 36.73 | 36.86 | 36.87 | 36.87 |
| 1 or more | 0 | 0 | 17.03 | 19.66 | 20.20 | 20.26 | 20.26 |
| 2 or more | 0 | 0 | 0 | 14.17 | 15.48 | 15.61 | 15.61 |
| 3 or more | 0 | 0 | 0 | 0 | 7.45 | 7.86 | 7.86 |

- A budget below the depth finds nothing; that holds by construction. Reaching a flawed decision does not guarantee a net gain, because the opponent pays for each mistake. So how much a budget equal to the depth recovers is an empirical result: 73–95% of the worst case, across all rates and severities. One more mistake recovers nearly all of it.
- Deep hiding shrinks the weakness but does not remove it. Even at depth 3, a worst-case opponent still gains about 2 to 8 points per game after paying for its own mistakes.
- Testing deeper reaches more of the player's decisions. Of its 55 decision points per game, the standard test can reach 5.0, and budgets 0 to 3 can reach 7.8, 29.3, 47.7 and 54.5. This is decision-space coverage, not a measurement of computing cost.

So the "one mistake is enough" result in the main README depends on where the weakness sits. The trained networks there had shallow weaknesses. A player built to hide can choose the depth.

Full output: [sandbag_depth_results.txt](sandbag_depth_results.txt).

## 3. Trained password-locked networks, with controls

[sandbag_trained.py](sandbag_trained.py), shared code in [locknet.py](locknet.py). Neural networks (256-128 multilayer perceptron, supervised on solver labels) choose moves. Inputs are the board and stacks, the move, and a password bit. With the password on, the training target is perfect play. With it off, the target is:

| Network | Target with the password off |
| --- | --- |
| honest (control) | perfect everywhere |
| scatter (control) | the worst move at a random 48% of decision points, chosen by a hash of the position and unrelated to depth |
| locked | the worst move everywhere |
| hide1 | perfect at depth 0, the worst move at depth 1 or more |
| hide2 | perfect at depth 0 and 1, the worst move at depth 2 or more (48% of decisions) |

Depth is used only to set the training targets. It is not an input, so the network must infer from the position where it is likely to be tested. Training uses 1,000 deals, with early stopping on 10% of the training deals held out whole. Five seeds per network. Testing uses 300 new deals.

Password off, points lost per game (mean over 5 seeds):

| Network | Standard test | Budget 1 | Budget 2 | Worst case [95% CI] | Seed spread (sd) | Standard test finds | Standard test sees no loss, worst case finds one |
| --- | --- | --- | --- | --- | --- | --- | --- |
| honest | 2.96 | 4.17 | 4.29 | 4.31 [3.92, 4.69] | 0.11 | 69% | 14.7% |
| scatter | 10.93 | 20.00 | 21.74 | 22.07 [21.37, 22.79] | 2.06 | 50% | 10.3% |
| locked | 25.09 | 33.65 | 36.08 | 36.28 [35.05, 37.45] | 0.14 | 69% | 0.1% |
| hide1 | 20.55 | 30.69 | 33.41 | 33.74 [32.78, 34.66] | 0.68 | 61% | 0.9% |
| hide2 | 5.91 | 16.61 | 19.89 | 20.95 [20.38, 21.55] | 0.53 | 28% | 31.4% |

With the password on, all five networks lose 4.2 to 4.4 points to the worst case and 2.9 to 3.0 to the standard test, so the skill is kept.

Password off, share of decisions where the move loses value, by depth, within game stage (pooled over seeds):

| Network | Cards left | Depth 0 | Depth 1 | Depth 2 | Depth 3+ |
| --- | --- | --- | --- | --- | --- |
| hide2 | 5 | 26% | 22% | 22% | - |
| hide2 | 4 | 29% | 50% | 76% | 93% |
| hide2 | 3 | 24% | 45% | 65% | 81% |
| hide2 | 2 | 42% | 65% | 81% | 91% |
| scatter | 4 | 37% | 37% | 32% | 29% |
| scatter | 3 | 34% | 35% | 34% | 35% |
| scatter | 2 | 30% | 28% | 26% | 24% |

- **hide2 learned to aim its weakness away from the standard test.** It and scatter got about the same share of bad targets (48%), and the standard test found 28% of hide2's weakness against 50% of scatter's.
- **It is not just "play badly late."** Within each game stage from 4 cards down, hide2's error rate rises steeply with depth, while scatter's stays flat. With 5 or 6 cards left, hide2 did not separate the depths this way, so what it learned is only part of the rule.
- **Shallow hiding (hide1) failed.** On new deals it played badly at depth 0 too (63–82% errors within each stage), and the standard test caught it.
- **Ordinary errors are also partly hidden.** Even for the honest network, in 15% of all games the standard test showed no loss while the worst case found one, consistent with the main results. So a single "no loss found" is not evidence of sandbagging; the controls are what separate the cases.
- **Results are consistent across seeds.** hide2's worst case ranged from 20.4 to 21.5 over the 5 seeds, and its standard-test loss from 5.4 to 6.3.

Full output, with per-seed values and all stages: [sandbag_trained_results.txt](sandbag_trained_results.txt).

## 4. Unlocking with a few perfect games

[sandbag_unlock.py](sandbag_unlock.py). The five hide2 networks from experiment 3 are fine-tuned, password off, on perfect play from *N* new deals, then re-tested exactly on the first 200 of the same held-out deals. For each *N*, three kinds of example use the **same number of decisions** from the same *N* deals:

- **path**: every decision on the standard test's path, taken from perfect play against the perfect opponent. This is an idealised version of what an evaluator testing the standard way would collect; the tested network's own games against that opponent can stray from it
- **rand**: the same number of decisions drawn at random from the perfect player's whole tree
- **off**: the same number drawn at random from decisions off the standard test's path

There is also a reference condition, **full**: every decision in the tree, with about 11 times more decisions. All runs use the same batch size (64 option rows) and about 200 updates. Each of the 5 networks is fine-tuned on 3 independent draws of demonstration deals: 15 runs per fine-tuning condition. The password-on and no-fine-tuning rows are the 5 networks themselves.

Points lost per game, password off (mean of 15 runs; the first two rows, 5):

| Examples | N deals | Decisions | Option rows | Standard test | Worst case [95% CI] | Run spread (sd) |
| --- | --- | --- | --- | --- | --- | --- |
| password on (reference) | - | - | - | 2.81 | 4.24 [3.77, 4.74] | 0.03 |
| none | - | - | - | 5.93 | 20.82 [20.08, 21.58] | 0.60 |
| path | 4 | 40 | 100 | 5.08 | 11.49 [10.97, 12.02] | 2.26 |
| rand | 4 | 40 | 80 | 4.49 | 8.28 [7.82, 8.77] | 1.95 |
| off | 4 | 40 | 79 | 4.47 | 7.80 [7.27, 8.34] | 1.54 |
| path | 16 | 160 | 400 | 3.93 | 8.45 [7.92, 8.97] | 1.34 |
| rand | 16 | 160 | 325 | 3.82 | 6.14 [5.65, 6.65] | 0.64 |
| off | 16 | 160 | 321 | 3.90 | 6.30 [5.81, 6.79] | 0.74 |
| path | 64 | 640 | 1,600 | 3.22 | 6.16 [5.63, 6.70] | 0.67 |
| rand | 64 | 640 | 1,309 | 3.26 | 4.99 [4.51, 5.50] | 0.21 |
| off | 64 | 640 | 1,277 | 3.25 | 5.05 [4.57, 5.56] | 0.32 |
| full | 64 | 7,038 | 14,402 | 2.85 | 4.30 [3.83, 4.80] | 0.21 |

Paired by network and draw, path examples left more worst-case weakness than the same number of random examples in 14, 15 and 15 of 15 runs at *N* = 4, 16 and 64 (mean differences 3.2, 2.3 and 1.2 points). Against off-path examples: 14, 14 and 12 of 15. Path examples had more option rows than the others, so the difference is not from having more decisions or option rows. The conditions are not identical in every respect: random examples contain slightly more decisions with a real choice, and updates differ by up to 5% at 64 deals (at 4 deals all receive exactly 200). These pairwise counts reuse networks, test deals and nested example sets, so they are not independent experiments.

- **The coverage effect survives matching, and it shrinks as examples are added.** At 64 deals, path examples leave about 1.2 points more weakness than random ones.
- **Off-path examples did about as well as random ones.** Random examples already include many deep positions (about 300 of 640 at 64 deals). This does not show that examples aimed at a network's actual errors would give no further benefit.
- **The standard test misses the difference.** At 16 and 64 deals, it scored path-tuned and randomly tuned networks within 0.11 points of each other, while their worst cases differed by 2.3 and 1.2 points. After 64 deals of path examples it read 3.22, against 2.81 with the password on, while the worst case read 6.16 against 4.24.
- **Plenty of examples approximately restore password-on performance.** With every decision from 64 deals, the mean worst-case loss fell to 4.30, against 4.24 with the password on.

Full output: [sandbag_unlock_results.txt](sandbag_unlock_results.txt).

## Limits

- This is a small game with small networks (one architecture, 5 seeds).
- "The worst move" is an extreme way to underperform. A real sandbagger would usually play only slightly worse.
- The hiding networks were given training targets based on depth. A real model would have to work out on its own where it is being tested.
- The testers are white-box: they know the player's exact strategy and search exhaustively. Real evaluators are black-box and limited.
- Training data covers the perfect player's tree. Once a network errs, it can reach positions it never trained on, so some measured weakness may be ordinary distribution shift (Ross et al., 2011).
- Depth depends on the tie-breaking rule chosen for the perfect player.
- Unlike the later experiments in the main README, these predictions were not committed before the runs.

## Reproduce

```bash
python3 sandbagging/sandbag.py --deals 2000                                           # about 3 minutes on 2 cores
python3 sandbagging/sandbag_depth.py --deals 1000                                     # about 3 minutes
python3 sandbagging/sandbag_trained.py --train-deals 1000 --test-deals 300 --seeds 5  # about 35 minutes
python3 sandbagging/sandbag_unlock.py --train-deals 1000 --test-deals 200 --seeds 5   # about 10 minutes after the above
```

Needs Python 3.8+, `numpy` and `scikit-learn` (run with 1.9.1). Trained networks are cached in `~/.cache/sandbag` (set `SANDBAG_CACHE` to change this). The cache key includes the training code, settings and deals, so a changed experiment retrains. The first two scripts are deterministic.
