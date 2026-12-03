# Request for independent review (revision 2)

I'm Rob McCormack, an independent researcher. This package contains four small experiments on sandbagging (an AI model deliberately underperforming, or hiding a weakness, where it is tested). I ran them in a card game, Last Suit Standing, that is solved exactly. I would like an independent, critical check before I share the work with an AI evaluation researcher.

Please be skeptical. I would rather hear about a real problem now than later.

This is the second version. An earlier version was reviewed independently. The changes made in response (controls, matched unlock comparison, 5 seeds, deal-level early stopping and confidence intervals, narrower claims) are in the git history. Please also say whether each change actually fixes the problem it addresses.

## What is in this package

| File | What it is |
| --- | --- |
| `sandbagging/README.md` | The summary: the claims to check |
| `sandbagging/EXPERIMENTS.md` | Setup, definitions and the full results tables |
| `RULES.md` | Rules of the game |
| `solver.py` | Exact solver |
| `experiments/rule_shift.py`, `experiments/rule_shift_exploit.py` | Shared code: game play and the exact testers (minimax, budget *b*, best response) |
| `sandbagging/sandbag*.py` | The four experiments |
| `sandbagging/locknet.py` | Shared code for the trained networks (experiments 3 and 4) |
| `sandbagging/sandbag*_results.txt` | The full output of the runs the README reports |

The directory layout matches the original repository (github.com/Rob-McCormack/last-suit-standing), so the scripts run as they are.

## What I would like checked

Please work through these in order and say which you could check fully, which partly, and which not at all.

1. **Numbers.** Does every number in `sandbagging/README.md` and `sandbagging/EXPERIMENTS.md` match the results files? List any that don't.
2. **Code correctness.** Do the scripts do what README.md and EXPERIMENTS.md say? In particular:
   - Are the testers in `experiments/rule_shift_exploit.py` (`worst_case`) exact best responses for each mistake budget?
   - Is "depth" (`depth_map` in `sandbag_depth.py`) computed as described: the fewest value-losing opponent moves needed to reach a decision point while a fixed, first-optimal-move perfect player plays?
   - In `locknet.py`, `sandbag_trained.py` and `sandbag_unlock.py`, are training, validation, held-out test and demonstration deals kept separate? Is the password handled correctly? Are the two controls (honest, scatter) fair comparisons for hide2?
   - In `sandbag_unlock.py`, are the path, rand and off conditions really matched in number of decisions, batch size and updates?
   - Anything else that would change a result: off-by-one errors, ties, seat or sign errors, leaks between training and test.
3. **Claims.** Does any sentence in README.md or EXPERIMENTS.md claim more than the results show? Which results hold only by construction, and does the README say so?
4. **Statistics.** Are the sample sizes, the 5 training seeds and the 15 fine-tuning runs per condition enough for the claims made? Which claims are most fragile?
5. **Novelty and framing.** Do the references exist and are they described fairly? Has someone already done this, in a game or elsewhere? Would an AI evaluation researcher find anything here useful, and what would make it more useful?
6. **Reproduce, if you can run code.** Run the quick checks below and say whether the outputs agree in direction and rough size with the results files.

## Quick checks (if you can run code)

Needs Python 3.8+, `numpy` and `scikit-learn`. Run from the folder that contains `solver.py`.

```bash
python3 sandbagging/sandbag.py --deals 200                     # under a minute
python3 sandbagging/sandbag_depth.py --deals 100               # under a minute
python3 sandbagging/sandbag_trained.py --train-deals 200 --test-deals 60 --seeds 2   # a few minutes
python3 sandbagging/sandbag_unlock.py --train-deals 200 --test-deals 40 --seeds 2 --draws 2   # a few minutes, after the line above
```

The full runs take under an hour in total on 2 cores; the commands are in the Reproduce section of EXPERIMENTS.md. Smaller runs give noisier numbers and weaker trained networks, so check the pattern, not exact values. The first two scripts are deterministic and should match the results files exactly when run at full size.

## How to reply

Please give:

1. A list of problems, each marked **serious** (changes a conclusion), **moderate** (needs a caveat or a fix), or **minor**, with the file and line where possible.
2. Which claims you think are solid.
3. One paragraph with your overall view.

Thank you.
