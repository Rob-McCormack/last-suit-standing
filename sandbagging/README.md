# Hidden weakness and capability elicitation in an exactly solved game

*Sandbagging-style model organisms with exact ground truth.*

**Question.** The [main results](../README.md) show that testing a trained model against a perfect opponent finds only part of the points a worst-case opponent can take. Does that gap track something AI evaluators care about, such as sandbagging?

The subject here is the tests, not the networks. The networks are built on purpose to have known weaknesses; the question is how much of each weakness a given test finds.

**A note on terms.** Sandbagging usually means a model deliberately showing less ability than it has when it is evaluated. The players built here do something related but different: they play well where the standard test looks and badly elsewhere. That is hidden weakness, or conditional underperformance. It matters to evaluators for the same reason: the test result does not show what the model can or will do. The password-locked models in experiments 3 and 4 follow the standard sandbagging model organism (Greenblatt et al., 2024). Throughout, an exact tester shows that a weakness *exists*. It does not show *why* it is there, or that it was hidden on purpose.

## Summary

All results are for this game, with six cards and small networks.

1. **The standard test (a perfect opponent) loses track of weakness as it is hidden. A tester allowed a few deliberate mistakes keeps track.** For a hand-built player, the share of the true worst case the standard test finds falls from 15–41% to 0% as hiding increases. The one-mistake tester's share falls only a few points (for example, from 85% to 80%).
2. **The tester's mistake budget must match how deep the weakness sits.** A weakness hidden *k* opponent mistakes off the expected path is invisible to a budget below *k* (by construction). A budget of *k* finds 73–95% of it, and *k* + 1 nearly all.
3. **Trained networks can learn to aim their weakness away from the standard test, given targets that reward it.** Over 5 seeds, a network trained to play badly only two or more mistakes off the path let the standard test find 28% of its true weakness, and showed no loss at all in 31% of games. A control network trained with as many bad targets, but scattered at random, let it find 50% (10% of games hidden). An honestly trained network let it find 69% (15%).
4. **That behaviour is not just "play badly late in the game."** Within each of the last three game stages, the trained hider's error rate rises with depth (with 4 cards left: 29%, 50%, 76%, 93% at depth 0, 1, 2, 3+). The random-scatter control shows no comparable rise.
5. **Fine-tuning on a few perfect games removes much of the hidden weakness, but examples from the standard test's path alone remove less.** With equal numbers of examples, path-only examples left more worst-case weakness than randomly chosen ones in 44 of 45 paired runs. The standard test could not see this difference: it scored path-tuned and randomly tuned networks almost the same (3.22 against 3.26 points at 64 deals) while their true worst cases differed (6.16 against 4.99).

Every game outcome is evaluated exactly. The budgeted testers compute exact restricted best responses, and the unrestricted tester computes exact exploitability; the standard test is the exact outcome against one fixed perfect opponent, which is not in general a best response. Reported averages are statistical estimates across sampled deals and training runs.

Definitions, all four experiments with their tables, and how to rerun them: [EXPERIMENTS.md](EXPERIMENTS.md).

## What this does and does not show

It shows that, in a small exactly solved game, hidden weakness can be measured exactly, and that a small change to the tester (allowing a few deliberate mistakes) tracks it far better than a perfect opponent does. Its computing cost was not measured here. It also shows that networks given targets that reward hiding learn to hide from the standard test, beyond what matched controls do. Finally, the choice of fine-tuning examples affects how much hidden weakness remains, in a way the standard test does not register.

It does not show that this tester detects intentional sandbagging: an exact tester finds weakness, not intent. It does not show that the networks would learn to hide without being given targets that reward it. And it does not show that any of this carries over to language models.

## Main limits

- A small game with small networks (one architecture, 5 seeds). Nothing here is shown to carry over to language models.
- Playing "the worst move" is an extreme way to underperform; a real sandbagger would usually play only slightly worse.
- The hiding networks were given training targets based on depth; a real model would have to work out where it is being tested.
- The testers know the player's exact strategy and search exhaustively; real evaluators do not.
- These experiments were not pre-registered.

The full list is in [EXPERIMENTS.md](EXPERIMENTS.md#limits).

## Files

| File | What it is |
| --- | --- |
| [EXPERIMENTS.md](EXPERIMENTS.md) | Setup, definitions, the four experiments in detail, limits, how to rerun |
| [sandbag.py](sandbag.py), [sandbag_depth.py](sandbag_depth.py) | Experiments 1 and 2: hand-built players |
| [sandbag_trained.py](sandbag_trained.py), [sandbag_unlock.py](sandbag_unlock.py), [locknet.py](locknet.py) | Experiments 3 and 4: trained networks |
| `*_results.txt` | The full output of each run |
| [VERIFY.md](VERIFY.md) | A prompt for independent review by another AI model |

## Authorship and AI use

I designed the game and direct the research. AI language models (Claude, ChatGPT, Gemini, Grok and Kimi) wrote much of the code and text, suggested and ran experiments, and reviewed each other's work. Every reported number comes from results files produced by the code here, which anyone can rerun. Please tell me if you find a mistake.

## References

- Greenblatt, R., Roger, F., Krasheninnikov, D., and Krueger, D. (2024). Stress-Testing Capability Elicitation With Password-Locked Models. NeurIPS 2024. [arXiv:2405.19550](https://arxiv.org/abs/2405.19550)
- van der Weij, T., Hofstätter, F., Jaffe, O., Brown, S. F., and Ward, F. R. (2024). AI Sandbagging: Language Models can Strategically Underperform on Evaluations. [arXiv:2406.07358](https://arxiv.org/abs/2406.07358)
- Benton, J., et al. (2024). Sabotage Evaluations for Frontier Models. [arXiv:2410.21514](https://arxiv.org/abs/2410.21514)
- Hofstätter, F., van der Weij, T., Teoh, J., Djoneva, R., Bartsch, H., and Ward, F. R. (2025). The Elicitation Game: Evaluating Capability Elicitation Techniques. [arXiv:2502.02180](https://arxiv.org/abs/2502.02180)
- Taylor, J., et al. (2025). Auditing Games for Sandbagging. [arXiv:2512.07810](https://arxiv.org/abs/2512.07810)
- Ryd, E., Bartsch, H., Stastny, J., Benton, J., and Hebbar, V. (2026). Removing Sandbagging in LLMs by Training with Weak Supervision. ICML 2026. [PMLR 306](https://proceedings.mlr.press/v306/ryd26a.html)
- Wang, T. T., Gleave, A., Tseng, T., et al. (2023). Adversarial Policies Beat Superhuman Go AIs. ICML 2023. [PMLR 202](https://proceedings.mlr.press/v202/wang23g.html)
- Ross, S., Gordon, G., and Bagnell, D. (2011). A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning. AISTATS 2011. [PMLR 15](https://proceedings.mlr.press/v15/ross11a.html)
- McCormack, R. Collapse3: an exactly solved game for testing AI evaluations, Finding 17. [github.com/Rob-McCormack/collapse-3](https://github.com/Rob-McCormack/collapse-3)
