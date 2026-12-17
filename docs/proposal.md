# Proposal: Does recurrent depth lower the alignment tax of steering?

Dec 16, 2026 · @Thomas Berhe

Steering vectors are an important tool for alignment, but they can come with a sharp “alignment tax”: steering hard enough to change behavior also degrades capabilities. I want to study how this tradeoff extends to looped transformers, which apply the same block of layers many times. My hypothesis is that the extra loop iterations undo the capability degradation of a steering vector faster than they undo the steering itself. If so, alignment researchers could steer a looped model much more aggressively without giving up performance.

This is meant for a 3–4 page workshop-style paper for a course, so the design is kept small, and a null result is acceptable.

## Intuition

I imagine that steering pushes the model’s activations toward safer areas, but may also push them off the “manifold” that the later layers expect, which is what degrades capabilities. With extra recurrent depth, the looped transformer may be able to find its way back onto the manifold without undoing the steering. We will not test the manifold picture directly; it is only the motivation.

One catch shapes the whole design. Simply turning down the steering strength α also reduces the damage, and it costs no extra compute. So the loop is only interesting if it does better than a weaker vector would.

## Setup

We use Huginn-0125 (Geiping et al., 2025), an off-the-shelf 3.5B-parameter looped transformer that fits on one 24 GB GPU. It runs a 4-layer core r times between a 2-layer prelude and a 2-layer coda, and r can be chosen at inference, so no training is needed. Two facts from the paper matter here. At r = 1 the model is at chance on ARC-Challenge (24.1%, against 38.2% at r = 32), so there is no capability to degrade at depth 1 and we work at r = 4 to 64. Also, the loop forgets its random starting state, so it may forget a steering vector that is added only once.

We steer one behavior. Refusal is preferred (a vector from harmful vs. harmless instructions); sentiment is the fallback if refusal does not respond cleanly to steering in a short pilot. Vectors are built with contrastive activation addition (Rimsky et al., 2024): the difference of mean states over about 200 contrastive pairs. We build one vector per loop iteration, since the direction may drift from one iteration to the next.

The vector is added in three ways:

| Mode | Where the vector is added | Settings | What it tells us |
| --- | --- | --- | --- |
| **Reference** | Once, after the last iteration and just before the coda | r = 4, 8, 16, 32, 64 | The loop never acts on the vector, so this is plain steering. It is the baseline for the other two. |
| **One-shot** | Once, n iterations before the end of a 32-iteration run | n = 1, 2, 4, 8, 16, 28 | My original idea: does the loop recover from a single kick? |
| **Persistent** | After every iteration | r = 4, 8, 16, 32, 64 | Whether a constant push settles into a useful state, in case the loop simply forgets a single kick. |

## Measurement

Each run is compared with an unsteered run at the same depth.

| Quantity | How we measure it | Data |
| --- | --- | --- |
| Steering effect (ΔB) | Shift in log-probability toward refusal at the first response token | About 200 harmless instructions |
| Capability degradation (ΔC) | Increase in next-token loss | About 200 neutral passages of 256 tokens |
| Sanity check | ARC-Challenge accuracy at r = 32, for a few values of α | About 500 questions |
| Control | The same two measurements with a random vector of the same size | Same as above |

Everything is scored from likelihoods with no generation. With each setting run from 2 random starting states, the whole grid is about 300 runs, roughly one GPU-day.

We cannot just compare how fast the two effects fall off. For small perturbations, the steering effect grows roughly linearly with the size of the perturbation and the damage roughly with its square, so the damage falls faster whenever a vector merely shrinks. Instead we convert both effects into the same unit, the strength of a plain vector, and call the ratio the selectivity S:

1. **Calibrate.** At each depth, sweep α in the reference mode (8 values). This gives the steering effect and the damage as functions of α.
2. **Convert.** For any other run, α\_B is the reference α that gives the same steering effect, and α\_C is the reference α that gives the same damage.
3. **Divide.**

```latex
S = \frac{\alpha_B}{\alpha_C}
```

S = 1 means the run is no better than a plain vector of some other strength. S > 1 means it steers like a strong vector and damages like a weak one.

## What we expect to find

My hypothesis predicts that S is above 1 and grows with the number of loop iterations (n for one-shot, r for persistent). The growth is the important part: S above 1 at a single depth could come from a poor reference vector, or from the processing that later layers do in any transformer. Every outcome below is something we can report.

| Result | What it would mean |
| --- | --- |
| S above 1 and growing with iterations, in both modes | The hypothesis holds: the loop repairs damage selectively. |
| S above 1 in one-shot only, before the effect fades | The mechanism exists but is transient. |
| S above 1 in persistent only | Settling under a constant push helps; recovery from a single kick does not. |
| S above 1 but flat across depth | The vector is reshaped, but extra loops add nothing. Not a recurrence effect. |
| S ≈ 1 everywhere | Null: extra depth is equivalent to a smaller α. |
| S below 1 | The loop erases the steering faster than the damage. |
| One-shot steering effect gone within a few iterations | The loop forgets the kick before S can be measured. We report how fast it forgets. |

## Out of scope

No training or fine-tuning, no other models, no second behavior, no generation-based benchmarks, and no direct test of the manifold intuition. We also skip a comparison against a non-looped transformer: Huginn’s fixed-depth twin is near chance on ARC-Challenge (27%), so it has little capability to degrade.

## Still to settle

- [x] How the released Huginn code exposes the state at each iteration (settled in week 1; see the study README)
- [x] Whether refusal is strong enough to steer in this model: it is not, so the study uses sentiment
- [x] The exact range of α (frozen before the main grid; see the study README, "Main-run settings")
- [x] Checking the citations against their sources

The full method, run grid, analysis rules, risks and design decisions are in Full draft.
