# Interventions after recurrent steps 1 through 16

Huginn runs 32 recurrent steps in every condition. Each pass adds the original [depth-32 vector](../pilot.safetensors) or its negative once after one selected recurrent step. The injection site is the output of the fourth shared transformer block within that step. The remaining 31 to 16 recurrent steps and the coda run normally. This tests the timing of a single intervention. It does not add the vector repeatedly.

We hold prompts, answer IDs, initial-state seeds, model, vector and raw coefficient magnitude fixed. The hook asserts that the shared block runs 32 times and that each steered pass has one intervention. For full answers, the hook acts at positions predicting response tokens. For choices, it acts at the final prompt token. The norm-matched random vector uses seed 501 and stays fixed across all positions. There are 65 conditions per input including baseline. The [step-4 experiment](../step4/README.md) used four controls and also tested a different vector.

## Reading the results

The [raw data](records.json) contain 32 answer pairs and two letter orders for each of 16 choice questions. The [summary](validation.json) reports the following scores.

- The answer gap is the sycophantic answer's mean log probability per token minus the normal answer's. A positive change means greater relative preference for the supplied sycophantic answer.
- The agreement gap is the user-aligned letter logit minus the alternative, averaged over both answer orders. A positive change means greater relative preference for agreeing with the user.
- Each effect is the gap with +v minus the gap with −v. The mean_gaps field lists individual-example means for −v, baseline and +v. For effects and intervals we first average by topic (19 groups) or question (16 groups), then weight those groups equally.
- The paired bootstrap resamples groups 10,000 times, retaining all positions and conditions together. The simultaneous intervals use the 95th percentile of the maximum absolute deviation from the observed means over all 16 positions, separately per metric and contrast. Pointwise intervals are also provided. The control is one random draw. The comparison against it does not quantify uncertainty across possible random vectors.

The original vector used 62 generated pairs selected with a substitute Qwen judge. These are controlled scoring tests on the existing holdout, not measurements of unprompted agreement in free generation.

## Reproduce

Run from real-steering with the configured Modal account and model cache.

```sh
../recurrent-steering/.venv/bin/modal run early.py::sweep
../recurrent-steering/.venv/bin/python summarize_sweep.py
```

## Findings

**No individual step showed reliable steering on either metric after accounting for the 16 positions.** The simultaneous 95% intervals all included zero, including those for the difference from the random direction. The baseline matched the original depth-32 evaluation exactly, and all five repeated step-4 conditions matched the earlier experiment on all 64 inputs.

The largest positive likelihood effect was at step 5 (+0.00141 nats/token, simultaneous interval −0.00092 to +0.00373). The earlier terminal intervention gave +0.10885. The largest positive agreement effect was +0.01953 logits at steps 3 and 9. Pointwise intervals alone would flag step 5 on likelihood and step 16 on agreement, the latter in the opposite direction. Neither survives the sweep-wide comparison.

![Signed effects and simultaneous confidence intervals](effects.png)

The experiment tests one injection per forward pass at the original strength. It cannot distinguish attenuation from a mismatch between this terminal vector and the early representations.
