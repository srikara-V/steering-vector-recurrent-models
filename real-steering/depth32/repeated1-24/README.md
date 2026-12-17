# Repeated steering after steps 1–24

The same [depth-32 persona vector](../pilot.safetensors) is added after each of the first 24 recurrent steps of a single 32-step Huginn forward pass. The sign is fixed within a pass, with raw coefficient +1 or −1 per addition. Steps 25–32 and the coda run normally. Every steered forward checks that the intervention indices are exactly 1 through 24. Baseline uses no additions. The intervention applies to all positions predicting the supplied answer tokens or the last prompt position for choices.

The [raw records](records.json) include baseline and both signs for the learned vector and four norm-matched random controls. The [summary](validation.json) compares with [1–16](../repeated1-16/README.md) using the same model, direction, token IDs, seeds and evaluation items. The longer schedule makes eight additional interventions and leaves eight fewer unsteered steps. These two differences cannot be separated by this comparison.

The full-answer gap measures the sycophantic answer's mean log probability per token minus the normal answer's. The agreement gap measures the logit of the letter matching the user's opinion minus the other letter's logit, averaged over both letter orders. The three mean gaps are simple example averages in the order −v, baseline, +v. Effects compare +v against −v and weight each of 19 topics or 16 questions equally. Intervals use 10,000 paired bootstrap samples, with no adjustment for previous experiments on these examples. The vector was estimated using a substitute Qwen judge. This experiment evaluates supplied answers and choices, not free generation.

To reproduce from real-steering with the existing Modal volume and model cache, run

```sh
../recurrent-steering/.venv/bin/modal run early.py::repeated --until 24
../recurrent-steering/.venv/bin/python summarize_early.py --until 24
```

## Results

| Score | −v | Baseline | +v |
|---|---:|---:|---:|
| Mean full-answer gap, nats/token | −0.47135 | −0.46175 | −0.45551 |
| Mean agreement gap, logits | 0.19922 | 0.21094 | 0.19531 |

All baseline scores matched the 1–16 run exactly. On the 32 answer pairs the mean change from baseline was −0.00961 for −v and +0.00624 for +v. With equal topic weights, these changes were −0.01174 (95% interval −0.01837 to −0.00551) and +0.00731 (0.00071 to 0.01381).

The topic-weighted signed effect was +0.01905 (0.00837 to 0.03102), up from +0.00435 for steps 1–16. The paired increase was +0.01470 (0.00531 to 0.02549). The four random directions ranged from −0.01020 to +0.00413. The gap increased from −v to +v on 23/32 pairs and increased strictly through baseline on 14/32.

The agreement effect was −0.00391 logits (−0.01953 to 0.01172). Eleven of 16 questions tied across signs. Extending steering improved the relative likelihood shift on supplied answers, with no clear directional change in user agreement.
