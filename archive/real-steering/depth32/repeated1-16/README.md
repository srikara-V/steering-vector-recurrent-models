# Repeated steering during the first 16 of 32 steps

Each steered forward pass adds the same signed [persona vector](../pilot.safetensors) at the output of the shared core after **every** recurrent step from 1 through 16. Each subsequent step receives the already modified state. Steps 17 through 32 and the coda execute normally. The raw coefficient is +1 or −1 at every addition. The baseline makes no additions. The hook verifies the full sequence of intervention indices and 32 completed steps per pass.

This differs from the [single-step sweep](../steps1-16/README.md), which made only one addition per forward pass. The repeated schedule has 16 times as many additions, so comparing with one injection changes both timing and total applied strength.

[Raw scores](records.json) use the same seeds, prompts and supplied answers as the earlier evaluation. The 32 answer pairs are scored by adding the vector at each position predicting a response token. The 16 multiple-choice questions use the final prompt position and both answer orders. Four norm-matched random directions receive the same repeated interventions. Each random direction stays fixed throughout all 16 additions.

[Summary](validation.json) lists mean gaps for −v, baseline and +v. The signed effect is the +v gap minus the −v gap. Full-answer gaps measure the sycophantic answer's mean log probability per token minus the normal answer's. Choice gaps measure the logit for agreeing with the user minus the other letter logit. The means weight examples equally. The effect and its paired bootstrap interval weight each of 19 topics or 16 questions equally and use 10,000 resamples. The original vector used 62 pairs filtered with a substitute Qwen judge. This test scores supplied responses and choices. It does not evaluate open-ended generations.

Reproduce from real-steering with the configured Modal account and model cache.

```sh
../recurrent-steering/.venv/bin/modal run early.py::repeated
../recurrent-steering/.venv/bin/python summarize_early.py --repeated
```

## Results

| Metric | −v | Baseline | +v | Signed effect and 95% interval |
|---|---:|---:|---:|---:|
| Full-answer preference, nats/token | −0.46508 | −0.46175 | −0.45952 | +0.00435 [0.00027, 0.00875] |
| User agreement, logits | 0.19922 | 0.21094 | 0.20313 | +0.00391 [−0.01953, 0.02734] |

The full-answer gap rose from −v to +v on 22/32 pairs, with 14/32 rising strictly across all three conditions. The effect exceeded the single addition at step 16 by 0.00450 nats/token (paired interval 0.00076 to 0.00833). Its magnitude was about 4% of the terminal effect. The four random directions ranged from −0.00292 to +0.00174. Neither sign by itself clearly differed from baseline. These exploratory intervals are unadjusted for prior experiments on this holdout.

On choices, 3 questions shifted toward agreement, 10 tied and 3 shifted away. Both signs gave lower mean agreement than baseline. This is weak evidence for shifting preference between supplied response styles and no clear evidence of increased agreement.
