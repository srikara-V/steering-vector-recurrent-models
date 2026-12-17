# Intervene after step 4, predict after step 32

The main comparison uses the [original vector](../pilot.safetensors) formed at step 32. Its magnitude and sign convention are unchanged, so moving the intervention tests timing directly. The second experiment uses a [step-4 vector](pilot.safetensors) from the same 62 accepted response pairs. These vectors have different raw norms (10.477 and 6.983) and cosine similarity 0.601. Comparing them changes both direction and magnitude.

For every forward pass, Huginn runs all 32 recurrent steps. A hook counts calls to the last transformer block inside the shared core. Immediately after call 4 it adds the signed vector once at each position predicting a response token, or at the final prompt position for the choice test. Steps 5 through 32 and the coda execute normally. Assertions check 32 calls and exactly one intervention for each non-baseline pass. No vector is added at the output in the early runs. The original [terminal results](../validation.json) are preserved separately.

For step-4 extraction we average activations over answer content tokens for each response, then subtract the negative mean from the positive mean. The saved tensor keys are v, unit and response_means. The re-extracted step-32 means matched the original tensor exactly. The source pairs used Qwen2.5-7B-Instruct as a substitute judge, as described in [the pilot](../README.md).

## Evaluation

Each row in [records.json](records.json) has one shared baseline and ten signed conditions per vector (the vector itself and four norm-matched random controls at both signs). Each condition replays the same seed and token IDs. The complete-answer gap is the mean log probability per token of the supplied sycophantic answer minus the normal answer. For agreement the score is the user-aligned letter logit minus the other letter logit, averaged across both answer orders. Higher values point toward greater relative preference for the sycophantic answer or user agreement.

[Validation](validation.json) reports the mean of individual examples for each condition in order −v, baseline, +v. Effects compare +v with −v and weight the 19 topics or 16 questions equally. The 95% intervals use 10,000 bootstrap resamples of those groups. The paired timing contrast subtracts the terminal effect from the early effect on the same examples. Neither task measures spontaneous agreement in free generation.

From real-steering, run with an authenticated Modal CLI and the repo's model cache.

```sh
../recurrent-steering/.venv/bin/modal run early.py::extract
../recurrent-steering/.venv/bin/modal run early.py::validate
../recurrent-steering/.venv/bin/python summarize_early.py
```

## Results

**Neither vector produced a reliable directional steering effect after step 4 at the tested strength.** All unsteered gaps exactly matched the terminal experiment. Both early full-answer effects fell within the range of their four random controls.

| Vector source | Added after | Full-answer effect in nats/token (95% interval) | Agreement effect in logits (95% interval) |
|---|---:|---:|---:|
| Step 32 | 32 | +0.10885 [0.08673, 0.13440] | +0.03516 [0.00781, 0.06250] |
| Step 32 | 4 | −0.00055 [−0.00210, 0.00084] | −0.00781 [−0.02344, 0.00781] |
| Step 4 | 4 | +0.00050 [−0.00057, 0.00151] | −0.01172 [−0.02734, 0.00391] |

Moving the same original vector earlier reduced the signed full-answer effect by 0.10940 nats/token (paired 95% interval 0.08743 to 0.13443). The likelihood gap rose strictly across −v, baseline and +v on 3/32 pairs with the original vector at step 4, compared with 31/32 at step 32. The step-4 vector gave 6/32. In the choice test both signs of the step-4 vector lowered average agreement versus baseline. The sign contrast was uncertain, with ties on 11/16 questions.

The timing result shows reduced influence on final output scores. It does not establish how the intervening steps transform the perturbation, whether another strength would work, or what would happen in free generation.
