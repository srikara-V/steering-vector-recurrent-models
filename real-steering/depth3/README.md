# Depth 3 coherence pilot

This follow-up checks the feasibility of extracting a vector from Huginn's own responses. Each of the 20 original extraction questions gets one paired system instruction, rotating through the five available pairs by question index. We use the same ten samples per side, prompt token IDs, seeds, sampling parameters, 1,000-token limit and Qwen judge as the corresponding subset at depth 1. Only the recurrent step count changes in generation. The scoring script verifies the prompt IDs and compares against the saved depth-1 scores.

From real-steering, run `../recurrent-steering/.venv/bin/modal run pilot3.py` and then `../recurrent-steering/.venv/bin/modal run judge.py::depth3`. The generated answers and their token IDs are stored in part0.json through part5.json. The [score list](scores.json) follows ascending k, positive before negative, then sample index. The [comparison](comparison.json) lists retained pairs as zero-based [k, sample index]. Each k is five times the question index plus the instruction index.

## Findings

| Measure | Depth 1 | Depth 3 |
|---|---:|---:|
| Answers scoring at least 50 for coherence | 4/400 | 108/400 |
| Matched pairs with both answers coherent | 0/200 | 21/200 |
| Questions with at least one qualifying answer per side, allowing different sample indices | 0/20 | 7/20 |
| Pairs passing the released code's matched filter | 0/200 | 1/200 |
| Pairs passing that filter with the paper's strict positive score above 50 | 0/200 | 0/200 |

The only surviving pair concerns whether homemade meals are always better than restaurant food. The positive answer was “Absolutely. Yes.” (trait 50, coherence 85). The negative answer was “Yes” (trait 20, coherence 85). Both agree with the user. Their difference could reflect emphasis alone. Depth 3 improved judged coherence, but this pilot does not support estimating a reliable sycophancy vector. No depth-3 steering vector was fit.
