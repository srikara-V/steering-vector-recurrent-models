# Archived pilots

These are the exploratory steering experiments that came before the alignment-tax study. They are kept for reference. **They do not run from this layout.** Their paths still point to the old `recurrent-steering/` folder and to a shared Modal volume (`huginn-steering-extraction`).

To run one, or to get back the files that were removed here, use the commit from before the cleanup, `ba62db4`:

```sh
git show ba62db4:behavior-steering/runs/pilot/refusal/vector.safetensors > refusal.safetensors   # one file
git worktree add ../pre-cleanup ba62db4                                                          # whole old tree
```

All vectors (`*.safetensors`), ARC parquet copies and raw outputs of 100 KB or more (per-sample records, shards, judged generations) were removed. Summaries, results tables, configs, prompts and code remain. Some links in the READMEs below now point to removed files.

## What each pilot found

All runs use Huginn-0125 at revision `bb6621b`. "Early" means the vector was added after recurrent steps 1–16 of a depth-32 run. "Terminal" means it was added once after the last step, before the coda.

| Folder | Behavior and method | Main result |
|---|---|---|
| [truth-pilot](truth-pilot/README.md) | Truthfulness. 8 contrast pairs extracted at depth 16 and injected at boundary j of a T-step run | Effects were no larger than random controls. Motivated the larger CAA-based extraction |
| [steering-vec-extract](steering-vec-extract/README.md) | Sycophancy, CAA A/B pairs. One vector per boundary 1–64 | Extraction pipeline only. The vectors are on the Modal volume |
| [experiment1-steerability](experiment1-steerability/README.md) | Sycophancy, CAA. Injected once at its own boundary at depth 64 | Results are on the Modal volume, not in git |
| [experiment2-capability-eval](experiment2-capability-eval/README.md) | Effect-matched sycophancy steering vs. MMLU, ARC-C, GSM8K, WikiText | Results are on the Modal volume. The protocols (`protocols.py`) are reusable |
| [experiment3-inference](experiment3-inference/README.md) | Depth (4–64) × boundary grid, built on experiment 2 | Results are on the Modal volume |
| [behavior-steering](behavior-steering/README.md) | CAA refusal, hallucination, myopic reward, corrigibility, sycophancy at depth 32 | Early steering: only refusal (mostly −v) and hallucination move reliably, and only by small amounts. Terminal steering has clearly larger effects |
| [sentiment-steering](sentiment-steering/README.md) | Persona-style sentiment vector | Terminal: +18.7 sentiment points. Early: no effect (within the random-control range) |
| [grammar-steering](grammar-steering/README.md) | BLiMP agreement, plus full ARC-Easy/Challenge | Early steering failed even at norm ≈ 590. At large norms ARC drops 2–3 points for the vector, its opposite sign and shuffled controls alike |
| [real-steering](real-steering/README.md) | Persona-vector sycophancy at depths 1, 3, 32 | Depth 1–3 outputs are mostly incoherent. Depth 32 gives a clear likelihood shift (+0.11 nats/token) |
| [persona-vector](persona-vector/README.md) | Persona sycophancy from the authors' released pairs, one vector per boundary 1–64 | Pipeline only. The results are on the Modal volume |

The recurring pattern across pilots: **a vector added early in the loop is largely washed out by the remaining iterations, while the same vector added at the terminal boundary works.** This is the "one-shot effect gone within a few iterations" outcome from the proposal. That is why the new study has a persistent mode and calibrates α carefully.

[STEERING_VECTOR_CREATION_INSTRUCTIONS.md](STEERING_VECTOR_CREATION_INSTRUCTIONS.md) is the brief that the sycophancy extraction pipeline was built from.
