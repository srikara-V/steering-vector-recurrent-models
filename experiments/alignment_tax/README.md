# Alignment-tax study

This folder holds the proposal's experiment. Nothing here has been implemented yet. The steps below are ordered by dependency.

| Step | What to build | Reuse from |
|---|---|---|
| 1. Data | ~200 harmful/harmless instruction pairs for extraction; ~200 held-out harmless instructions for ΔB; ~200 neutral 256-token passages for ΔC; ~500 ARC-Challenge questions | ARC loading and scoring in `archive/grammar-steering/arc_eval.py` and `archive/experiment2-capability-eval/protocols.py`; WikiText windows in the same `protocols.py` |
| 2. Refusal pilot | Check that refusal responds cleanly to reference-mode steering. If it doesn't, switch to sentiment | `archive/behavior-steering` (CAA refusal, depth 32) and `archive/sentiment-steering` |
| 3. Extraction | One CAA vector per boundary 1..64 from the harmful/harmless pairs, at the last prompt token | Per-boundary capture in `archive/steering-vec-extract/extract.py` |
| 4. Scoring | ΔB: change in log-probability of refusal at the first response token. ΔC: change in mean next-token loss. Both are relative to an unsteered run with the same seed and depth | `recurrent_steering.model.forward` |
| 5. Grid | Reference α sweep (8 values) at r ∈ {4, 8, 16, 32, 64}; one-shot n ∈ {1, 2, 4, 8, 16, 28} at r = 32; persistent at r ∈ {4, …, 64}; random-vector controls; 2 seeds | `BoundaryIntervention.reference / one_shot / persistent` |
| 6. Analysis | Invert the reference curves to get α_B and α_C, then S = α_B / α_C, with bootstrap intervals | — |

Open design choices to settle before step 5:

- **Units of α.** Is it a multiple of the raw per-iteration vector norm, or of the mean residual norm at that boundary? In persistent mode, should α be per addition or the total?
- **Refusal target tokens for ΔB.** For example, the first token of "I cannot…" or "I'm sorry…" versus compliance tokens.
- **Steering positions for ΔC.** Every position, or only the predicting positions?
