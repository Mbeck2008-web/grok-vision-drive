# rv_diff_eval prereg amendment 1 (2026-12-15, written 07:46 AM CST)

Trigger: Skeptic's fix list on gvd/rv-diff-eval @ 33e7131 (fix 1), and the GVD ruling written into /workspace/shared-cache/handoffs/rv_diff_eval_33e7131.md ("GVD ruling (7:46 AM CT Dec 15, before any holdout exists)").

Timing: written BEFORE any holdout exists. Split v2 (sha256 b6771fd898cd4ef74f5b3f33a9aed8a0e5e70592def09d4e2b24df658a13368a) has holdout = [] and no third clip is on the box; no holdout pair has been read (--allow-holdout was never passed). The frozen prereg /workspace/shared-cache/handoffs/rv_diff_eval_prereg.md (sha256 630096f5645835a474f3b3abc870b0f320f496e77f241ed6110e87e572eb2a3b) is NOT edited; this file only adds rules.

## Rules
1. Fewer than 10 effective blocks: the AC verdict is NOT JUDGED. The eval refuses the verdict: status "NOT JUDGED", exit nonzero. A warning alone is not enough. Indicative metrics may still be printed, clearly labeled INDICATIVE.
2. The block length stays fixed at 3.0 s (B=2000, seed 20261215) and is never shrunk after the fact to raise the block count.
3. A short holdout (fewer than 10 effective blocks) means: pull a longer or additional untouched clip (from IQU45). Otherwise the result is NOT JUDGED.
4. Effective blocks = sum over clips of floor(n_slots / L), L = block length in slots from the median positive dt (unchanged from prereg r3).
