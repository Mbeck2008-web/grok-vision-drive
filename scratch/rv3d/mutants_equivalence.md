# rv_bev_densify.py — surviving mutants (pass 7 @ 458ae9c): written equivalence arguments

Runner: /workspace/swarm/swarm-4/rv-3d-densify-evidence/mutate.py (AST operators: comparison swaps, arithmetic / bitwise swaps, and/or
swap, unary drop, int +-1, float x2 / x0.5 / 0, bool flip, np.* swaps). Test = the full scripts/test_rv_bev_densify.py (example checks +
9 hypothesis properties, derandomized). NumPy 2.5.4 (venv312). Every survivor below has an argument; every survivor stays counted.

History (rv_bev_densify.py only): pass 1 525: 350 killed / 175 survived. Pass 2 453 / 72. Pass 3 @ 28eefc5 532 generated: 474 / 55.
Pass 5 @ 53ad9c7 (memory code added) 709 generated, 6 unchanged: 610 killed / 93 survived. Pass 6 @ 49eb646: 636 / 67.
Pass 7 @ 458ae9c: 709 generated, 6 unchanged source, 639 killed / 64 survived / 0 timeouts. Survivors killed since pass 5 by the
exact-value tests (check_memory_exact): 77, 688, 694 and 26 others.
Hand mutants on scripts/rv_far_preview.py (preview integration, memory ingest, held-out path): 14 mutants, 14 killed, 0 survived
(hand_mutants_458ae9c.log; the first attempt was invalid because the copied tree lacked tests/, redone with a baseline check rc 0).

CLASS N (28eefc5, agreement lexsort key z -> y tie order) IS DROPPED: the key is now the total order (x, y, z, group) and
prop_agreement_permutation_invariant checks it. The four survivors that change the x / y tie-break keys (class R) are argued below.

| class | mutants (id: line) | why it cannot change any output |
|---|---|---|
| A. reshape(-1, ...) -> reshape(-2, ...) | 240:102 242:103 485:104 487:105 259:136 415:218 300:259 302:260 507:261 311:271 344:425 | NumPy 2.5.4 treats any negative size as the one inferred dimension (arange(6).reshape(-2,3) -> (2,3)). Same array, same shape. |
| B. tuple index [0] -> [-1] on np.nonzero of a 1-D array | 118:69 141:129 264:152 298:232 186:279 335:349 536:354 445:362 542:381 | np.nonzero of a 1-D array returns a 1-tuple: element 0 and element -1 are the same object. |
| C. shape[0] -> shape[-1] on 1-D arrays | 379:106 381:106 347:426 | lab, src, f are reshaped to 1-D first, so shape[0] == shape[-1]. |
| D. size == 0 -> size == -1 (fast path removed) | 230:53 114:63 143:130 284:207 288:215 191:301 | size is never -1, so the early return is skipped; the general path on an empty input gives the same result (searchsorted on empty, unique of empty, concatenate of the empty list). |
| E. blocked = zeros(0) -> zeros(1) | 315:302 | The extra key is 0 = cell (-2**30, -2**30), outside the BEV domain (G): no cell is ever that key. |
| F. symmetric neighbour sets: x + o -> x - o | 500:210 501:210 529:304 530:304 562:459 563:459 | _NB8, _NB4 and the 3x3 block are closed under negation. {x - o : o in S} = {x + o : o in S}; only per-candidate counts / sums or set membership are used. |
| G. cell-index offset 2**30 -> 2**29 | 89:37 | Domain: |ix|, |iy| <= 1e8 + 2, +-1 for neighbours; 2**29 = 5.4e8 > 1e8 + 3, no overflow, codec exact and order-preserving. |
| H. bit loop range(63) -> range(64) | 148:165 | source is validated to 0..62, so bit 63 of cam_mask is never set. |
| I. clip bounds 0 -> -1, 255 -> 256 on a mean of uint8 values | 497:161 498:161 504:235 505:235 616:366 617:366 | The mean (and its rint) of values in [0, 255] lies in [0, 255]; the clip never binds. |
| J. memory-only rgb guard | 494:160 584:160 635:160 | sums is a bincount over CAMERA points only, so a memory-only cell has sums = 0. (>= 0 / > -1): where takes 0 / 1 = 0. max(n,0): the 0/0 = NaN lands only where n_cam == 0, masked to 0.0 by the unchanged where. |
| K. hidden = ~seen & (n_mem > 0) -> >= 0 / > -1 | 159:176 274:176 | Every grid cell holds >= 1 point; ~seen means n_cam = 0, hence n_mem >= 1 > 0; the term is redundant. |
| M. agreement only-mask index max(pc, 0) -> max(pc, -1) | 423:265 | Rows with point_cell = -1 are already False in sel (requires point_cell >= 0); AND-ing with only[-1] keeps them False. |
| P. foot cap on point cell 0: (pcell >= 0) -> > 0 / >= 1 / >= -1, max(pcell,0) -> max(pcell,-1) | 354:461 461:461 462:461 568:461 | The lowest-key cell (index 0) is never "closed": its left neighbour (ix0 - 1, iy) has a smaller key, is not a grid cell, and could only be covered by a fill; a fill there needs >= 5 ground-or-filled neighbours but only 3 of its 8 neighbours lie in columns >= ix0, and by induction no fill lands in a column < ix0. So closed[0] is False and excluding / including index 0 (or reading closed[-1] for masked rows) changes nothing. |
| R. agreement lexsort tie-break keys x / y changed (273) | 509:273 510:273 511:273 512:273 | The summed value is z. z stays a sort key (third key, after the group), so within a (cell, camera) group the sequence of z values is sorted by z whatever the tie-break among equal z; equal z values are interchangeable, so the summation order of the z values, and the float sum, are unchanged. Input order cannot leak in because the primary keys (group, z) already order by value. |
| S. ingest guard "blocked.size and self._ck.size" -> or (353) | 197:353 | If blocked is empty, _in_sorted(empty, keys) is all False, so the erase keeps every voxel; if memory is empty, _select on an empty array stays empty. Running the body when either side is empty is a no-op. |
| T. capacity test size > max_voxels -> >= (382) | 199:382 | At size == max_voxels the body keeps the newest max_voxels = all of them, so nothing is dropped. |
| U. empty age array np.empty(0) -> np.empty(1) when memory is None (433) | 455:433 | Only mage[drawn] is read and drawn has length = number of memory points = 0, so the result is empty either way; mage is not stored or returned otherwise. |
| V. memory-drawn index guards: mcell >= 0 -> >= -1, max(mcell, 0) -> max(mcell, -1) (447) | 460:447 554:447 557:447 | Memory points are finite and within +-BEV_MAX_ABS_M in x, y (ingest drops the others, same test as build_bev), so their point_cell is >= 0; mcell == -1 never occurs for them. |

Net: 64 survivors, all with an argument above; none claimed equivalent without one. Per-id kill evidence: mutants_pass7.json ("all").
