# Multifocus coarse affine coefficient reuse decision

## Decision: rejected after matched end-to-end measurements

The exact candidate-order/score contract test remains, but the production affine cache was
removed. Two paired runs did not establish a stable full-operation improvement:

| Path | Batch run 1 | Node run 1 | Batch run 2 | Node run 2 |
| --- | ---: | ---: | ---: | ---: |
| Existing | 0.705 s | 0.682 s | 0.674 s | 0.689 s |
| Cached | 0.839 s | 0.958 s | 0.637 s | 0.632 s |

Candidate run 1 regressed materially, and candidate p95 remained noisier/worse. All transform
fingerprints matched (`2c957a62d8185e6e` for the batch and `f40f9423f85a51d2` for the node), so
the cache did not alter output, but timing evidence is insufficient to retain extra production
complexity. The exact 13,689-candidate scoring test passes. The visual review of the Multifocus
example found no new seams or halos. `make examples-quality` passed.

## Tested hypothesis (not retained)

In the exhaustive rotation/scale/translation candidate search, compute the 81 `(a, b)` pairs for
`a = scale * cos(angle)` and `b = scale * sin(angle)` once, then reuse them for all translation
candidates with that rotation/scale pair. Keep the current angle/scale candidate values, order,
and translation generation. Preserve the affine offset expressions and operation order literally:

```text
center_x - a * center_x + b * center_y + shift_x
center_y - b * center_x - a * center_y + shift_y
```

Do not factor or reassociate the arithmetic, alter the NCC accumulation order, reduce samples, or
change fallback/acceptance logic. The checked-in test-first contract enumerates the full 9×9
rotation/scale grid and shifts ±6 on a deterministic nonsymmetric 40×32 pair; every candidate and
F32 score must match the serial `Candidate::sampling_warp` reference bit-for-bit.

This is an internal CPU optimization only: no public API, graph, or GPU changes. It avoids hundreds
of thousands of repeated trigonometric evaluations in the hard 160×120 fallback, whose 301,401
candidates each sample 1,200 proxy positions. The main sampling and F64 accumulation cost remains,
so expected gains are modest and must be measured.

## Acceptance and rollback

Run the exact score oracle and all registration/facade tests. In release mode, measure the same
hard pair cases, 14-pair batch, and full `MultifocusNode` preparation using matched 11-sample runs,
reporting median/p95 and stable transform/diagnostic fingerprints. Keep the change only if the
fallback pairs improve without a material complete-node regression. Do not claim an end-to-end win
based on candidate-scoring microbenchmarks alone. No visual change is expected; still rerun the
Multifocus example pixel oracle because the transformation is used for image alignment.

The independent analysis recommends log-polar Fourier–Mellin angle/scale proposals as a later
quality-gated fallback shortcut; proposals must pass existing NCC/ambiguity checks and preserve the
current exhaustive search on uncertainty. Primary rotation/scale proposal reference:
Reddy and Chatterji, https://doi.org/10.1109/83.506761.
