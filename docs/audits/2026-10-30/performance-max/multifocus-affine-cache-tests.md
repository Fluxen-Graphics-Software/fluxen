# Multifocus precomputed-affine score contract

## Contract and classification

`coarse_candidate_parallel_scoring_matches_serial_order_and_bits` is a unit-level algorithm
contract in `crates/algorithms/similarity_registration.rs`. It constructs the expected candidate
sequence by explicitly iterating all nine rotation values, all nine scale values, and every
positive and negative translation in the search range. Each expected score uses the existing
`Candidate::sampling_warp` and serial `correlation_score` path. The optimized coarse scorer must
return the identical candidate at every index and the identical F32 score bits.

This is suitable for validating a future precomputed rotation-scale affine coefficient table:
candidate order, parameter values, translation offsets, bilinear sample coordinates, and score
accumulation must remain exact. The deterministic luminance fields are non-symmetric and use
distinct formulas for the reference and moving image, so axis/sign/index mistakes are observable.
The fixture covers the full 9x9 rotation/scale grid and translations from -6 through +6 in both
axes, including zero shift.

The previous fixture was 64x48 with shifts through +/-12, which generated 50,625 candidates. The
focused equivalence oracle was reduced to 40x32 with +/-6 shifts (13,689 candidates), keeping the
full parameter-grid and positive/negative-translation contract while reducing test runtime.

## Test-first evidence

This optimization is required to preserve observable behavior exactly, so the correctness oracle
is expected to pass before and after the implementation; performance is measured separately rather
than by a timing threshold in unit tests. Before production changes, run:

```sh
cargo test -p motionforge-algorithms --lib \
  coarse_candidate_parallel_scoring_matches_serial_order_and_bits
```

Result: 1 passed, 0 failed; 109 filtered out; 0.05 seconds. The existing `Candidate` and serial
score path are the reference; no test-only copy of the correlation algorithm was added.

## Scope and limits

No public API, graph, GPU, benchmark, or production implementation code is changed by this
test-design slice. The focused oracle does not establish a runtime win or a full
`MultifocusNode` win. Those require matched release measurements of the affected fallback pairs,
the 14-pair batch, and full node preparation, along with transform/diagnostic fingerprints.
