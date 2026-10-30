# Multifocus Exact Coarse-Scoring Verification

## Change

The exhaustive coarse registration candidates are scored in parallel ranges. Candidate generation,
sample stride, correlation arithmetic, range order, strict-best tie handling, refinement, and
rejection paths remain unchanged. Results are written to their original candidate indices before
the existing stable ranking runs.

An experiment that moved both adjacent-pair work and candidate ranges onto a shared Rayon pool was
rejected. Its 11-sample `MultifocusNode` preparation median was 1.202 s versus 0.668 s for the
serial-scoring/std-worker baseline. The retained implementation keeps the existing outer pair
worker scheduler and uses Rayon only for sufficiently large coarse candidate ranges.

## Evidence

The release benchmark used the checked-in 15-frame, 1280x960 Multifocus fixture, 160x120 proxies,
one warmup, and 11 timed samples per case. One matched serial/candidate run measured:

| Measurement | Serial baseline | Parallel coarse scoring | Change |
| --- | ---: | ---: | ---: |
| Hard pair 00→01 median | 0.577 s | 0.493 s | 14.6% faster |
| Hard pair 05→06 median | 0.556 s | 0.491 s | 11.7% faster |
| Hard pair 12→13 median | 0.471 s | 0.392 s | 16.8% faster |
| 14-pair registration batch median | 0.872 s | 0.602 s | 31.0% faster |
| `MultifocusNode` CPU preparation median | 0.668 s | 0.611 s | 8.5% faster |

The benchmark now prints stable fingerprints for all 14 pair transforms and for the node's 15
registration records. Serial baseline and candidate matched exactly:

- 14-pair transform, confidence, overlap, and iteration fingerprint: `2c957a62d8185e6e`
- `MultifocusNode` transforms and diagnostics fingerprint: `f40f9423f85a51d2`

The same candidate was measured again while other builds were active; its node median varied to
0.911 s. Treat the timing gain as promising but not yet established across independent quiet runs.
No public API changed.

## Correctness checks

- `cargo test -p motionforge-algorithms --lib coarse_candidate_parallel_scoring_matches_serial_order_and_bits`: passed; candidate order and every `f32` score bit match the serial loop.
- `cargo test -p motionforge --no-default-features --features wgpu --test similarity_registration`: passed, 6 tests.
- `cargo test -p motionforge --no-default-features --features wgpu --test multifocus_facade`: passed, 4 tests.
- `cargo fmt --all -- --check`: passed.
