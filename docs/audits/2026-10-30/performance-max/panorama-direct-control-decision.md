# Panorama direct control-record experiment

## Question

Can the unordered pair validator consume the reducer's 1x1 RGBA32Float registration record
directly, removing the per-pair RGBA8 control-encoding pass and 3x1 intermediate texture?

## Contract and test-first result

The proposed graph contract required pair validation to read the reducer output directly and
removed the `unordered-control-pack` pass. The focused test was added first and failed on the
existing graph as expected: validation read texture index 6 (the encoded intermediate), while the
reducer wrote texture index 5. The candidate then passed the focused test and the required Metal
Panorama node suite (25/25).

The complete `make examples-quality` gate passed on the candidate. Its pixel oracle verified nine
shuffled panorama inputs against independent weighted RGBA pixels, four exclusive markers, and six
overlap seams. Visual review inspected:

- `examples/panorama/input/frame-001.png`
- `examples/panorama/output/frame-001.png`

The output retained the four markers in the expected canvas corners, with continuous horizontal
and vertical bars and no new seams or doubled edges.

## Performance decision: reject

Apple M1 Pro, Metal, release, 11 samples per case, same graph fixtures and build. Values are
median/p95 milliseconds through layout readback; every graph computes its final panorama texture,
while the separate pixel oracle reads and validates the final pixels.

| Workload | Existing path, run 1 | Candidate, run 1 | Candidate, run 2 | Existing path, run 2 |
| --- | ---: | ---: | ---: | ---: |
| 512² N=2 | 24.199 / 28.925 | 23.167 / 26.823 | 23.474 / 25.803 | 21.302 / 23.922 |
| 512² N=3 | 67.442 / 73.026 | 62.395 / 64.246 | 64.571 / 66.560 | 62.336 / 64.682 |
| 512² N=4 | 91.620 / 122.264 | 84.430 / 85.808 | 86.174 / 88.275 | 79.899 / 84.557 |
| 512² N=6 | 291.778 / 329.574 | 228.333 / 236.053 | 232.215 / 240.943 | 215.452 / 220.051 |
| 512² N=9 | 880.972 / 1258.404 | 589.567 / 624.788 | 624.902 / 628.868 | 564.107 / 586.540 |
| 1024² N=9 | 1208.244 / 1389.164 | 638.549 / 661.743 | 670.793 / 680.816 | 599.895 / 606.748 |

The first existing-path run had large tails and is not a reliable baseline. The second baseline was
stable and faster than both candidate runs for every listed workload except 512² N=3, where the
candidate was within run variance. Candidate medians were about 6–11% slower than the second
baseline at N=2, 4, 6, and 9 and at 1024² N=9. Removing one pass per pair did not translate into a
repeatable whole-call win. The candidate production changes and its proposal-only graph assertions
were removed. The test removal is justified because it encoded an optimization that the matched
full-path benchmark rejected; existing Metal pair-registration, layout, pixel, and seam tests
remain.

## Implementation details and risk

The candidate merged the old control-pack validation into the pair validator and preserved the
integer displacement, ambiguity classification, and full-resolution content validator. It changed
no public API. Its extra inline validation work and altered texture format at the binding boundary
did not outperform the two simpler passes on the tested Metal device. Do not retry this exact form
without a different benchmarked shader layout or a device-specific profile.

## Multifocus scheduling diagnostic

The same release 15-frame fixture was measured at `RAYON_NUM_THREADS=1/4/8`, 11 samples. Complete
`MultifocusNode` CPU preparation medians were 651/639/620 ms and fingerprints stayed
`f40f9423f85a51d2`. The 14-pair batch medians were 649/654/610 ms with matching
`2c957a62d8185e6e`. This small fixture-specific spread does not justify changing the existing
pair/scorer scheduler. The difficult individual pairs remain about 0.40–0.55 s, while ordinary
pairs remain about 0.057 s; an optimization must preserve the exhaustive candidate scores and
complete-node behavior.

## Verification commands

- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 cargo test -p motionforge --test panorama_node` —
  candidate passed 25/25 on Metal.
- `nix develop --command make examples-quality` — candidate passed, including panorama and
  multifocus decoded-pixel oracles.
- `nix develop --command env MOTIONFORGE_REQUIRE_GPU=1 MOTIONFORGE_PANORAMA_BENCH_SAMPLES=11 cargo run --release -p motionforge-benchmarks --bin panorama_scaling` —
  candidate and existing route measured in alternating A/B/A/B runs; candidate rejected on complete
  timings.
- A direct invocation of `make examples-quality` outside the Nix development shell failed while
  linking FFmpeg against the host Command Line Tools SDK. The Nix development-shell invocation
  passed.
