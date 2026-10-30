# Multifocus affine sample basis

## Hypothesis

The exhaustive coarse fallback scores about 301,401 transforms for hard adjacent frames. Every
rotation/scale transform samples the same 1,200 reference proxy coordinates, and the old scorer
recomputed the two linear affine terms for every translation candidate. Precomputing those terms
once per 81 rotation/scale bases should reduce repeated arithmetic without changing the candidate
grid, score accumulation, tie ordering, or public API.

## Implementation and correctness contract

`crates/algorithms/similarity_registration.rs` shares the reference sample list and stores the
precomputed X/Y linear terms for each rotation/scale basis. Translation is added after those terms.
The F32 operation order is preserved: each basis uses the same multiply/add order as the previous
scorer, followed by the same offset addition. The NCC accumulator remains F64 and traverses samples
in its original order. Candidate order and fallback semantics are unchanged. The extra basis arrays
use approximately 0.74 MiB for the 1,200-sample fixture (81 × 2 × 1,200 × 4 bytes), plus one shared
reference-sample array.

The focused test `coarse_candidate_parallel_scoring_matches_serial_order_and_bits` evaluates the
old scorer and new basis scorer for every candidate in a deterministic fixture, asserts exact score
bits and order, and passes. Existing transform/registration fingerprints also match in the release
benchmark (`2c957a62d8185e6e` and `f40f9423f85a51d2`).

## Performance evidence

Release benchmark: `RAYON_NUM_THREADS=4 cargo run --release -p motionforge-benchmarks --bin
similarity_registration`; benchmark profile uses 8 workers, 5 measured samples, 1 warmup. The
pre-change run recorded 1.918 s median / 1.972 s p95 for the 14-pair batch and 1.706 s / 2.472 s for
`MultifocusNode` CPU preparation. Two post-change runs recorded:

| Measurement | Run 1 median / p95 | Run 2 median / p95 | Fingerprint |
| --- | ---: | ---: | --- |
| 14-pair batch | 716 / 737 ms | 721 / 773 ms | `2c957a62d8185e6e` |
| MultifocusNode preparation | 713 / 715 ms | 723 / 738 ms | `f40f9423f85a51d2` |
| Rotation-scale fallback fixture | 160.1 / 173.5 ms | 161.6 / 162.1 ms | transform RMS < 1.25 px |

Relative to that pre-change run, the two post-change batch medians are 62.4–62.6% lower, and node
preparation medians are 57.6–58.2% lower. The high baseline p95 indicates substantial variance;
this is a pre/post comparison, not an interleaved paired run, so these figures are specific to this
fixture and machine. The repeated post-change runs are stable. This optimization is retained because
the exact scorer contract passes and the complete node benchmark improves with identical output
fingerprints.

## Verification

- `cargo fmt --all -- --check`: passed.
- `cargo test -p motionforge-algorithms coarse_candidate_parallel_scoring_matches_serial_order_and_bits --lib`: passed.
- `cargo clippy -p motionforge-algorithms --all-targets -- -D warnings`: passed.
- Release `similarity_registration` benchmark: passed twice with matching fingerprints.
- `nix develop --command env MOTIONFORGE_ONNX_RUNTIME=... MOTIONFORGE_REQUIRE_ONNX=1 MOTIONFORGE_REQUIRE_GPU=1 cargo test --workspace --all-targets`: passed; required Metal and ONNX execution ran, including 69 wgpu backend tests and native 15-frame Multifocus execution.
- `CARGO_NET_OFFLINE=true nix develop --command make examples-quality`: passed every registered example and pixel oracle. The 15-image Multifocus CPU oracle reported maximum pixel error 5, increased detail energy from 5,993,493 to 10,794,056, adjacent edge support 0.920 against 0.90 minimum, and mapped closure RMS 1.747 px against 2.0 px maximum.

## Visual oracle

Inspected `examples/multifocus/input/frame-001.jpg` and the generated
`examples/multifocus/output/frame-001.png`. The output keeps the same microscope field and crop,
with recovered structure/detail in the previously blurred areas. No new seam, border, ringing, or
geometric distortion was visible. The known soft/low-contrast rendering remains a fusion-quality
limitation; this optimization only reuses arithmetic inside registration and leaves its exact score
bits unchanged.

## Research context and next candidates

The speed improvement comes from algebraic reuse in the existing exhaustive objective, rather than
changing to a different registration or fusion method. This preserves the existing robustness
contract. The comparative MFIF literature explicitly evaluates quality, artifacts, and runtime;
registration changes must therefore be compared on the same output-quality criteria, not timing
alone: [Multi-Focus Image Fusion: Algorithms, Evaluation, and a Library](https://pmc.ncbi.nlm.nih.gov/articles/PMC8321074/).
An unregistered microscopic fusion approach combines SURF registration with saliency reuse, but
would materially change feature extraction and fusion behavior; evaluate it as a quality benchmark,
not as a transparent drop-in optimization:
[Efficient Misalignment-Robust Multi-Focus Microscopical Images Fusion](https://arxiv.org/abs/1812.08915).

The next high-impact research directions remain reducing exhaustive search work while retaining
transform fidelity, and profiling full-resolution focus-map/fusion work separately. Any new search
proposal needs a hard-pair corpus, transform RMS/overlap checks, rejection parity, and pixel/visual
comparison before it can replace the current search.
