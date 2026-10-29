# Runtime and backend API disposition

## Verdict

The current ownership model and feature routes meet the audited contract. Keep `GraphSession` as
the ordinary wgpu runtime, `Executor<B>` as the explicit low-level backend path, and concrete
Metal/wgpu integration behind their namespaces and feature/platform gates. No wrapper or runtime
dispatch layer is justified by this audit.

## Evidence

- `motionforge::graph::Executor` and `Backend` are backend-neutral integration contracts;
  `motionforge::advanced::Executor` is the explicit advanced route. `GraphSession` owns one
  statically selected `Executor<WgpuBackend>` and bounded scheduling (`crates/motionforge/session.rs`).
- Facade features are explicit: `wgpu` and `metal` are optional; `motionforge::wgpu` requires the
  `wgpu` feature, while `motionforge::metal` requires both `metal` and macOS. `GraphSession` exports
  are gated by `wgpu` (`crates/motionforge/Cargo.toml`, `crates/motionforge/lib.rs`). The
  implementation crate's non-macOS Metal placeholder returns a typed error, while the public
  facade does not advertise Metal on unsupported platforms (`crates/metal/backend.rs`).
- Capability failures are typed at the selected boundary: session preflight uses
  `ProcessingSessionError::UnsupportedCapability` plus `SessionCapability`; wgpu uses typed
  unsupported pass/tensor/tile variants; Metal has corresponding `MetalError` variants. These
  boundaries reject unsupported work instead of dropping steps or silently falling back.
- `GraphSession` preflight tests enumerate unsupported tensor, conversion, and external execution
  cases; integration tests cover host-staged behavior and explicit metrics. Backend tests cover
  typed unsupported tile and tensor-conversion paths.
- No runtime backend polymorphism is added to the frame hot path; backend selection occurs where
  the executor/session is constructed. Host-staged execution remains explicitly named and reports
  copies; no zero-copy claim is implied by neutral interop certificates.

## Retained boundaries

- `GraphSession` is wgpu-specific; Metal implements the neutral backend contract but does not claim
  parity for session streaming, storage buffers, temporal helpers, or host-staged inference.
- Feature-disabled applications do not receive disabled backend types from the facade. On
  non-macOS, Metal is absent from `motionforge::metal`; applications can gate their own imports by
  target and feature.
- Physical GPU memory aliasing and provider-native ONNX execution remain unsupported until proved
  by a real adapter/provider boundary. Host staging and its copies remain observable.
- The constructor family is broad, but each specialized constructor expresses a distinct output,
  temporal, buffer, or host-staging contract. A universal runtime builder would risk hiding these
  capability differences without removing execution work.

## Verification

Existing source evidence: `crates/motionforge/tests/graph_session.rs`,
`crates/motionforge/tests/segmented_execution.rs`, `crates/gpu/tests/host_staged_execution.rs`,
`crates/gpu/tests/segmented_execution.rs`, `crates/gpu/tests/onnx_host_staging.rs`, and backend
unsupported-path tests in `crates/wgpu/backend_tests.rs` and `crates/metal/backend.rs`.

- `nix develop --command cargo test -p motionforge --test direct_nodes --test public_api --test graph_session` — 21 + 28 + 24 passed.
- `nix develop --command cargo check -p motionforge --no-default-features` — passed; neutral
  facade builds with runtime features disabled.
- `nix develop --command cargo check -p motionforge --no-default-features --features metal` —
  passed on macOS; the feature-gated facade route resolves to the native Metal implementation.
- `MOTIONFORGE_REQUIRE_GPU=1` was not set for the general session suite; adapter-dependent
  session tests ran in the normal hardware-tolerant mode. The required-GPU slice was not needed
  for this static route/typed-preflight disposition.
- `nix develop --command cargo clippy -p motionforge --tests -- -D warnings` — passed.
