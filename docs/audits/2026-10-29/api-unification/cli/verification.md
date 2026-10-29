# CLI API Unification Verification

## Scope

- Use the facade's canonical namespaces in the CLI where they exist.
- Parse blur options into validated `GaussianBlur` values.
- Transfer owned frame pixels into GPU upload without cloning while retaining timestamp, index,
  output ordering, and the bounded three-frame nonblocking Executor queue.

## Changes

- `EffectArgs.blur` is now `Option<GaussianBlur>`. The CLI syntax is `--blur RADIUS,SIGMA`; Clap
  parsing delegates numerical validation to `GaussianBlur::new`. Invalid or malformed values are
  rejected while parsing arguments. `parse_effects` no longer reparses strings.
- CLI imports now use `motionforge::algorithms`, `effects`, `graph`, `io`, `prelude`, and `wgpu`.
  `EffectChain` remains the intentional advanced effect adapter. Executor remains in use because
  this change did not establish GraphSession's equivalent in-flight scheduling and throughput.
- `submit_frame` consumes its `FrameEnvelope`, moves `PackedImage.pixels` into graph upload, and
  retains only `FrameDesc` alongside the pending submission/readback. Output is reconstructed from
  readback bytes and descriptor metadata. The queue remains capped at three pending frames and
  writes in FIFO order after both readback and submission completion.
- Added parser coverage for typed valid blur values and invalid sigma, plus an ownership contract
  asserting the pixel allocation pointer, frame index, timestamp, and dimensions survive transfer.

## Verification

- Test-first order: parser and pixel-ownership assertions were added before production changes.
  The initial RED attempt did not reach Rust test compilation because the host linker could not
  parse the local macOS SDK. Running inside `nix develop` resolves that FFmpeg/SDK blocker.
- `cargo fmt --check`: passed.
- `nix develop --command cargo test -p motionforge-cli`: passed, 6 tests (including typed parser
  rejection and pixel-allocation/timestamp/index ownership assertions). FFmpeg built successfully
  in the Nix development shell. These are CLI unit tests; media/GPU integration cases are not part
  of this package's unit target.
- The first Nix test attempt hit transient compile errors in concurrently edited Object Marker
  code; those were corrected in the shared workspace, and the subsequent complete CLI test run
  passed.
- `nix develop --command cargo clippy -p motionforge-cli --all-targets -- -D warnings`: passed
  after the concurrent Object Marker warning was corrected.
- CLI-local unused imports and the overwritten assignment warning were removed.
- FFmpeg media round-trip and GPU visual verification were not run; passing CLI unit tests do not
  establish media artifact correctness.
- No release benchmark was run. Therefore this change makes no throughput claim and does not
  change the Executor queue policy or migrate to GraphSession.

## Remaining verification

Run deterministic media round-trip/GPU checks separately. Measure GraphSession against the
existing three-frame Executor queue before considering a scheduling migration. This slice does not
claim visual correctness, FFmpeg media artifact correctness, or a throughput gain.
