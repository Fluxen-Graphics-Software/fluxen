# Video cadence validation audit

## Defect

`FrameWriter` previously accepted a frame whenever the timestamp delta differed from the configured
CFR interval by at most an absolute `100 µs`. `FrameRate` permits rates up to `i32::MAX` fps. At
20,000 fps the expected interval is `50 µs`, so a duplicate timestamp had only `50 µs` error and
passed the old tolerance. The writer then silently emitted duplicate-PTS input as another CFR
frame, violating its timestamp-validation contract.

## Test-first evidence

Added `writer::tests::rejects_duplicate_timestamps_at_high_constant_frame_rates` before changing
production code. Its RED run with an actual FFmpeg PNG-sequence sink wrote both frames and failed
the assertion because the repeated PTS was accepted.

## Correction

CFR cadence tolerance is now capped by the previous `100 µs` limit and scales to `0.25%` of the
expected frame interval for high rates. A small ULP allowance covers representational rounding at
large PTS values. If the timestamp precision allowance would consume at least half the frame
interval, the writer rejects the timing as unverifiable. This only changes validation; frame
payloads still stream directly to FFmpeg. VFR manifest and packet-writer routes are unchanged.

## Verification

- `nix develop --command cargo test -p motionforge-io rejects_duplicate_timestamps_at_high_constant_frame_rates -- --nocapture` — passed after the fix; RED failure reproduced before it.
- The high-rate regression also verifies that a correctly spaced `50 µs` timestamp is accepted after the duplicate is rejected.
- `nix develop --command cargo test -p motionforge-io writer::tests` — passed, 7 writer tests, including irregular VFR round trip.
- `nix develop --command cargo clippy -p motionforge-io --all-targets -- -D warnings` — passed.
- `rustfmt --check crates/io/writer.rs` — passed.

FFmpeg 9.0.1 and ffprobe 9.0.1 were available in the Nix development shell. The test uses a 20,000
fps PNG sequence and duplicate PTS; successful rejection happens before the duplicate frame write.
