# Paired scientific artifact replay

Use [replay_artifacts.py](../../../scripts/replay_artifacts.py) for a suspected measurement
defect in two trusted local mforge builds. Both need the default media feature and
`scientific`. The [CLI contract](../../../docs/cli.md#scientific-region-measurements)
covers the CPU command. This fixture establishes behavior on one finite input.
Keep the route's separate parity, performance and release evidence.

## Freeze the scenario

Use a fresh audit path. The default calibrated mask contains a 4 by 4 region at
pixel (2, 3) in a 40 by 30 field. The saved JSON includes independent input and
expected rectangles as [x, y, width, height]. Drop `--rotate` for the original
orientation. Rotation turns the mask clockwise before measurement and transforms
the expected rectangle independently. Saving refuses to replace an existing file.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 30 -- \
  python3 -B scripts/replay_artifacts.py --rotate --write-scenario scenario.json
```

Record the canonical scenario SHA-256. Before replay, select the two actual
executables and their corresponding source directories. Use independently recorded
SHA-256 values from the builds. The script runs those executables with the caller's
permissions. A digest identifies a file. Trust in the executable and the build
record must come from the build workflow.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 180 -- \
  python3 -B scripts/replay_artifacts.py --scenario scenario.json \
  --baseline "$BASELINE" --baseline-sha256 "$BASELINE_SHA256" --baseline-source "$BASELINE_SOURCE" \
  --candidate "$CANDIDATE" --candidate-sha256 "$CANDIDATE_SHA256" --candidate-source "$CANDIDATE_SOURCE" \
  --baseline-build-record "$BASELINE_RECORD" --candidate-build-record "$CANDIDATE_RECORD"
```

Each trusted build record is a version 1 JSON object with `artifact_sha256`, full
Sapling `revision`, and `inputs` mapping checkout-relative source paths to SHA-256
digests. Include all build inputs, including the minimum set in `REPLAY_SOURCES`.
Both records, their source inputs and both executables are checked before and after
the replay. Omit both record flags for a digest-only comparison with
`source_verified: false`. A successful source check covers the listed inputs.

## Preserve evidence

Keep the command, JSON output, exit status, scenario, records and environment in the
task audit. Every invocation uses a fresh temporary directory, a 15-second deadline
and a bounded CSV read. The four-connected control must give two isolated diagonal
pixels. The calibrated region must reproduce the same rows on retry. Bounds use
exclusive upper edges. Pixel area, centroid, physical area at 0.5 µm per axis and
perimeter have exact expectations. Circularity uses the CSV's six decimal places.

- `verified_fix` requires a failing baseline assertion, a fully passing candidate
  and stable controls on both builds.
- `reproduced` means a defect persists without a new failing assertion.
- `no_baseline_failure` means the fixture found no baseline defect.
- `inconclusive` covers unstable controls, regressions, malformed data, failed
  commands and mismatched identities.

Only a verified fix or a standalone scenario save exits zero. Record an outer
timeout separately as a failed gate. Follow the [evidence policy](evidence.md)
for the actual optimization decision.
