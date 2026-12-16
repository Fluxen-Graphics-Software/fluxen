# Animated Exposure

`make examples-quality` builds `mforge` and runs this example with both the library's
`ExposureNode` and the CLI's versioned animation sidecar. It reads four checked-in RGBA PNG frames
and writes library output under `output/` and CLI output under `cli-output/`. The verifier compares
decoded pixels from both paths with the public CPU Exposure implementation and checks dimensions,
frame ordering, and alpha preservation.

To run it directly, build the CLI first and set `MFORGE_BIN=target/debug/mforge` when invoking
`cargo run -p motionforge-examples --bin animated-exposure` from the workspace. The sidecar uses
stable graph node IDs and exact frame-index keys; its serialized contract is documented in
`docs/cli.md`.
