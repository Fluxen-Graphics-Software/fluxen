# Graph Attachment Allocation Regression

## Contract

`RenderGraph::attach` must keep its transactional error behavior without copying resources that
were already added to the graph. In particular, attaching a node after an upload must not clone
the upload's pixel bytes.

## Test-first evidence

Added `crates/gpu/tests/graph_attach_allocations.rs`. Before the implementation change:

```text
cargo test -p motionforge-gpu --test graph_attach_allocations attaching_a_node_does_not_copy_existing_upload_payloads -- --exact --nocapture
```

The test failed as intended: a no-op node attached after one 16 MiB upload caused 33,555,016 bytes
of allocations. The failed-node fixture also adds a texture/upload, buffer, history texture, and
shader source before returning an error; the final plan asserts those additions are all rolled back.

## Implementation

Replaced `GraphState`'s deep copies with a `GraphCheckpoint` containing the graph ID and lengths of
all graph-owned append-only collections. On an attachment error, the graph restores its prior ID
and truncates newly appended textures, buffers, tensors, passes, steps, tensor conversions, shader
sources, pointwise semantics, and history texture IDs. This keeps rollback proportional to the
number of collections and independent of the amount of previously uploaded image data.

Audited all public `RenderGraph` mutation methods in `crates/gpu/lib.rs`: they create or append
resources, passes/steps, conversions, history IDs, shader sources, and semantics. Existing entries
are validated but not replaced or mutated, so length checkpoints preserve the rollback contract.

After the change, the allocation test reports **0 bytes allocated** for the no-op attachment after
the 16 MiB upload. The test also verifies the failed attachment leaves one original texture, one
original upload pass/step, no buffer, no history texture, and no new shader source.

## Verification

- `cargo fmt --all -- --check` — passed.
- `cargo test -p motionforge-gpu --test graph_attach_allocations -- --nocapture` — passed; 1 test.
- `cargo test -p motionforge-gpu` — passed; 98 tests across unit and integration targets.
- `cargo clippy -p motionforge-gpu --all-targets -- -D warnings` — passed.

No GPU execution was needed: this change only affects neutral graph construction and rollback.
