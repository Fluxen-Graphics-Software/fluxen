# Review missions

Follow the user operation from facade or CLI through graph, backend and IO.
Apply the [public contracts](../../../public-contracts.md), [Rust policy](../../rust-policy/SKILL.md)
and [numerical register](../../../../docs/numerical-validation.md) as applicable.
Use the rule prefixes to connect lint records to independent evidence.

## 1. Graph and model contracts (MDL, VAL)

- Trace resource declarations, producer and consumer order, IDs, dependency
  culling and metadata from `RenderGraph` to `RenderPlan` and `GraphSession`.
  Verify resource identity after filtering, remapping, aliasing and reuse.
- Match graph inputs, outputs, parameters, workgroups, formats and access flags
  to backend bindings and shader declarations. Check empty, one-pixel and
  partial workgroups, border conditions, coordinates and read/write hazards.
- Test structural changes, failed builds and retries. Verify cache invalidation,
  reset generation, bounded history, first frame, discontinuity, cancellation
  and ordered completion. Effects declare work, the executor submits it.
- Match comparison boundaries, units, rounding and non-finite handling with
  independent references. Check decoded pixels and visual evidence when required.

## 2. Ownership and lifecycle (LCY, FFI)

- Identify owner, borrow scope, destruction order and every copy on host,
  GPU and native paths. Trace pool reuse, mapping, readback, failure and
  cancellation. Check that release waits for completion and happens once.
- Follow raw pointers and handles across ABI boundaries. Verify provenance,
  nullability, alignment, element counts, stride, initialized bytes, aliasing,
  layout, unwind policy and teardown. Check the caller and callee together.
- Check moved-from state, clone cost, weak links, cyclic ownership, borrowed
  views and retained callbacks. Prove bounded history, queue and cache growth.
  Ensure release builds preserve essential validation and side effects.

## 3. Thread safety (THR, TMO)

- Map each mutable field, counter, queue and device to its owner and
  synchronization protocol. Check every access path, lock order, poisoning,
  atomic ordering and consistency of shared snapshots.
- Trace submissions, worker callbacks, wakeups and main-thread delivery.
  Check stale results, cancellation races, reentrancy, contention, shutdown
  and joins. Verify progress when a future is dropped or a channel closes.
- Inspect guards across suspension, blocking operations on the executor,
  thread-affine native objects and shader barrier participation on edge tiles.

## 4. API and Rust correctness (API, DEP, CND)

- Check naming, imports, visibility, feature isolation and re-exports.
  Look for unnecessary getters, shadowed methods, hidden mutable access,
  unbounded generic requirements, redundant traits and overly broad macros.
- Trace ownership through return values, lifetimes, borrowing, conversions,
  closures, trait objects and consuming methods. Check accessors, defaults,
  enum exhaustiveness, sentinel values and flags. Verify equality, hashing,
  order and floating-point semantics together.
- Review documented caller obligations, unsafe preconditions, test-only
  branches, conditional compilation, supported features and platform behavior.
  Check application examples use only the facade.

## 5. Error handling and validation (ERR, VAL, TMO)

- Follow typed errors from input to caller. Check ignored results, panics,
  partial reads and writes, flush, native status, failed publication,
  cancellation and cleanup. Validate retry and recovery paths.
- Verify imported schema, version, units, dimensions, signedness, bounds,
  size arithmetic, timestamps, allocation budgets and malformed payloads.
  Check negative, zero, extreme and non-finite values. Inspect logging for
  sensitive content and diagnostic context.
- For external channels verify authentication, secure transport, endpoint
  constraints, timeouts, certificate failures and bounded responses.
  Check CLI parsing, defaults, exit status, output artifacts and diagnostics.

## 6. Performance and quality (PRF, LCY)

- Trace copies, allocations, GPU transfers, synchronization and eager
  computation in hot paths. Verify early exits and bounded streaming.
  Check repeated pattern compilation, pipeline creation and cache churn.
- Inspect deterministic ordering, tie breaks, accumulation and invalidation
  on configuration changes. Check for dead state, unreachable branches,
  silent resets, repeated validation, magic constants and unused abstractions.
  Consider generated code, feature-specific paths and downstream callers.
- Verify workload parity and paired measurements for performance claims.
  Check that tests exercise actual behavior, required resources and failure
  cases with independent expected values.
