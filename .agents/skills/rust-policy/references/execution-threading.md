# Execution ownership and frame lifetime

Read the [execution architecture](../../../../docs/architecture.md) and
the [session implementation](../../../../crates/fluxen/session.rs).
Trace each mutable value to its owner and each asynchronous reader to a
snapshot or lease. Check the actual synchronization contract at each
handoff. A progress notification does not authorize reading live state.

## Submission and readback

- The host synchronizes sources and supplies ordered bindings with one
  frame descriptor. Validate the entire input set before replacing uploads.
  Keep frame identity, temporal generation, dynamic parameters and selected
  output metadata together. A worker must see a consistent submission
  even if a later edit changes the graph or the requested region.
- The session owns bounded FIFO submission and readback. A synchronous
  call on a busy queue preserves the queue and caller's iterator. Check
  full-frame compatibility before polling a drain. Test partial submission
  failures, output changes while pending and retry after completion.
- The executor owns scheduling and completion. Effects declare graph
  resources. Keep backend handles inside their adapter. A wgpu readback
  ticket retains its frame slot through mapping. Check the last consumer
  before reuse, including cancellation, error paths and destruction.
  Distinguish pending, mapped, released and pooled memory.
- Keep temporal history separate from transient allocations. Check reset
  generation, retained frames and the next submission after a discontinuity.
  For preview publication compare the originating graph and source identity
  with the current request. Reject stale results without overwriting a newer
  view. An edit or cancellation can arrive after submission.

## Workers and shutdown

Trace the cancellation token, progress snapshots, result channel and owner
of the final artifact. Check blocked sends, disconnected consumers, wakes,
joins and native callbacks. Establish shutdown order before changing locks.
Keep the wait predicate and notification protocol under the same mutex.
Exercise a queued item, an in-flight cancellation, a late completion and
a restart with a fresh generation. Use a deterministic synchronization
point to expose the ordering. Assert result identity, publication count,
resource release and the next successful operation.
