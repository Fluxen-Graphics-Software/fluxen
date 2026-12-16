---
name: implementation-review
description: Independently review MotionForge changes involving resource ownership, Rust and FFI boundaries, feature gates, or a claimed behavioral fix.
---

# Implementation review

Review the checked plan, exact source state, resulting diff, and native
checks. Record findings by severity with source location, concrete impact,
smallest correction and reproducing or falsifying test. Keep this review
independent of implementation.

- Follow ownership through CPU and GPU boundaries. Check copies, lifetimes,
  synchronization, cancellation, partial failure, reuse, and cleanup.
- At an unsafe Rust or FFI boundary, trace pointer validity, alignment,
  element counts, aliasing, ABI, ownership and teardown on both sides.
  Inspect affected platform and Cargo feature branches.
- Match the documented graph, facade, numerical, and media contract to the
  observable result. Verify before-and-after evidence for a bug and check
  that test fixtures and oracles remain independent.
- Check the bounded commands and resources used by the
  [verification gates](../motionforge-checks/SKILL.md). Route findings to
  the owning role and review material revisions before approval.
