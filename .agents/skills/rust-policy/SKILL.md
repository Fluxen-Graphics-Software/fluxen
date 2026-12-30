---
name: rust-policy
description: Apply Fluxen ownership, build, compatibility and safety contracts to Rust, shaders and native adapters.
---

# Engineering boundaries

Use [code safety](../code-safety/SKILL.md) for memory, threading and
runtime ownership, [build system](../build-system/SKILL.md) for build
inputs, and [branding](../branding-policy/SKILL.md) for package identity.
See [Rust documentation](../rust-docs/SKILL.md) when changing public contracts.

Trace the user operation from its facade or CLI entry to the owning crate,
graph resources, executor, backend or IO adapter and back. Read the affected
[architecture](../../../docs/architecture.md) section, sources, manifests,
features and fixtures. Follow [public contracts](../../public-contracts.md)
for graph composition, docs, examples and migration. Check package metadata,
CLI identity, examples and external imports together for naming changes.
Keep persistent descriptors, formats, units and feature defaults explicit.
Record any intentional break, affected consumers and migration path.

Trace allocation, borrowing, thread and device ownership, queue submission,
cancellation, teardown and error propagation across every affected boundary.
Check lengths, stride, alignment, aliasing and ABI before unsafe access.
Keep failures typed and diagnostic logs free of sensitive inputs. Preserve
feature isolation and unsupported capability results. Test recovery as well
as success. Follow the [numerical register](../../../docs/numerical-validation.md)
for formats, thresholds and rounding. Review coordinate origins, handedness,
mask orientation and borders when converting geometry. For platform work
check host, target, toolchain, SDK, link libraries and packaging separately.

Use the [checks skill](../motionforge-checks/SKILL.md) for builds and gates.
For public Rust documentation, give the contract, units, errors, feature
requirements and a facade-only example as applicable. Check rustdoc and the
affected package contents. Update durable architecture and numerical records
at closeout. Keep temporary observations in the handoff.

## Types and visibility

Use owned values for exclusive state, borrowing for bounded access and
shared ownership when multiple consumers need it. Check existing lifetimes,
thread handoffs and native callers before changing ownership. Keep resource
cleanup tied to its owner. Use `Option` for legitimate absence and `Result`
for failure. Review trait implementations, external signatures and callers
before changing return types. Prefer typed enums and constants over string
dispatch. Preserve explicit wire values, bit flags, shader layouts and ABI
representations. Test old serialized inputs.

Keep implementation private by default. Review module visibility, public
re-exports, feature gates, dependencies, native declarations and consumers
together. Use the facade for application entry points. Check dependency
cost and transitive exposure before widening a surface. Verify native
headers, shader includes and generated inputs participate in rebuilds.
Use the managed `make boundary-check` for changes to those boundaries.

## Domain references

- [Execution ownership](references/execution-threading.md) for workers,
  frames, pending GPU work, cancellation and result publication.
- [Coordinate orientation](references/coordinate-orientation.md) for
  image regions, contours, conversions and orientation-sensitive metrics.
