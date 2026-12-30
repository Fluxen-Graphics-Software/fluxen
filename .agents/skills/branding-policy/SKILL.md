---
name: branding-policy
description: Check Fluxen identity, package metadata, CLI resources, and compatibility names before changing product presentation or distribution.
---

# Product identity

Read the [migration note](../../../README.md#migrating-from-motionforge),
[workspace manifest](../../../Cargo.toml), [CLI manifest](../../../crates/cli/Cargo.toml)
and [CLI guide](../../../docs/cli.md). Determine which surface owns a value
before replacing it. The library, executable and persisted graph have
independent consumers.

| Surface | Authoritative source | Check |
| --- | --- | --- |
| Product and documentation | README, assets and package descriptions | Use Fluxen for current product references. Check the logo, links and published README together. |
| Public package and imports | `fluxen` manifest and facade | Check examples, CLI and external consumer imports. Keep implementation packages under `fluxen-`. |
| Executables | `fluxen-cli` bin targets and bundle assembly | Keep `mforge` and its bundled `mforge-media` sibling discoverable. Test command help, fallback and error output. |
| Persistent and runtime identifiers | Graph documents, animation sidecars, environment readers and shader IDs | Preserve `motionforge.*` names and `MOTIONFORGE_*` switches. Exercise old inputs and compare saved values. |

Keep user-facing identity at its owning presentation or packaging boundary.
Use shared package metadata for version and description where available.
Keep neutral processing, wire data and reusable templates independent of
presentation text. When adding a resource, trace its inclusion through
the consuming binary, package and staged files. Check paths from a fresh
consumer and with a working directory outside the source tree.

Before integrating an identity change, inspect new literals and generated
outputs. Classify each older spelling by consumer, including historical
migration examples, native symbols and test fixtures. Run the managed
`make boundary-check` ratchet and inspect its findings. For staged artifacts
use the bounded launcher with `python3 scripts/boundary_audit.py --check --artifact PATH`.
Verify affected
package contents and the external consumer. For a deliberate contract
break, include an audit entry, facade test and migration note. Follow
[build checks](../build-system/SKILL.md) and [Rust documentation](../rust-docs/SKILL.md).
