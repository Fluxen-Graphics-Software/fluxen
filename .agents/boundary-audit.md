# Workspace boundary audit

Run `make boundary-check COMMAND_TIMEOUT_SECONDS=90` after changing workspace
membership, dependencies, application imports, product identity or release
resources. The audit reads offline Cargo metadata and workspace files. It
requires Cargo and Python 3.9 or newer. The GPU test recipe is checked as text.
Use `make test-gpu-required` for actual adapter and execution evidence.

## Inspect a package or release

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 90 -- python3 -B scripts/boundary_audit.py --package fluxen-cli
python3 scripts/run_with_timeout.py --timeout-seconds 90 -- python3 -B scripts/boundary_audit.py --check --artifact target/cli-bundle
```

The report lists each package's transitive dependencies, longest chain,
weight, reach and cost. A package filter affects graph output only. The
optional repeatable artifact argument scans files, directory trees and ZIP
members for the legacy product name, including wide strings. Shader IDs
prefixed with `motionforge.` and environment names prefixed with
`MOTIONFORGE_REQUIRE_` remain valid compatibility identifiers. Review
findings in context. The byte scan cannot interpret compressed PDF streams
or other opaque formats. Use trusted local bundles that fit in memory.

## Policy and limits

[Workspace policy](boundaries.json) assigns every member a role. Applications
use the `fluxen` facade. Neutral packages cannot depend on concrete GPU
backends. Direct checks include build, development, optional and platform
dependencies and use the underlying package names even for renamed entries.
The production graph includes all declared non-development edges. This
conservative union can include mutually exclusive platform or feature paths.

The audit also checks repository and library names, CLI entry points, the
README title and logo reference, the JPEG signature, and the required GPU
test recipe. Application sources, facade integration tests and fenced
documentation snippets receive a textual check for internal crate names.
This can flag comments and literals. Cargo metadata covers declared package
dependencies, while the textual scan provides clues for source review.

The numeric ceilings cover distinct production edges, longest path in edges,
maximum cost, logo bytes and per-package case-insensitive legacy token counts
in Rust sources and package manifests. Weight counts all reachable packages
including the package itself. Reach counts consumers including itself. Cost
multiplies weight by reach. Each package reports its three largest token
contributors. The counts include compatibility identifiers so that a new
use in one package cannot hide behind a reduction in another.

For intentional changes, review the report, explain the difference and update
the role map if membership changed. Refresh the ceilings explicitly only
after review, then inspect the policy diff and run the check again.

```sh
python3 scripts/run_with_timeout.py --timeout-seconds 90 -- python3 -B scripts/boundary_audit.py --update-baseline
```

Refresh replaces the numeric limits atomically and fails on hard policy
violations. Checks accept reductions and leave the baseline untouched.
