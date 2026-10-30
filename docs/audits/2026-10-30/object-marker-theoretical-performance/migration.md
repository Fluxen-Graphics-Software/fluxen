# ObjectMarkerConfig iteration budget migration

`ObjectMarkerConfig::iteration_budget` was replaced by two independently validated fields:
`component_iteration_budget` and `watershed_iteration_budget`. Set both to the previous value to
retain the former configured round counts. The defaults remain 256/256; component propagation keeps
its finite-round behavior, while the high-level watershed setting now controls its initial chunk and
`GraphSession` continues to convergence.

`mask_source` and `cleanup_shape` expose the two previously implicit preprocessing choices. Their
defaults are `ObjectMarkerMaskSource::Luminance` and `ObjectMarkerCleanupShape::Ellipse`, preserving
the prior implementation. Select `RedChannel` or `Rectangle` only when that mask interpretation or
cleanup geometry is desired.

The component budget controls both foreground component labeling and marker component labeling.
The watershed setting controls only watershed propagation. It must be in `1..=4096`; invalid
settings are rejected before graph mutation. On `ObjectMarkerNode`, it sets initial work and
`GraphSession` continues bounded GPU chunks until the status is terminal. This changes its former
high-level total-cap meaning. The low-level `add_object_watershed_to_graph` builder still executes
the requested finite rounds and exposes exhaustion through status.

The benchmark accepts corresponding per-stage environment variables. The former
`MOTIONFORGE_OBJECT_MARKER_ITERATIONS` variable remains a fallback for both when neither explicit
variable is set.

`ObjectMarkerConfig::component_solver` defaults to `ObjectMarkerComponentSolver::Synchronous`,
which preserves the previous finite-round recurrence. `PointerJumping` is an opt-in alternative;
set `component_iteration_budget` to the maximum number of rounds to schedule. Intermediate labels
differ, but status zero denotes exact canonical components. Nonzero status means exhaustion and
labels are incomplete. Exhaustive 4x4 CPU checks and strict Metal adversarial fixtures validate the
new recurrence and the final flood-fill labels. Existing full-field `ObjectMarkerConfig` literals
must specify `component_solver` or use `..ObjectMarkerConfig::default()`. The example selects this mode with
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump` and defaults its budget to 64; the
benchmark accepts the same solver value and stage-specific budget environment variable.
