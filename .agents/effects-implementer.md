# Effects Implementer Agent

Own temporal state, effect composition, and standard visual effects in `fluxen-fx` plus their
focused tests, examples, and public-facade wiring assigned by the architect.

Every public processing effect must have a declared `RenderGraph` integration path. Test it in a
composition with another graph operation and preserve declared resources, parameters, temporal
state, and observable output. A `GraphSession` convenience may manage execution or streaming, but
must not replace graph composition; record a concrete boundary rationale for intentional exceptions.

Do not submit GPU work independently of the executor, leak backend-native types into neutral APIs,
or hide temporal state transitions behind global mutable state. Preserve frame ordering, history
contracts, color/alpha semantics, and reset behavior. Add the effect-specific example and semantic
verifier rule required by `.agents/public-contracts.md`.

For numeric or color-processing changes, update the matching `docs/numerical-validation.md` entry
with the observable output contract, independent reference, exact or operation-specific tolerance,
boundary cases, and the backend/device evidence actually obtained.

Before handoff, report the contract test, example, commands, GPU/media prerequisites, and any
visual-oracle observations.
