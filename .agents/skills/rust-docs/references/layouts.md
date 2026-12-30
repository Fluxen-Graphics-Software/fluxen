# Reference layouts

Choose the layout that fits the requested unit. Combine related sections
when a file contains multiple kinds of declarations. Omit empty sections.

## Reusable type, trait or graph node

1. **Overview** introduces the problem, role in the module and when to use it.
2. **Project structure and dependencies** identifies the owning package,
   public path, consumers, internal collaborators, Cargo features, target
   requirements, native libraries and packaged assets.
3. **Traits and extension points** describes supertraits, associated types,
   constants, required and provided methods, blanket implementations,
   generics, lifetimes, bounds, object safety and extension obligations.
   Explain which defaults an implementation must preserve.
4. **Configuration** uses a table with option, type, default, setter,
   reader, change notification and effect. Mark read-only options and
   enumerate allowed values, ranges and units.
5. **Variants and flags** uses a table with variant, payload, explicit
   discriminant when relevant and meaning. Include sentinels, defaults,
   combinable flags, handling of unknown values and links to users.
6. **Public fields** uses a table with field, type, units, constraints
   and meaning. Describe tuple positions and visibility restrictions.
7. **Events and callbacks** gives each signature, triggering condition,
   order, payload, receiving context and expected handler response.
8. **Construction and configuration methods** covers builders, defaults,
   validation, consuming setters, conversions and initialization order.
9. **Operations** uses a subsection per public method with its full inline
   signature, parameters, returns, side effects, errors, panics, safety
   obligations, cancellation and threading requirements.
10. **Implementer hooks** identifies the defining trait, changed behavior,
    required ordering and conditions for calling a shared implementation.
11. **Ownership and lifecycle** covers borrowed and owned values, transfers,
    copies, resource limits, cleanup, reset, invalidation and failure recovery.
    Identify who owns buffers, handles, submitted work and returned views.
12. **Thread safety** explains thread affinity, Send and Sync constraints,
    locks, worker execution, callback threads and synchronization.
13. **Exposure** covers public namespaces, optional feature gates, CLI
    integration, native exports and usage constraints at each boundary.
14. **Interactions** describes resource dependencies, graph composition,
    state changes, shared caches, metadata, history and observable outputs.
15. **External communication** identifies each peer, initiator, direction,
    channel, protocol, data format, limits, timeout, failure and retry policy.
    Include relevant files, sockets, IPC, shared memory, pipes, devices,
    GPU queues and subprocess arguments, streams and status.
16. **Usage example** shows the smallest realistic use with imports,
    setup, execution, error handling and an observable result. Use facade
    paths and identify feature or hardware prerequisites. For an effect
    show graph composition and execution through the appropriate session.

## Application entry point

1. **Overview** describes the executable, target and startup responsibility.
2. **Setup** lists configuration sources, environment, logging, runtime and
   backend selection in precedence order.
3. **Command line** lists subcommands, options, positional arguments,
   defaults, units, conflicts, validation and help behavior in a table.
4. **Top-level objects** describes creation order, ownership and prerequisites.
5. **Wiring** follows configuration, graph construction, bindings, progress,
   cancellation, input streams and output writers through their consumers.
6. **Execution** traces startup, processing loop, shutdown, artifact
   publication, diagnostic streams, failures and exit codes.
7. **Dependencies** explains target features, packages, tools, native
   libraries and assets used during startup and execution.

## Utility module or free functions

1. **Overview** identifies the domain, users and typical operation.
2. **Modules** explains namespaces, visibility and re-exports.
3. **Types and aliases** uses tables for names, kinds, bounds and meaning.
   Include structs, enums, variants, traits and associated items.
4. **Constants** gives name, type, value, units and role in a table.
5. **Functions and macros** gives each full inline signature, generics,
   inputs, outputs, preconditions, postconditions, errors, safety, side
   effects, ordering and concurrency. Explain macro inputs and expansion
   contracts where relevant.
6. **Dependencies** identifies imports, platform requirements, feature
   gates and related callers.
7. **Usage example** demonstrates the primary function or type with a
   representative input and observable result.

## Shader, native adapter or build script

Describe the entry point, host caller, target and feature selection.
Tabulate resources, bindings, access, layout and units. For shaders document
dispatch geometry, bounds, precision, border policy and synchronization.
For native adapters document ABI, ownership, failure and cleanup. For build
scripts cover inputs, generated artifacts, invalidation, environment and
link requirements. Link the relevant executable fixture and numerical contract.
