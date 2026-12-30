# Framework mode

Apply these checks alongside the six missions when requested.

- Follow public names, bounds, errors, feature flags and documentation from
  each implementation crate to the `fluxen` namespace and external consumer.
  Verify canonical imports, doctests, examples, crate metadata, published
  dependencies and supported platform combinations.
- Compare public signatures, enum variants, trait defaults, auto traits,
  ownership, lifetimes, layout and serialization with the prior snapshot.
  Check downstream construction, pattern matching and trait implementations.
  For a breaking pre-1.0 change require an audit, facade test and migration note.
- Check exported symbols, calling conventions, layout, padding, alignment,
  integer widths, ownership transfer, nullability and panic containment at
  native interfaces. Verify header, Rust wrapper and native implementation
  agree for every enabled target.
- Trace optional capabilities through build scripts, package contents, feature
  gates, shader assets, native libraries and documentation. Verify fallback
  behavior and typed errors when a capability is unavailable.
- Check the integration boundary decision, facade tests, public API guide,
  applicable examples, numerical register and independent validation evidence.
