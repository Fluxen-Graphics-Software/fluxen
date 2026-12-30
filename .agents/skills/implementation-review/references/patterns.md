# Sensitive patterns and alternatives

Confirm the actual type, caller and feature before recommending a change.
Read the [rule table](../../../../scripts/review_lint.py) for exact matching.

| Pattern | Alternative to verify |
| --- | --- |
| Deprecated uninitialized storage | Initialized values or `MaybeUninit` with proven initialization |
| Deprecated error descriptions | Typed variants, source chains and contextual display |
| Deprecated home-directory lookup | Explicit caller-supplied path or supported platform resolver |
| Implicit narrowing and unchecked sizes | Checked arithmetic and fallible conversions before allocating |
| Bare timeouts and sleeps | Explicit durations, cancellation and bounded completion |
| Ignored write or join result | Propagate the error and handle partial completion |
| Unrestricted history or channels | Capacity, eviction policy and backpressure |
| Repeated cloning and collection | Borrowed views or bounded streaming |
| Arbitrary first map element | Explicit selection with a stable tie break |
| Direct backend submission by an effect | Declared graph work executed by the backend |
| Application import from an implementation crate | Canonical `fluxen` namespace |
| Repeated hand-written FFI conversions | Shared checked adapter with explicit safety obligations |

Look for deprecation attributes and migration guidance in the actual dependency
version. Check the compiler, feature selection and callers before replacing
an API. Preserve documented compatibility paths where required.
