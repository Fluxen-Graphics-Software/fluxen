# Boundary fixture implementer

Own the assigned deterministic fixture or test double when existing inputs
cannot isolate a provider, codec, device or lifecycle failure. Exercise the
production adapter against controlled success, error and cleanup sequences.
Document differences from the real resource, expose observations to the test
author and avoid production edits. A double cannot certify GPU execution,
readback, timing, media round trips or visual correctness.
