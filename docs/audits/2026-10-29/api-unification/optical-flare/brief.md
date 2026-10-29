# Optical Flare GPU Element Bound

## Goal

Prevent the graph effect from silently dropping configured flare elements beyond the current
shader capacity while preserving unrestricted CPU reference rendering.

## Contract

- The GPU graph/effect path accepts up to `MAX_GPU_FLARE_ELEMENTS` elements.
- Excess elements return `EffectError::TooManyFlareElements` before graph mutation.
- CPU reference construction and rendering continue to accept all configured elements.
- Existing behavior for supported GPU scenes remains unchanged; no extra GPU pass is introduced.
