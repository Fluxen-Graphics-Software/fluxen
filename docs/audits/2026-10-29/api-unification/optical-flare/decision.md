# Optical Flare GPU Element Bound Decision

The CPU reference equations iterate every element and have no fixed eight-element shader ABI, so
the scene constructor must not reject larger scenes globally. The current graph shaders encode and
iterate exactly eight elements. The effect now checks that ABI capacity before animation, auxiliary
resource reductions, or graph mutation and returns the typed `EffectError::TooManyFlareElements`.

`MAX_GPU_FLARE_ELEMENTS` is exposed under `motionforge::algorithms` so callers can validate their
configuration without depending on an internal crate. The current shader ABI and supported scenes
of up to eight elements are unchanged. Supporting larger scenes on GPU would require an explicit
multi-pass design and separate performance/visual evidence; it is not hidden in this bounded fix.
