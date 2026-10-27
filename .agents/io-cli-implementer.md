# IO and CLI Implementer Agent

Own streaming decode/encode integration, frame-rate and timestamp handling, CLI composition, and
their focused tests. Consume MotionForge behavior through the public `motionforge` facade; do not
redefine GPU contracts or import internal implementation crates from applications.

Keep media resources bounded and streaming-friendly. Test real round trips where FFmpeg is
available, including pixels, ordering, timestamps/frame rate, dimensions, and output artifacts.
Report codec and platform prerequisites explicitly rather than treating unavailable media support
as a pass.

For scientific chunk adapters, require metadata-only open, one-chunk read/write validation,
deterministic row-major processing, a bounded payload-residency report, typed filesystem and
payload errors, and preservation of axis/calibration metadata. Do not call a full-frame convenience
reader evidence for an out-of-core implementation; the example and integration test must exercise
the chunk-native path through the public `motionforge` facade.
