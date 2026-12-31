# Public API guide

Applications depend on the `fluxen` crate only. Workspace crate names such as
`fluxen-algorithms` and `fluxen-wgpu` are implementation details and must not appear in
application, CLI, or example manifests.

The canonical imports are grouped by responsibility:

```rust
use fluxen::algorithms::GaussianBlur;
use fluxen::effects::GaussianBlurEffect;
use fluxen::graph::{Executor, RenderGraph};
use fluxen::prelude::{FrameDesc, TextureDesc, TextureUsage};
use fluxen::frame::{Frame, ImageBuffer};
```

Use the focused namespaces below when a pipeline grows beyond a small example:

- `prelude` — frame and image types, semantic descriptors, texture and buffer types, optional streams
- `algorithms` — reusable algorithm contracts, reference implementations, and graph builders;
- `algorithms::shaders` — checked-in WGSL sources for custom or backend-specific effects;
- `effects` — typed unary effect nodes and `ShaderEffect` used by graph nodes;
- `graph` — the canonical neutral graph, plan, executor, IDs, capabilities, optimization/lifetime contracts, allocation
  planning types and typed external-inference declarations. Enable `wgpu` to also import
  `GraphSession`, readback types and session errors from `graph`. `TensorDescriptor`, `HostTensorPayload`,
  `ExternalInferencePass`, segmented host-staged execution, provider policy, and the G0 interop
  contract are neutral graph vocabulary. The interop contract exposes opaque device/allocation
  identities, synchronization, leases, binding plans, lifetime inspection, and copy-count reports;
  it does not expose
  provider handles or claim physical zero-copy. `TraceBackend` and `TraceExternalExecutor` are deterministic
  testing adapter; the optional ONNX CPU adapter is exposed separately through `inference` and
  keeps `ort` private;
- `color` — profiles, transfer functions, professional color controls, and color effects;
- `io` — optional FFmpeg/video transport, single-image and sequence destinations, EXR document models, and feature-gated OME-TIFF/
  OME-Zarr scientific dataset adapters;
- `wgpu` / `metal` — concrete backend construction;
- `testing` — deterministic trace backend for graph and effect contract tests.
- `frame` — media-independent CPU-owned buffers for callers that supply their own pixels.
- `advanced` — custom runtime integrations, including `HostTensorBridge` and the segmented execution result
  `HostStagedExecutionWithBridge`.

In the development version, use `graph::{AllocationAliasDecision, AllocationAliasError}`
to name the result of `AllocationPlan::logical_alias_decision`. Import `ScalarType` and
`TensorLayout` from `graph` when constructing a `TensorDescriptor`. All six names are
available with default features disabled. Existing import paths still work.

## Animation and calibrated perspective

`fluxen::algorithms::animation::validate_keys` checks a curve without selecting
a frame. Use `MAX_KEYS` for the key count limit and check parameter-specific
ranges separately. `animation::sample` evaluates 1–4096 strictly ordered,
finite scalar keys at an absolute frame. It holds the endpoints and uses
linear interpolation in the caller's units. `remap` applies a signed rational
rate, floors the result and adds the offset. Both return `None` on invalid
input or a frame outside 0–999999. See the [consumer tests](../crates/fluxen/tests/animation.rs).

For mixed modes, use `fluxen::algorithms::animation::Curve::new` with a
borrowed slice of `CurveKey`. The view validates all keys once and samples
absolute integer or fractional frames in any order. Each key owns the
outgoing segment. Exact keys preserve their value bits. The last mode
survives for later extension. Linear is the default. Hold steps at the
next key. EaseIn and EaseOut are quadratic. EaseInOut uses cubic smoothstep.
Smooth estimates monotone Hermite tangents from the adjacent keys, including
neighbors with other modes. Bézier controls use normalized time and signed
value coordinates in [0, 1]. The two times must be ordered. See the
[fractional and mixed-mode cases](../crates/fluxen/tests/animation_curves.rs).

Use `insert_key` for an authored value or `insert_sampled_key` to sample the
original curve and inherit the preceding mode. Before the first key the
insertion uses Linear. Splitting an eased or smooth span can reshape it.
`update_key` replaces a key at the same frame. `bezier_handle_at` maps a
frame and scalar value to a constrained segment control. `delete_keys` and
`set_interpolation` take a `KeySelection` with unique ascending indices.
For multiple channels, use `movement_bounds` and `move_keys` with a shared
integer offset. Use `shift_values` with one `ValueSelection` per channel
in compatible units. It clamps the common offset to all supplied limits.
Publish returned keys in input order only after the entire edit succeeds.
See the [transactional editor cases](../crates/fluxen/tests/animation_editing.rs).

For a validated clock, `fluxen::algorithms::animation::absolute_pts` returns
exact unreduced ticks and scale from frame zero. Use `seconds` to obtain
binary64 seconds. `relative_index` measures distance from the output range
start. `source_index` checks a mapped source frame against the clip origin
before returning its decoded ordinal. `frame_count` counts an inclusive
range. These host functions require no optional backend.

Use `animation::frame_at_fraction` to select a frame within an inclusive
range. Finite positions clamp to the endpoints. Binary32 offsets round to
the nearest frame with ties toward the later frame. `rate_in_range` compares
positive rational rates with inclusive integer fps limits by exact cross
multiplication. `frame_period` converts the reciprocal rate to a Duration
using binary64 seconds and the standard nanosecond rounding.

For numbered sequences, use `animation::format_frame_number` and
`animation::parse_frame_number` for canonical ASCII frame tokens. The
minimum width is four digits. `first_missing_frame` finds gaps in sorted
numbers. `default_clip_range` assigns a one-based inclusive range unless
the full frame domain is needed. These functions perform no file access.

Use `fluxen::algorithms::expression::run` for 1–64 typed postfix instructions.
Supply resolved scalar operands in frames, stops or ratios. Pass no range for
unit and stack validation, or an inclusive result range to evaluate the
program. Binary operations use binary32 in source order. Errors retain the
instruction index or the caller's operand error. This host API is available
without default features. See the [facade tests](../crates/fluxen/tests/expression.rs).

Use the `scene` admission predicates to validate authored camera, card,
transform, depth and raster parameters without rendering. For two-view
measurements, `Pair::conflicts_with` checks repeated IDs and positions in
either corresponding frame. See the [admission consumer](../crates/fluxen/tests/scene_admission.rs).

Use `scene::SolveCalibration::new` to validate a measured raster, a focal
length in pixels and optional lens evidence. The caller distinguishes a raw
calibrated file from an actively undistorted raster. Convert a solved pose
to a render camera with `SolveCalibration::camera`. See the [calibration consumer](../crates/fluxen/tests/scene_calibration.rs).

Use `fluxen::algorithms::scene::solve` with 8–12 distinct pixel pairs, a
centered undistorted raster, known focal length in pixels and camera baseline
in meters. The first view sets the origin. Inspect inliers, residuals and
untriangulated IDs. Use `locate` for another view with 6–12 noncoplanar
landmarks. Both return a signed world-space camera center and XYZ angles in
degrees. The camera looks down local −Z. Insufficient support or ambiguity
returns an error.

Use `Solution::cloud_bounds` to fit the two camera centers and accepted
landmarks. A `scene::CloudView` projects these points in units of the fitted
radius and rotates with a logical pointer delta. The caller maps the
projected coordinates to screen space. See the [diagnostic cloud consumer](../crates/fluxen/tests/scene_cloud.rs).

Use `fluxen::algorithms::scene::orbit_camera` with an authored `Camera` and
absolute pitch and yaw in degrees. The new pose preserves the camera-space
position of world zero, roll, optics and clipping. Invalid input or output
returns `scene::Error::Camera`. See the [orbit consumer](../crates/fluxen/tests/scene_orbit.rs).

The CPU `prepare` and `shade` operations accept one to four textured cards
and produce straight RGBA8 color and positive metric depth. The caller owns
the texture and output buffers. See the [three-view consumer](../crates/fluxen/tests/scene_camera.rs)
for a held-out projection and depth check.

For GPU rendering, use `scene::add_scene_to_graph` with the camera,
render settings, ordered cards and texture IDs. Request color, depth or
both. The graph returns optional texture IDs for RGBA8 and metric R32Float.
Use `scene::add_depth_display_to_graph` to map a depth plane to a grayscale
image. See the [GPU consumer](../crates/fluxen/tests/scene_projection.rs).

Use `scene::DepthMatte::new(near_m, far_m, feather_m, invert)` and
`add_to_graph` to select a distance band from typed camera depth. A hard
matte includes both endpoints. Feather softens coverage inward from each
edge. The output is a straight-alpha mask with zero RGB. Zero depth has
no coverage, including with inversion. Provide finite depth values for
portable results. See
the [graph and GPU fixtures](../crates/fluxen/tests/depth_matte.rs).

Use `scene::add_z_merge_to_graph` for two pixel-aligned pairs of straight
color and metric depth. Both pairs must describe the same camera,
projection, raster and time. Use matching sRGB RGBA8 or linear RGBA32Float
color formats. The graph returns the composited color and the nearest
covered depth in separate typed textures. The depth stays in meters.
See the [public ZMerge fixtures](../crates/fluxen/tests/scene_z_merge.rs).

Use `scene::ZDefocus::new(focus_m, max_radius_px)` with
`scene::add_z_defocus_to_graph` to apply bounded defocus to straight
sRGB RGBA8 color and aligned typed metric depth. The optional RGBA8
mask uses alpha. Zero radius or zero mask coverage copies source
bytes. The gather separates foreground and background bands. See the
[public defocus fixtures](../crates/fluxen/tests/scene_z_defocus.rs).

Use `scene::validate_projected_scene_projection` to validate a view, cards and
projectors before allocating graph resources.

For camera projection, supply one optional projector camera per card to
`scene::prepare_projected` on CPU or `scene::add_projected_scene_to_graph`
on GPU. A card without a projector uses its local UV coordinates. A projector
samples the texture at the view ray's intersection with the card. The view
camera still determines visibility and depth. See the [CPU projection fixture](../crates/fluxen/tests/scene_projector.rs)
and [GPU readback](../crates/fluxen/tests/scene_projected_graph.rs).

### Inspect and repair a shot

Use `fluxen::algorithms::analysis::review::review_tracks` to inspect one to
twelve tracks over an inclusive interval of up to 4096 frames. A correction
takes precedence over the stored observation. The original center, confidence
and reason for a loss remain available. Omitted samples are missing. Navigate
issues in frame and ID order without decoding images. The caller supplies
a single source, raster and clock. See the [timeline cases](../crates/fluxen/tests/point_timeline.rs).

Use `analysis::repair` for a bounded reanalysis of an existing batch. Keep the
original request and include every protected anchor inside the interval.
A manual center can replace an unprotected sample. Each frame uses the nearest
anchor, with the earlier anchor winning a tie. The loader supplies pixels and
the same source fingerprint used in the original run. The library checks the
extent and fingerprint of each requested frame before accepting a result.
A successful batch covers the full original range and leaves other frames
unchanged. On cancellation, a changed source or a failed read, discard the
candidate. Recheck the job identity before publishing. See
[interval and cancellation tests](../crates/fluxen/tests/point_repair.rs).

The `viewer` module operates on logical screen coordinates in
`[left, top, right, bottom]` order. Use `ImageView` to pan and zoom around a
cursor position. Use `SceneSeed` and `FreeCamera` for an orthographic inspection
view with independent orbit, pan and magnification. These operations leave the
render camera unchanged. See the [navigation tests](../crates/fluxen/tests/viewer.rs).

For an origin-anchored floor guide, call `FreeCamera::floor_lattice` with the
full logical viewport. It returns an optional XZ lattice at world Y = 0,
with metric spacing, center indices and clipped logical-point endpoints.
The lattice does not change the camera. `FreeCamera::cursor_ray` and
`WorldRay::intersect_plane` provide reusable world-space inspection
intersection with an explicit front distance and plane.

Use `viewer::gizmo::axis_translation` for a world-axis drag in the free
orthographic view. Pass the original press, current cursor and frozen
viewport. The result is an unsnapped displacement in meters. Use
`Transform3D::translated` to check the absolute destination in its
parent coordinate frame before publishing the candidate. A parentless
transform's axes are world axes. See [axis and pose cases](../crates/fluxen/tests/viewer_gizmo.rs).

Use `scene::inspection::card_corners` for the transformed UV corners and
`camera_frustum` for the four outer sensor edges at a specified optical depth.
Use `scene::diagnostics::diagnose` to compare a supplied pose with measured
pixels. Residuals are measured minus projected in raster coordinates, with
positive X to the right and positive Y down. Missing poses and observations
remain visible. A comparison point can be independent of the fit. See the
[geometry](../crates/fluxen/tests/scene_inspection.rs) and
[reprojection](../crates/fluxen/tests/scene_diagnostics.rs) cases.

Use `scene::alignment::Alignment::new` to define a floor from the current
reconstruction. Supply accepted tracker IDs in origin, +X, then floor
toward −Z order. An optional positive length in meters calibrates the
origin-to-X segment. The transform maps landmarks and both camera poses
with the same positive scale and exposes point, direction and pose inverses.
The authored camera adapter scales its clipping interval and retains optics.
Call `validate` before reusing an alignment on a new solve. The host owns
document, media and calibration revision checks. See the [alignment cases](../crates/fluxen/tests/scene_alignment.rs).

For a proposed placement, pass three distinct accepted IDs to `scene::place_card`
in center, right and up-hint order. The resulting metric transform has unit
scale. The caller decides whether to apply it. Inconsistent facing, unstable
landmarks or a transform outside the supported range produce an error. See
the [two-view placement cases](../crates/fluxen/tests/scene_placement.rs).

## Compositing and image geometry

`fluxen::algorithms::dusk_rgba8_v1` generates the fixed 960 × 540 opaque
sRGB plate with revision-one noise and color. See the [Dusk fixture](../crates/fluxen/tests/dusk_v1.rs).

Under `fluxen::algorithms`, use `Keyer` and `Roto` for RGBA8 keys and polygon
mattes. Use `FloatExposure`, `FloatGrade`, `FloatOver` and `FloatPlanarPin` for scene-linear
straight RGBA32Float inputs. Construct each operation with `new` and attach it
with `add_to_graph`. The caller supplies finite samples and alpha in [0, 1]
for float compositing. See the [matte](../crates/fluxen/tests/matte_facade.rs)
and [float](../crates/fluxen/tests/float_image_facade.rs) consumers.

Construct `FloatGrade::new(offset, gain, gamma)` with three RGB triples.
Each channel computes a signed power of `(value + offset) * gain` using the
reciprocal gamma. Zero stays zero after the linear step. The pass leaves
alpha untouched and keeps hidden color and highlights. Use zero offset,
unit gain and unit gamma for identity. See [grade tests](../crates/fluxen/tests/float_grade.rs).

Use `scopes_rgba8` on stored bytes and `scopes_rgba32f` on straight linear
samples. Both take a `ScopeConfig` and an optional crop. Read per-channel
histograms, luminance columns and chroma density separately. The mask for
transparent pixels and the handling of nonfinite values are documented in
[scope tests](../crates/fluxen/tests/image_scopes.rs).
For display, `Scopes::waveform_trace` and `Scopes::vectorscope_trace` derive
top-down opacity planes from the counts. Peak-relative logarithmic coverage
and a bounded halo distinguish sparse marks. Long waveform rows are reduced
to at most 512 columns. Use the `*_trace_at` methods to reduce to a
physical plot extent while keeping the strongest count in each display bin.
The underlying counts stay available for inspection.
`compare_rgba8` reports the maximum component difference at each pixel,
the changed pixel count, peak, sum and mean across all four components.

`AffineWarp::from_centered_transform` builds a centered inverse transform.
`AffineWarp::reformat` aligns the first and last pixel centers independently
on each axis. For lens correction, use `calibration::warp_rgba8_radial` or
`calibration::RadialWarp::add_to_graph` with a calibrated extent and direction.
See the [affine](../crates/fluxen/tests/affine_centers.rs) and [radial](../crates/fluxen/tests/radial_warp_graph.rs)
fixtures. The `raw_rgba8_pixels`, `raw_rgba8_pixel`, `raw_rgba8_channel` and
`raw_rgba8_histogram` helpers preserve stored bytes, including hidden RGB.

For an explicit display conversion, `fluxen::algorithms::linear_srgb_to_rgba8`
takes straight linear sRGB pixels in storage order. It clips RGB before
sRGB encoding, clips alpha independently and rounds to the nearest byte
with half steps up. Hidden RGB is preserved. Non-finite samples fail the
entire conversion. Keep the source float pixels for HDR output. See the
[CPU display fixture](../crates/fluxen/tests/linear_display.rs).

Use `ProjectiveWarp::sample_center` for a single destination pixel center,
`AffineWarp::from_translation` for forward offsets and `AffineWarp::crop`
for a source origin. `tracking::point_shift` takes accepted centers and
returns the requested displacement. See the [sampling fixtures](../crates/fluxen/tests/point_sampling.rs).

Use `fluxen::algorithms::RasterMapping` to map display points and drags
to source pixels. Supply the full image rectangle in display units, even
when a smaller clip is visible. `pixel_at` returns a pixel index for
`raw_rgba8_pixel`. `source_bounds` converts a clipped drag to the half-open
bounds accepted by `analysis::propose_region`. Use `project` for raster
centers and edges. Use `depth_at` with a full row-major plane and the visible
clip to retrieve a pixel and its exact stored meters. Zero remains a valid
sample for a miss. Invalid or hidden samples return `None`.
See the [mapping fixture](../crates/fluxen/tests/raster_mapping.rs).

## Point motion and analysis

`fluxen::algorithms::calibration` maps ideal and measured pixel centers
using a known radial lens model. Validate the lens over the full raster.
`measured_center` applies the forward model and `ideal_center` inverts
the central branch. These functions operate on point coordinates.
See the [calibration tests](../crates/fluxen/tests/lens_calibration.rs).

Use `fluxen::algorithms::tracking::track` on two equal scalar planes to
measure one point. `fluxen::algorithms::analysis` accepts straight sRGB
RGBA8 frames through a caller-supplied loader. Use `propose_region` for
initial centers, `analyze` for one point, `analyze_set` for a shared frame
interval and `reacquire` to propose a recovery after loss. Coordinates use
top-left origin, Y down and first center (0.5, 0.5). The caller owns media,
publication, corrections and stale-result rejection. Cancellation returns
an error without a partial batch. See the [motion](../crates/fluxen/tests/point_motion.rs)
and [recovery](../crates/fluxen/tests/point_recovery.rs) examples.

Use `analysis::template_fits` for continuous centers, with a 1 × 1 footprint
for manual corrections. Use `valid_region`, `region_contains` and
`valid_tracker_centers` for source-space region proposals. A recovery
`Candidate::reviewable` checks support and confidence independently of
the host's stale-result checks. See the [review consumer](../crates/fluxen/tests/point_review.rs).

Use `analysis::propose_region_with_limits` for automatic scattering when
an admissible group smaller than the preferred count is useful. The
inclusive minimum and maximum both lie in 5 through 12. The bounded
selector keeps the same geometric support, unique self-match and sorting
as the exact-count tool. It returns an error when the minimum cannot
be met. See the [bounded proposal fixtures](../crates/fluxen/tests/point_region_set.rs).

Use `analysis::analyze_auto_tracks` to scatter and track one bounded shot
with the same anchor image. The loader is called once per requested
frame. Each accepted forward observation has a unique reverse match
within the stated pixel error from the original center. Look up rejected
cycles separately from ordinary tracking losses. A rejected candidate
does not seed the next search. The batch exposes the stable slot IDs and
original per-frame fingerprints for the caller's publication checks.
See the [reciprocal fixture](../crates/fluxen/tests/point_region_set.rs).

With `internal-candidate-tests`, `fluxen::graph::CoarseNccBatch` builds an
experimental storage-buffer score graph for one bounded luminance plane and
caller-provided integral candidate origins. Its readback preserves reference IDs
and candidate order. The binary32 coefficients are diagnostic. Continue using
the CPU tracking APIs for refined positions, uniqueness and reciprocal checks.

With the same feature, `fluxen::graph::CoarseMomentsBatch` accepts a
caller-quantized plane and 11×11 references stored as `u32` samples in
0–4095. Submit its plan through the executor and decode the complete
output range. Each ordered row contains the reference ID, candidate
ordinal, sum, squared sum and reference dot product. The graph supports
11–640 columns, 11–480 rows, up to 12 references and 1,089 integral
origins per reference. It computes exact integer moments. The caller
owns quantization and interpretation. Decoding validates identity and
upper bounds without certifying match quality.

Use `analysis::analyze_auto_tracks_with_budget` to request up to 32 anchors
with the expanded spatial grid. Provide an observation limit and a patch
work limit through `analysis::AutoTrackBudget`. Validation admits the
conservative maximum request before the loader runs. A requested minimum
above the number of possible uniqueness checks is rejected before
loading as well. Work charges the
bounded scatter scan and uniqueness search and two matches for every
non-anchor frame and requested anchor. It does not estimate elapsed time,
frame decoding or transfers. All observations and reciprocal outcomes
retain their original IDs. Use `analysis::valid_expanded_auto_centers`
to validate returned geometry at the publishing boundary. Choose any
camera fit subset separately.

Use `scene::partition_camera_bootstrap` to prepare 24–384 measured
pairs with unique IDs and distinct positions in each frame. It validates
every pair against the published count range and geometry requirements.
Read `scene::CAMERA_BOOTSTRAP_POOL_PAIRS` for the inclusive limits.
The operation alternates fit, ranking and confirmation assignments
up to 128 pairs in total. Each group favors 4×3 coverage in both views,
then separation, with ties resolved by ID. The result preserves pixels,
reports omitted IDs and sorts each group by ID. Spatial proximity and
common scene motion can still correlate disjoint groups. Partitioning
alone provides no evidence that a pose fits.

Use `scene::select_camera_bootstrap` to choose a bounded two-view camera
subset from independently declared fit, ranking and confirmation groups.
The fit group supplies all proposed legacy subsets, and a common
ranking group evaluates their public poses. The confirmation group is
checked once against the selected pose. Failure in that group rejects
the request without retrying for a different winner. This CPU operation
accepts up to 128 combined pairs and tries at most 16 legacy
8–12-pair subsets. It returns the chosen subset and separate evidence
for both external groups. It does not select the groups from a shot.

Use `analysis::analyze_dense_auto_tracks_with_budget` to opt into a 24×16
detector grid with up to 384 requested anchors. It retains the same track
matcher and reciprocal cycle policy as the expanded entry. A valid
request still needs sufficient raster support, distinct texture and a
budgeted number of unique candidates. An impossible minimum for the
decoded support is rejected before scanning the frame. Use
`analysis::valid_dense_auto_centers` to validate returned geometry at the
publication boundary. The dense API's work and row budgets do not set
Studio's graph, project-size or publication limits.

For tighter spacing, pass `analysis::AutoTrackSpacing::Template` to
`analysis::analyze_dense_auto_tracks_with_spacing` and use the same
policy with `analysis::valid_dense_auto_centers_with_spacing` before
publication. The minimum Chebyshev distance is the longer template
side in pixels. The default `SearchWindow` also requires at least
twice the radius plus one. Search margins, uniqueness and reciprocal
matching remain identical. Overlapping windows can sample the same
scene structure. A larger count can renumber tracks because returned
centers are sorted in raster order. Keep identities with their batch.
For saved dense or expanded tracks after deletion, pass the original
centers to `analysis::valid_auto_track_spacing`. A nonempty subset
may have fewer than five anchors or become collinear. Corrections to
later measurements never change the original packing geometry.

Use `valid_region_proposal` for region review with the original settings.
It checks the same template and search margins as `propose_region`.

Use `PlanarFit::estimate_centers` with pixel-center observations.
`calibration::planar_diagnostics` evaluates a calibrated fit and reports
both ideal and measured residuals. See the [center fixtures](../crates/fluxen/tests/planar_centers.rs).

Use `fluxen::io::ImageDocument::select_rgba32f` for a named EXR layer and
channel selection. Empty alpha selects opaque coverage. Use `from_rgba32f`
to construct a new float layer. See the [round trip](../crates/fluxen/tests/exr_rgba32f.rs).

For graph transport use `fluxen::io::pack_rgba32f` and `unpack_rgba32f`
with dimensions and tightly packed RGBA values. These functions validate
all four finite components and preserve native-endian binary32 words.
See the [transport consumer](../crates/fluxen/tests/rgba32f_transport.rs).

Use `ImageDocument::read_with_admission` to inspect the checked extent,
layer count, channels and samples on the open reader before pixel decoding.
Call `ExrReadHeader::staged_payload_bytes` for packed staging or
`fluxen::io::exr_template_payload_bytes` for a retained document. For
equal-sized branches with image passes, use the checked estimate from
`fluxen::algorithms::rgba32f_branch_payload_bytes`. These are logical
payload estimates. Budget codec scratch, cached images, backend storage
and other allocations separately.

To grade an existing flat document, select one named layer, read its
channels, run the graph and call `ImageDocument::replace_rgb32f` with the
same extent and three destination names. Unselected channels keep their
samples and precision, including alpha. Only metadata represented by
`ImageMetadata` can be retained. See [template tests](../crates/fluxen/tests/exr_template.rs).
For a separate depth pass use `ImageDocument::from_depth_r32f` with
tightly packed little-endian float words. It writes one Float channel
`Z` on the `depth` layer. Positive samples are camera-space depth in meters
and zero indicates a miss. See the [depth round trip](../crates/fluxen/tests/exr_depth_r32f.rs).

### Observation filters

Use `fluxen::algorithms::analysis::filter` for a v1 single-frame exclusion
request. The codec needs no optional features. `Parameters::decode` accepts
a nonzero little-endian u64 target ID and an absolute u32 frame through
999999. `Batch::from_replay` preserves raw observations, corrections and
prior exclusions. For legacy records with no measurement, use
`Sample::Missing` with the optional correction. Encode the ordered 1–12
rows with `Batch::encode`. Decode the exact returned ID bytes against the
original batch with `Batch::decode_exclusions`.

Enable `observation-filter` for `Filter::compile` and `Filter::filter`.
Supply only approved module bytes. Pass a borrowed batch or a `BatchView`
for an existing slice of point rows. Each call has fresh memory, a bounded
fuel budget, a cooperative deadline and cancellation. Results contain
only additional exclusions. The caller owns approval, identity, replay
edits and publication. See the [facade consumer](../crates/fluxen/tests/observation_filter.rs).

Use `ProjectiveWarp::from_center_quads` for measured source and destination
points with the first pixel center at (0.5, 0.5). See the [quad fixtures](../crates/fluxen/tests/projective_center_quads.rs).

## Standalone Bloom

Attach `fluxen::graph::BloomNode::new(input, config)` to a `RenderGraph`. Configure the
bounded pyramid with `fluxen::algorithms::Bloom`. Radius controls the scale budget, and the
threshold and knee apply to linear luminance before Gaussian filtering at successive scales.
Input and output use sRGB RGBA8 with straight or opaque alpha; the output retains source alpha
and hidden RGB at zero coverage. See [the Bloom example](../examples/bloom/README.md).

## Standalone Glow

Attach `fluxen::graph::GlowNode::new(input, config)` to a `RenderGraph`. Construct
`fluxen::algorithms::Glow` with a Gaussian radius in source pixels, linear intensity, optional
linear Rec.709 luminance gate, and `GlowMode::Add` or `GlowMode::Screen`. The supported input is
single-layer sRGB RGBA8 with straight or opaque alpha. The node interprets a plain RGBA8 texture
as straight-alpha sRGB and validates semantic metadata when present. The graph retains linear
float emission through the blur and preserves source alpha and hidden RGB. A zero intensity retains
the input texture identity. See [the Glow example](../examples/glow/README.md).

## Bounded PNG streams

Enable the optional `png` feature independently of FFmpeg.
`fluxen::png::decode_rgba8` accepts a buffered, seekable stream and a
`DecodeLimits` value with width, height and decoder allocation limits.
It returns a packed straight RGBA8 `ImageBuffer` under the caller's sRGB
interpretation, without profile conversion. The allocation limit is not
a process-wide memory ceiling. Bound the encoded source separately.

`fluxen::png::encode_rgba8` validates a tightly packed raster before
writing one PNG with perceptual sRGB metadata. It preserves hidden
RGB and alpha. The caller owns the stream, path, synchronization,
cancellation and publication. Discard a partially written stream if
encoding fails. See the [standalone PNG fixture](../crates/fluxen/tests/png_codec.rs).

## Media stream timing

`fluxen::io::FrameStream::source_end_pts_seconds()` reports an absolute source end PTS in
seconds when the decoder can read it from stream metadata. It uses the same timestamp coordinate as
`FrameEnvelope::pts_seconds`; it returns `None` when the source end is unknown. The decoder prefers
the video stream's duration and uses the FFmpeg container endpoint only when the container has a
single stream. Container duration is already expressed as an endpoint on the input timeline; it is
not offset by the video stream's start PTS. Multi-stream inputs without video stream duration remain
unknown because container duration may include a longer audio stream. Cached streams do not preserve source
duration metadata and therefore report `None`. Hosts must not infer a precise source end from decoder
EOF or a nominal frame rate. Decoded media frames without a presentation timestamp return
`fluxen::io::Error::MissingFrameTimestamp` instead of being assigned PTS zero.

### Frame cache compatibility

New raw-frame caches use version 5. Each entry retains its own color space and alpha mode,
index and presentation timestamp. Version 4 caches remain readable with the original shared
color metadata. Upgrade readers before sharing new caches with older installations, or rebuild
caches on the consuming version. An empty input does not publish an empty cache.

### Variable-rate frame starts

`FrameWriter::open(Output::VideoVfr { path, codec })` stages packed RGBA8 images in a private
directory until `finish()`. It rounds each nonnegative start to the nearest millisecond and
requires strictly increasing ticks. A duplicate or earlier tick returns `Error::VariableFrameRate`
before accepting the frame. The caller can retry with a later start. The writer emits one entry
per accepted frame, including a nonzero first offset, and never repeats the final image to
extend its duration. Use a codec and container that can represent the chosen clock.
For an explicit final interval use the timed packet API below.

### Local FFV1 decoding

For a trusted, stable local `.mkv` containing a single FFV1 video track,
use the `ffmpeg` feature and pass inclusive width and height limits.

```rust
use fluxen::io::{FrameDecoder, FrameStream};

let mut decoder = FrameDecoder::open_local_ffv1("clip.mkv", 4096, 4096)?;
while let Some(frame) = decoder.next_envelope()? {
    let image = frame.packed()?;
    println!("{} {}×{}", frame.index, image.width, image.height);
}
```

The decoder reads sequentially into packed RGBA8 and preserves presentation
timestamps. It rejects additional tracks, including audio. It checks declared
dimensions before opening the codec and rejects any size change before RGBA
conversion. A separate native pixel limit allows storage padding to multiples
of 64 columns and 32 rows. The caller controls file size, duration and the
number of frames read. Use this path only with trusted files. It provides
neither process isolation nor a total memory limit.

For a bounded scan, use `fluxen::io::LocalFfv1Reader::open(path, limits)` with
`LocalFfv1Limits` specifying positive inclusive file bytes, width, height and
frame count. The reader checks the length and EBML signature on the same handle
passed to the demuxer. It requires a trusted, stable source. Inspect the optional
nominal rate with `frame_rate()` before consuming a fresh reader with
`probe(cancelled)`. The probe counts decoded frames through EOF and returns
fixed dimensions and the count. It checks cancellation before each read and
after EOF, returning no partial metadata. The nominal rate does not imply
constant spacing. Use `next_frame()` for individual envelopes and `next_index()`
for the expected ordinal. The first read at the frame limit checks for EOF and
rejects an additional frame. Reopen after a failed read.

For constant-rate output, call `rate.timed_ffv1_interval(index)` with a zero-based
ordinal. It returns the start and exclusive end in seconds. Start at ordinal zero
for a new clip. Each boundary rounds independently to the nearest millisecond, with
ties rounded up. At 16 fps the first two intervals are [0, 63) and [63, 125) ms.
The helper rejects rates above 1000 fps and rounded ends above 2^42 ms.
Use `rate.reduced()` for the equivalent rate in lowest terms. The original
`FrameRate` retains the declared components.

### Exact variable-rate video output

Use `fluxen::io::VideoPacketWriter::open_timed_ffv1(path, nominal_frame_rate)` for a
streaming lossless FFV1 Matroska (`.mkv`) output with explicit presentation intervals.
For each packed RGBA8 envelope, pass the absolute end of its presentation interval to
`write_envelope_with_end(&envelope, end_seconds)`. Starts and ends must be on the
nonnegative millisecond grid, up to two binary floating-point units of representation
error. Every span has a positive duration and starts at or after the preceding span's end.
The nominal frame rate can be up to 1000 fps. When its period includes a fraction of
a millisecond, adjacent intervals must share a boundary. Round each absolute boundary
once to avoid cumulative drift. For example, three frames at 24000/1001 fps use
0, 42, 83 and 125 ms. Matroska readers may report a rounded default packet duration.
Use successive presentation timestamps and the final video bound to recover each span.

With the `ffmpeg` feature, given three packed RGBA8 envelopes starting at 0, 0.042 and
0.083 seconds, write the clip as follows.

```rust
use fluxen::io::{FrameEnvelope, FrameRate, VideoPacketWriter};

fn write_clip(frames: &[FrameEnvelope; 3]) -> Result<(), fluxen::io::Error> {
    let rate = FrameRate::new(24000, 1001)?;
    let mut writer = VideoPacketWriter::open_timed_ffv1("clip.mkv", rate)?;
    for (frame, end) in frames.iter().zip([0.042, 0.083, 0.125]) {
        writer.write_envelope_with_end(frame, end)?;
    }
    writer.finish()
}
```

The writer borrows each envelope, copies its packed rows into encoder-owned frames, and
retains at most 64 pending packet timings. Call `finish()` to flush packets and write the
trailer. A native encode or mux failure prevents successful finalization. The caller owns
temporary-file cleanup and transactional publication. Use the existing
`VideoPacketWriter::open` and `write_envelope` pair for the timestamp-only packet interface.

### Seeking previously decoded video frames

For a local, seekable, single-stream FFV1 Matroska input, call
`FrameSequence::enable_video_ordinal_index` before reading the first frame to opt in to observed
ordinal seeking. `try_seek_observed_frame(ordinal)` returns an exact decoded envelope and the
number of replayed frames on success. The next read continues at the following ordinal. The
bounded index stores verified keyframe packet locations and checks presentation timestamps, keys
and pixels on replay. It cannot estimate ordinals that were never decoded. Reopen after an
unsuccessful attempt before reading again. A caller retaining the stream across requests is
responsible for source-file identity and invalidation.

### Copying encoded audio alongside an encoded video

Use `fluxen::io::has_audio_stream(path)` to inspect a local media source before rendering.
`AudioCopyWindow::new(input_origin_seconds, output_origin_seconds, duration_seconds)` defines
the interval to keep on the audio source clock and its placement on the encoded video clock.
Use `AudioCopyWindow::with_cfr_duration(input_origin_seconds, output_origin_seconds, frame_rate,
frame_count)` when video has a known constant rate and frame count. This keeps the exact fractional
duration for packet containment, including a packet ending on the boundary at 24 fps.
`copy_video_audio(encoded_video, audio_source, destination, window)` maps the video from the
first file and all audio tracks from the second. Supply a video-only encoded stage and a separate
destination that is absent or reserved as an empty regular file. Use
`copy_video_audio_with_cancellation` to pass an optional `fluxen::CancellationToken`.
The caller owns staging, cleanup and publication after success.

The operation keeps complete audio packets inside the requested interval and shifts their PTS
and DTS by the difference between the two origins. Partially intersecting packets are dropped
at either boundary. Both constructors round their origins to nanoseconds, and the seconds-based
constructor also rounds its duration. Packet timestamps
are projected to the muxer's actual output time base, rounding ties away from zero. Packet
duration is the difference between projected end and start. The stage video keeps its own
presentation origin. FFmpeg packet copying does not decode or mix samples. The muxer must be
able to receive the original codec parameters. Missing packet timing, incompatible containers,
decode-order violations, and clipped leading codec priming that cannot be represented return
errors. The MP4 adapter can retain one fully skipped first AAC packet ending exactly at the
input origin when the video stage starts at zero. Its negative timestamp and skip-sample
data are preserved using an MP4 edit list. The skip count must cover the entire packet on
the AAC sample clock. See the [numerical validation register](numerical-validation.md) for
the tested codec/container combinations.

For a constant-rate video stage created specifically for this operation, use
`FrameWriter::open_for_audio_copy(output)`. It requests encoding without B-frames so the
stage can retain explicit decode timestamps in containers such as Matroska. The regular
`FrameWriter::open` uses the ordinary encoding options. The remux still validates the
packet timestamps it reads. A timed FFV1 stage uses the exact variable-rate writer above.

### Mixing named PCM audio sources

Use `fluxen::io::validate_audio_mix_inputs(sources, destination)` to preflight two
through sixteen distinct source files for a Matroska (`.mkv`) mix. The mixer uses each file's
default-marked audio stream or its first audio stream. Every selected track must be native
mono S16LE PCM at the same sample rate. Pass the same ordered paths to
`mix_video_audio(encoded_video, sources, destination, window, cancellation)` after encoding
the video-only stage. The existing `AudioCopyWindow` supplies the primary source origin,
encoded video origin and final duration. The output origin and duration must lie on both
the whole-millisecond and whole-sample grids. The input origin must be sample-aligned.

The mixer places all tracks on that common clock and synthesizes silence for missing samples.
Each output sample is the sum of aligned input samples divided by the number of requested
tracks, rounded to nearest with ties away from zero. Silence stays in the denominator.
On a coarser native clock, an inferred contiguous sample position must project back to the
packet's actual timestamp. Gaps visible on the native clock become silence, and overlaps that
cannot be explained by clock rounding are rejected.
The mixer performs no sample-rate conversion, time stretching or channel conversion.

Mixing processes fixed sample blocks and retains at most one capped PCM packet per source.
It writes a temporary RIFF WAV and remuxes that audio without transcoding the encoded
video. The WAV's data size must fit the RIFF length fields. The mixer removes its own scratch
file on return. The caller owns the separate Matroska stage and publishes it after success.

### Still-image input

`fluxen::io::read_still_rgba8(path, cancellation)` reads one image frame into an owned packed
RGBA8 `FrameEnvelope`. It preserves the media decoder's presentation timestamp and color metadata
with straight alpha, and checks end of stream before returning. An empty source or one that
decodes to multiple frames is rejected. The optional `CancellationToken` is checked before opening
and between native calls. For eligible local PNGs, the linked FFmpeg demuxer and decoder can read
the image without a separate stream discovery pass. Other inputs and failed shortcut attempts use
the ordinary media decoder.

```rust
let image_frame = fluxen::io::read_still_rgba8("plate.png", None)?;
let image = image_frame.packed()?;
println!("{}x{}", image.width, image.height);
```

### Still-image output

`fluxen::io::Output::Image { path, format }` and `FrameWriter` provide one-frame PNG output
from a packed RGBA8 frame. `StillImageFormat::Png` requires a `.png` extension; the writer rejects a
second frame and `finish()` rejects a writer that received no frame. The linked FFmpeg PNG codec
encodes stills in process when available. PNG still and sequence outputs use lossless Up filtering
and a low compression level for throughput. If the linked library lacks the PNG encoder, the writer
uses the installed `ffmpeg` executable. The writer preserves the packed RGBA8 bytes and writes
full-range RGB with BT.2020 primaries and BT.2020-10 transfer for Rec.2020 input, or BT.709 primaries
and transfer for the other supported input color spaces. Use `Output::Sequence` for multiple
numbered PNG frames. Readers recognize the Rec.2020 RGB tag combination. Other RGB outputs
share BT.709 tags, so the reader cannot reconstruct a unique original transfer from those
tags and retains the sRGB interpretation.
The CLI applies staged publication and refuses to replace an existing still-image destination;
lower-level `FrameWriter` users own their destination-path policy.

### EXR edits and scientific calibration

Use `ImageDocument::read_with_limits` to check a flat EXR before allocating
channel sample arrays. Enable the `ffmpeg` feature for the media facade.

```rust
use fluxen::io::{ExrReadLimits, ImageDocument};

let limits = ExrReadLimits::new(8_388_608, 8).with_max_samples(32_000_000);
let image = ImageDocument::read_with_limits("frame.exr", limits)?;
```

The two required limits count pixels on the shared display canvas and
channels across all layers. Use `with_max_samples` to limit their product.
Use `with_max_dimensions(width, height)` to limit each display axis before
decoding any channel samples. The default imposes no additional axis limits.
Each Half or Float value counts once. Limits are inclusive. Exceeding one
returns `fluxen::io::Error::InvalidArgument`. Header parsing, compressed file
size and decoder scratch space fall outside these limits.

The reader accepts flat scanline or tiled layers whose full-resolution data
windows match the zero-origin display window. Ordinary `ImageDocument::read`
retains its existing behavior. See the [round-trip tests](../crates/fluxen/tests/exr_scalar_planes.rs).

Flat `ImageDocument` channels must remain finite at their declared precision. A finite f32
that overflows to infinity in binary16 is rejected for a Half channel. Use a Float channel
to preserve the value. `replace_plane` validates every destination before applying any edits.

Use `image.select_depth_meters("camera", "front.Z", 0.01)` to select an
explicit depth channel stored in centimeters. Layer and channel names are
case-sensitive. An empty layer name selects an unnamed layer. The channel
must be `Z` or a qualified name ending in `.Z`. The result is a tightly
packed little-endian `R32Float` plane in meters, with zero for a miss. Half
samples are converted at their stored precision. The output has no display
mapping and can be uploaded with `ImageKind::Depth` and `ChannelRole::Depth`.
Select admission limits for the complete flat document before decoding.

The U16 OME-TIFF adapter uses one calibration unit for all spatial axes. It writes that unit
for each spacing and position. Normalize mixed units before import. Differing explicit units
return `ScientificFormatError::Unsupported`. Older files with omitted position units retain
the shared spacing unit. The adapter uses the first plane for the origin.

## GPU-generated indirect dispatch

Advanced graph algorithms can dispatch from a three-`u32` workgroup-count record produced by an
earlier GPU pass. Declare the argument buffer with `BufferUsage::INDIRECT`; the graph validates
four-byte alignment, the complete 12-byte record range, resource dependencies, and write aliases.
When one storage buffer is both read and modified by an indirect or fixed-dispatch pass (for
example, atomic state), declare it in both `reads` and `writes` and bind that buffer exactly once
with `Access::ReadWrite`. An alias without that matching binding, or with additional bindings for
the same resource, is rejected. The indirect dispatch-argument buffer itself remains read-only to
that pass. The wgpu backend lowers indirect passes to native dispatch. Producers are responsible
for clamping generated counts to device limits and the capacity of the resources they address.

```rust
use fluxen::graph::{
    Access, BufferBinding, BufferDesc, BufferUsage, IndirectBufferComputePass,
    IndirectDispatch, RenderGraph, ShaderId,
};

let mut graph = RenderGraph::new();
let arguments = graph.import_buffer(BufferDesc::new(
    12,
    BufferUsage::STORAGE | BufferUsage::INDIRECT,
))?;
let output = graph.create_buffer(BufferDesc::storage(1024))?;
graph.add_indirect_buffer_compute_pass(IndirectBufferComputePass {
    label: "process active work items".into(),
    shader: ShaderId::new("app.process-active-items"),
    reads: vec![],
    writes: vec![output],
    bindings: vec![BufferBinding::storage(0, output, Access::Write)],
    dispatch: IndirectDispatch { buffer: arguments, offset: 0 },
    parameters: Vec::new(),
})?;
```

## Spatial graph effects

For four-point tracking, use `fluxen::algorithms::ProjectiveWarp::from_quads(current,
reference, [width, height])` and pass the result to `fluxen::graph::ProjectiveWarpNode`.
Each argument of type `[[f64; 2]; 4]` lists matching pins in clockwise order with Y increasing
downward. Keep the same starting pin in both arrays. Use integer pixel centers, subtracting
0.5 once from coordinates measured from pixel edges. The warp samples from the reference
at each current output position. It does not mask the area outside the pins.

The fit checks the full output raster, including positions beyond the pins. Use the checked
size for execution. Empty extents, coordinates or last pixel indices beyond magnitude 2²⁴,
nonfinite, reversed, concave or poorly conditioned quads, unsafe projections and inaccurate
fits return `MotionError::InvalidTransform`. See the [numerical limits](numerical-validation.md).
For an existing output-to-input matrix, use `ProjectiveWarp::new`.

For redundant tracks, pass 4 to 32 eligible `fluxen::algorithms::PlanarPair` values to
`PlanarFit::estimate(&pairs, threshold_px)`. Use unique `u64` IDs, finite pixel-center
coordinates of magnitude at most 2²⁴ and a positive finite threshold in pixels. Two
observations can share one endpoint. Repeating a complete correspondence under another
ID returns `PlanarFitError::InvalidPoint`, including when only the sign of zero differs.

Each usable four-pair subset defines a candidate. A point supports it when both forward
and inverse Euclidean distances are within the inclusive threshold. All four defining
points must support their candidate. The largest support wins. Different ID sets tied for
first return `PlanarFitError::Ambiguous`. Within one set the smallest worst inlier distance
wins, with defining IDs in lexicographic order breaking exact ties. There is no further
refit. The search evaluates up to 35,960 candidates. Cache the result for playback.

`fit.residuals()` returns every ID in ascending order, both f64 distances and its inlier flag.
An undefined projection has infinite error and cannot vote. Decide whether
`fit.inlier_count()` suffices for your application. To stabilize, call
`fit.warp(PlanarDirection::ReferenceToCurrent, [width, height])` on the reference grid.
For a corner pin use `CurrentToReference` on the current grid. Check each direction and
output size you need. A successful fit can still yield `MotionError::InvalidTransform`
if the stored f32 warp fails the four-pin precision or raster safety checks.

Spatial image effects attach to `RenderGraph` with a graph-local input texture and a typed
operation config. The graph derives input format and extent from that texture; blur, Sobel, sharpen,
translation, bilinear warp, and projective warp preserve the input extent. For example:

```rust
use fluxen::algorithms::{AffineWarp, GaussianBlur};
use fluxen::graph::{AffineWarpNode, BlurNode, RenderGraph, SobelNode};
use fluxen::prelude::{Extent, TextureDesc, TextureUsage};

let mut graph = RenderGraph::new();
let input = graph.import_texture(TextureDesc::rgba8_2d(
    1920,
    1080,
    TextureUsage::SAMPLED | TextureUsage::COPY_DST,
))?;
let blurred = graph.attach(BlurNode::new(input, GaussianBlur::new(3, 1.2)?))?;
let edges = graph.attach(SobelNode::new(blurred))?;
let warped = graph.attach(AffineWarpNode::new(edges, AffineWarp::identity()))?;
```

Affine warp preserves the input extent by default. Set an explicit extent when the warp should crop
or change the output canvas:

```rust
let cropped = graph.attach(
    AffineWarpNode::new(input, transform).with_output_extent(Extent::new_2d(1280, 720)),
)?;
```

The explicit output extent changes only the declared output descriptor, workgroups, and warp
parameters; it does not add an intermediate image or a graph pass. Host-buffer references such as
`fluxen::algorithms::warp_rgba8_affine_to_extent` and CPU geometry such as `crop_rgba8` and
`resize_rgba8` remain direct algorithm calls and do not submit GPU work.

## Scientific distance images

`fluxen::scientific::distance_transform` returns a `DistanceImage2d` containing the image
extent, validated `[x, y]` spacing, and row-major distance values. Read pixels through `values()`;
use `into_values()` to move the existing allocation into an API that accepts a `Vec<f64>`.
Spacing retains the caller's units, and distances are reported in those same units.
The exact anisotropic Euclidean transform uses a separable O(P) CPU algorithm and preserves
positive infinity when the mask has no background pixels. The calculation is a host algorithm;
there is no implicit graph upload or GPU submission.

This is a pre-1.0 migration from `Vec<f64>`: use `distance.values()` instead of iterating the
returned value directly. `distance_transform_with_config` returns the same typed image.

## GPU focus stacking

`fluxen::algorithms::FocusStack` adds a multiscale focus-stack pipeline to an existing
`RenderGraph`. It accepts two or more D2 RGBA8 textures with matching extents. The graph converts
them to float, builds Gaussian pyramids, computes Laplacian bands, derives local focus weights,
accumulates the weighted bands, and reconstructs an RGBA8 result. All image processing passes run
through the selected graph executor; inputs are not read back between pyramid stages. Use
`fluxen::algorithms::focus_stack_rgba8` as a deterministic CPU reference for validation.
The output alpha channel is preserved from the first input frame.

The input textures must already be aligned and describe a static scene. `FocusStack` remains the
low-level fusion primitive for callers that already own graph-local textures.

For owned RGBA8 frames that need registration, crop, fusion, and post-processing, attach one
`fluxen::graph::MultifocusNode`:

```rust
use fluxen::graph::{MultifocusNode, RenderGraph};

let mut graph = RenderGraph::new();
let output = graph.attach(
    MultifocusNode::new(images)
        .with_maximum_iterations(200)
        .with_automatic_crop(true)
        .with_sharpness(1.0)
        .with_contrast_enhancement(false),
)?;
let output_texture = output.texture;
let output_extent = output.extent;
```

The defaults match these settings: 200 maximum similarity-refinement rounds, automatic common crop
with a 1.5% inward inset, six focus levels, sharpen amount 1.0, and contrast enhancement disabled.
`MultifocusOutput` includes the output texture and extent, inherited color metadata, crop origin,
safe crop scale, CPU proxy/registration/crop `preparation_duration`, and one cumulative
output-to-input transform with confidence, overlap, and actual iteration count for each source
frame. This duration excludes graph lowering and GPU execution; measure those separately through
the graph/session execution boundary. Invalid sharpness is rejected before CPU registration begins.
Inputs must share an extent and color metadata and use RGBA8.
Registration compares RGB luminance; alpha does not participate in transform estimation. No input
color conversion is performed, and the returned `color` value is metadata for the caller to
associate with the output texture.

Attachment performs CPU similarity registration and crop calculation synchronously so the output
extent is known before graph compilation. It then declares the affine warps, GPU focus fusion,
sharpening, and optional percentile auto-levels. With `new`, source buffers are moved into graph
uploads when no external input textures are supplied. With borrowed images and no external textures,
their bytes are copied into graph-owned uploads. Supplying external input textures avoids those
static uploads.
Attachment does not submit GPU work; graph compilation and execution remain with `RenderGraph` and
its executor. The registration estimator is deterministic and bounded, but is not equivalent to an
ITK optimizer and does not correct parallax or moving subjects. The crop-aware warp maps output
coordinates to each source; `warp_rgba8_affine_to_extent` and `focus_stack_rgba8` remain independent
CPU references. The `examples/multifocus/` fixture exercises the complete 15-frame operation.

Hosts that already own graph input textures can call `with_input_textures` with one ordered texture
ID per CPU image. The CPU image bytes still drive registration and crop preparation; each supplied
texture must contain the corresponding RGBA8 image, have the same extent, be a unique sampled
single-layer resource, and be bound by the host during execution. When set, these graph textures
are reused for warping/fusion and the node adds no static input uploads. This is the path used by
`mforge` so `GraphSession` submits each still image once. The current registration implementation
still needs host pixels before attachment, so a texture produced only by an upstream GPU node cannot
be a Multifocus source without a future explicit CPU/registration boundary. Multifocus output can
compose normally with downstream graph nodes.

`MultifocusNode::from_borrowed_images` accepts `Vec<&ImageBuffer>` when the host needs to retain
decoded pixels or avoid constructing another full-resolution owned set. The borrows need to remain
valid only for the synchronous `RenderGraph::attach` call. Pair it with `with_input_textures` to
avoid both owning another CPU image set and adding duplicate static uploads. If external textures
are omitted, attachment copies borrowed pixels into graph-owned uploads before the borrows end.

## GPU object marker autosplit

The backend-neutral `fluxen::algorithms::ObjectMarkerOutOfCoreCclPlan` labels a caller-supplied
binary mask through ordered page source and transactional label sink traits. It resolves all
cross-page 4- or 8-neighbor equivalences before emitting canonical minimum-global-row-major IDs;
source visitation may be row-major or reverse, while output is row-major. The caller supplies a
scratch directory and separate persistent-payload and page-working-set budgets. Output is committed
only after the scratch files are removed; after `begin` succeeds, errors and cancellation abort
the sink transaction. The current operation covers page-supplied mask CCL only. It does not page the threshold/distance input,
compute global marker fallback statistics, integrate watershed paging, or bound filesystem metadata,
OS page cache, allocator slack, or a sink that retains page payloads.

`fluxen::algorithms::ObjectMarkerOutOfCoreFallbackPlan` reduces canonical labels, finite
distance samples, and binary explicit-peak flags through an ordered page source, then transactionally
emits a binary marker mask. It reserves `17P` logical scratch bytes for retained labels, peak flags,
and three words per possible canonical ID; working memory is separately bounded at `25Q` payload
bytes for the configured maximum page size, including bounded per-page ID aggregation and lookup.
Global statistics file access occurs once per distinct canonical ID on each page rather than once
per foreground pixel. Negative finite distances clamp to zero, equal maxima choose the earliest global
row-major pixel, and every explicit peak in a seeded component is preserved. A nonzero upstream CCL
status returns a typed suppression error before source reads or sink begin. This remains a
standalone host stage; the full GraphSession OOC operation composes it with preprocessing,
watershed, and output streaming below rather than exposing it as a separate execution facade.

`fluxen::algorithms::ObjectMarkerOutOfCoreCclFallbackPlan` composes page-supplied mask CCL and
fallback-marker generation in one execution. Its source provides normalized binary mask bytes,
finite distance samples, and normalized binary explicit-peak bytes exactly once per page. It emits
canonical labels and marker pages row-major through one transactional sink; neither output plane is
published until the shared `commit` succeeds. The plan checks the peak simultaneous logical scratch
payload and internal page-working payload before reading the source or beginning the sink. For a
33×17 image with 16×16 pages, these are 11,781 and 6,400 bytes respectively. Scratch payload is
file-backed and does not bound filesystem metadata, physical disk reservation, OS cache, allocator
slack, or memory retained by caller implementations. This remains a host CCL-plus-fallback
primitive; the full Object Marker pipeline is available through the `GraphSession` OOC route below.

`fluxen::algorithms::ObjectMarkerOutOfCoreDistancePlan` computes the exact separable Euclidean
distance transform from normalized binary mask pages. It retains the foreground plane (matching
the Object Marker distance texture's alpha) and emits final row-major distance/foreground pages
after a global horizontal and vertical transform. The plan reserves `9P` logical scratch bytes and
accounts for a peak line/page payload of `max(9Q, 5W, 8HC + 16H + 4C)` bytes, where `P=WH`, `Q`
is maximum page pixels, and `C=min(page_width,W)`. The vertical working block grows with image
height and page width; this is not a fixed-size RAM guarantee. The executor consumes each input mask
page once, supports row-major or reverse input order, and validates exact `0|1` mask values. Its
transaction covers distance pages only. The full GraphSession OOC operation composes it with raw
RGBA thresholding, CCL, watershed, and contours through the private preprocessing pipeline below.
It uses wider host envelope arithmetic and returns
mathematical Euclidean distances; parity with the existing GPU shader is established only for tested
ordinary extents because that shader currently has narrower signed/floating-point intermediates.

`fluxen::algorithms::ObjectMarkerOutOfCoreMaskPlan` consumes tightly packed RGBA pages in one
of the four Object Marker pixel formats, applies the current red or luminance threshold semantics,
then runs clamped binary opening with rectangular or elliptical neighborhoods. It reads each source
page once, accepts row-major or reverse input order, and emits normalized `0|1` mask pages in
row-major order through a transaction. Its logical scratch payload is `2P` bytes and its accounted
page working set is `max(Q*(S+1), B+Q+4*(Bx+1))` bytes (`Q`: maximum core pixels, `S`: input bytes
per pixel, `B`: clipped halo pixels, `Bx`: clipped halo width). Row prefix sums reduce rectangle and
ellipse neighborhood work to O(P*radius). Float RGB values outside `[0,1]` are clamped; non-finite RGB values are
rejected, and alpha is ignored. RGBA8 luminance reproduces the shader's f32 operation order before
quantizing to a byte; an integer weighted-sum shortcut differs at some RGB rounding ties. The quotas
do not include caller-owned memory, filesystem metadata,
OS cache, allocator slack, or physical disk guarantees. This remains a standalone preprocessing
algorithm; the full GraphSession OOC operation composes it with the following stages.

`fluxen::algorithms::ObjectMarkerOutOfCorePeaksPlan` consumes page-supplied f32 distances and
normalized foreground flags, reproduces the Object Marker Gaussian blur (`radius=4`, `sigma=1.0`),
and emits the rounded-ellipse local-peak mask for a configured radius in `1..=250`. It accepts
positive-infinity distances produced by an all-foreground image; NaN, negative infinity, negative
distances, and nonbinary foreground are rejected. All tied local maxima survive, and the original
foreground flag gates the result. Source pages can be row-major or reverse; output is row-major and
transactional. A sink may opt into Gaussian-smoothed distance pages with
`wants_smoothed_distance()` and consume them through `write_smoothed_distance_page()` in the same
transaction. Peak-only sinks keep the default opt-out, avoiding extra scratch reads and callbacks.
The full Object Marker OOC pipeline uses this output for component fallback seed selection, which
matches the resident node's use of the smoothed distance map.

The plan reserves `9P` logical scratch bytes through sequential spool lifetimes. Its resident
working budget includes `5Q + 4*page_width` bytes for input pages, up to `48W` bytes plus kernel
weights for Gaussian row processing, and up to `26W + 4*(2*250+1)` bytes for peak reduction
(`P=WH`, `Q` is maximum core-page pixels, `W` is image width). Thus host working memory still grows
with image width; this is a checked logical quota, not a fixed-RAM guarantee. The peak reducer uses
a monotone sliding maximum per ellipse row, O(P*r) work rather than O(P*r²). This standalone
algorithm is composed by the full GraphSession OOC pipeline below; it does not by itself establish
GPU bitwise parity or end-to-end performance.

`fluxen::graph::ObjectMarkerNode` packages the existing graph-native binary-mask autosplit
stages behind `RenderGraph::attach`:

```rust
use fluxen::graph::{ObjectMarkerNode, RenderGraph};

let mut graph = RenderGraph::new();
let result = graph.attach(ObjectMarkerNode::new(foreground_mask))?;
let config = result.config;
let labels_and_status = result.labels_and_status;
let optional_contours = result.contours;
```

`ObjectMarkerOutput::config` preserves the exact settings attached to the graph node so that
session-owned execution modes can reuse the same semantics. Pre-0.1 migration: code constructing
`ObjectMarkerOutput` with a struct literal must provide the `config` field; ordinary callers should
obtain the value from `RenderGraph::attach(ObjectMarkerNode::...)`.

The input is a 2D texture in any declared RGBA `PixelFormat`: RGBA8, unsigned RGBA16, RGBA16Float,
or RGBA32Float. RGBA8 keeps the established path and exact threshold behavior. Unsigned RGBA16
channels are normalized by 65535; floating-point channels are interpreted as encoded normalized
values and clamped to `[0, 1]`. The byte-scale threshold remains in `0..=255`. Defaults are
threshold 128 on encoded luminance, elliptical opening with radius 1, peak radius 2, an initial
component chunk of 32 iterations, a watershed chunk of 256 iterations, and label-separated contour
edge output enabled. `ObjectMarkerConfig` can select the red channel instead of luminance and a rectangular
opening instead of an ellipse, alongside the existing threshold, radius, iteration, contour, and
component-solver settings. The default `ObjectMarkerComponentSolver::PointerJumping` propagates
neighbor minima with parent-pointer jumps and continues foreground and marker labeling through
runtime status checks in `GraphSession`; the configured component iteration count is the initial
chunk size, not a total convergence cap. Its converged labels match canonical row-major components,
although intermediate labels differ from the `Synchronous` solver. Callers may select
`Synchronous` explicitly when they need that recurrence. Matched release measurements show lower
median and p95 on 640x360 sparse, grid, dense, and checkerboard fixtures and on 1920x1080 sparse/grid
fixtures, with exact labels and contour rings. Small 129x97 adversarial profiles had occasional
absolute p95 regressions, so these device-specific results do not promise universal latency.
`ResidentTiled` remains a supported opt-in solver for 8-connected CCL. It uses fixed 16×16 tiles,
cross-tile equivalence merging, and full-frame `O(P)` graph buffers; its per-stage graph-buffer
payload is `16P + 4T + 8M + 20` bytes (`P` pixels, `T` tiles, `M` maximum cross-tile adjacencies).
Its known complete-plan payload is higher than `Synchronous`, so select it explicitly when its
measured workload benefits justify the additional resident resources. No automatic fallback occurs.
In all modes, nonzero output status means the component budget was exhausted and labels must not be
consumed as complete. Invalid radius/budget values, tiled resource-capacity overflow, and executor
device-limit violations are reported through typed errors before graph mutation or resource
allocation where the corresponding limits are knowable. These descriptor estimates are logical
payload, not a physical VRAM cap. Contour index arithmetic overflow is also rejected before graph
mutation.

The execution envelope is route-specific. The ordinary whole-frame graph accepts the four RGBA
formats above, subject to the selected adapter's texture, storage-buffer, workgroup, and allocation
limits; it keeps extent-sized resources and provides no device-independent maximum extent. Contour
index arithmetic supports at most `0x3fff_ffff` pixels, but this arithmetic ceiling is not an
executable-capacity promise. Adapter capability preflight rejects unsupported plans with a typed
backend error before resource allocation or dispatch. On the tested Metal adapter, a 3840x2160
whole-frame contour pass requests 129,600 workgroups where the axis limit is 65,535. Use a paged or
full OOC `GraphSession` route for large images when its own quotas and page constraints admit the
input. Paged mode still retains O(P) upstream/readback/label payloads. OOC category quotas bound
accounted logical payload, not physical RSS, VRAM, allocator overhead, filesystem reservation, OS
page cache, or opaque driver staging. Unsupported formats, extents, dispatches, and resource plans
fail preflight; they are not silently resized or guaranteed to fall back unless the selected session
route explicitly documents that fallback.

Pre-1.0 migration: replace the validation-only `TiledCandidate` variant with the supported
`ObjectMarkerComponentSolver::ResidentTiled`; remove the `internal-candidate-tests` feature
requirement for tiled CCL. The component solver default changed from `Synchronous` to
`PointerJumping` on 2026-11-02. Existing struct literals that omit `component_solver` now build the
pointer-jump graph; set `component_solver: ObjectMarkerComponentSolver::Synchronous` to retain the
former schedule. Converged output labels remain canonical and exact. `ResidentTiled` remains an
explicit opt-in because its resource and connectivity contracts differ.
Contour successor scratch now uses direct-index full-width SoA fields; the legacy packed 30-bit
successor ceiling is removed. The compact two-word edge record stores active `(cycle_id, rank)` with
the full `u32` rank domain, inactive `(u32::MAX, 0)`, and errors under the reserved cycle ID
`u32::MAX - 2`. The sentinel-safe edge-slot and signed-area domain supports at most 1,073,741,823
pixels (four edge slots per pixel); larger extents return
`ObjectThresholdError::ContourIndexLimit` before graph mutation. The selected executor must also
support every declared storage buffer and dispatch. Pre-1.0 migration: callers that inspect the raw
`GpuObjectContourEdges.buffer` must stop using rank bit 31 as the active flag and recognize the
documented cycle-ID sentinels. `GpuObjectContourEdges::decode` and decoded ring values are unchanged.
The wgpu executor preflights all plan texture
and graph-buffer descriptors before allocating graph resources: texture dimension/mip/layer shape,
adapter texture-format usages, texture extents, storage-buffer usage/size, dispatch dimensions, and
per-pass storage-buffer binding counts. It returns typed errors such as `TextureTooLarge`,
`StorageBufferTooLarge`, `StorageBindingsTooLarge`, and `WorkgroupsTooLarge`. This rejects known
device-limit violations before partial graph allocation, but it is not an aggregate memory budget
and cannot guarantee valid native allocations will succeed. The legacy
`fluxen::wgpu::WgpuBackend::preflight_plan_capabilities(&RenderPlan)` exposes the same adapter
dispatch and resource check without graph-resource allocation or submission, for runtimes that
must establish device feasibility before beginning input or scratch I/O. The legacy
full-frame contour path does not page its global working set
or enforce an aggregate memory budget. Pre-0.1 migration: `MAX_GPU_OBJECT_CONTOUR_EDGE_PIXELS` and the
`ContourExtentTooLarge` error variants were removed. Callers should build the graph from the image
extent and handle the selected executor's resource-limit error when submitting it; the executor,
not a Fluxen-wide pixel constant, now decides whether its device can run the plan.

`GraphSession::new_object_marker_paged(graph, input, output, options)` opts an Object Marker node
into one capacity-one upstream CCL → paged watershed → optional contour operation. It polls
asynchronously through the existing `submit_outputs` / `poll_outputs_completed` surface and
publishes only the final `labels_and_status` result and, when enabled on the node, `contours` after
every phase succeeds. Call
`cancel_object_marker_paged` to cancel; the session retires active work before returning a typed
cancellation error and can then accept another frame. `object_marker_paged_progress()` exposes
upstream, watershed, page-in-flight, contour, and ready phases for progress reporting and controlled
cancellation. The options preflight the complete node plan and the conservative peak sum of
simultaneously live upstream plus page/contour child-plan payloads (the complete node plan bounds
the contour child estimate), along with readback-staging and host payload limits, before the first
backend is created. This GPU figure is a logical known-payload
reservation, not a physical VRAM cap; allocator slack and opaque driver allocations remain outside
it. The
host admission floor is `96P + 4096` bytes (`P = width × height`), followed by selected-output
accounting; this is a logical estimate, not a full process-memory cap. The limits do not cap
physical VRAM/RSS, allocator slack, driver-private staging, or opaque backend residency.
`ObjectMarkerPagedOptions` requires an existing `scratch_directory` and a
`maximum_scratch_payload_bytes` quota of at least `8P` for its two little-endian `u32` watershed
generation files. The files are removed after completion, failure, cancellation, or drop. This is a
logical file-length quota; it does not reserve physical disk blocks or bound OS page cache. The
iterative generations are scratch-backed and page working buffers are fixed-size, but upstream
readbacks, initial/final labels, and contour inputs remain O(P), so this mode is not fully out of
core. Pre-0.1 migration: add the scratch directory and quota fields when constructing
`ObjectMarkerPagedOptions`; `Copy` is no longer implemented because the options own a path. The
graph-local resource IDs remain tied to the graph passed to
the constructor. Ordinary `GraphSession` constructors continue to execute the default whole-frame
graph unchanged. `known_payload_estimate()` returns typed `UnsupportedCapability::PagedObjectMarker`
for this mode until it can account for every phase-owned session and host buffer; the idle-pool
query includes the outer and current child session pools. The returned batch's `ExecutionReport`
describes the terminal contour/labels readback session only, not aggregate upstream and page work.
The paged contour suffix reads converged labels directly through
`add_object_label_contour_edges_from_labels_to_graph`; it does not retain or re-upload the full
foreground RGBA readback for contour extraction. This removes one full-frame host copy and texture
upload from that phase. Upstream readbacks and final labels remain O(P), and contour edge buffers
remain extent-sized, so this is a bounded payload reduction rather than full out-of-core execution.

`GraphSession::new_object_marker_out_of_core(graph, input, output, descriptor, source, sink,
options)` runs the complete Object Marker operation from tightly packed RGBA source pages to one
transactional final label-page and optional contour-ring sink. It uses `output.config` exactly,
accepts the same four RGBA formats as the graph API, retains preprocessing and watershed state in
session-owned scratch, and writes labels in row-major order regardless of source page order. The
`fluxen::graph::ObjectMarkerOutOfCorePageSource` fills tightly packed pages in the declared
`Rgba8`, `Rgba16`, `Rgba16Float`, or `Rgba32Float` representation; page buffers have no row padding.
The `fluxen::graph::ObjectMarkerOutOfCoreResultSink` receives final `u32` label pages and
owned contour rings inside one transaction. The caller can call
`poll_object_marker_out_of_core()` for coalesced progress and the terminal result,
or `cancel_object_marker_out_of_core()` for cooperative cancellation.

The worker owns one job. `pending_len()` stays at one until a poll delivers
`Complete` or the terminal error, including cancellation. It then returns zero
and subsequent worker polls return `Ok(None)`. A real channel disconnect before
delivery produces `WorkerDisconnected` once. Callers that previously waited for
a second error should stop at the first terminal result. Start a new session
for another job. The retired worker cannot submit texture frames.

Source and sink calls must return in bounded time and honor the provided
cancellation token. Dropping the session cancels and joins its worker.
Sink `begin` starts one unpublished transaction, every failure after a successful
begin invokes `abort` once, and only a successful `commit` publishes results. A worker panic is
reported as a typed error when panic unwinding is enabled; abort callbacks must not unwind.
Paged watershed failures are preserved as `ObjectMarkerOutOfCoreSessionError::Watershed` with
their typed `fluxen::algorithms::ObjectWatershedPagedSessionError` source, including scratch,
readback, runtime-status, and convergence-exhaustion failures.
Progress is a coalesced snapshot, not an event history. Preprocessing phases advance at stage
boundaries because those CPU plans do not expose per-page completion callbacks; watershed counts
advance after each completed GPU page readback, and output counts advance after each sink label-page
write. During watershed, `total_pages` is a checked upper bound until convergence, then becomes the
actual completed-page count.

`ObjectMarkerOutOfCoreOptions::page_width` and `page_height` tune source, preprocessing, CCL, and
final label pages independently of `watershed_page_shape`. The caller supplies both page
dimensions. Larger source pages can increase the host and contour scratch estimates. Compare
the estimates for your frame size and budget before changing them. The
[full out-of-core session comparison](../benchmarks/README.md#full-out-of-core-session-comparison)
documents the paired measurements and the workloads and devices they cover.

`preflight_object_marker_out_of_core` computes checked quotas before worker creation. The worker
then probes the adapter against the page graph before reading source pages, creating scratch, or
beginning the sink transaction. `maximum_scratch_payload_bytes` caps aggregate scratch-file payload
across overlapping stages; `maximum_host_payload_bytes` caps the known host working set for a phase;
`maximum_gpu_payload_bytes` caps the possible watershed route's declared GPU resources;
`maximum_transfer_staging_bytes` covers its upload and readback; `maximum_contour_scratch_bytes` covers contour edge
records and stitch traversal state; and `maximum_contour_result_bytes` caps cumulative ring output.
`maximum_total_known_payload_bytes` caps the checked sum of those six category maxima; the returned
`ObjectMarkerOutOfCorePayloadEstimate::total_known_payload_bytes` reports that same value. Because
category maxima are independently conservative and can describe overlapping buffers, this sum is
a conservative logical admission bound and may double-count some live bytes. The returned estimate
is an upper bound across paging and any resident Jacobi route that can be selected after mask
preparation; when the resident estimate does not fit the caller's limits, the worker keeps the
paged route. A resident candidate rejected by adapter capability checks or shared-budget admission
falls back before resident dispatch. The estimate does not cap RSS,
VRAM, OS page cache, or opaque driver staging. Direct struct-literal construction of
`ObjectMarkerOutOfCoreOptions` must initialize the `watershed_page_shape`,
`shared_resource_budget`, and `scratch_io_counts` fields; set them to `None` for automatic page
sizing, independent-session admission, and uninstrumented scratch transfers. To coordinate
admission across OOC sessions, construct one
`fluxen::graph::ObjectMarkerOutOfCoreResourceBudget` and pass clones through this option. Each
session reserves the paged estimate before worker startup. If preparation selects resident Jacobi,
the worker reserves the additional route delta before GPU dispatch; if that reservation is denied,
it continues with paging. Reservations are released when the worker exits, including cancellation
and failure.
The handle coordinates only sessions given clones of that same value: it does not account for
ordinary `GraphSession`s, independently created budgets, other processes, allocator/RSS/VRAM usage,
or opaque driver allocations. The category-sum limit can conservatively double-count overlapping
payloads. Callers that want only the per-category quotas can set
`maximum_total_known_payload_bytes` to `u64::MAX`.
`ObjectMarkerOutOfCoreOptions::watershed_page_shape` can tune the iterative GPU stage separately
from source/preprocessing/output pages. `None` selects a frame-sized page capped at 2048 per axis;
an explicit `ObjectMarkerWatershedPageShape::new(width, height)` accepts dimensions in `16..=2048`
and is clipped to the input extent (pages retain a 16-pixel minimum for smaller frames). The
preflight estimate is calculated for the selected shape, and the worker uses the same shape. Larger
pages may reduce page submissions while increasing GPU and transfer payload; benchmark the target
device and workload before selecting them. When the resolved watershed page covers the full image,
the Jacobi generation pair stays in host memory to avoid per-generation scratch-file transfers. Its
8 bytes per pixel are included in the host-payload estimate and removed from the scratch estimate.
Multi-page execution keeps the generation pair file-backed.
For diagnostics, set `scratch_io_counts` to `Some(fluxen::algorithms::ScratchIoByteCounts::default())`.
After completion, its `read_bytes()` and `written_bytes()` report successful logical transfers
through scratch handles, including algorithm files, intermediate planes, and watershed generations.
This opt-in adds atomic operations and does not measure physical device traffic, file sizing,
metadata, flush amplification, or filesystem cache activity. The counters saturate at `u64::MAX`;
`overflowed()` reports when either total ceased to be exact, so saturated values must not be used as
exact traffic measurements.
Host accounting includes preprocessing page buffers, pagewise initialization and its row buffer,
watershed halo/dispatch/readback buffers, contour page records, and a conservative capacity bound
for one active ring, including up to twice the maximum edge count in its vertex vector. `finish_with`
transfers each completed ring immediately, so memory retained by the sink after transfer is excluded
from the host quota; cumulative ring bytes remain enforced independently by the contour-result quota.
Contour scratch counts the byte-per-entry visited and page-coverage vectors plus logical lookup
entries; `HashMap` bucket/control storage, allocator metadata, and capacity slack remain excluded.
These
are logical payload caps and exclude allocator slack beyond the stated vector-capacity allowance,
native driver allocations, physical disk reservation, and OS page cache. Source and sink
implementations must return in bounded time and observe cancellation; drop cancels and joins the
worker. Sink begin must be atomic on failure, every post-begin failure aborts once, and abort itself
must not unwind. Worker panics are reported when panic unwinding is enabled; panic-abort builds do
not provide that recovery. Out-of-core mode is one-shot and ordinary executor submit/readback
operations return a typed unsupported-session error. Pre-0.1 migration: this is a new API with no
migration path from the paged session, whose upstream stages retain O(P) state. The
`GraphSession::set_idle_pool_budget_bytes` method now returns `Result`; standard sessions should
propagate or handle it, while out-of-core mode returns a typed unsupported-capability error.

`GraphSession::adapter_identity()` returns the backend API and device name reported by the
session's selected runtime adapter as `fluxen::graph::GraphAdapterIdentity`. It queries the
adapter already owned by the session. Out-of-core sessions without a local executor return
`None`. Use the returned names for diagnostics.

For a standard non-temporal image graph whose displayed output changes during an interactive
session, use `GraphSession::new_with_selectable_outputs(graph, input, outputs, capacity)` and call
`select_outputs` after `pending_len()` reaches zero. Selection is transactional: a foreign resource,
unsupported output, or invalid plan leaves the active plan and bindings unchanged. Attempting to
switch while work is pending returns `ProcessingSessionError::SessionBusy { pending }`; the caller
must poll the existing output batch before retrying. Each selection derives a dependency-pruned
plan from the retained graph source while preserving its logical resource IDs and the existing
executor. This opt-in constructor supports 2D texture outputs only; `new_outputs` remains the
ordinary fixed-output path. The retained source plan has its dynamic input upload payload removed,
so it does not duplicate frame pixels. The session owns the frame-sized upload allocation through
its active plan or bounded reusable input pool. Other static upload payloads remain in the source
and active plans, and compiling a selected variant creates temporary copies of those payloads.
The selectable-output constructor is intended for interactive output changes, not as a
lower-memory replacement for `new_outputs`.

Use `GraphSession::new_for_preview` with named inputs and a `GraphPreviewRequest` to bind one
graph-owned texture for a host viewer. The request names the selected branch's original image
extent and declares Full, Half, or regional geometry. Half requires a graph-produced texture
with rounded-up half dimensions. Regional requests supply both the desired original-coordinate
ROI and the original-coordinate rectangle represented by the selected texture. The session
checks that the latter contains the former and reads back the corresponding texture-local ROI.
The output is named `preview`, and the batch preserves the primary input's frame metadata.
Build resizing and cropping operations explicitly in the graph before creating the session.
An interactive host can store successful readbacks in `fluxen::graph::GraphPreviewCache`.
Include the selected dependency revision, input identity, frame time, and preview geometry in
the exact key. The cache owns its results and evicts least recent entries under the host's
configured entry limit and logical byte charges. File identity, cancellation, and display remain
the host's responsibility.

`ObjectMarkerOutput::watershed_inputs` remains available for advanced callers that want to select
the graph-local foreground and CCL resources directly. That lower-level route still requires
caller-orchestrated sessions and is not the recommended application path for paged watershed.
Advanced shader-graph users can declare a single immutable halo-page update with
`fluxen::algorithms::add_object_watershed_jacobi_page_to_graph`; it declares one pass only and
does not schedule generations or detect convergence.

For the full-width contour-page route, create the node with
`ObjectMarkerNode::for_contour_stream(input, config)`. It forces `include_contours = false` so the
legacy full-frame contour buffers are not declared. `PointerJumping` is supported: both component
solvers run in ordered, status-gated runtime regions before fallback and watershed, so the
final output status remains the watershed status. The caller can stream `labels_and_status` through
`GraphSession::new_buffer_output_stream`, separate
the appended native-endian status word from the row-aligned labels, and accept contour rings only
after status zero, complete range coverage, the `Complete` event, and successful
`ContourEdgeStitcher::finish`. This bounds host label payloads and per-page contour GPU working
memory; the input, distance, CCL, watershed, and stitcher state remain image-sized and subject to
device and caller budget limits.

An experimental GPU Jacobi page session is available only when compiling with the hidden
`internal-candidate-tests` feature as
`fluxen::algorithms::ObjectWatershedPagedSession`. It accepts an already initialized watershed
label image and upstream component/marker status words, and requires an explicit host-payload cap
and generation limit. Each GPU page reads immutable current labels and writes a separate next
generation; output is returned only after full page coverage and convergence. This is bounded GPU
page residency, not out-of-core processing: two full label generations remain in host memory, and
boundary marking temporarily allocates a third full-frame result. Every page is uploaded/read back
each generation, and the API is not yet integrated into `ObjectMarkerNode`. The feature is a
validation surface and is not a supported production route. Device staging, allocator overhead, and
driver residency are excluded from its host-payload estimate. The validation API also offers
`new_from_upstream_readbacks`, which accepts RGBA8 foreground bytes and both `P + 1` CCL buffers
including their status trailers, validates the lengths/statuses, and reproduces the watershed init
shader's background, foreground, and marker-label encoding. This constructor does not execute or
read back the upstream graph; callers still orchestrate those graph phases themselves, and the
upstream readback allocations are outside the page session's host-payload budget.

For contour extraction whose per-frame pointer-jump scratch exceeds a storage binding, use the
bounded page API under `fluxen::algorithms`: `ObjectContourLabelPages` lazily packs little-endian
`u32` labels into RGBA8 tiles with a one-pixel halo; attach each tile with
`add_object_contour_edge_page_to_graph`; execute and read back pages through a reusable
`GraphSession`; decode records with `GpuObjectContourEdgePage::decode`; then submit every aligned
page to `ContourEdgeStitcher` with explicit scratch and result payload budgets. Scratch accounts for
retained edge records, logical coordinate-lookup entries, and byte-per-entry `Vec<bool>` page
coverage and traversal flags; result budget accounts cumulatively for returned ring headers and
vertices. HashMap bucket/control allocation, allocator metadata, and capacity slack are excluded
from the logical scratch estimate. Each page readback
uses one four-direction edge mask and one label word per core pixel, then expands active bits into
coordinate-based edge records on the host. The page builder
checks the caller's estimated per-page GPU residency budget, including the input texture, a
possible upload staging allocation with 256-byte row alignment, edge buffer, and readback staging.
Backend allocator metadata and pool fragmentation are excluded from this estimate. Stitching
preserves canonical order, diagonal-saddle separation, labels, winding,
and exact `i128` twice-area. No rings are returned until the complete page grid is present and valid.
This lowers contour working memory to one page but still requires the label array on the host, and
does not remove the existing full-frame CCL/watershed label-buffer or device texture limits. The
legacy single-buffer contour API remains available for callers whose full-frame graph fits.

When a graph already produces its finalized labels in a storage buffer, use
`GraphSession::new_buffer_output_stream` to read contiguous, aligned ranges after graph completion.
Each `BufferOutputPage` owns its bytes and its drop lease; move the bytes into the
backend-neutral `ObjectContourLabelBandAssembler::push_range` to release the session slot and
incrementally assemble full-width contour bands with a one-row seam halo. The assembler interprets
streamed GPU-buffer words in native endian, matching `BufferReadback::into_u32s`, and packs emitted
page texels as little-endian `u32`. It requires strictly contiguous, row-aligned ranges, rejects a
chunk larger than its configured input-page size, emits one band at a time, and requires `finish()`
before it emits the final zero-bottom-halo band. Its checked logical payload budget is
`input_page_bytes + 4 * width * (core_rows + 1) + 4 * (width + 2) * (core_rows + 2)`. This includes
one input chunk, retained core rows plus a seam row, and one padded output band; allocator overhead,
pages retained by the caller, stitcher state, and GPU allocations are excluded. Full-width bands
still scale with image width and do not provide horizontal tiling or remove the upstream full-frame
CCL/watershed resource limits. The streaming session's `cancel_buffer_output_stream` marks all
pending frames; each emits a typed `Cancelled` terminal after its current submission/readback is
retired. Unread terminal events continue to consume session capacity until polled.

Component labeling (foreground and marker masks) and watershed propagation have independent
iteration settings, with the component budget defaulting to 32 and the watershed budget defaulting
to 256; each is validated in `1..=4096`. For either component
solver, the component setting controls the initial chunk and `GraphSession` continues bounded chunks
until labels stabilize. Both have a checked conservative maximum of `P` rounds for an image of `P`
pixels. Since each round visits the image, conservative worst-case total work remains `O(P^2)`;
graph size stays bounded as image size grows. Pointer jumping's direct-neighbor term proves this
`P`-round convergence bound; parent-pointer jumps may improve particular masks but do not establish a
logarithmic worst-case work guarantee. For watershed, the configured setting controls the initial
chunk; `GraphSession`
checks GPU status and repeats bounded chunks until propagation is stable. The extent-derived watershed
bound is `width * height`. Direct low-level fixed-budget component and `add_object_watershed_to_graph`
calls retain finite-budget behavior; `add_object_components_until_converged_to_graph` and
`add_object_components_pointer_jump_until_converged_to_graph` provide runtime convergence for their
respective component recurrences. The former
`iteration_budget` field was replaced; migrate it to both new fields to preserve the previous
behavior, or tune them independently when the output status confirms convergence.

To try pointer jumping in the full example, run it with
`MOTIONFORGE_OBJECT_MARKER_COMPONENT_SOLVER=pointer-jump`. Its configured iteration count sets the
first chunk (the default is 64); override that with `MOTIONFORGE_OBJECT_MARKER_COMPONENT_ITERATIONS`.
Runtime status continuation owns the total convergence budget. This mode remains an opt-in
performance candidate and has no logarithmic worst-case work guarantee.

The exact GPU distance transform always uses separable O(P) passes. Row and column batches reuse
one scratch buffer sized to fit the portable 128 MiB storage binding limit. The graph remains GPU
resident; explicit texture readback is still subject to the backend's maximum readback-buffer size.
Contour output is bounded by checked indexing and the selected backend's resource limits. Input
threshold conversion is also available as `fluxen::algorithms::add_object_input_mask_to_graph`
for callers composing lower-level stages.
It returns RGBA8 inputs unchanged and emits an opaque RGBA8 mask for the other declared formats.

This node accepts a graph-local mask so callers can reuse graph resources and avoid an implicit
upload. The convenience is in declaring the established stage sequence as one typed `GraphNode`;
composition, execution, and readback still use `RenderGraph` and `GraphSession`. Existing callers of
individual `fluxen::algorithms` builders need no migration and can keep composing custom stages.

`labels_and_status` is a GPU buffer containing one `u32` per pixel and a trailing watershed status
word. The component-labeling status is consumed by later GPU stages; the final watershed status
must still be inspected by the caller after explicit `GraphSession` readback. Optional contour output
is only a graph buffer descriptor. Decoded host rings do not exist at attachment time: include both
the contour buffer range and labels/status buffer in explicit outputs, then call
`GpuObjectContourEdges::decode` after readback. Intermediate masks, distances, peaks, and labels stay
GPU-resident, with no implicit submission or readback. This is the deterministic synchronous
wavefront implementation, not OpenCV watershed parity; callers must treat a nonzero status as an
incomplete or failed segmentation. Low-level functions remain available under `fluxen::algorithms`.

## GPU translation panorama

Pass captures in any order and attach `PanoramaNode` to the existing graph:

```rust
let panorama = graph.attach(
    PanoramaNode::new(images)
        .canvas(PanoramaCanvas::new(Extent::new_2d(896, 896), (0, 0))?)
        .feather_width(48),
)?;
```

The node registers image pairs, validates their overlap with luminance and local high-pass
correlation, solves source poses using full-resolution content scores, and checks redundant matches.
A contradictory edge weaker than the solved path is discarded; an equally strong or stronger
contradiction returns a typed status. The node then accumulates weighted RGBA and geometric feather
weights through storage-buffer passes followed by one normalization pass. Every image contributes
alpha as well as color. All work is declared in one `RenderGraph`; attach performs no submission,
pixel readback, or host-side image processing. Source images are uploaded once by the caller and the
plan executes in one submission.

`PanoramaNodeOutput` contains the output texture, fixed extent/origin, `source_count`, and a storage
`layout` buffer. Read the layout only when host diagnostics or placements are needed, then call
`PanoramaReadback::decode_buffer(bytes, source_count)`. Its little-endian header contains a typed
status and u32 source/pair index, followed by signed canvas-relative x/y positions. Disconnected or
inconsistent registration returns a typed status; a canvas-bounds failure has no valid placement
list. Any runtime failure makes the output transparent rather than clipping silently.

The node accepts any runtime source count, subject to quadratic all-pairs work and the selected
backend's storage-binding and device-memory limits; it has no fixed four-image limit. Inputs must be
same-size RGBA8 images with power-of-two dimensions of at least 8×8. Their overlap graph must be
connected, with distinct integer phase-correlation matches and at least 30% common area for each
accepted pair. The caller supplies fixed canvas bounds because exact output bounds depend on
registration results. Storage buffers use at least WebGPU's guaranteed 128 MiB binding limit, while
actual adapters may expose lower limits.

The lower-level `PanoramaRegistration`, `PanoramaGridAlignment`, and `PanoramaStitch` operations
remain available for custom compositions and staged exact-union output. That staged path explicitly
reads registration controls and reuploads source images into a later graph. The semantic node is
translation-only; it does not provide SIFT/RANSAC, rotation, scale, perspective, exposure correction,
Graph Cut, multiband blending, parallax correction, or arbitrary real-photo robustness. All-pairs
registration costs O(N²) pair comparisons. See `examples/panorama/` for the shuffled fixture and its acceptance checks.

The neutral allocation planner is available from both `fluxen::graph` and the facade root.
`RenderPlan::allocation_plan()` returns typed `AllocationResource`, `ResourceAllocation`, and
`AllocationSlot` records grouped by `AllocationClass`, with deterministic `AllocationSlotId`
values and `ResourceLifetime` intervals. The result is a backend-neutral scheduling contract: it
identifies compatible non-overlapping transient resources, but does not claim physical GPU memory
aliasing. Backends remain responsible for usage compatibility, synchronization, and ownership.

Graph copy passes declare `COPY_SRC` on their source and `COPY_DST` on their destination. Backend
readback is a transfer operation: WGPU provides physical `COPY_SRC` usage for its textures, and
Metal uses its native blit-readback path. Low-level backend and executor callers can therefore read
a submitted texture without adding a logical copy-source usage to its graph descriptor. This
backend-owned readback capability does not grant any additional sampled, storage, or render usage.

`RenderPlan::known_payload_estimate()` provides a checked backend-neutral logical payload estimate
through `fluxen::graph::KnownPayloadEstimate`. It counts each transient texture slot once,
counts imported/history/unused textures individually, and sums every declared graph buffer because
the current executor does not reuse graph-buffer descriptors through the neutral plan. The report
is useful for caller budgets and preflight planning; it is not a hard VRAM/RSS estimate and excludes
native texture layout, allocator overhead, and driver-managed memory. Overflow is reported as the
typed `KnownPayloadEstimateError`.

`RenderPlan::known_execution_payload_estimate(pinned_textures)` extends that estimate for a selected
execution: it accounts for separate allocations required by readback-pinned textures that otherwise
share a transient slot, and aligned per-pass uniform buffers including maximum runtime-repeat replay.
It keeps graph-declared history in the descriptor total once, but does not model temporal ring
ownership/lifetime or multiply history by session capacity. It excludes transfer staging,
host-owned payloads, tile-lowering uniforms, allocator overhead, and driver-managed memory. Unknown
graph-local texture IDs return `KnownPayloadEstimateError::UnknownPinnedTexture`.

`GraphSession::preflight_with_plan_payload_budget` validates this total without creating a backend.
`GraphSession::new_with_plan_payload_budget` enforces the same per-plan budget before wgpu backend
creation and returns `ProcessingSessionError::PlanPayloadBudgetExceeded` with the limit and
estimate. Both single-output texture budget paths use the execution estimate for their selected
output. The in-flight variant multiplies its conservative execution estimate by capacity. These
remain plan/execution preflights: they do not cap session input pools, transfer staging, pending
host-owned outputs, all session constructors, or driver residency.

`GraphSession::preflight_with_in_flight_plan_payload_budget` and
`new_with_in_flight_plan_payload_budget` multiply the known optimized-plan GPU payload by the
configured in-flight capacity using checked arithmetic. They return
`ProcessingSessionError::InFlightPlanPayloadBudgetExceeded` or
`InFlightPlanPayloadOverflow` before creating the backend. This remains a capacity-aware plan
resource estimate, not a whole-session budget: uniforms, host input/output vectors, upload/readback
staging, idle pools, temporal history, other sessions, and driver overhead are excluded.

`GraphSession::known_payload_estimate()` exposes a broader partial snapshot as
`fluxen::graph::KnownSessionPayloadEstimate`: in-flight plan resources, actual persistent
temporal ring descriptors, retained upload `Vec::capacity`, active readback staging allocations,
host output capacities retained by pending batches/pages, and the current idle-pool counter.
Upload capacity includes texture and buffer data owned by ordinary passes, static uploads
retained for selectable outputs, and reusable input vectors. Steps borrow these payloads.
Each allocation contributes its actual capacity, including any spare capacity in a replacement
vector. The sum
is checked, but it remains an estimate rather than admission control. Queue-write upload staging,
allocator slack, and driver memory are not included. Host-staged sessions return a typed
`UnsupportedCapability` because their external provider allocations are not observable here.

`GraphSession::with_known_payload_budget(KnownPayloadBudget)` adds opt-in per-category admission
for known active plan reservations, padded readback staging, retained host upload/output capacity,
and the backend idle pool. It rejects incompatible host-staged sessions with a typed unsupported
capability error. The plan reservation is conservative across session capacity and can overlap
resources reusable from the idle pool, so it can reject a workload whose physical allocation would
fit. A single 1×1 RGBA8 input with tightly sized uploads and one matching output at capacity one
requires 8 host bytes at preflight (one four-byte upload and one four-byte output). Retaining
a recycled four-byte input raises the requirement to 12. The previous dual-owner representation
reserved an extra four bytes in both cases.

When the host budget rejects a named input batch, the plan uploads, reusable buffer capacities
and pool order stay unchanged. Switching selectable outputs checks the new full-frame
reservations before replacing the selection or clearing its readback regions. The session
drops idle resources as needed to enforce the idle-pool limit. Temporary allocations during
preparation, queue-write staging, driver allocations, allocator overhead and caller-owned
returned outputs are outside the estimate. The budget cannot bound process memory or VRAM.

For selected texture and buffer outputs, `GraphSession::preflight_outputs_with_known_payload_budget`
checks the optimized execution plan and output readback reservations without creating a backend.
`new_outputs_with_known_payload_budget` applies the same validation before backend creation and
configures the idle-pool cap. This supports Object Marker label and contour buffer selections using
the concrete compiled descriptors, including textures, uniforms, runtime-repeat resources, and
readback ranges. It remains a per-category known-payload policy, not a hard physical-memory cap.

Temporal sessions that need rejection before native allocation should use
`GraphSession::new_temporal_with_known_payload_budget`. It checks the selected plan, padded output
readback, initial upload capacity, and one-slot GPU history reservation before creating the wgpu
backend or history texture. The existing `new_temporal` constructor remains available without an
explicit budget. Temporal execution currently requires one in-flight slot and one history texture.

Concrete `WgpuBackend` users can separately call `set_idle_pool_budget_bytes(Some(limit))` to cap
known payload retained by idle wgpu texture, graph-buffer, storage-buffer, uniform, and readback
pools. `known_idle_pool_payload_bytes()` reports the aggregate descriptor-sized payload. The default
is unlimited for compatibility. Lowering the finite limit below the currently pooled payload drops
all idle resources; active frames and pending readback tickets remain valid and outside this cap.
`GraphSession` exposes the same setter and counter for its owned wgpu backend.
The estimate excludes host memory, alignment, and driver-private residency, so it is not a process
or physical VRAM limit.

Allocation evidence has three distinct levels and must not be collapsed into one reuse counter:

- `AllocationReuseLevel::LogicalSlot` means that the neutral planner assigned compatible,
  non-overlapping resources to one logical transient slot.
- `AllocationReuseLevel::ResourceHandle` means that a concrete backend reused its own completed
  resource handle, either by applying a planned non-overlapping transient slot in one execution or
  by reusing a pooled `wgpu::Texture` or storage buffer from a completed execution.
- `AllocationReuseLevel::PhysicalMemory` means that the backend proved driver-managed memory
  aliasing. This is a stronger claim than handle reuse and requires backend-specific allocation,
  synchronization, and lifetime evidence.

Use `executor.allocation_capabilities()` to check backend support and
`executor.allocation_report()` to inspect the most recent execution. Both use
types from `fluxen::graph`. A handle pool can report `NotExecuted` before the
first frame, `Available(0)` on its first allocation and a positive count after
resources return to the pool.

```rust
use fluxen::graph::{AllocationCapability, AllocationReport, ReportValue};

fn show_reuse(report: &AllocationReport) {
    match report.physical_resource_reuse {
        ReportValue::Available(count) => println!("{count} handles reused"),
        ReportValue::Unavailable(reason) => println!("Handle count unavailable ({reason:?})"),
    }

    if let AllocationCapability::Unavailable(reason) = report.capabilities.physical_memory_aliasing {
        println!("Memory aliasing unavailable ({reason:?})");
    }
}
```

Pass `&executor.allocation_report()` to `show_reuse`. The current `WgpuBackend`
reports these levels separately.

- logical slot reuse is reported from the compiled neutral allocation plan;
- resource-handle reuse is available and includes planned transient texture-slot reuse for
  `WgpuBackend::execute_with_output_readbacks` plus completed texture and storage-buffer pool reuse;
- physical-memory aliasing is explicitly unavailable with
  `AllocationCapabilityUnavailable::Unsupported`, so physical-memory reuse is not reported.

`execute_with_output_readbacks` pins every requested texture through its same-submission copy. A
requested texture receives a unique handle even when its logical allocation slot is shared; other
transient textures in that slot can reuse one handle according to their non-overlapping lifetimes.
Unrequested transient textures may be overwritten by a later logical resource that shares their
slot. A late `begin_readback_for_submission` for such an ID returns the typed
`WgpuBackendError::TransientTextureAliased`; add every texture needed after submit to the output
request list to pin it. Pinned requested IDs remain valid for later readback. The ordinary delayed
readback path does not enable within-plan aliasing.

The wgpu backend therefore supports safe pooled handle reuse, not native driver-memory aliasing.
This API does not claim native heap/suballocation control or cross-API allocation import.

### Executable tile ABI

Use `fluxen::graph` for the whole schedule, from the region of interest to the
borrowed `&[TileWindow]`, `&[TilePass]` and `&[TileDispatch]` views. For a tileable
pointwise plan with a 3840 × 2160 RGBA8 output, this limits the full-frame path
to an 8 MiB packed output. The threshold applies only to that output. Other graph
allocations and staging buffers can use additional memory.

```rust
use fluxen::graph::{AutoTilePolicy, BorderPolicy, ExecutionSelection, Roi, TileShape};

let region = Roi::new(0, 0, 3840, 2160)?;
let shape = TileShape::new(256, 256, 0)?;
let policy = AutoTilePolicy::new(8 * 1024 * 1024, shape, region, BorderPolicy::Clamp)?;

if let ExecutionSelection::Tiled(tiles) = plan.select_execution(output, policy)? {
    println!("{} windows, {} dispatches", tiles.windows().len(), tiles.dispatches().len());
}
```

This one-pass example selects 135 windows and 135 dispatches. A smaller output
that fits the threshold uses `ExecutionSelection::FullFrame`.

Build the tile shape with `TileShape::new`. If a literal or a later edit sets either
tile dimension to zero, `TileGrid::new` and window lookup return
`TileGridError::InvalidExtent`. The affected axis has zero tiles and the grid
iterator is empty. Automatic selection checks the grid only when the output
exceeds the full-frame threshold. At the exact limit it still selects `FullFrame`.

For explicit control, pass a grid, region and border policy to
`RenderPlan::lower_tiles_with_border`. The resulting `TileExecutionPlan` lists dispatches
in pass order, then row-major window order within each pass. Each dispatch carries
the pass and tile indices, core and source regions, padding, border policy,
compatibility class and workgroup dimensions. Read the image extent from `tiles.grid().extent`.

Both explicit lowering and automatic selection can produce a schedule with too little
halo for a neighborhood operation. Call `tiles.validate(&plan)?` to detect
`TilePlanError::InsufficientHalo` before execution. The executor also performs this
check before opening a frame.

`Executor::execute_tiles` is the advanced backend escape hatch for this ABI. It validates the
schedule, gives the backend the explicit tile dispatches, and submits only if the backend accepts
the tile-coordinate contract. `TraceBackend` records one `EncodeTileDispatch` event per dispatch
and is useful for deterministic graph tests. The neutral ABI has two compatibility classes:
`Pointwise` and `HaloAware { halo }`. Shader identifiers use
`motionforge.tileable.halo<N>.<name>` for a declared neighborhood radius; the tile grid must
provide at least that halo.

The wgpu backend executes the current ABI for D2 `Rgba8` texture passes with one matching input
and output, `Clamp` borders, and one submission for the complete schedule. A registered pointwise
WGSL source receives the tile block at group 0 binding 2. The 48-byte block contains core and
source ROI origins/extents, image extent, and border policy. Built-in Gaussian horizontal and
vertical tile shaders use a 304-byte block that additionally carries the radius and packed blur
weights. The wgpu implementation covers the partial-tile pointwise path and the two-pass Gaussian
halo path; both have adapter-gated differential tests against independent CPU references.

Native Metal implements the same neutral ABI for registered MSL tile shaders through
`MetalBackend::register_tile_msl`. Metal binds ordinary pass parameters at buffer index 2 and a
stable 96-byte tile parameter block at buffer index 3. That block carries core/source ROIs, edge
padding, image extent, encoded border policy, required halo, and constant-border color. Metal
dispatches the declared core with the ABI workgroup size and keeps all tile dispatches in one
command buffer. The ABI encodes Clamp, Mirror, Wrap, Constant, and Transparent border policies;
the checked-in native tests currently validate Clamp pointwise and halo behavior.

Both backends require a dedicated tile-coordinate shader contract and never replay the ordinary
full-frame shader. Missing or incompatible sources, non-supported formats, unsupported pass
shapes, and unsupported border/feature combinations return typed errors. wgpu reports
`WgpuBackendError::UnsupportedTileExecution` with the rejected pass index and label; Metal
reports `MetalError::MissingTileShader` for an unregistered dedicated source and typed
`UnsupportedTileExecution` for an incompatible pass. The current native wgpu limits are D2/Rgba8,
Clamp borders, texture-only passes, no history or tensor-conversion steps, and no arbitrary
multi-input tile ABI.

### Semantic pointwise fusion

`GraphSession` automatically considers eligible pointwise passes while preparing its plan.
Low-level callers can inspect `RenderPlan::explain_pointwise_fusion` and call
`RenderPlan::fuse_pointwise` explicitly. A custom shader opts in by registering the same
operation, resource layout and uniform contract that it executes.

```rust
graph.register_pointwise_wgsl(
    ShaderId::new("studio.exposure"),
    exposure_wgsl,
    PointwiseSemantics::for_operation(PointwiseOperation::Exposure),
)?;
```

The registration contract is available through `fluxen::graph`, so custom semantic
registration does not require an implementation-crate dependency. The source remains the
ordinary execution source; fusion uses the typed semantic contract and never parses or
concatenates arbitrary WGSL.

The contract describes the operation, channel masks, alpha behavior, numeric domain, precision,
parameter-block size, auxiliary resources, side effects, and explicit barrier status. The source
is retained for normal execution; fusion does not inspect or concatenate arbitrary WGSL. The
supported semantic operation vocabulary is `Exposure`, `Gamma`, `Levels`, `ColorMatrix`, `Clamp`,
and `TransferFunction`. The exact built-in identities for Exposure, Gamma and Levels have
default semantics. Other shader identities require explicit registration. For example,
Brightness/Contrast and Exposure have different equations even when their uniform sizes match.

`RenderPlan::validate_pointwise_fusion` is the rejection boundary. Two passes must be adjacent,
single-input/single-output compute passes connected by one intermediate texture, with matching
formats and workgroups, compatible channel flow, alpha behavior, numeric domain, precision, and
parameter sizes. Auxiliary resources, side effects, explicit barriers, uploads, buffer or mixed
passes, external inference, temporal/reduction operations, unknown semantics, and incompatible
resource metadata remain barriers. The generated kernel needs matching D2 RGBA8 layouts,
one mip and layer, F32 arithmetic, and workgroups covering the image with a 16×16 local size.
A requested intermediate, another reader, a tensor conversion or a repeat boundary keeps its
original producer. A new output selection replaces the old selection.

Each step preserves the intermediate RGBA8 clipping and rounding before the next operation.
The floating-point `evaluate_fused_pointwise` reference intentionally omits storage conversions.
For Levels, the two 16-byte vectors are `[black, white, gamma, 0]` and
`[output_black, output_white, 0, 0]`. Rebuild any saved 36-byte payloads with
`Levels::parameters()`. The normalized and clamped input is raised to `1 / gamma` before
mapping to the output interval.

`RenderPlan::fuse_pointwise` generates a supported semantic WGSL module, preserves the operation
order and parameter blocks, replaces the compatible pass group with one compute pass, and records
a `FusionReport`. `TraceBackend` exposes the executable neutral proof as
`TraceEvent::EncodeFusedPointwise`, including generated shader identity and operation order.

The current wgpu evidence is intentionally narrower than the neutral API: real adapter tests
compare fused and unfused results for exposure-plus-gamma and execute the identity-LUT color-grade
case. This does not claim universal fusion for every semantic operation, format, precision,
custom WGSL module, or GPU adapter. Provider zero-copy, tile-coordinate execution, and unrelated
global/reduction operations are separate runtime concerns and are not implied by this API.

Use `RenderGraph` as the composition API for every pipeline shape. `RenderGraph::attach` accepts
any `GraphNode`, while `EffectChainNode` represents a reusable linear segment of unary effects:

```rust
let mut graph = RenderGraph::new();
let preprocessed = graph.attach(
    EffectChainNode::new(input)
        .with_effect(blur)
        .with_effect(color_grade),
)?;
let composited = graph.attach(BlendNode::new(preprocessed, overlay, blend))?;
let output = graph.attach(EffectChainNode::new(composited).with_effect(sharpen))?;
```

Graph construction records neutral resources and passes. `RenderPlan` is the immutable compiled
graph. `GraphSession` owns the wgpu runtime concerns for a graph: upload replacement, bounded
in-flight submissions, ordered asynchronous readback, and synchronous `process` convenience.
The texture session accepts packed 2D RGBA8, unsigned RGBA16, RGBA16Float, and RGBA32Float resources, so HDR
processing does not require a separate execution API.
Runtime repeat regions execute as ordered plan segments: the session checks each region before
entering the next dependent stage and publishes requested outputs only after the final region
converges. A status word of 0 means success, 1 requests another bounded chunk, and values greater
than 1 return `ProcessingSessionError::RuntimeAlgorithmStatus` without publishing the batch.
`RenderGraph` is the sole composition API. `GraphSession` is the high-level wgpu execution
surface for uploads, bounded submissions, ordered readback, streaming, and temporal state.
`EffectChain` remains available under `fluxen::advanced` only as a reusable unary-effect
adapter; it is not a second composition or execution model.

For a selected image output, `GraphSession::set_output_readback_regions` can request exact
top-left-origin pixel regions using `OutputReadbackRegion` and the existing `Roi` type. Regions
must be non-empty and fully inside the source texture; duplicate names, unknown outputs, non-texture
outputs, and changes while submissions are pending return typed errors without changing the prior
configuration. Outputs without a region continue to return the complete image as
`GraphOutputValue::Texture`. A regional result uses `GraphOutputValue::TextureRegion`, which
retains the complete source `TextureDesc`, the exact source-coordinate `Roi`, and tightly packed
pixels for that region. `select_outputs` clears prior region settings. The graph still executes the
full image; this API reduces only staging and host readback payloads. It does not propagate ROI
through graph dependencies or provide proxy-quality execution.

Migration note: exhaustive matches on `GraphOutputValue` must handle the new `TextureRegion`
variant. Existing full-frame results continue to use `Texture`.

### Frame-scoped graph parameters

An explicitly animatable node registers a typed slot in the compiled graph. For example,
`ExposureNode::with_animatable_stops(input, exposure)` exposes its `exposure.stops` slot as an
`f32` in inclusive stops range `[-32, 32]`; `ExposureNode::new` remains static. Resolve the
graph-local ID from the selected output and bind each immutable snapshot to the frame submission:

```rust
let stops = graph
    .parameters_for_output(output)
    .into_iter()
    .find(|parameter| parameter.name == "exposure.stops")
    .expect("animatable Exposure declares its stops slot");
let parameters = GraphParameterSnapshot::try_new(vec![GraphParameterUpdate::new(
    stops.id,
    GraphParameterValue::F32(0.75),
)])?;
session.submit_with_parameters(frame, pixels, parameters)?;
```

`GraphParameterSnapshot::try_new` rejects duplicate IDs. Submission validates graph ownership,
type, finiteness, and the declared range before replacing upload data or queueing GPU work. Empty
snapshots preserve graph-declared values. Each non-empty snapshot belongs to one submission; the
compiled graph is not mutated, and pointwise fusion remaps its slots. Current node registration
supports scalar `f32` slots. The public value enum includes fixed-vector shapes for typed schema
evolution, but the current runtime rejects them with `UnsupportedValueShape` until a node declares
and validates a concrete vector slot contract.

The `mforge` CLI exposes animatable Exposure through its versioned animation sidecar and repeatable
inline `--keyframe` options. `OpticalFlareNode::with_animatable_source(input, scene)` similarly
declares `lens_flare.source.x` and `.y` as normalized `[0, 1]` scalar slots on its existing compute
pass; `OpticalFlareNode::new` remains static. These slots animate the primary source only, while
additional scene sources keep their configured coordinates. Stable document node IDs and semantic parameter IDs are resolved to
fresh graph-local IDs after lowering; the CLI evaluates each track against the submitted primary
frame descriptor and passes an immutable snapshot through the existing `GraphSession` API. This is
host behavior, not a separate library animation API. See the [CLI keyframe contract](cli.md#exposure-keyframes).

For a graph with synchronized named texture inputs, call
`GraphSession::submit_inputs_with_parameters(frame, inputs, snapshot)` so the complete input set and
its parameter values are validated and queued atomically. It uses the same graph-local descriptors
and per-frame ownership contract as the single-input method.

The parameter-aware `GraphSession` path currently supports standard texture outputs on the wgpu
executor, including wgpu through Metal. Native `fluxen-metal`, temporal/history sessions,
buffer outputs, host-staged tensor execution, runtime-repeat regions, and specialized paged Object
Marker sessions reject non-empty snapshots with a typed unsupported-capability error. Dynamic
values update per-frame uniform storage and do not alter pipeline identity. The graph-local IDs are
runtime handles, not saved document IDs; a graph rebuild must resolve them again from its output.

### Borrowed plan steps

**Breaking change before 1.0.** `RenderPlan::steps()` previously returned `&[PlanStep]`
with a second owned copy of each operation. It now returns `fluxen::graph::PlanSteps<'_>`,
a cloneable, double-ended, exact-size iterator. Each `PlanStep<'a>` contains copied graph IDs
and either a borrowed `&'a Pass` or a borrowed `&'a TensorConversionPass`. The same types
are available under `fluxen::gpu` and at the crate root. No backend feature is required.

| Earlier code | Current code |
| --- | --- |
| `plan.steps().iter().enumerate()` | `plan.steps().enumerate()` |
| `&plan.steps()[i]` | `plan.steps().get(i)` returns an option |
| `&plan.steps()[start..end]` | `plan.steps().skip(start).take(end - start)` for a validated range |
| `let [a, b] = plan.steps() else { return };` | Match two calls to `next()` and check `is_empty()` |
| `step.clone()` to retain an owned operation | Clone the referenced pass or conversion explicitly |

Calling `get(0)` inspects the first remaining item without advancing the iterator.
`len()` and `is_empty()` also describe the remaining range. A step may outlive its iterator
but borrows its plan. Finish using the step before taking or replacing an upload.

```rust
use fluxen::graph::{Pass, PlanStep, RenderPlan};

fn first_pass_snapshot(plan: &RenderPlan) -> Option<Pass> {
    plan.steps().find_map(|step| match step {
        PlanStep::Pass { pass, .. } => Some(pass.clone()),
        PlanStep::TensorConversion { .. } => None,
    })
}
```

`passes()` and `pass_ids()` still return aligned slices in ordinary execution order.
`tensor_conversions()` still returns a slice in attachment order. Use `steps()` when
conversion placement matters. `segments()` preserves ordered GPU ranges and external
barriers. `Backend::execute_tensor_conversion` receives the validated
`TensorConversionExecution` ABI. `TraceBackend` records it as an ordered event. The wgpu
host-staged adapter owns the RGBA32Float readback and upload boundary for
`SegmentedExecutor`. Unsupported formats and layouts return typed errors.

### Single-texture preflight

Use `GraphSession::preflight(graph, input, output)` to check the graph for
`GraphSession::new` without creating a device. Both require an explicit input
upload. Both finish the graph, estimate its full payload and validate the output
binding before pruning unrelated passes. They then check session capabilities
on the selected plan. The constructor also checks queue capacity and sets up
the backend. Preflight cannot predict device availability.

**Breaking change before 1.0.** Ordinary preflight previously applied session
capability restrictions to the full graph. An unused buffer upload can now be
discarded. If a detached conversion or external operation disappears but its
tensor declaration remains, expect `SessionCapability::Tensors`. Match errors
for the selected plan and check other required outputs separately.

For `new_with_plan_payload_budget` or `new_with_in_flight_plan_payload_budget`,
use the matching budget preflight. Those paths still check session capabilities
on both the full and selected plans before applying the byte limit.

### Buffer readback admission

`GraphSession::preflight_buffer_output`, `new_buffer_output` and both public
stream constructors check the selected range before creating a backend. The
buffer needs `COPY_SRC` and a size divisible by four. A range can start at any
four-byte boundary and must contain a positive multiple of four bytes. Paged
reads preserve absolute offsets and may end with a shorter page.

**Breaking change before 1.0.** Preflight previously reported a generic
`UnsupportedCapability` for alignment errors and could accept a four-byte range
in a buffer with an unaligned size. Construction could report a backend error
before checking the range. Update matches on `ProcessingSessionError` in this order.

| Condition | Error |
| --- | --- |
| Missing copy-source usage or unaligned buffer size | `UnsupportedCapability { capability: SessionCapability::BufferReadback }` |
| Range end overflows or exceeds the buffer, even if misaligned | `BufferRange` with `Overflow` or `OutOfBounds` |
| In-bounds range is empty or its offset or size is misaligned | `BufferReadbackAlignment { offset, size }` |

Stream constructors check the page size first. A zero or misaligned page
returns `BufferReadbackAlignment` with offset zero and the requested page size.

### Named graph inputs and outputs

Named `GraphInputs` and `GraphOutputs` store typed bindings in insertion order and reject empty or
duplicate names without relying on map iteration order. `OutputBinding::with_buffer_range` can bind
a validated byte range of a buffer output when a graph produces a compact result inside a larger
scratch allocation; range offsets and sizes must satisfy the buffer alignment contract.
For large finalized storage-buffer outputs, `GraphSession::new_buffer_output_stream` executes the
graph once and `poll_buffer_page` returns the selected byte range in bounded chunks. Each
`BufferOutputPage` carries its absolute range and frame descriptor; keep it alive while consuming
the bytes, then drop it to let the session schedule the next readback. The session retains the GPU
frame slot until the final page copy completes and reports a separate `Complete` event.
`new_buffer_output_stream_with_known_payload_budget` checks category limits before backend
creation and reserves one page per in-flight slot rather than the entire selected range.
An unread terminal event continues to occupy one session-capacity slot, so consume it before
submitting another frame when the stream capacity is full.
`cancel_buffer_output_stream` marks every pending frame for cancellation. An in-flight submission
and page copy are retired before the stream emits `Cancelled { descriptor, pages_emitted,
bytes_emitted }`; no later page is scheduled for that frame. The session can accept new frames
after those terminal events have been polled.
`ExecutionReport` uses `ReportValue` so
an unavailable measurement is distinct from an observed zero. The neutral graph does not
manufacture runtime metrics before an executor has actually run.

Layer compositing is a graph operation because it consumes independent resources:

```rust
use fluxen::algorithms::{Blend, BlendMode};
use fluxen::graph::{BlendMaskFit, BlendNode, GraphNode, RenderGraph};

let config = Blend::new(BlendMode::Screen, 0.75)?;
let output = BlendNode::new(background, foreground, config)
    .with_mask(mask)
    .with_mask_fit(BlendMaskFit::Contain)
    .with_mask_offset(40, -12)
    .attach(&mut graph)?;
```

`with_mask` consumes an RGBA8 2D texture and multiplies only the foreground alpha by the matte
alpha before applying the selected blend equation. `with_mask_fit` chooses `Native`, `Contain`,
`Cover`, or `Stretch`; the fitted matte is centered in the background/foreground output extent.
`with_mask_offset` applies signed integer output-pixel translation after centering, with positive X
moving right and positive Y moving down. The GPU samples matte alpha bilinearly at output pixel
centers; positions outside the fitted matte contribute zero alpha. RGB is ignored. The default
`Native` fit at zero offset preserves one-to-one same-size behavior. Base and foreground must have
matching extents at the Blend pass. The matte can have a different extent.

`GraphSession::new_with_inputs` checks each upload against its own descriptor.
For two RGBA8 sources with different dimensions, attach an `AffineWarpNode`
with `with_output_extent` to bring the color branches to a common extent before
`BlendNode`. The transform maps output pixels to input coordinates. Selecting
a larger canvas alone does not stretch the image. Either source may be primary.
Pass its original descriptor with the frame. The batch keeps that metadata,
and the returned texture describes the blended extent.

For stacked Blends, choose any color source as primary. Each pair of colors
must agree in size where they meet. Each matte may have its own dimensions.
For example, blend two layers on a 5×3 canvas, then use that result as the
background for another layer warped to 5×3. Supply the original bytes for
all named sources, including the matte. Color and matte paths may include
extent-preserving unary compute passes such as Exposure, Shuffle or a custom
`ShaderNode`, and explicit affine warps. A matte can itself be another Blend. For example, combine two
textures on a 3×1 canvas and pass that result to `with_mask` on a 5×1
Blend. The default native fit centers the three mask pixels. Choose the
primary from an outer color path. A source used only to build the mask
cannot establish that connection. Selecting an unrelated Blend or warp as an additional
output does not qualify its differently sized inputs. Matte sampling and compositing execute in one GPU
Blend pass and preserve RGBA8 masked-alpha quantization.

### Independent input sizes in custom passes

With the `wgpu` feature, use `fluxen::graph::GraphSession::new_with_independent_inputs`
when your graph maps each input to its own texel coordinates. It takes the same
arguments as `new_with_inputs`. Only the check for alignment between input sizes
changes. Existing callers can keep the default constructor.

For example, the [custom pass fixture](../crates/fluxen/tests/graph_session_multi_input.rs)
reads a 1×1 background and the second pixel of a 2×1 card. A second branch reads
both textures plus a 1×2 matte and a 3×1 depth source. All four uploads are RGBA8.
The primary frame descriptor still describes the background. Supply every binding
in order with its exact packed length. The session performs no resizing. Each
pass must respect its operation's size requirements and guard out-of-bounds
invocations. The format and single-mip, single-layer 2D restrictions still apply.

For a registered WGSL `ComputePass`, bind the first sampled texture at 0, the
storage output at 1 and optional uniform data at 2. Additional reads start at 3
in declaration order. On a device supporting the required usages, a 2D pass
with one to four RGBA8 reads can write an `r32float` texture. A subsequent pass
can sample that texture and write `rgba8unorm`. Declare the matching storage
format explicitly. For [direct scalar readback](../crates/fluxen/tests/frame_session.rs)
with one source, pass the depth output to `GraphSession::for_frames`, submit the
input and call `finish()`. Each result carries the output descriptor and tightly
packed little-endian binary32 bytes.

### RGBA channel Shuffle

`ChannelShuffle` maps each RGBA output component to a primary input component, an optional
secondary input component, or a black/white constant. `ShuffleNode` is one pointwise GPU graph
pass and does not convert color or alpha representations:

```rust
use fluxen::algorithms::{ChannelShuffle, RgbaChannel, ShuffleSource};
use fluxen::graph::{GraphNode, RenderGraph, ShuffleNode};

let output = graph.attach(
    ShuffleNode::new(
        primary,
        ChannelShuffle::identity()
            .with_red(ShuffleSource::Secondary(RgbaChannel::Blue))
            .with_green(ShuffleSource::Primary(RgbaChannel::Alpha))
            .with_blue(ShuffleSource::Black)
            .with_alpha(ShuffleSource::White),
    )
    .with_secondary(secondary),
)?;
```

The current graph texture model is RGBA8, so this node does not represent arbitrary Nuke layers,
custom channel names, deep channels, or more than four output components. It copies stored values
exactly. The output preserves the primary image descriptor; callers must update or avoid asserting
`Premultiplied` alpha metadata when the mapping makes that declaration false.

Use `ShuffleNode::mask_to_image(mask)` to visualize the stored alpha of a
sampled RGBA8 carrier. It copies alpha bytes into all three RGB components,
sets alpha to 255 and declares an sRGB Color output with straight alpha.
The output can feed color consumers such as a 3D card.

For changing sources, bind both imported textures once with ordered `GraphInputs` and create the
session with `GraphSession::new_with_inputs`. Submit one `GraphSessionInput` per named binding via
`submit_inputs`; the inputs must have matching dimensions and share the supplied frame timestamp
and index. The host synchronizes source streams before submission. GraphSession validates the full
batch before replacing uploads and retains FIFO/capacity behavior. Existing single-input session
constructors remain available. A named binding may reuse exactly one upload already declared in
the graph; aliasing two dynamic names to one texture or declaring multiple uploads for a dynamic
texture is rejected as an unsupported session capability. Once multiple names are configured,
single-payload submissions return `ProcessingSessionError::NamedInputMismatch`, including when
output selection prunes one input. Resubmit a complete batch to continue.

Each completed batch reports the sum of the packed byte lengths for caller inputs uploaded for
that frame as `report.host_input_bytes`. The counter excludes graph-owned static uploads and
named inputs eliminated by output selection. Each declared binding still requires a valid payload.

For scalar AOV streams, `GraphSession::new_with_inputs` also accepts a common-extent set mixing
`R16Float` and `R32Float` textures, each with one 2D mip and one array layer. `FrameDesc.image`
must match the selected primary texture; its timestamp and index identify the synchronized batch.
Every payload is validated against its own graph texture descriptor, including its exact packed
byte size. Invalid batches are rejected before any upload changes. The session copies borrowed
bytes for live inputs once into its upload storage and performs no channel interleaving or format
conversion.

`fluxen::io::ImageDocument::select_scalar_planes(PlaneSelection)` converts explicitly selected
flat EXR channels into ordered `ExrScalarPlane` payloads. Half channels use `R16Float`; Float
channels use `R32Float`. The payload bytes are tightly packed little-endian values. Bind each
payload by name to a graph texture with the matching format and extent, then pass its bytes through
`GraphSessionInput`. `replace_scalar_plane(layer, plane)` writes one processed channel back while
preserving that channel's EXR sample type and all unselected channels. Half values are quantized to
binary16; exact original EXR bit patterns are not promised. Channel selection follows the requested
order, while `ImageDocument` stores and writes channels in canonical lexicographic order. Flat
document import rejects nonzero data/display origins, mismatched windows, and layer sizes that the
current document model cannot preserve. Multipart/deep/integer EXR data is not accepted by this
scalar graph bridge.

### Scalar textures and graph copies

`NamedPlane` and `NamedPlaneSet` provide an ordered graph-local view over existing scalar textures.
Construct a set with `NamedPlaneSet::try_new(&graph, planes)`; it validates exact, nonempty unique
names, graph ownership, R16Float/R32Float formats, 2D topology with one mip and one array layer,
and a shared extent. `select(name)`
uses exact case-sensitive matching and returns a borrowed plane. `NamedPlaneSet::merge` preserves
the order of input sets and their planes, and rejects duplicate names or sets from different graphs.
`graph_outputs()` maps the ordered names and existing texture IDs to `GraphOutputs`. These metadata
operations create no GPU resource, graph pass, dispatch, or pixel copy; constructing or merging the
owned host metadata may allocate CPU memory. Use `TextureCopyNode` when independent pixel storage
is required.

`PixelFormat::R16Float` and `PixelFormat::R32Float` describe one floating-point sample per texel.
They are physical graph texture formats and can be uploaded, copied, and read back without
interleaving samples into RGBA storage. `R16Float` stores IEEE binary16 values; readback returns the
stored two-byte representation. Format availability does not guarantee every usage: a backend may
support upload/copy/readback while rejecting shader storage access for a scalar format.

`TextureCopyNode` explicitly materializes independent storage for a compatible 2D source. The
source must declare `COPY_SRC`; the node's destination declares `COPY_DST` and `COPY_SRC`. Extent,
format, mip count, and array-layer count must match, with one mip and one layer. The pass uses a
native texture copy and preserves source bytes exactly. Scalar graph textures are not yet accepted by
the FFmpeg frame decoder, RGBA image effects, or the tensor image conversion contract.

ONNX follows the same graph rule: it is a multi-input/multi-output graph node, not an
`EffectNode` or an `InferenceEffect`.

Standard unary effects can also be attached directly to a graph when a host is already building
other graph operations. `UnaryNode` remains a migration adapter; direct built-in nodes are the
preferred surface:

```rust
use fluxen::algorithms::GaussianBlur;
use fluxen::effects::GaussianBlurEffect;
use fluxen::graph::{GraphNode, RenderGraph, UnaryNode};

let mut graph = RenderGraph::new();
let output = UnaryNode::new(input, GaussianBlurEffect::new(GaussianBlur::new(3, 1.2)?))
    .attach(&mut graph)?;
```

Grayscale RGBA8 morphology uses a direct graph node with an explicit typed operation. Binary
morphology remains a reference-only operation until its threshold semantics have a dedicated GPU
lowering; attempting to attach it returns a typed error instead of silently changing the result.

```rust
use fluxen::algorithms::{GrayscaleMorphologyConfig, MorphologyConfig, MorphologyOperation,
    MorphologyRadius};
use fluxen::graph::{GraphNode, MorphologyNode};

let config = MorphologyConfig::from(GrayscaleMorphologyConfig::new(MorphologyRadius::square(1)?));
let dilated = MorphologyNode::new(input, config, MorphologyOperation::Dilate)
    .attach(&mut graph)?;
```

Algorithm-backed motion, transform, temporal, and flare-tracking operations use named facade
nodes when their neutral implementation already exposes an attachable graph builder:

```rust
use fluxen::graph::{
    DenseOpticalFlowNode, FftNode, PhaseCorrelationNode, RenderGraph, RollingShutterNode,
    StabilizationNode, TemporalDenoiseNode,
};

let flow = graph.attach(DenseOpticalFlowNode::new(reference, current, 1920, 1080, 2)?)?;
let flow_texture = flow.texture;
let vector_semantics = flow.field;
let confidence_semantics = flow.confidence;
let shift_surface = graph.attach(PhaseCorrelationNode::new(reference, current, 1024, 1024)?)?;
let spectrum = graph.attach(FftNode::forward(float_image, 1024, 1024)?)?;
let corrected = graph.attach(RollingShutterNode::new(input, rolling_model))?;
let stabilized = graph.attach(StabilizationNode::new(corrected, stabilization))?;
let denoised = graph.attach(
    TemporalDenoiseNode::new(stabilized, denoise_config).with_history(history),
)?;
```

These nodes are facade adapters only: they delegate once to the existing algorithm/effect
builder, preserve its shader identity, resource formats, parameters, and workgroups, and never
submit GPU work while the graph is being assembled. `UnaryAlgorithmNode<O>` is available for a
custom unary operation that implements `UnaryGraphOperation`; multi-input and auxiliary-resource
operations keep named types so their resource topology remains visible.

`DenseOpticalFlowNode` returns `DenseOpticalFlowOutput`: a graph-local RGBA32Float texture and typed
field metadata. Its channels are `(dx, dy, confidence, 1.0)`. The vector maps a reference-frame
pixel to its location in the current frame, measured in source pixels per frame; confidence is
normalized to `[0, 1]`. Border and singular-window pixels contain `(0, 0, 0, 1)`. The texture stays
GPU-resident and can feed later graph nodes without conversion. This pre-1.0 return-type change
requires callers that previously used the node result as a `TextureId` to use `output.texture`;
other metadata is available through `output.field`, `output.confidence`, and `output.pixel_format`.

`FlareSourceExtractionNode` and `FlareVisibilityNode` expose the confidence-map and source-set
stages used by lens-flare tracking. GPU statistics and bounded watershed also have direct graph
nodes, but their buffer-shaped contracts remain explicit:

The pre-1.0 statistics node constructors no longer take an extent and pixel format already
declared by the input texture. Migrate `EqualizationNode::new(input, extent, format, config)` to
`EqualizationNode::new(input, config)`, `AutoLevelsNode::new(input, extent, format, config)` to
`AutoLevelsNode::new(input, config)`, and `HistogramNode::new(input, extent, format)` to
`HistogramNode::new(input)`. Remove the constructor-level `?`; descriptor and configuration errors
are returned by `RenderGraph::attach` as `StatisticsGraphError` before graph mutation.

```rust
use fluxen::graph::{AutoLevelsNode, EqualizationNode, HistogramNode, WatershedNode};
use fluxen::{AutoLevelsGpuConfig, EqualizationConfig, GpuWatershedConfig};

let equalized = graph.attach(EqualizationNode::new(input, EqualizationConfig))?;
let auto_levels = graph.attach(AutoLevelsNode::new(
    input,
    AutoLevelsGpuConfig::new(0.05, 0.95)?,
))?;
let histogram = graph.attach(HistogramNode::new(input))?;
let labels = graph.attach(WatershedNode::new(
    markers,
    foreground,
    GpuWatershedConfig::new(1920, 1080, 64)?,
))?;
```

The CPU lens-flare reference accepts any number of procedural elements. The current GPU shader
supports at most `algorithms::MAX_GPU_FLARE_ELEMENTS` (8); `OpticalFlareNode` returns
`fluxen::advanced::EffectError::TooManyFlareElements` before changing the graph when that
limit is exceeded. It never silently drops configured elements.

`EqualizationNode` returns the output image plus its histogram, partial-histogram, and LUT
buffers. `AutoLevelsNode` uses the same typed multi-stage graph contract, but builds a percentile
stretch LUT from the GPU brightness histogram; its percentile range is validated before graph
mutation and its output is an RGBA8 texture. `HistogramNode` returns its two storage buffers
rather than hiding them behind a texture ID. `WatershedNode` reuses the caller-owned marker buffer in place and returns its bounded budget
and tie policy with the label buffer. It does not expose a convergence report: the checked-in
wavefront shader has no convergence reduction stage, so callers must not interpret the iteration
budget as convergence. These nodes declare and validate neutral GPU work; execution still depends
on an executor that supports the corresponding storage/mixed passes. CPU statistics and scientific
analysis remain separate reference contracts, not disguised GPU nodes.

`EffectChainNode` is a public graph-level adapter for a linear effect chain; it avoids exposing
`EffectChain::build` as the required application composition mechanism.

For one input and one output, start with the [first-frame example](../crates/fluxen/README.md#process-a-frame).
With `wgpu`, the development version provides `GraphSession::for_frames`. Import the first
frame's image descriptor, attach nodes, then pass the unfinished graph to the session.
Use capacity one for synchronous processing. Reuse the session for matching frames.
The session inserts a frame-sized upload when missing, keeps a single existing upload
in place and rejects duplicates. Its host storage counts towards retained upload capacity.
Other uploads stay static.

For `GraphSession::new` and `GraphSession::new_temporal`, declare an upload for the dynamic
texture with `graph.add_upload` before passing the unfinished graph to the constructor.
Importing the texture alone results in `GraphError::MissingUpload`.
`new_with_selectable_outputs` and `new_with_inputs` insert a missing upload for each dynamic
texture and reject duplicate uploads. As with `for_frames`, insertion requires
`TextureUsage::COPY_DST`. A missing flag returns `GraphError::MissingTextureUsage`
before the session reserves pixel storage. If reservation of the upload fails,
the session returns `GraphError::UploadTooLarge`. Both errors carry the texture ID
inside `ProcessingSessionError::Graph`. A declared upload still needs fresh pixels
for every submission. The following example uses explicit placement.

```rust,no_run
graph.add_upload(input, vec![0; pixels.len()])?;
let mut session = fluxen::graph::GraphSession::new(graph, input, output, 3)?;
session.submit_borrowed(frame_descriptor, &pixels)?;
let processed = session.finish()?.remove(0);
# Ok::<(), fluxen::ProcessingSessionError>(())
```

`process`, `process_frame`, `process_frames`, `process_stream` and `process_buffer` expect
an idle session. `ProcessingSessionError::SessionBusy` preserves the earlier work, input iterator
and sink. Drain texture submissions with `finish` and dedicated buffer submissions with
`finish_buffer_output`. Use `poll_outputs_completed` for named sets, buffer-only sets or regions.
A texture drain on a buffer-only selection returns `UnsupportedCapability` with `BufferReadback`
and leaves the batch available. `GraphOutputBatch` describes the submission. `ProcessedFrame`
carries the output texture shape and submitted timing and color. The owned `Frame` helpers
use the declared color of the selected output image when present.

The session compiles and applies safe plan optimization automatically. The ordinary constructors
are texture-only and reject external-provider passes rather than staging them implicitly. For the
bounded host-staged contract, use `GraphSession::new_host_staged` and
`GraphSession::process_host_staged`: it accepts one 2D RGBA32Float graph with static contiguous
F32/NHWC host tensors, requires an explicit final `ImageToTensor` conversion, and returns the
processed frame together with `SegmentedExecutionReport`. The method uses the same backend for
the GPU prefix and suffix and reports the required host copies; it does not claim zero-copy.
`process_frames` keeps bounded overlap and ordered results for the texture-only path, while
`process_stream` forwards completed frames incrementally to the sink.

Temporal graphs use the bounded session constructor. The first runtime slice intentionally allows
one in-flight frame and one history frame so GPU history publication cannot race a later frame:

```rust,ignore
let mut session = fluxen::graph::GraphSession::new_temporal(
    graph,
    input,
    output,
    1,
    Some(1.0 / 30.0),
    0.0001,
    fluxen::TemporalRequirements::new(
        1,
        0,
        0,
        fluxen::DiscontinuityPolicy::ResetHistory,
    ),
)?;
let result = session.process(frame_descriptor, pixels)?;
assert!(result.temporal.is_some());
```

Input, history and output must share dimension, extent, format, mip count and array layers.
Their usage flags can differ by role. See the [named blend example](../examples/temporal_graph/main.rs).
With `DiscontinuityPolicy::Reject`, a corrected frame can follow a rejected one. The scheduler
compares it with the most recently accepted frame.

The first or reset frame uses a GPU `SeedFromInput` copy. The output-to-history copy is submitted
with the frame, but its slot is not published until submission completion. Lookahead, latency,
and multi-frame history are not part of this constructor; host-staged tensor/ONNX execution has
the separate bounded constructor described above.

The old flat `fluxen::{Type, ...}` paths remain available while the project is pre-1.0.
New code should use `graph`, `effects`, and `prelude`; `gpu` is a transitional alias for older
advanced integrations. `RenderGraph` is the sole composition API and `GraphSession` is the
high-level execution/session API.

The optional `onnx` feature exposes model-bound inference through `fluxen::inference`.
The normal graph path starts from the loaded model and returns named graph tensors:

```rust
use fluxen::graph::{RenderGraph, TensorDescriptor, TensorMemory, TensorResource, TensorShape};
use fluxen::inference::{OnnxModel, ProviderKind, ProviderPolicy, RuntimeConfig};

let model = OnnxModel::load("segmentation.onnx", RuntimeConfig::default())?;
let descriptor = TensorDescriptor {
    scalar: fluxen::ScalarType::F32,
    shape: TensorShape::Static(vec![1, 1, 512, 512]),
    layout: fluxen::TensorLayout::NCHW,
    strides: vec![1_048_576, 1_048_576, 2_048, 4],
    alignment: 16,
    memory: TensorMemory::Host,
};
let mut graph = RenderGraph::new();
let mut input = TensorResource::new("image", descriptor.clone());
input.external = true;
let input = graph.import_tensor(input)?;
let outputs = model
    .inference()
    .input("image", input)
    .output("mask", descriptor)
    .provider(ProviderPolicy::preferred(vec![ProviderKind::Cuda, ProviderKind::Cpu]))
    .attach(&mut graph)?;
let mask = outputs.tensor("mask")?;
let plan = graph.finish()?;
```

`OnnxModel::run("input", &tensor)` is the convenience path for single-input models. Generic
multi-input/multi-output models stay graph operations. Runtime sessions, plan caches, ABI labels,
staging payloads, and concrete executors are implementation details and are not part of the
normal facade API.

The executable CPU provider path is feature-gated and host-staged: a backend-aware segmented
executor submits the GPU prefix, reads a validated RGBA32Float/NHWC/F32 tensor, invokes ONNX
Runtime's CPU session, uploads the returned payload, and submits the GPU suffix. The adapter
reports provider selection, fallback, inference timing, and input/output transfer bytes through
its typed inference report; the segmented executor reports submissions, provider invocations, and
host copy bytes. This path requires an externally supplied ONNX Runtime dynamic library through
`MOTIONFORGE_ONNX_RUNTIME` or runtime discovery. The repository Nix development shell provides
`pkgs.onnxruntime` and exports a discovered `libonnxruntime*` shared library through that variable
without hardcoding a platform-specific filename. Fluxen uses one runtime environment for the
process and creates a separate session for each model. Explicit runtime paths are canonicalized
before loading. Later explicit requests must identify the same library or return
`InferenceError::RuntimeLibraryConflict`. If platform discovery cannot identify the loaded file's
canonical path, subsequent requests can reuse it through discovery. Tests skip with an explicit
reason when the runtime or GPU is unavailable, unless `MOTIONFORGE_REQUIRE_ONNX=1` or
`MOTIONFORGE_REQUIRE_GPU=1` makes that prerequisite mandatory.

Low-level host-staged integrations can use `fluxen::inference::InferenceNode`,
`TensorBinding`, and `OnnxExternalExecutor` with `SegmentedExecutor`. The model-bound
`OnnxModel::inference()` builder remains the normal graph-construction API; these adapter types are
for hosts that explicitly own segmented execution and its synchronization boundary.

The optional CUDA zero-copy proof boundary is exposed as
`fluxen::inference::{CudaZeroCopyRuntime, CudaZeroCopyCertificate, CudaZeroCopyError}` and
is also available through `fluxen::graph` for graph/runtime integrations. Runtime discovery
is provider-specific and does not manufacture a CUDA device, load a missing provider, or import
wgpu allocations. Normal discovery returns an explicit unavailable result when the CUDA provider
runtime is absent; `MOTIONFORGE_REQUIRE_ZERO_COPY=1` turns that result into a typed failure.
`CudaZeroCopyCertificate` can be issued only after an adapter supplies matching CUDA device and
allocation identities, provider I/O-binding capabilities, shared leases, backend/provider CUDA
event completion, and a zero-host-copy report. The certificate is not evidence that the current
wgpu host-staged path is zero-copy: that path deliberately reports its readback/upload copies.
The checked-in CUDA contract test uses synthetic capability values to validate rejection and error
propagation; real CUDA provider/device execution is an environmental prerequisite and is not
claimed by the default build.

### ONNX migration before 0.1

The old adapter-shaped ONNX API is no longer part of the normal `fluxen` facade. Migrate
callers as follows:

- `InferenceNode::new(...).add_to_graph(...)` becomes
  `model.inference().input(...).output(...).attach(&mut graph)`;
- manual `ModelDescriptor` and `TensorBinding` construction becomes model-bound builder input and
  output declarations;
- single-input direct execution becomes `model.run("input", &tensor)`;
- runtime plans, caches, ABI values, and staging executors are no longer application concerns.

The model-bound builder is also the atomic graph boundary: invalid input or output declarations
are rejected before graph resources are committed.

`onnx-coreml` is a separate opt-in feature: it registers ONNX Runtime's CoreML execution
provider only for an explicit CoreML request after runtime capability discovery. CoreML remains
host-staged with one input and one output copy; it is hardware-accelerated provider selection,
not device interop or zero-copy.

### HSL object selection

`fluxen::algorithms::HslThreshold` declares a graph compute pass producing an opaque binary RGBA8 mask. Hue ranges use degrees and can wrap across zero; saturation and lightness use normalized inclusive ranges. Selection uses floating-point HSL from encoded RGB and does not guarantee OpenCV integer rounding parity. The graph remains responsible for execution; `examples/object_marker` demonstrates the mask. This operation alone does not extract objects or perform autosplit.

`fluxen::algorithms::GaussianAdaptiveThreshold` adds an inverted local Gaussian threshold pass with clamp borders, a radius of 1–15 and an offset in 8-bit luminance units. It computes floating-point luminance and weights; OpenCV rounding equivalence is not asserted. The direct 2D kernel has work proportional to the neighborhood area and has not been benchmarked.

`BinaryMorphologyConfig::add_elliptical_to_graph` lowers binary morphology with rounded elliptical row extents and supports primitive, opening, closing, gradient, top-hat, and black-hat transforms. It uses the existing border, channel, and alpha policies.

With the `scientific` feature, `fluxen::scientific::fill_holes` fills host masks using four-connected exterior background. `object_contours` extracts eight-connected external polygons in pixel-center coordinates, omits nested contours, simplifies them and filters polygons below three square pixels. GPU-produced masks require explicit readback and conversion to `BinaryMask`. Vertex parity with AS/OpenCV is not guaranteed.

GPU object segmentation primitives are available in `fluxen::algorithms` as graph builders:
`add_object_distance_to_graph`, `add_object_peaks_to_graph`, `add_object_components_to_graph`,
`add_object_marker_fallback_to_graph`, `add_object_watershed_to_graph`,
`add_object_watershed_to_graph_until_converged`, and
`add_object_fill_holes_to_graph`. Their work stays in the supplied `RenderGraph`. Distance is
exact Euclidean in floating-point precision rather than OpenCV's mask-5 approximation; its alpha
channel carries the foreground mask. The peak stage uses Gaussian sigma 1 and elliptical local
maxima. Component propagation uses a caller-supplied finite iteration budget; the low-level
watershed builder does too, while the `ObjectMarkerNode` path continues bounded chunks through
`GraphSession`. Checked buffers expose convergence, and callers must reject nonzero statuses. A
failed hole-fill component check returns a black image plus a nonzero status, not a valid empty
result. The synchronous
four-connected watershed uses explicit boundaries and preserves foreground extent; it is not an
OpenCV queue-equivalent implementation. `examples/object_marker` demonstrates the graph and
checks its final result. The direct distance scans and quadratic-radius neighborhood, as well as
single-invocation convergence reductions, have not been benchmarked for production-scale images.
Runtime repeat chunks keep graph size independent of the full convergence bound; the matched
performance impact of status readbacks has not been measured. `add_object_contour_edges_to_graph` emits directed
pixel-cell boundary edges into a fixed-capacity GPU buffer, computes successor cycles, canonical
IDs, ranks, and lossless corner compaction on GPU. The graph sizes its resources from the checked
image extent; execution remains bounded by the selected backend's per-buffer and total memory
limits. The wgpu backend reports a typed storage-limit error before creating an unsupported buffer.
Internal ping-pong records pack edge state into successor indices and use three `u32` words
per edge slot; the final two-word-per-slot wire format is unchanged. `add_object_label_contour_edges_to_graph` uses the same pipeline with a converged watershed
label buffer and returns separate rings for each foreground label. Include the contour buffer and
label buffer in one ordered graph output batch, then call
`GpuObjectContourEdges::decode(edge_words, Some(label_words))`. Binary masks use
`decode(edge_words, None)`. For finalized canonical watershed labels, the
`add_object_label_contour_edges_from_labels_to_graph` variant omits the image texture and requires
converged labels: background `1`, object labels greater than `1`, optional watershed-boundary
sentinels `u32::MAX`, and a trailing zero status word. The builder validates descriptors, not label
contents. Decoding validates records and serializes GPU-computed geometry and
order, then computes signed integer area from the returned cell corners. It does not infer or repair
geometry. Both paths include hole rings and use cell-corner
coordinates; diagonal foreground cells remain separate rings. The decoder accepts the fixed-slot
wire format and the versioned compact record format used by the paged session's sparse route when
its host-known edge bound is below the fixed output capacity. Compact output
keeps the same cycle/rank/slot semantics; `byte_len` remains the conservative maximum for caller
preflight, while the actual readback can be shorter. The old pixel-center external and
label polygon builders were removed. This pre-1.0 migration changes geometry and returns all rings
instead of only external polygons; callers must migrate to the new graph builders and update
expected winding/area semantics. OpenCV vertex parity and universal artifact freedom are not
claimed. The pre-0.1 `GpuObjectContourEdges.buffer` wire format changed from three to two `u32`
words per pixel-side slot; consumers that inspect or serialize this low-level buffer directly must
update their record stride. `GpuObjectContourEdges::decode` and `GpuContourRing` retain their
semantic contract. On the current adapter, the Object Marker full-HD examples complete at 377 ms
(sparse objects) and 570 ms (grid islands) with contours enabled; see the benchmark section for
readback sizes and measurement conditions. These local measurements are not real-time guarantees.

Callers that already own finalized labels and have enumerated their boundary slots on the host may
use `fluxen::algorithms::add_object_label_contour_edges_sparse_slots_to_graph`. It requires a
strictly increasing list containing every directed boundary side for labels greater than one,
excluding `u32::MAX` emitters, with four slots per pixel in up/right/down/left order. The descriptor
and ordering are checked before graph mutation; GPU validation rejects incomplete lists as a typed
edge-state error and the decoder publishes no partial rings. This route uses compact active-edge
scratch and a versioned output record buffer. `ObjectMarkerPaged` applies the same route
automatically only to Full HD-or-larger frames with a bounded low-perimeter list; other masks keep
the fixed-capacity solver. Its high-level API and decoded contour semantics do not change.

The low-level iterative component and watershed graph builders accept budgets of 1 through
`MAX_OBJECT_GRAPH_ITERATIONS` (4096); larger or zero values return
`ObjectThresholdError::InvalidIterationBudget` before adding passes. The high-level watershed node
uses that same bound for its initial chunk, then lets `GraphSession` repeat a fixed-size GPU chunk
until the status becomes terminal. This bounds graph construction while GPU execution time still
depends on mask topology and the number of propagation rounds.
`add_object_watershed_to_graph_until_converged` declares the same runtime continuation region for
custom graphs; automatic continuation requires `GraphSession`, while direct executor use runs the
declared initial and repeat chunks once and must inspect the status itself.
