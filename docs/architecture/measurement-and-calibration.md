# Pixel Measurements and Application Calibration

**Status:** the library already exposes several scientific measurements. The manual ruler, annotation editor, calibration profile management and measurement overlays described here are proposed application systems.

## Separate coordinates and values

A scientific viewer uses at least three coordinate spaces:

1. **Source pixel coordinates:** coordinates in the selected image plane, independent of zoom, pan, device pixel ratio and viewer layout.
2. **Viewer coordinates:** canvas/screen coordinates after display transform, pan, zoom and UI scaling.
3. **Calibrated coordinates:** a user-facing physical coordinate system derived from an explicit calibration profile or explicit imported acquisition metadata.

The inverse viewer transform maps pointer positions back into source pixel coordinates. All stored annotations and measurements use source coordinates. Zooming, panning or resizing the window must not change a measurement.

Use a declared pixel coordinate convention. A useful geometry convention treats pixel `(i,j)` as covering `[i,i+1) × [j,j+1)` with its sample center at `(i+0.5,j+0.5)`. Drawing tools may collect subpixel edge coordinates; mask/object measurements use discrete sample counts and pixel centers. Clipping and inclusive/exclusive ROI behavior must be consistent and documented per geometry operation.

## Measurement service

The application measurement service owns:

- line, polyline, rectangle, ellipse, polygon and point annotations;
- association to project, dataset/source identity and optional series/T/C/Z plane scope;
- annotation IDs, style/visibility, comments and calibration references;
- measurement display and editing gestures;
- conversion of pixel-domain values to the selected output unit;
- serialization, undo/redo and export fields.

The service does not alter source pixels. Viewer overlays are presentation data. Manual annotations are project/document objects, not graph passes unless a future operation intentionally rasterizes them into a graph mask.

### Pixel-domain values

Keep pixel results available whether or not calibration exists:

| Measurement | Pixel-domain value | Notes |
|---|---|---|
| Point | `(x, y)` px | Source-plane coordinates |
| Line | Euclidean length in px | `sqrt(dx² + dy²)` |
| Polyline | Sum of segment lengths in px | Vertex order is persisted |
| Rectangle | Width, height in px; area in px² | Edge convention is explicit |
| Ellipse | Major/minor axes in px; area in px² | Fit/model and edge convention are explicit |
| Polygon | Area in px², perimeter in px, centroid in px | Polygon orientation/self-intersection policy must be defined |
| Segmented object | Pixel count, centroid, bounds and pixel perimeter | Discrete label geometry; exact for a fixed connectivity/boundary rule |
| Angle | Degrees or radians | Unit is explicit; angle is not a length calibration |

The current scientific `RegionTable` already exposes pixel area, centroid, bounds and perimeter alongside optional physical fields. It is a host/domain result today, not automatically a RenderGraph node.

## User ruler calibration

A manual ruler is evidence supplied by the user: two source-pixel endpoints and the known distance between them in a selected unit. It creates an application-owned, versioned calibration profile scoped to a source/series/plane or explicitly selected project scope.

For an isotropic ruler with pixel endpoints `p0`, `p1` and known length `L`:

```text
d_px = sqrt((x1 - x0)^2 + (y1 - y0)^2)
scale = L / d_px                  # selected length unit per source pixel
length_user = length_px * scale
area_user = area_px2 * scale^2
```

Validate that the measured pixel length is non-zero and the entered length is finite and positive. Keep the original pixel value and expose the calibration profile ID/source beside the converted value. Never use viewer zoom, display resolution or a default constant as calibration.

One ruler determines one isotropic scale. It cannot establish independent X/Y spacing, image rotation, shear, lens distortion or a 3D Z scale. A future anisotropic model needs independent axis references or enough point correspondences to fit a declared transform, with residual/error and confidence shown. Until such a fit is validated, reject or explicitly label unsupported geometry rather than guessing.

### Calibration provenance and precedence

A profile stores the source identity/fingerprint, scope, ruler endpoints, known value/unit, method/model, author/time, optional residual/confidence, and version. If the source contains acquisition spacing (for example OME metadata), preserve it as imported metadata. A user override creates a separate profile and never silently rewrites that source metadata. The UI states which profile supplied each calibrated result and when an override applies.

The project may have several profiles (per image, series, channel or plane). Resolution follows an explicit precedence rule and returns an unresolved result when no unique applicable profile exists. Unit conversions use an explicit dimension-aware unit registry; incompatible dimensions fail with a typed diagnostic.

## Boundary with MotionForge core

The manual ruler/profile registry and annotation UI are app-only. They are not passed to `RenderGraph`, stored in `Frame`, or used to mutate processing parameters. For manual annotations, the app converts pixel geometry after the pixel measurement is produced.

There is a real current-code distinction to preserve:

- `PhysicalCalibration` is exported from `motionforge::scientific`/`motionforge::dataset` and currently lives in `motionforge-core` (`crates/core/scientific.rs`).
- `DatasetDesc`, `RegionTable`, volume region tables, registration and spacing-aware scientific algorithms may consume explicit physical spacing/calibration values.
- The user-requested ruler profile is not currently implemented and should not be conflated with these source/algorithm values.

Do not claim that MotionForge currently knows nothing about calibration. If the product requirement later means removing every calibration type from the library, that is a separate breaking pre-1.0 architecture migration: move source metadata ownership to adapters/host, make core object geometry pixel-domain, revise spacing-aware algorithm contracts, update numerical evidence/tests and provide migration notes. This document only sets the application ruler boundary; it does not silently deprecate current public APIs.

For algorithmic measurements intended to compose with downstream operations, a future capability must declare its graph input/output boundary and resource type. A manual viewer measurement remains application support. Do not invent a fake GPU node for a host-only table helper.

## Future acceptance contracts

- Pixel fixtures: a known line, axis-aligned and rotated rectangle, ellipse and polygon produce expected pixel geometry; object-label area/counts are exact.
- Calibration fixture: ruler of known length converts line length and area correctly; missing calibration yields px/px² only.
- Anisotropy: unequal X/Y calibration is either handled by a tested transform or rejected as unsupported; one diagonal ruler must not silently prove isotropy.
- Viewer transform: changing zoom, pan, DPI or window size leaves source-pixel geometry and calibrated values unchanged.
- Scope/provenance: switch dataset/series/plane and verify the correct profile or unresolved state; override does not mutate imported metadata.
- Numerical outputs: exact discrete pixel counts; floating geometry tolerances are operation-specific and recorded in [`numerical-validation.md`](../numerical-validation.md) when implementation begins.
