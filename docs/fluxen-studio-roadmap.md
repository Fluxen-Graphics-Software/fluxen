# Fluxen and Fluxen Studio product roadmap

The goal is to let a compositor finish a shot, revisit any decision and
deliver the same result from the saved graph. Start with a handheld screen
replacement. Then reconstruct a moving camera and attach a virtual sign to a
wall. Both shots must survive a correction after the first export.

This is a proposed sequence. The [Fluxen 1.0 plan](roadmap-1.0.md) governs
library stability. Studio can ship useful workflows as their dependencies
qualify. Camera reconstruction and the UI redesign do not gate library 1.0.

## Mandatory engine ownership

The [Fluxen boundary](../AGENTS.md#mandatory-fluxen-studio-boundary) is a
condition for every Studio integration and release. A standalone consumer
using only `fluxen` must be able to execute every computational operation.
Studio owns the editable graph, controls, project state and orchestration.
For each operation verify its public contract first, then bind the adapter,
remove any local duplicate and compare results on the same pinned inputs.

Existing local computations are migration obligations. Audit point tracking,
region proposals, recovery, analysis, camera solving, scene geometry, card
and depth rendering, compositing, media transforms and animation evaluation.
Do not extend an unmigrated path. A proposal or test oracle is not proof of
public support.

## Starting point

- Fluxen has graph composition, session execution, masked blending, projective
  sampling and [planar fitting](public-api.md) for 4–32 eligible pairs.
  The fit reports directional residuals and rejects ambiguous support.
- Studio uses the public planar fit, point analysis, camera reconstruction,
  radial warp and perspective rendering operations. It has an Animation panel
  and typed parameter curves, a separate projection camera for each card,
  and independent color and depth outputs.
- The editable animation, radial warp and projector examples exercise those
  paths. The five-frame Camera Shot study measures twelve features from PNG
  images and keeps three landmarks outside the fit. The Studio fixture
  repairs a lost interval, places a card, reopens the graph and compares the
  GPU preview with a numbered PNG export. Next combine this workflow with
  calibrated footage, projection and redistortion.
- The [public Viewer operations](../crates/fluxen/tests/viewer.rs) keep the
  free camera separate from the render camera. [Review and repair](../crates/fluxen/tests/point_repair.rs)
  preserve manual anchors. The Inspector and the free scene share a landmark
  selection. A pose gap hides the current camera and leaves the measured
  cloud available for inspection.

## Next implementation milestones

The current priority is a shot with a moving camera, animated optics and
several image layers. Complete each workflow through the public Rust API,
an editable graph, media output and a repeatable project fixture.

| Order | Workflow | Acceptance |
| --- | --- | --- |
| 1 | Animation editor | Show every curve, the graph selection or pinned channels. Edit several keys with one undo. Sample held, linear, eased, smooth and custom cubic segments identically in the graph, Inspector, Viewer and exported frames. Open legacy projects with unchanged linear values. |
| 2 | Large node graphs | Offer expansion when Fit cannot show every card. Restore the original layout and camera after a visit. Check a folded group, a visual frame and the 12-input Camera Solve in a compact workspace. |
| 3 | Track repair | Review confidence, coverage and outliers across time. Jump to a suspect frame, correct or reanalyze a bounded interval and retain manual anchors. Verify cancellation and undo against the accepted data. |
| 4 | 2D and 3D Viewer | Switch using the Viewer toolbar or V over the Viewer. Preserve frame, selection, 2D pan and zoom and free 3D view separately. Inspect the scene without modifying the render camera. |
| 5 | Camera inspection | Draw the solved camera path, sparse points and reprojection errors. Link an observation to its tracker. Check a card anchored to measured points from a second view and show gaps in the solve. |
| 6 | Float compositing | Admit the live EXR branch against its memory budget before decoding pixels. Inspect a selected plane, compare two previews and verify that display changes preserve the linear output. |
| 7 | Integrated shot | Reopen the project, seek out of order, render with required GPU coverage and compare Viewer and Write. Verify the macOS bundle with the same project. Record platform coverage for each window behavior. |

The first end-to-end target ties these milestones together. Start from Read,
repair a lost observation, solve the camera, inspect the scene, place a card
and render the composite. Add the first four generators from the
[everyday toolset](#expand-the-everyday-toolset) as an independent study
that can run without an external plate. Longer-term capabilities in that
section remain separate deliverables with their own acceptance examples.

The next animation tools share the same key selection. Add a dope sheet
for timing, paste at the playhead, range scaling, repeat and offset cycles.
Use the [Houdini channel list and views](https://www.sidefx.com/docs/houdini/ref/panes/animeditor.html)
and [Nuke parameter animation](https://learn.foundry.com/nuke/content/getting_started/using_interface/animating_parameters.html)
as workflow references. Switching views should keep selected keys and the
active time range. Curves that feed several targets should move once.

### Viewer and tracking acceptance shot

1. Open a plate with measured tracks. In 2D, review a source frame and
   the rendered composite. Select a tracker and step to a low-confidence
   observation. Show its status and residual separately.
2. Switch to 3D from the same Viewer. Show the scene, camera frustum,
   trajectory and measured points in the same time domain. Preserve the
   selected track identity across the 2D observation and 3D point. Identify
   unavailable poses and missing observations at the current frame.
3. Orbit, pan, dolly and frame the selection in a local inspection view.
   Return to the saved 2D framing. A free inspection must preserve the
   authored camera, Viewer links, render inputs and undo stack. Keep V over
   the node graph assigned to routing. Ignore the shortcut while typing,
   manipulating a handle or using a modal dialog.
4. Inspect a card projected through the solved camera in both views.
   Correct a track or reanalyze an interval, revisit its reprojection
   and compare the held-out plate positions before and after correction.
   Check that undo restores the prior observations and render.
5. Reopen the graph. Compare Viewer and exported color for the same frame,
   then inspect depth and verify that it retains linear scene distance.
   Record measured error, dropped or excluded observations and unavailable
   frames for each shot. Keep synthetic and real-plate evidence distinct.

Use an identical input, output resolution, range and review checklist when
comparing products. Track completed artist actions, corrective edits, failure
recovery, render accuracy and playback cost. Reference workflows include
[3D Viewer navigation](https://learn.foundry.com/nuke/content/comp_environment/usd-3d-comp/viewing-scene.html),
[solve inspection](https://learn.foundry.com/nuke/content/comp_environment/cameratracker/viewing_solve_data.html)
and [solve repair](https://learn.foundry.com/nuke/content/comp_environment/cameratracker/troubleshooting_solves.html).
Label a comparison as measured only after running the same shot in both
products. Until then, record the documented workflow and local evidence.

## Product rules

| Owner | Responsibility |
| --- | --- |
| Fluxen | Reusable math, image operations, resource limits, execution and independent numerical references. Expose capabilities through the public facade. |
| Studio document | Stable node IDs, typed ports, time, authored parameters, analysis results, dependencies, history and migrations. Keep the document independent of UI and GPU handles. |
| Studio render adapter | Translate the requested branch into a Fluxen graph, validate capabilities and map failures back to the originating node, port and frame. |
| Studio editor | Present the same graph through the canvas, Viewer, Inspector, timeline and curve editor. Navigation and layout remain local. A change to output pixels must have a visible graph representation. |

Use **one editable graph per composition**. A guided action can insert and
connect several nodes after showing the proposed changes. One undo reverses
the whole action. A group exposes real ports and can be opened to inspect
the wiring. Analysis is explicit, cancellable and revision-bound. Playback
uses accepted results. Opening a project or seeking never starts a solve.

### Connections and collections

An operation gets its inputs from the visible graph. For example, wire
Read Video to Auto Tracker, then its Tracks output to Camera Solve. The
Viewer may display another branch. A command that promises to connect a
node either makes that connection in one edit or identifies the incompatible
input without creating a node. A deliberately placed draft remains editable.

Use a single wide input for interchangeable contributions. Camera Solve
should accept both individual Tracker outputs and Auto Tracker collections
on **Tracks**. Show source and usable track counts, reveal each producer,
and support removing one connection without replacing the others. Explain
duplicates, incompatible clocks and capacity limits. Named corners, foreground
and background keep their own sockets because swapping them changes the result.
Verify saved legacy edges, mixed sources, undo, reordering where meaningful,
and the connected result through the Inspector, Viewer and Write.

## 1. Redesign the entire interface

Prototype the new interaction model in the existing native shell. Keep
Compose, Track, Grade and Tools as layouts over one document. Test the
design with a screen replacement before extending it to every node.
Use the [seven-session plan](studio-redesign-sessions.md) for the first cycle.

### Visual language

Give Studio a custom egui theme and a recognizably consistent set of
controls. Define shared typography, colors, spacing, strokes, radii and
interaction states in the application style. Use custom painting for graph
cards, typed ports, wires, the grid and tracking overlays. Keep the active
path, selection, keyboard focus and pending edits distinguishable at a
glance. Review annotated mockups before implementing the theme and compare
native captures at several display scales against the approved design.

Design the application as a single workspace. Establish typography,
spacing, panel surfaces, icons, focus rings, control density and motion
for every screen. Use a neutral surround for color judgment. Reserve
strong accents for selection, active connections and actionable faults.
Apply the same rules to menus, dialogs, the node picker, tool browser,
timeline, scopes, progress and recovery. Review normal, compact and
high-density layouts, including disabled, pending and error states.
Support reduced motion and keyboard navigation throughout.

### Functional window header

Replace the standard title bar and the existing workspace strip with one
custom egui header. Keep a visible drag region around the project title.
Use native window movement on primary drag. Reserve independent hit areas
for window controls, menus and other actions. A drag beginning on a control
must never move the window. Preserve platform behavior for resizing,
minimizing, maximizing, full screen and closing with unsaved work.

Show the project name and edited state, workspace selector, project
commands, command search and current job progress. Let the artist locate
the active Write node and inspect or cancel its job. Keep explicit output
actions on the graph. In narrow windows collapse secondary commands into
an accessible menu before reducing the drag area. Keep all actions
reachable by keyboard and show the full path on demand.

Test the header on native windows with long filenames and active jobs.
Check dragging across displays with different scaling, double-click,
focus changes, window edges, full screen, unsaved edits and cancellation.
Verify that a header gesture cannot select a node or move a panel.

### Graph navigation and editing

Treat graph navigation as a primary editing task. The current canvas
combines vertical scrolling and zoom input, anchors zoom at the pointer
and can stretch the horizontal projection in a shallow pane. Compare
this baseline with a uniform camera and an independent compact layout.

| Interaction | Proposed behavior | Acceptance |
| --- | --- | --- |
| Wheel and pinch | Zoom around the pointer or gesture centroid. Normalize input by device. Apply each physical gesture once. | The anchored world point stays within one logical pixel through repeated zoom cycles, including at limits. |
| Pan | Use two-finger translation, middle drag or Space and primary drag. Preserve empty-canvas drag. | A pan starting on a card or port with the pan modifier moves only the camera. Releasing the modifier mid-gesture retains ownership until release. |
| Frame and return | Fit all, fit selection, center the active node and return to the previous view. Allow direct input to interrupt animated framing. | Resize, layout changes and Back preserve context. No unexpected fit after manual navigation. |
| Move nodes | Keep the grabbed point under the pointer. Move selected and folded members together. Preview alignment and allow free placement. | Preserve relative positions across zoom levels. One undo restores the group. Escape restores the exact start state. |
| Edge scrolling | Pan near the edge while moving nodes, drawing a wire or selecting a region. Recompute the target in the current projection. | Release outside, focus loss and cancellation leave no stuck drag or unintended connection. |
| Detail and hit testing | Switch between overview, editing and fine detail with stable thresholds. Use the same geometry for painting, picking and wire endpoints. | Ports remain identifiable at low zoom. Test overlapping targets, long labels, folded groups and narrow panels. |

Measure mouse and trackpad behavior separately on native hardware.
Record input traces, anchor drift, accidental edits, dropped frames
and presentation latency. Replay small, dense and deep graphs at several
display scales. Navigation must leave document history, render revisions
and exported pixels untouched. Moving cards changes layout only.

### Shot workspace

- **Viewer.** Give the image the largest area. Keep the viewed output pinned
  while another node is selected for editing. Show both names and the frame.
  Offer a temporary full-screen view, A/B comparison, channel inspection
  and a direct path back to the edited node. Draw handles in image space
  and keep their hit areas usable at any zoom.
- **Graph.** Use a quiet neutral canvas, readable titles, consistent port
  positions and restrained accents for selection, active paths and faults.
  At low zoom show topology and names. Reveal controls on approach.
  Distinguish port types by shape and label as well as color. Preview
  compatible connections, insertion on a wire and the impact of deletion.
- **Inspector.** Keep common controls first. Reveal advanced parameters,
  units, defaults, animation and source links on demand. Show whether a
  value is local, driven or overridden. Drag for coarse edits, use a modifier
  for precision and allow direct numeric entry. Escape restores the start
  value. A completed gesture creates one history entry.
- **Time.** Align the playhead, keys, track gaps, cached ranges and error
  markers. Selecting a marker opens the corresponding frame and control.
  Preserve the user's zoom, selection and context when switching layouts.
- **Feedback.** Distinguish the requested frame from the last displayed
  frame during a seek. Show proxy scale, stale analysis and progress at the
  affected node. An error should identify the first repairable input and
  provide a route to it. Keep the graph editable during analysis.

**Acceptance.** Record the existing workflow first. Give artists the same
plate and task in both versions. Measure completion, time to first correct
preview, wrong connections, recovery time and help requests. Test keyboard
and pointer paths, narrow windows, high-density displays and long names.
Require a successful correction, undo and reopen with identical output.
Choose the layout after observing where people lose context.

### Graph organization and reusable networks

Studio already supports disjoint groups with real boundary ports and flat,
versioned tools with promoted controls. Extend these workflows in three
steps. Keep visual organization, graph ownership and reusable definitions
explicit in the editor and in saved projects.

1. **Frames and notes.** Add named, resizable frames with a tint, title and
   optional description. Move a frame with its members or resize its
   boundary independently. Preview membership changes before committing.
   Add editable sticky notes with a title, multiline text and an optional
   anchor to a node, frame or connection. Keep notes readable on zoom,
   searchable and visible on demand. Save them with the project. Copying,
   deleting or moving annotations must leave graph evaluation unchanged.
2. **Nested groups.** Turn a selection into a single group node with named,
   typed inputs and outputs. Enter it by double-click or keyboard. Show
   the path to the root and preserve camera, selection and scroll per level.
   Allow groups inside groups. Support moving a branch into or out of
   a group, preview all affected wires and undo the operation as one edit.
   Preserve shared sources, distinct sockets, fan-out and the pinned Viewer.
3. **Interface nodes.** Create Input and Output nodes inside a group from
   the node picker. Each Input exposes one inlet on the parent card and
   supplies a typed value to internal consumers. Each Output accepts one
   internal source and exposes one outlet with external fan-out. Create
   as many as needed. The internal nodes own the external interface.
   Set the signal type, name and order on each node. Show the same port
   in the parent Inspector with a direct jump to the defining node.
   Offer supported signals such as Image, Float Image, Mask, Time, Track,
   Camera, Geometry, Scene and Depth. Distinguish signal types from
   socket roles such as foreground and background.
4. **Promoted parameters.** Select a control inside a group and expose it
   on the parent Inspector. Allow promotion through multiple levels, with
   a stable target, display name, unit, default, range, ordering and optional
   section. Show the source path, animation, driver and instance override.
   Jump to the source or reset the override from the parent. Make driver
   conflicts explicit. Keep the binding valid through renames and copies.
   Review broken bindings before removing or upgrading a group.

Use stable interface IDs independent of display labels and row order.
Renaming or reordering preserves existing wires. Changing type or removing
a connected interface node previews affected internal and external links
before one atomic edit. Reject incompatible connections and require an
explicit conversion node when needed. Cancel preserves the old interface.
Expose disconnected required inputs and unresolved outputs on the group
card. When grouping an existing selection, generate interface nodes from
crossing edges and preserve each binding. Keep distinct inputs distinct
even when they share a producer. Preserve fan-out from a single output.

Start with a local editable group. Offer an explicit conversion to a
versioned tool after the nested document contract is stable. Validate
recursion, maximum depth, expansion size and dependency cycles before
admission. Lower the reachable network through the existing render adapter.
Keep group and instance paths available for diagnostics. Preserve the
flat project reader and define migration before saving nested projects.

**Acceptance.** Wrap the two screen replacement pins, matte and Merge
in a nested group. Promote the fit threshold, opacity and exposure.
Trace a control from the root to its source and back. Add a note about
the occluded frame. Compare output before grouping, after grouping,
after an override and after undo. Verify independent instances, copies,
shared inputs, missing targets, cancellation, save and reopen, and
headless parity. Moving a frame or note must leave pixels and render
keys unchanged. A promoted edit invalidates only affected branches.
Create two image inputs, one mask input and two outputs for clean and
held composites. Rename and reorder them, then try to change a connected
image input to a mask. Verify the affected links, cancellation, undo,
interface identity after reopening and the result at both Write nodes.

## 2. Finish the screen replacement

Use the Studio screen replacement examples and QA fixtures as regression
cases. Add a real handheld shot with a reflection, an occluding hand,
motion blur and a temporarily lost feature. Keep the clean reference frame
and a set of independently marked checkpoints.

1. **Select and track.** Start from Tracker and PlanarPin. Add region
   selection, automatic feature suggestions, forward and backward analysis,
   exclusion masks and a review strip for suspect frames. Keep match
   confidence separate from geometric agreement.
2. **Repair.** Show a trail, the observed and predicted positions, and the
   residual for each point. Let the artist replace a key, exclude a point
   for a range or retrack from a trusted frame. Preserve manual anchors.
   Preview the affected range before accepting a replacement.
3. **Apply.** Reuse the accepted motion for stabilization, match move,
   corner pinning and mask attachment. Keep sampling direction and
   reference frame explicit. Show the source and destination grids.
4. **Match the lens.** Qualify calibrated undistortion and redistortion
   independently. Put the operations on visible branches with explicit
   output bounds, sampling and edge coverage. Use the same calibration for
   measurements and pixels. Restore the plate geometry before final delivery.
5. **Finish.** Combine the inserted image, original reflections and animated
   foreground holdout in scene-linear space. Add edge treatment, blur and
   grain matching as editable nodes. Compare against the original and
   route the final branch to Write.

**Acceptance.** A false high-confidence match must be inspectable. A lost
point or two equally supported motions must produce a clear recovery path.
Verify held-out screen corners in full-resolution pixels, both warp
directions, occlusion edges and the saved result after a track correction.
Cancel halfway through analysis and confirm the accepted tracks survive.

## 3. Expand compositing and animation

Build the tools in the order the first shot needs them. Use explicit
image, mask, scalar and time connections. Each new operation needs a
preview, a saved example and an independent output reference.

| Workflow | Proposed additions | Proof |
| --- | --- | --- |
| Roto and paint | Animated spline shapes, per-point feather, tracked offsets, holdouts, clone and clean-patch strokes | Repair an occlusion over a range without changing unrelated frames. |
| Keying | Screen sample, core and edge mattes, despill, matte cleanup and light wrap | Preserve fine hair, semitransparent edges and foreground color on two backgrounds. |
| Color and channels | Explicit input and display transforms, float grading, named EXR planes, channel math and scopes | Preserve highlights, alpha and depth through a round trip. Changing the display leaves Write unchanged. |
| Motion and time | Curve tangents, range edits, retiming, optical flow with occlusion diagnostics and motion blur | Verify cuts, reverse playback, held frames and random access against sequential playback. |
| Reuse | Searchable tools with promoted controls, versioned instances, previewed upgrades and dependency tracing | Transfer a shot setup to another project and replace its plate without losing bindings. |

### Depth and lens workflows

Prioritize these two connected workflows alongside float compositing. Keep
pixel operations, camera math, sampling rules and reference implementations
in Fluxen. Studio owns graph bindings, gestures, undo and file selection.

1. **Use the same depth throughout the graph.** Route Render 3D depth and a
   selected EXR Z plane through typed Depth sockets. Use positive linear
   camera distance in meters for rendered hits and zero for a miss. Require
   an explicit conversion for other conventions. Preserve the Float Z
   samples through Write, including on repeated or reverse seeks. Depth
   Display controls only the preview. The Viewer should report the actual
   sample under the cursor at any zoom or pan.
2. **Composite by depth.** Build a feathered range matte and a Z Merge that
   keeps color, coverage and nearest valid depth together. Define ties,
   missing depth and masked pixels explicitly. Verify two intersecting
   layers and a transparent foreground against independent sample values.
3. **Pull focus with ZDefocus.** Connect Image, Depth and an optional Mask.
   Pick focus in meters from the Viewer, keyframe it and bound the blur
   radius in pixels. Verify two cards exchanging focus, a thin foreground
   silhouette over a bright background, a zero radius and a masked bypass.
   Use the same focus curve during playback and Write.
4. **Work in corrected lens space.** Apply one calibration to Undistort,
   track and solve the corrected plate, then composite and Redistort to
   sensor space. Create a matching inverse node without rerouting other
   consumers. Make lens direction, principal point, focal scale, distortion
   and raster dimensions explicit. Check fit residuals on held-out marks.
5. **Exchange distortion maps.** Generate a reusable ST map in each
   direction with a declared pixel-center and UV convention. Validate
   identity, off-center optics, positive and negative distortion, borders,
   invalid rays and an EXR round trip. Track the valid area when working
   with overscan. Compare positions on the original plate after reopening.

Use the five-frame generated shot for reproducible placement and export.
Keep automatic tracking of photographed parallax as a separate acceptance
case. Record accepted and missing tracks per view, the chosen baseline and
reprojection and pose errors against calibration unavailable to the fit.
An unsuccessful solve remains a recorded failure even when tracking alone
returns enough points.

### Expand the everyday toolset

Develop these three workstreams alongside the moving-camera shot. Each
operation starts with a public `fluxen` contract and an independent consumer
test. Studio provides the graph controls, presentation and project history.
Keep these milestones visible until each saved example reopens and its
preview and headless output agree on the same frame.

#### 1. Generators and branch composition

| Order | Nodes | Acceptance |
| --- | --- | --- |
| 1 | Constant, Ramp, Noise, Checkerboard | Start with an empty graph. Choose the format, color and alpha explicitly. Test ramp direction, a one-pixel dimension, tile boundaries and repeatable Noise for a given seed and frame. |
| 2 | Text | Render a title with explicit font, fallback behavior, alignment and line spacing. Animate its placement and opacity. Reopen with missing fonts and surface the substitution before writing. |
| 3 | Switch, Dissolve | Select an input or animate a transition. Check exact endpoints, a mid-transition frame, missing inputs, alpha and which branches must be evaluated. |
| 4 | Copy, ChannelMerge | Copy named channels and combine channel pairs. Preserve untouched planes, declare missing-channel behavior and verify alpha association and data channels independently. |

The first self-contained study builds a background and title, animates the
reveal, switches between two variants and writes a numbered sequence.
Render the frames sequentially and in a different order without a source plate.

#### 2. Image processing and quality control

| Order | Tools | Acceptance |
| --- | --- | --- |
| 1 | Erode and Dilate | Bind the existing Fluxen morphology operation to mask controls. Check radius, border handling, a single-pixel feature and preservation of unaffected channels. |
| 2 | Glow and Bloom | Expose the existing [Fluxen effects](public-api.md#standalone-bloom) as distinct nodes. Confirm the supported pixel formats, highlight response, radius, borders and alpha using the same input in Studio and the library. |
| 3 | Histogram, waveform, vectorscope | Extend the existing full-frame RGBA8 histogram to selected regions and float inputs. Inspect the selected stream with explicit units, range and color space. Compare a gray ramp, color bars and over-range samples to independent values. Switching scopes leaves Write unchanged. |
| 4 | Pixel difference between versions | Align frame, dimensions and color space before comparison. Show signed pixel differences, absolute error and the number of changed pixels. Verify identical images and a single changed channel at a known coordinate. |

Use the same generated scenes to validate the Viewer, scope measurements
and exported pixels. Keep diagnostic gain and overlays local to the Viewer.
An exported difference must have an explicit graph output.

#### 3. Project and media management

| Order | Workflow | Acceptance |
| --- | --- | --- |
| 1 | Read source list and missing frames | Show each Read ID, path, media type, range, status and affected branches. Locate its node and list exact missing intervals, including first and last frames, without changing the playhead. |
| 2 | Batch relink with preview | Show old and proposed paths, detected formats, frame ranges and conflicts before applying. Preserve node IDs and wiring. Reject stale previews and incompatible media. Cancel without edits or undo the whole accepted batch in one step. |
| 3 | Autosave and recovery | Keep bounded recovery snapshots separate from the saved original. After an interrupted save, offer the latest valid snapshot and the original. Verify missing media, invalid snapshots and a full disk. Opening a recovery never starts a Write. |
| 4 | Multiple Write jobs | Queue several explicit sinks with frozen inputs, ranges and destinations. Preflight overlapping outputs and source aliases. Report missing frames, progress, cancellation and per-job failures. Retry a failed job without overwriting completed outputs. |

Exercise this workflow by moving a sequence with a missing frame, previewing
and undoing a path replacement, recovering an unsaved edit and sending two
Write nodes to separate destinations. Verify the surviving files and the
graph after each interruption.

## 4. Reconstruct a moving camera

The current Studio prototype recovers two calibrated views from 8–12
usable pairs and locates intermediate poses from six or more noncoplanar
landmarks. It renders up to four cards with a separate depth output.
Keep solver and rendering extensions in the public Fluxen API.
The first acceptance shot must demonstrate lens correction, camera solving,
scene alignment, projection and foreground occlusion on a real moving plate.

Use a static set with features at several depths and measurable camera
translation. Begin with known intrinsics and a fixed lens. Add focal
refinement and distortion estimation only after the calibrated case passes.
Keep object tracking as a separate solve with its own moving observations.

Proposed graph, with names subject to the node design review.

```text
Read + Time + Exclusion Mask → Feature Tracks → Camera Solve
Camera Solve → Point Cloud → Scene Align
Camera Solve + Scene Align → Camera
Scene Align + Texture → Card
Camera + Card → Render3D
Render3D.Image + Plate → Merge → Write
Render3D.Depth → Depth inspection
```

1. Track features across multiple frames. Review coverage, track length,
   moving objects and gaps. Choose a useful initial frame pair and show
   the available parallax.
2. Estimate camera poses and triangulate points. Refine the joint solution
   against image observations. Keep per-point and per-frame reprojection
   errors, rejected observations and the solve settings available for review.
3. Report insufficient baseline, pure rotation and planar ambiguity.
   Offer a rotation-only result where supported. Require an explicit
   scale reference before treating reconstructed distances as meters.
4. Show the camera path, frusta and sparse points in a 3D view beside
   the plate. Select a point in either view to inspect its observations.
   Set ground, origin, axes and scale. Allow manual constraints and a
   new solve with a comparison against the accepted version.
5. Attach a card to the wall, inspect it through the solved camera and
   composite its image and linear depth. Follow with mesh import,
   projection mapping, lights, shadows and object tracking.

**Acceptance.** Test known synthetic poses, a calibrated real shot and
degenerate cases. Measure pose error after alignment, held-out reprojection
error and visible drift at the wall corners. Report the distribution across
the shot. Check coordinate conventions, depth ordering, lens round trips
and the result after reopening. A low mean residual alone cannot qualify
the solve.

### Make placement immediate in 3D

Use a moving shot of a facade and a column as the acceptance task. The
artist should place a sign on the wall, check it from another viewpoint,
and see it pass behind the column. Keep the shot visible during the edit.

- Offer Image, 3D and Split in the same Viewer. Keep one playhead, a
  movable split, a shared selection and independent view transforms. The
  pointer chooses the pane for orbit, pan and zoom. Preserve graph shortcuts.
- Select a landmark on the plate or in the cloud. Highlight its peer,
  residual and track status. Frame it with one action. Fit and camera
  navigation must leave render settings and undo history intact.
- Use an ordered selection for the origin, positive X and floor. Show the
  proposed grid, axes, measured scale and reprojection before applying one
  editable Scene Align transaction. Explain missing, collinear or stale
  selections in place. Escape restores the previous view and selection.
- Place and adjust the object with constrained handles, grid snapping and
  numeric entry. Preview the result through the shot camera during a drag.
  Commit the gesture as a single undo step. Support a linked Axis, Plane,
  Box and imported meshes. Use Holdout geometry for occlusion before
  extending direct lights and shadow catchers.

Compare with the documented [3D Viewer](https://learn.foundry.com/nuke/content/comp_environment/3d_compositing/using_3d_viewer.html)
and [ground setup](https://learn.foundry.com/nuke/content/comp_environment/cameratracker/setting_groundplane.html).
Measure time to first correct placement, tool and view changes, corrective
actions, dropped input, feedback latency and drift after reopening. Compare
products only on identical tasks and media. Include a compact laptop and
a full work area, each with trackpad and mouse input.

## Shot-level comparisons and acceptance targets

Compare saved graphs, output frames and editability on the same source.
Treat the following as development targets. The references describe the
other products' workflows. Each Fluxen operation needs its own contract.

| Workflow | Current Studio boundary | Next verifiable result |
| --- | --- | --- |
| [NukeX camera tracking](https://learn.foundry.com/nuke/content/comp_environment/cameratracker/camera_tracking.html) | The point set is bounded to 12. Camera Solve uses known focal length, scale and undistorted input. | Select features over the shot, exclude moving subjects, refine multiple views, align a ground plane and anchor a card. Compare held-out reprojections across a measured sequence. |
| [NukeX lens distortion](https://learn.foundry.com/nuke/Content/reference_guide/transform_nodes/lensdistortion.html) | Radial Warp implements undistortion and redistortion with a known k1. Camera Solve accepts a centered corrected source. | Undistort for the solve, project onto geometry, restore distortion and compare the result against surveyed landmarks. Verify edge policy and coordinate direction. |
| [Nuke 3D and Deep compositing](https://www.foundry.com/products/nuke-family/nuke/features) | Four textured cards with optional independent projectors, one depth per pixel, flat EXR and a separate float composite path. | Import geometry and use a foreground holdout with the projected plate and depth. Then qualify ordered deep samples with a transparent occluder. |
| [Nuke 17 USD scene support](https://www.foundry.com/news-and-awards/foundry-releases-nuke-17-advancing-compositing-workflows) | The graph authors its own cameras and cards. | Import a mesh and animated camera with explicit units, coordinate basis and time sampling. Validate a saved scene before expanding interchange. |
| [Nuke curves and keyframes](https://learn.foundry.com/nuke/content/getting_started/using_interface/animating_parameters.html) and [Fusion spline editing](https://www.blackmagicdesign.com/uk/products/davinciresolve/fusion) | The Animation panel supports project-wide, selected and pinned channels, group edits and seven segment modes. A mixed camera and blur study checks 17 rendered frames against export. | Share selection with a dope sheet, copy a range at the playhead, scale timing and check cycle boundaries in a longer shot. |
| [Blender Cryptomatte](https://docs.blender.org/manual/en/4.3/compositing/types/mask/cryptomatte.html) | Flat EXR selects four channels. | Preserve named planes and metadata, select an object and verify coverage at transparent and motion-blurred edges. |

### What still blocks a complete shot

Compare single-shot compositing with Nuke and camera reconstruction with
NukeX. Track editorial conform, review and delivery across multiple shots
separately. A reference to another application describes a workflow to test.
The following priorities use Fluxen source and examples as the baseline.

1. **Finish a moving plate.** The saved camera study replays three frames
   of authored observations. The separate Camera Shot generator starts with
   five images and no saved track samples. Repeat the measured workflow
   with photographed parallax, occlusion and lens distortion.
   Mark manual corrections separately from automatically accepted points.
   Refit over the usable range and report missing frames, inlier count,
   median and p95 reprojection error in source pixels. Reserve landmarks
   outside the fit to measure drift. Compare the time and edits required
   to recover a bad span using the [CameraTracker tools](https://learn.foundry.com/nuke/content/reference_guide/3d_nodes/cameratracker.html).
2. **Keep an EXR shot editable.** The current Studio graph chooses four
   flat channels and has a limited float branch. Carry named render passes,
   windows, alpha association and metadata through transforms, grading,
   Merge and Write. Add [Cryptomatte picking](https://learn.foundry.com/nuke/content/reference_guide/keyer_nodes/cryptomatte.html)
   after the graph preserves IDs and coverage. Support project, input,
   working, display and output transforms using an explicit
   [OCIO configuration](https://learn.foundry.com/nuke/content/comp_environment/configuring_nuke/using_ocio_config_files.html).
   Compare negative values, highlights above one and untouched data channels
   before and after a Viewer change and an EXR round trip.
3. **Finish difficult edges.** Studio has a polygon mask with uniform
   feather and a color-distance key. Add animated spline masks, tracked
   shape transforms, paint and clone strokes, core and edge mattes and
   spill control. Compare hair, motion blur and a moving foreground
   obstruction on two backgrounds. Include frame-by-frame correction,
   undo, random seeks and export. Use [Nuke roto, keying and retiming](https://www.foundry.com/products/nuke-family/nuke/features)
   as the reference for the artist's actions.
4. **Extend the scene beyond cards.** Qualify mesh import, object transforms,
   material assignment, lights, shadow catchers and animated cameras before
   expanding USD exchange. Verify object visibility and linear depth against
   an independent render. Deep EXR transport alone cannot composite samples.
   Add graph operations for merging, holding out and flattening depth-ordered
   samples using partial opacity and intersecting objects as the test.
5. **Repeat the result across a production.** Expose reusable, versioned
   graph tools and headless shot rendering through the same library operations.
   Test relinking and repeatable jobs with missing inputs. Measure region
   rendering, proxy playback and cache invalidation throughout the preceding
   work. Evaluate scripting and plugin compatibility against actual shot
   requirements once the graph contracts are stable.

For each comparison keep the plate, lens metadata, frame range, color
configuration, reference frames, application versions and hardware together.
Record whether a task completed, where an artist needed a workaround and
which outputs survived reopening. Separate automated numerical checks,
manual visual judgments and elapsed times measured in both applications.

## 5. Make long shots reliable

Start measurement in stage 1. Use a small interaction fixture, a 1080p
screen replacement and a 4K float composite with several branches. Record
the exact device, media, graph, preview scale and cache state. Separate
input-to-presentation latency from worker render time.

- Measure cold open, first preview, warm seek, drag latency, dropped frames,
  cache hits, transfer volume and peak memory. Report median and p95.
  Set budgets from the baseline and the intended playback rate.
- Prioritize the latest interactive request. Cancel obsolete work where
  possible and discard late results. Reuse unaffected branches. Compare
  proxy, region and full-frame results at the same coordinates.
- Add recovery snapshots, relinking, a render queue with frozen inputs,
  bounded caches and an inspectable job history. Test missing media, a
  full disk, interrupted publication and a project opened after migration.
- Qualify interchange and packaging against a declared support matrix.
  Choose additional codecs and geometry formats from actual shot needs.

## First development cycle

| Order | Work | Deliverable |
| --- | --- | --- |
| 1 | Studio and Fluxen owners pin compatible inputs and capture the current screen replacement workflow. | Editable reference project, expected frames, interaction recording and timing baseline. |
| 2 | Studio prototypes the Compose and Track layouts with the same project. | Interactive comparison of pinned Viewer, graph navigation, Inspector and timeline. |
| 3 | Studio implements one complete correction path. | Click a suspect frame, inspect the point, correct it, review the pin and undo atomically. |
| 4 | Fluxen qualifies the radial operation in parallel with the UI work. | Directional reference cases, facade coverage and a Studio adapter check before enabling the nodes. |
| 5 | Both projects replay the shot on the pinned inputs. | Saved project, matching headless output, recovery evidence and a prioritized list of observed usability problems. |

Defer a UI toolkit change until the prototype identifies a specific
limitation. Defer dense reconstruction, deep compositing and a general
plugin ABI until the two reference shots establish the required interfaces.
