# Optical flare example

This example builds a multi-source `LensFlare` scene with glow, halo, ring, streak, ghost, iris,
and starburst elements through the public `motionforge` crate. It writes the GPU result to the
output sequence without importing any workspace implementation crate.

`make examples-quality` also runs the `mforge` CLI on `input/frame-001.png` with `scene.json`,
composes `[base]lens-flare[flare];[flare]sobel[edges]`, and saves both the intermediate Flare and
final Sobel outputs. The verifier compares the intermediate with the facade CPU `lens_flare_rgba8`
reference and the final image with `lens_flare_rgba8` followed by `sobel_rgba8`; both checks assert
extent and unchanged alpha with at most two levels of channel error. CLI outputs are generated in
ignored `output/cli-flare/` and `cli-output/` directories.

The gate also renders the four-frame input sequence with `animation.mfg.anim.json`. Its stable-node
tracks animate the primary source X and Y with linear and smooth interpolation. The verifier checks
each decoded frame against `lens_flare_rgba8` at the coordinates evaluated for that frame. Animated
CLI outputs are generated under ignored `output/animated-cli/`.
