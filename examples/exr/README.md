# EXR document example

This example uses only the public `motionforge` facade to write and read a finite HDR RGBA
OpenEXR document plus a native multipart file containing flat scanline/tiled and deep
scanline/tiled parts. It preserves half/float channels, portable metadata, and per-pixel deep
sample counts without routing the file through the packed video path.

Run it with:

```text
cargo run -p motionforge-examples --bin exr
```

The deterministic input and output files are placed in `input/` and `output/`.
