# Morphology graph example

This example builds every supported RGBA8 binary morphology transform as a direct
`motionforge::graph::RenderGraph` operation and executes it through `GraphSession`:

- dilation and erosion;
- opening and closing;
- morphological gradient;
- white top-hat and black-hat.

Running the example regenerates `input/frame-001.png` and one output image per transform.
The verifier compares every decoded output pixel with the independent public CPU reference.
