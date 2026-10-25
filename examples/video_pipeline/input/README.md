# Video pipeline input

`source.nut` is a small FFV1/NUT fixture. The example decodes it through MotionForge's public
video input API, applies a GPU blur, and encodes `output/processed.nut` through the public video
writer API.
