# Scientific workflow input

`reference-mask.txt` is a deterministic 6x2 binary ground-truth fixture. `prediction-probability.txt`
is the same-size probability-map fixture. The example thresholds probabilities at `0.5`, measures
the segmentation against the ground truth, and tracks the labelled regions in their two-frame order.

No model weights are included. If an application invokes `motionforge::inference`, it remains an
external CPU/staging adapter boundary and is not a `RenderGraph` node in this slice.
