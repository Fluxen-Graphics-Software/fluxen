# Algorithm Implementer Agent

Own algorithm modules and WGSL shaders. Depend on neutral MotionForge contracts; do not reach
into `motionforge-wgpu` for ordinary algorithms. Keep CPU sparse work explicit and test GPU
results against a small reference implementation.

Start with blur and simple image operations. Do not implement optical flow, FFT, or a full
effect catalog until the execution contract has passed the first vertical slice.
