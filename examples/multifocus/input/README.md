# Multifocus input fixture

This directory contains all 15 original 1280x960 JPEG frames used by the example as
`frame-001.jpg` through `frame-015.jpg`. Their mapping to the supplied filenames is recorded in
`ORIGINALS.md`.

The example uploads each original frame at native resolution. It creates 160x120 CPU control
proxies only for adjacent similarity registration; those proxies are not used for image warping or
focus fusion. No resized or pre-aligned derivative is part of the active input sequence.
