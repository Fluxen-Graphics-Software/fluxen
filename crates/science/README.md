# fluxen-science

Backend-neutral scientific imaging and segmentation primitives for Fluxen. The crate contains dataset and chunk scheduling types alongside contour, measurement, registration, tracking, and volume utilities.

## For application developers

Enable the `scientific` feature of the [`fluxen`](https://crates.io/crates/fluxen) facade and use `fluxen::scientific`. Dataset contracts are exposed through `fluxen::dataset`. Scientific routines that work on host data do not implicitly read GPU resources back to the CPU.

See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) and [numerical validation register](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/numerical-validation.md) for supported operations and evidence.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
