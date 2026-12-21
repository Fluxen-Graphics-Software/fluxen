# fluxen-fx

Portable effect definitions for Fluxen, including color, spatial, compositing, and temporal processing. Effects declare graph operations rather than owning a GPU device or submitting commands.

## For application developers

Use the [`fluxen`](https://crates.io/crates/fluxen) facade and `fluxen::effects` for effect contracts and implementations. Attach operations to `fluxen::graph::RenderGraph` and use the graph/session API to execute them. Operations with independent inputs, such as blending, belong to graph nodes.

See the [public API guide](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/docs/public-api.md) for examples, feature availability, and temporal behavior.

## License

GPL-3.0-or-later. See the [license](https://codeberg.org/sacrilegewastaken/fluxen/src/branch/main/LICENSE).
