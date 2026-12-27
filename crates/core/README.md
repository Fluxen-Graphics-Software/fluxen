# fluxen-core

Backend-neutral data types shared by Fluxen: image and frame descriptors, timestamps, color metadata, resource descriptions, temporal history, and scientific axes. This crate does not depend on a GPU backend or media decoder.

## For application developers

Use the [`fluxen`](https://crates.io/crates/fluxen) facade instead of depending on this implementation crate. Common frame types are available through `fluxen::frame` and the prelude; graph and scientific descriptors are exposed through their respective facade namespaces.

## Development

The types describe data and scheduling requirements; executors and media transports are implemented elsewhere. See the [public API guide](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/docs/public-api.md) and [architecture](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/docs/architecture.md) for the contracts.

## License

GPL-3.0-or-later. See the [license](https://github.com/Fluxen-Graphics-Software/fluxen/blob/main/LICENSE).
