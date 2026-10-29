# Scientific Data API Verification

## Audit disposition

The public split between neutral `DatasetDesc`/chunk contracts and format-specific IO remains
appropriate. `OmeZarrDataset::open` reads metadata only, and `process_chunks` reads, transforms, and
writes one borrowed input payload plus one output buffer at a time. The full-buffer
`ScientificDatasetFile` and `read_ome_*` helpers are separate materializing APIs. OME-TIFF and
OME-Zarr adapters preserve the shared descriptor calibration and explicit U16 payload contract.

One concrete descriptor-validation hole was found: `PhysicalCalibration` exposes public fields, so
callers can construct invalid values without `PhysicalCalibration::new`. `DatasetDesc::new` accepted
such a calibration. A zero/non-finite spacing or non-finite origin could therefore enter a dataset
descriptor and be serialized into format metadata that the corresponding reader rejects on reopen.

## Change and migration

`DatasetDesc::new` now revalidates calibration through `PhysicalCalibration::new` and returns the
typed `DatasetError::InvalidCalibration` for invalid public-field values. Valid calibration and
chunk processing behavior are unchanged. No payload is copied or converted by this validation.

No migration is needed for valid descriptors. Callers that previously constructed
`PhysicalCalibration` with invalid public fields must correct the values; the same values were
already rejected by `PhysicalCalibration::new` and format readers.

## Test-first evidence

Added `dataset_descriptor_rejects_invalid_public_calibration_values` before implementation. The RED
run failed because `DatasetDesc::new` returned `Ok` for zero spacing and non-finite origin values
constructed directly through the public fields. The final test asserts both cases return
`DatasetError::InvalidCalibration`.

## Existing bounded-memory and format evidence

The existing adapter tests cover metadata-only OME-Zarr open, one-chunk read/write, deterministic
row-major chunk processing, exact payload sizes, calibration preservation, byte counters, and
single-payload peak residency. The API continues to distinguish these bounded operations from
full-dataset materialization. `ZarrExecutionConfig::max_resident_chunks` is a maximum allowance;
current synchronous processing uses one payload even when a higher limit is supplied, and does not
promise parallel IO or fill the allowance. Failure after a completed chunk leaves partial output;
there is no resume or transaction contract.

## Verification

- RED: `cargo test -p motionforge-science --test dataset_contracts dataset_descriptor_rejects_invalid_public_calibration_values -- --exact` — failed because `DatasetDesc::new` accepted invalid calibration.
- The same focused test passed after the fix; `cargo test -p motionforge-science` passed (29 tests).
- `cargo clippy -p motionforge-science --all-targets -- -D warnings` passed.
- `rustfmt --edition 2024 --check crates/science/dataset.rs crates/science/tests/dataset_contracts.rs` passed.
- `cargo test -p motionforge-io --no-default-features --features ome-zarr --test scientific_adapter_contracts` could not build `ffmpeg-sys-next`: the local macOS SDK linker rejected `libSystem.B.tbd` architecture `arm64e.x1-macos` as malformed. OME-Zarr adapter tests were therefore skipped for this environment.
- No GPU work, scalar conversion, or change to chunk residency behavior was introduced.
