#[test]
fn facade_has_no_legacy_pipeline_exports() {
    let facade = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/lib.rs"))
        .expect("facade source is available to the API contract test");

    assert!(!facade.contains("pub use pipeline"));
    assert!(!facade.contains("pub mod pipeline"));
    assert!(!facade.contains("WgpuPipeline"));
    assert!(!facade.contains("FrameProcessor"));
    assert!(!facade.contains("WgpuProcessingSession"));
    assert!(facade.contains("pub mod graph"));
    assert!(facade.contains("GraphSession"));
}
