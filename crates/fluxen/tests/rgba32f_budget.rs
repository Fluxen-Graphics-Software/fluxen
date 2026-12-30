//! Independently calculated packed and row-padded RGBA32F branch totals.
use fluxen::algorithms::rgba32f_branch_payload_bytes;

#[test]
fn full_branch_budget_counts_packed_planes_padded_transfers_and_uniforms() {
    for (width, height, sources, passes, bytes) in [
        (1, 1, 1, 1, 848),
        (16, 3, 3, 1, 11_776),
        (17, 3, 3, 1, 15_376),
        (17, 3, 2, 1, 11_392),
        (4096, 2048, 1, 1, 939_524_352),
        (4096, 2047, 1, 2, 1_073_218_048),
        (4096, 2048, 1, 2, 1_073_742_336),
        (4096, 1092, 3, 1, 1_073_479_936),
        (4096, 1093, 3, 1, 1_074_462_976),
    ] {
        let total = rgba32f_branch_payload_bytes(width, height, sources, passes);
        assert_eq!(
            total,
            Some(bytes),
            "{width}x{height}, {sources} inputs, {passes} passes"
        );
    }
}

#[test]
fn budget_estimate_rejects_empty_domains_and_overflow() {
    for (width, height, sources, passes) in [
        (0, 1, 1, 1),
        (1, 0, 1, 1),
        (1, 1, 0, 1),
        (1, 1, 1, 0),
        (u32::MAX, u32::MAX, 1, 1),
        (1, 1, u64::MAX, 1),
        (1, 1, 1, u64::MAX),
        (1, 1, 1, u64::MAX / 256),
        (u32::MAX, 1, 1_000_000_000, 1),
    ] {
        assert_eq!(
            rgba32f_branch_payload_bytes(width, height, sources, passes),
            None
        );
    }
}
