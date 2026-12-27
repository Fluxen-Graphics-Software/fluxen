//! One-to-one region assignment when candidate pairs compete for a successor.
#![cfg(feature = "scientific")]

use fluxen::scientific::{
    LabelImage, RegionTable,
    tracking::{AssociationPolicy, TrackTable, TrackingConfig, track_frames},
};

fn track(previous: &[u32], current: &[u32], policy: AssociationPolicy) -> TrackTable {
    let row = |labels: &[u32]| LabelImage::new(labels.len() as u32, 1, labels.to_vec()).unwrap();
    let previous = row(previous);
    let current = row(current);
    let first = RegionTable::from_labels(&previous, None);
    let second = RegionTable::from_labels(&current, None);
    let config = TrackingConfig::new(policy, [1.0, 1.0]).unwrap();
    track_frames(&[(&previous, &first), (&current, &second)], config).unwrap()
}

fn links(table: &TrackTable) -> Vec<(u32, u32, u32)> {
    table
        .links()
        .iter()
        .map(|link| (link.from_region, link.to_region, link.track_id.get()))
        .collect()
}

#[test]
fn merge_ends_the_track_that_lost_the_overlap_comparison() {
    let table = track(
        &[1, 1, 1, 0, 2, 2, 2],
        &[1, 1, 1, 1, 1, 1, 0],
        AssociationPolicy::MaximumOverlap,
    );
    assert_eq!(links(&table), [(1, 1, 1)]);
    assert_eq!(table.births().len(), 2);
    assert_eq!(table.deaths().len(), 1);
    let death = table.deaths()[0];
    assert_eq!(
        (death.frame_index, death.region_id, death.track_id.get()),
        (0, 2, 2)
    );
}

#[test]
fn rejected_pair_leaves_the_previous_track_available_for_another_match() {
    use AssociationPolicy::{MaximumOverlap, NearestCentroid};

    // IoU ranks 1→1 first (1/2), 2→1 second (3/10) and 2→2 last (1/5).
    let overlap = track(
        &[1, 1, 1, 1, 0, 2, 2, 2, 2, 2],
        &[1, 1, 1, 1, 1, 1, 1, 1, 0, 2],
        MaximumOverlap,
    );
    let centroid = track(
        &[1, 2, 2, 0, 0, 0, 0],
        &[1, 0, 0, 0, 0, 0, 2],
        NearestCentroid,
    );
    for (policy, table) in [(MaximumOverlap, overlap), (NearestCentroid, centroid)] {
        assert_eq!(links(&table), [(1, 1, 1), (2, 2, 2)], "{policy:?}");
        assert_eq!(table.births().len(), 2, "{policy:?}");
        assert!(table.deaths().is_empty(), "{policy:?}");
    }
}

#[test]
fn observation_order_is_independent_of_candidate_priority() {
    let table = track(
        &[1, 1, 0, 2],
        &[1, 0, 0, 2],
        AssociationPolicy::MaximumOverlap,
    );
    assert_eq!(links(&table), [(2, 2, 2), (1, 1, 1)]);
    let observations: Vec<_> = table
        .observations()
        .iter()
        .map(|obs| (obs.frame_index, obs.region_id, obs.track_id.get()))
        .collect();
    assert_eq!(observations, [(0, 1, 1), (0, 2, 2), (1, 1, 1), (1, 2, 2)]);
}
