#![cfg(feature = "wgpu")]

use motionforge::Roi;
use motionforge::graph::{GraphPreviewCache, GraphPreviewGeometry};

#[derive(Clone, PartialEq, Eq)]
struct Request {
    selected_dependencies: u32,
    source_revision: u32,
    frame: u64,
    pts_ns: u64,
    geometry: GraphPreviewGeometry,
}

fn request() -> Request {
    Request {
        selected_dependencies: 1,
        source_revision: 2,
        frame: 3,
        pts_ns: 4,
        geometry: GraphPreviewGeometry::Full,
    }
}

#[test]
fn cache_uses_exact_host_dependency_identity_and_returns_a_completed_result() {
    let mut cache = GraphPreviewCache::new(24, 3);
    let original = request();
    assert_eq!(cache.get(&original), None);
    assert!(cache.insert(original.clone(), [7, 11, 13, 255], 8));
    assert_eq!(cache.get(&original), Some((&[7, 11, 13, 255], 8)));
    for edited in [
        Request {
            selected_dependencies: 5,
            ..original.clone()
        },
        Request {
            source_revision: 6,
            ..original.clone()
        },
        Request {
            frame: 7,
            ..original.clone()
        },
        Request {
            pts_ns: 8,
            ..original.clone()
        },
        Request {
            geometry: GraphPreviewGeometry::Half,
            ..original.clone()
        },
        Request {
            geometry: GraphPreviewGeometry::Region {
                source_roi: Roi {
                    x: 1,
                    y: 2,
                    width: 3,
                    height: 4,
                },
                rendered_roi: Roi {
                    x: 0,
                    y: 0,
                    width: 8,
                    height: 9,
                },
            },
            ..original.clone()
        },
    ] {
        assert!(cache.get(&edited).is_none(), "changed dependency must miss");
    }
    assert_eq!(cache.get(&original), Some((&[7, 11, 13, 255], 8)));
}

#[test]
fn cache_enforces_bytes_count_and_lru_without_evicting_on_oversized_requests() {
    let mut cache = GraphPreviewCache::new(10, 2);
    assert!(cache.insert(1, "one", 4));
    assert!(cache.insert(2, "two", 4));
    assert_eq!(cache.get(&1), Some((&"one", 4)));
    assert!(!cache.insert(1, "oversized", 11));
    assert_eq!(cache.retained_bytes(), 8);
    assert!(cache.insert(3, "three", 2));
    assert_eq!(cache.get(&2), None);
    assert_eq!(cache.get(&1), Some((&"one", 4)));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.retained_bytes(), 6);
    assert!(cache.insert(1, "replacement", 10));
    assert_eq!(cache.get(&3), None);
    assert_eq!(cache.get(&1), Some((&"replacement", 10)));
    cache.clear();
    assert!(cache.is_empty());
    assert_eq!(cache.retained_bytes(), 0);
}
