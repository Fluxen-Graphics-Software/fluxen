//! Public mapping between a displayed image and its full-resolution raster.
use fluxen::algorithms::{RasterMapping, raw_rgba8_pixel};

#[test]
fn mapping_picks_original_bytes_with_half_open_edges() {
    let view = RasterMapping::new([3, 2], [10., 15., 70., 55.]).unwrap();
    let bytes = [
        190, 25, 50, 0, 3, 5, 7, 9, 0, 1, 2, 3, 4, 5, 6, 7, 42, 20, 99, 128, 13, 14, 15, 255,
    ];
    for (position, expected, color) in [
        ([10., 15.], [0, 0], [190, 25, 50, 0]),
        ([30., 35.], [1, 1], [42, 20, 99, 128]),
        ([69.99, 54.99], [2, 1], [13, 14, 15, 255]),
    ] {
        let [x, y] = view.pixel_at(position).unwrap();
        assert_eq!([x, y], expected);
        assert_eq!(raw_rgba8_pixel(&bytes, 3, 2, x, y), Some(color));
    }
    for point in [[9., 20.], [70., 35.], [15., 55.], [f32::NAN, 15.]] {
        assert_eq!(view.pixel_at(point), None);
    }
}

#[test]
fn mapping_clips_the_drag_but_uses_full_image_coordinates() {
    let view = RasterMapping::new([320, 180], [-140., -60., 1140., 660.]).unwrap();
    let clip = [20., 20., 820., 500.];
    assert_eq!(
        view.source_bounds(clip, [180., 100.], [900., 600.]),
        Some([80, 40, 240, 140])
    );
    assert_eq!(
        view.source_bounds(clip, [820., 500.], [180., 100.]),
        Some([80, 40, 240, 140])
    );
    assert_eq!(view.project([80.5, 40.5]), Some([182., 102.]));
    assert_eq!(view.project([320., 180.]), Some([1140., 660.]));
    assert_eq!(view.source_bounds(clip, [12., 40.], [180., 100.]), None);
    assert_eq!(view.source_bounds(clip, [20., 20.], [0., 0.]), None);

    let image = [0., 0., 16., 8.];
    let view = RasterMapping::new([4, 4], image).unwrap();
    assert_eq!(
        view.source_bounds(image, [7.5, 5.5], [4.5, 2.25]),
        Some([1, 1, 2, 3])
    );
    assert_eq!(
        view.source_bounds(image, [0., 0.], [16., 8.]),
        Some([0, 0, 4, 4])
    );
}

#[test]
fn mapping_rejects_invalid_geometry_and_empty_selections() {
    let image = [0., 0., 16., 8.];
    assert!(RasterMapping::new([0, 4], image).is_none());
    assert!(RasterMapping::new([1 << 24, 1], image).is_some());
    assert!(RasterMapping::new([(1 << 24) + 1, 1], image).is_none());
    assert!(RasterMapping::new([4, 4], [0., 0., 0., 8.]).is_none());
    assert!(RasterMapping::new([4, 4], [0., 0., 16., f32::INFINITY]).is_none());
    let view = RasterMapping::new([4, 4], image).unwrap();
    for clip in [
        [0., 0., 0., 8.],
        [20., 20., 24., 24.],
        [0., 0., f32::NAN, 8.],
    ] {
        assert_eq!(view.source_bounds(clip, [1., 2.], [5., 3.]), None);
    }
    for end in [[1., 2.], [1., 5.], [5., 2.], [f32::INFINITY, 8.]] {
        assert_eq!(view.source_bounds(image, [1., 2.], end), None);
    }
    assert_eq!(view.project([-1., 0.]), None);
    assert_eq!(view.project([4., f32::NAN]), None);
}

#[test]
fn metric_depth_pick_returns_the_stored_sample_or_a_visible_miss() {
    let plane = [0., 1.5, 3., 4., 5.25, 9.];
    let view = RasterMapping::new([3, 2], [-30., -10., 30., 30.]).unwrap();
    let crop = [-15., 0., 22., 25.];
    for (point, expected) in [
        ([-15., 0.], Some(([0, 0], 0.))),
        ([0., 10.], Some(([1, 1], 5.25))),
        ([21.99, 24.99], Some(([2, 1], 9.))),
        ([22., 0.], None),
        ([-16., 0.], None),
        ([0., 25.], None),
        ([f32::NAN, 10.], None),
    ] {
        assert_eq!(view.depth_at(&plane, crop, point), expected, "{point:?}");
    }
    assert_eq!(view.depth_at(&plane[..5], crop, [0., 10.]), None);
    assert_eq!(view.depth_at(&[1.; 7], crop, [0., 10.]), None);
    assert_eq!(
        view.depth_at(&plane, [-1., -1., f32::INFINITY, 25.], [0., 10.]),
        None
    );
    let pixel = RasterMapping::new([1, 1], [0., 0., 1., 1.]).unwrap();
    for invalid in [f32::NAN, f32::INFINITY, -1.] {
        assert_eq!(pixel.depth_at(&[invalid], crop, [0., 0.]), None);
    }
    let tiny = f32::from_bits(1);
    assert_eq!(
        pixel.depth_at(&[tiny], crop, [0., 0.]),
        Some(([0, 0], tiny))
    );
    let wide = RasterMapping::new([1, 1], [0., 0., 4., 4.]).unwrap();
    assert_eq!(wide.depth_at(&[1.], [-1., -1., 5., 5.], [-tiny, 1.]), None);
    let (_, negative_zero) = wide.depth_at(&[-0.], [-1., -1., 5., 5.], [0., 1.]).unwrap();
    assert_eq!(negative_zero.to_bits(), (-0.0_f32).to_bits());
}
