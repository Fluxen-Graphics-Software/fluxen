//! Exact byte scopes for a public, device-independent consumer.

use fluxen::algorithms::{
    RgbaChannel, StatisticsError, raw_rgba8_channel, raw_rgba8_histogram, raw_rgba8_pixel,
    raw_rgba8_pixels,
};

const FRAME: [u8; 24] = [
    255, 0, 1, 0, 0, 254, 1, 128, 22, 254, 102, 255, 255, 128, 0, 0, 22, 0, 102, 1, 0, 128, 255,
    255,
];

#[test]
fn stored_bytes_include_hidden_rgb_and_alpha_in_row_order() {
    let pixels = raw_rgba8_pixels(&FRAME, 3, 2).unwrap();
    let bins = raw_rgba8_histogram(pixels).unwrap();
    for (index, (channel, expected)) in [
        (RgbaChannel::Red, [255, 0, 22, 255, 22, 0]),
        (RgbaChannel::Green, [0, 254, 254, 128, 0, 128]),
        (RgbaChannel::Blue, [1, 1, 102, 0, 102, 255]),
        (RgbaChannel::Alpha, [0, 128, 255, 0, 1, 255]),
    ]
    .into_iter()
    .enumerate()
    {
        let values = raw_rgba8_channel(pixels, channel);
        assert_eq!(values.len(), 6);
        assert_eq!(values.collect::<Vec<_>>(), expected);
        for (value, count) in bins[index].iter().enumerate() {
            let expected_count = expected
                .iter()
                .filter(|&&v| usize::from(v) == value)
                .count();
            assert_eq!(*count as usize, expected_count, "{channel:?} bin {value}");
        }
    }
    assert_eq!(raw_rgba8_pixel(&FRAME, 3, 2, 0, 0), Some([255, 0, 1, 0]));
    assert_eq!(raw_rgba8_pixel(&FRAME, 3, 2, 0, 1), Some([255, 128, 0, 0]));
    assert_eq!(
        raw_rgba8_pixel(&FRAME, 3, 2, 2, 1),
        Some([0, 128, 255, 255])
    );
    assert_eq!(raw_rgba8_pixel(&FRAME, 3, 2, 3, 0), None);
    assert_eq!(raw_rgba8_pixel(&FRAME, 3, 2, 0, 2), None);
}

#[test]
fn every_byte_has_its_own_bin_and_empty_scopes_are_zero() {
    let pixels: Vec<_> = (0..=u8::MAX).map(|v| [v, 255 - v, v, 0]).collect();
    let bins = raw_rgba8_histogram(&pixels).unwrap();
    assert_eq!(bins[..3], [[1; 256]; 3]);
    assert_eq!(bins[3][0], 256);
    assert!(bins[3][1..].iter().all(|&count| count == 0));
    assert_eq!(raw_rgba8_histogram(&[]).unwrap(), [[0; 256]; 4]);
    assert_eq!(raw_rgba8_channel(&[], RgbaChannel::Alpha).len(), 0);
}

#[test]
fn malformed_layouts_fail_before_sampling_any_pixel() {
    assert_eq!(
        raw_rgba8_pixels(&[], 0, 1),
        Err(StatisticsError::ZeroExtent)
    );
    assert_eq!(
        raw_rgba8_pixels(&[], u32::MAX, u32::MAX),
        Err(StatisticsError::ImageTooLarge)
    );
    for input in [&FRAME[..23], &FRAME[..20], &[0; 28][..]] {
        assert_eq!(
            raw_rgba8_pixels(input, 3, 2),
            Err(StatisticsError::InputLength {
                expected: 24,
                actual: input.len(),
            })
        );
        assert_eq!(raw_rgba8_pixel(input, 3, 2, 0, 0), None);
    }
}
