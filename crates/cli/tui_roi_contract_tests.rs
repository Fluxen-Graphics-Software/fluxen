use super::{
    App, CanvasViewport, DragState, EditorState, fit_preview_rect, map_preview_drag_to_roi,
    preview_areas,
};
use crate::{PreviewFrame, PreviewTimings};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEventKind};
use motionforge::Roi;
use ratatui::layout::Rect;

#[test]
fn preview_fit_uses_two_vertical_pixels_per_half_block_cell() {
    let viewer = Rect::new(10, 20, 40, 20);
    assert_eq!(
        fit_preview_rect(160, 80, viewer),
        Some(Rect::new(10, 25, 40, 10)),
        "a 2:1 image uses 40 columns by 10 terminal rows because each row carries two pixel rows"
    );
}

#[test]
fn marquee_maps_to_source_pixels_and_accumulates_existing_roi_origin() {
    let image = Rect::new(10, 25, 40, 10);
    let base = Some(Roi::new(100, 50, 160, 80).unwrap());
    assert_eq!(
        map_preview_drag_to_roi((20, 27), (24, 29), image, 160, 80, base),
        Some(Roi::new(140, 66, 20, 24).unwrap()),
        "drag endpoints are inclusive terminal cells and the returned region uses source coordinates"
    );
}

#[test]
fn marquee_clamps_to_image_and_rejects_empty_selection() {
    let image = fit_preview_rect(120, 60, Rect::new(3, 4, 12, 6)).unwrap();
    assert_eq!(image, Rect::new(3, 5, 12, 3));
    assert_eq!(
        map_preview_drag_to_roi((0, 0), (40, 40), image, 120, 60, None),
        Some(Roi::new(0, 0, 120, 60).unwrap()),
        "drag outside the fitted image clamps to its upper-left edge"
    );
    assert_eq!(
        map_preview_drag_to_roi((4, 5), (4, 5), image, 120, 60, None),
        Some(Roi::new(10, 0, 10, 20).unwrap()),
        "one selected cell maps to its corresponding source-pixel span"
    );
    assert_eq!(
        map_preview_drag_to_roi((30, 5), (40, 5), image, 120, 60, None),
        None,
        "a drag fully outside the fitted image has no pixels to select"
    );
}

#[test]
fn r_arms_the_viewer_marquee_and_escape_clears_roi_before_closing_viewer() {
    let mut app = preview_app();
    app.reduce(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(app.preview_region_armed);
    assert!(app.preview_visible);
    assert!(!app.preview_requested);

    app.preview_region = Some(Roi::new(10, 8, 40, 20).unwrap());
    app.preview_region_armed = true;
    app.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(app.preview_region, None);
    assert!(!app.preview_region_armed);
    assert!(app.preview_requested);
    assert!(app.preview_visible, "clearing a crop keeps the viewer open");

    app.reduce(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
    assert!(
        !app.preview_visible,
        "Escape closes the viewer after the crop is cleared"
    );
}

#[test]
fn mouse_marquee_selects_source_roi_and_adds_the_previous_origin() {
    let mut app = preview_app();
    let base = Roi::new(100, 50, 160, 80).unwrap();
    app.preview.as_mut().unwrap().region = Some(base);
    app.preview_region = Some(base);
    app.preview_region_armed = true;
    let terminal = Rect::new(0, 0, 100, 50);
    let (viewer, image) = preview_areas(terminal);
    let fitted = fit_preview_rect(160, 80, image).unwrap();
    assert!(fitted.x >= viewer.x && fitted.y >= viewer.y);

    app.apply_mouse(
        MouseEventKind::Down(MouseButton::Left),
        fitted.x + 2,
        fitted.y + 1,
        terminal,
    );
    assert!(matches!(app.drag, Some(DragState::PreviewRegion { .. })));
    app.apply_mouse(
        MouseEventKind::Drag(MouseButton::Left),
        fitted.x + 5,
        fitted.y + 3,
        terminal,
    );
    app.apply_mouse(
        MouseEventKind::Up(MouseButton::Left),
        fitted.x + 5,
        fitted.y + 3,
        terminal,
    );

    let selected = app
        .preview_region
        .expect("marquee should retain a source-space ROI");
    assert!(selected.x >= base.x && selected.y >= base.y);
    assert!(selected.x + selected.width <= base.x + base.width);
    assert!(selected.y + selected.height <= base.y + base.height);
    assert!(!app.preview_region_armed);
    assert!(app.preview_requested);
}

fn preview_app() -> App {
    let mut app = App::new(
        EditorState::new(Vec::new()),
        None,
        CanvasViewport::default(),
    );
    app.preview_visible = true;
    app.preview = Some(PreviewFrame {
        output_label: "preview".into(),
        width: 160,
        height: 80,
        frame_index: 0,
        timestamp_seconds: 0.0,
        region: None,
        quality: crate::PreviewQuality::Full,
        pixels: vec![0; 160 * 80 * 4],
        elapsed: std::time::Duration::ZERO,
        timings: PreviewTimings::default(),
    });
    app
}
