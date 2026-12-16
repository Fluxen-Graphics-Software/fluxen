use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use motionforge::algorithms::{
    FlareColor, FlareElement, FlareElementId, FlareElementSpec, FlareSource,
};
use ratatui::{Terminal, backend::TestBackend};

use super::{App, CanvasViewport, draw};
use crate::{
    editor_state::{CanvasPosition, EditorSource, EditorState, ImageInput},
    filtergraph::{FilterOperation, GraphInput, LensFlareSettings},
    graph_document::GraphDocument,
    keyframes::{LENS_FLARE_SOURCE_X_PARAM_ID, LENS_FLARE_SOURCE_Y_PARAM_ID},
};

static TEST_DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock should be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mforge-lens-flare-tui-{}-{nonce}-{}",
            std::process::id(),
            TEST_DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&path).expect("test directory should be created");
        Self(path)
    }

    fn graph_path(&self) -> PathBuf {
        self.0.join("scene.mfg")
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn color(red: f32, green: f32, blue: f32) -> FlareColor {
    FlareColor {
        r: red,
        g: green,
        b: blue,
    }
}

fn complete_scene(changed: bool) -> LensFlareSettings {
    let delta = if changed { 0.01 } else { 0.0 };
    let integer_delta = u32::from(changed);
    LensFlareSettings {
        sources: vec![
            FlareSource {
                x: 0.31 + delta,
                y: 0.42 + delta,
            },
            FlareSource {
                x: 0.67 + delta,
                y: 0.58 + delta,
            },
        ],
        elements: vec![
            FlareElementSpec {
                id: FlareElementId::new(10),
                element: FlareElement::Glow {
                    radius: 0.19 + delta,
                    intensity: 0.41 + delta,
                    color: color(0.91 + delta, 0.72 + delta, 0.44 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(20),
                element: FlareElement::Halo {
                    inner_radius: 0.21 + delta,
                    outer_radius: 0.37 + delta,
                    intensity: 0.33 + delta,
                    color: color(0.83 + delta, 0.63 + delta, 0.43 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(30),
                element: FlareElement::Ring {
                    radius: 0.43 + delta,
                    thickness: 0.045 + delta,
                    intensity: 0.29 + delta,
                    color: color(0.75 + delta, 0.57 + delta, 0.39 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(40),
                element: FlareElement::Streak {
                    length: 0.56 + delta,
                    width: 0.023 + delta,
                    rotation: 0.31 + delta,
                    intensity: 0.27 + delta,
                    color: color(0.87 + delta, 0.68 + delta, 0.48 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(50),
                element: FlareElement::Ghost {
                    offset: -0.61 - delta,
                    radius: 0.11 + delta,
                    intensity: 0.23 + delta,
                    color: color(0.79 + delta, 0.59 + delta, 0.41 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(60),
                element: FlareElement::Iris {
                    radius: 0.23 + delta,
                    softness: 0.041 + delta,
                    blades: 6 + integer_delta,
                    intensity: 0.21 + delta,
                    color: color(0.89 + delta, 0.69 + delta, 0.49 + delta),
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(70),
                element: FlareElement::Starburst {
                    radius: 0.71 + delta,
                    rays: 9 + integer_delta,
                    rotation: 0.19 + delta,
                    intensity: 0.18 + delta,
                    color: color(0.93 + delta, 0.73 + delta, 0.53 + delta),
                },
            },
        ],
    }
}

fn connected_editor(operation: FilterOperation) -> (EditorState, crate::graph_document::NodeId) {
    let mut editor = EditorState::new(vec![GraphInput {
        label: "base".into(),
        path: "source.png".into(),
    }]);
    let node = editor
        .add_node(operation, CanvasPosition { x: 4.0, y: 3.0 })
        .expect("Lens Flare node should be added to the editor");
    editor
        .connect(
            EditorSource::ExternalInput("base".into()),
            ImageInput::new(node.clone()),
        )
        .expect("Lens Flare node should accept its image source");
    (editor, node)
}

fn app_with_scene(scene: LensFlareSettings) -> App {
    let (editor, _) = connected_editor(FilterOperation::LensFlare(scene));
    App::new(editor, None, CanvasViewport::default())
}

fn scene_from_app(app: &App) -> LensFlareSettings {
    let nodes = app.editor.canvas_nodes();
    let Some(FilterOperation::LensFlare(scene)) = nodes.first().map(|node| &node.operation) else {
        panic!("the editor should retain its Lens Flare operation");
    };
    scene.clone()
}

#[test]
fn editor_undo_redo_and_graph_save_reopen_preserve_all_typed_scene_fields() {
    let original = complete_scene(false);
    let edited = complete_scene(true);
    let (mut editor, node) = connected_editor(FilterOperation::LensFlare(original.clone()));

    editor
        .set_operation(&node, FilterOperation::LensFlare(edited.clone()))
        .expect("typed Lens Flare field edits should be undoable");
    assert_eq!(
        editor.canvas_nodes()[0].operation,
        FilterOperation::LensFlare(edited.clone()),
        "all source coordinates, stable element IDs, element parameters, and RGB fields should update"
    );

    assert!(editor.undo(), "scene edit should be undoable");
    assert_eq!(
        editor.canvas_nodes()[0].operation,
        FilterOperation::LensFlare(original),
        "undo should restore the complete prior scene"
    );
    assert!(editor.redo(), "scene edit should be redoable");
    assert_eq!(
        editor.canvas_nodes()[0].operation,
        FilterOperation::LensFlare(edited)
    );

    let document = editor.export().expect("edited graph should export");
    let original_node_id = document.node_ids()[0].clone();
    let directory = TestDirectory::new();
    let path = directory.graph_path();
    document
        .save_atomic(&path)
        .expect("edited scene should be saved atomically");
    let serialized = fs::read_to_string(&path).expect("saved graph should be readable");
    let reopened = GraphDocument::from_mfg(&serialized, &["base=source-rebound.png".into()], &[])
        .expect("saved graph should reopen with a rebound invocation input");

    assert_eq!(reopened.node_ids(), [original_node_id]);
    assert_eq!(reopened.canonical_text(), document.canonical_text());
}

#[test]
fn tui_lens_flare_add_inspector_edit_undo_and_redo_are_observable() {
    let editor = EditorState::new(vec![GraphInput {
        label: "base".into(),
        path: "source.png".into(),
    }]);
    let mut app = App::new(editor, None, CanvasViewport::default());
    app.reduce(KeyEvent::new(KeyCode::Char('O'), KeyModifiers::SHIFT));
    assert!(
        matches!(
            app.editor
                .canvas_nodes()
                .first()
                .map(|node| &node.operation),
            Some(FilterOperation::LensFlare(_))
        ),
        "Shift+O should add the default Lens Flare graph node"
    );
    let baseline = app.editor.export().unwrap().canonical_text();

    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
    let mut terminal = Terminal::new(TestBackend::new(120, 40)).unwrap();
    terminal.draw(|frame| draw(frame, &mut app)).unwrap();
    let inspector = terminal
        .backend()
        .buffer()
        .content()
        .iter()
        .map(|cell| cell.symbol())
        .collect::<String>();
    assert!(
        inspector.contains("Lens Flare"),
        "i should show the selected Lens Flare scene inspector:\n{inspector}"
    );

    app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
    let edited = app.editor.export().unwrap().canonical_text();
    assert_ne!(
        edited, baseline,
        "Right should edit the selected numeric field"
    );
    app.reduce(KeyEvent::new(KeyCode::Char('z'), KeyModifiers::CONTROL));
    assert_eq!(app.editor.export().unwrap().canonical_text(), baseline);
    app.reduce(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::CONTROL));
    assert_eq!(app.editor.export().unwrap().canonical_text(), edited);
}

#[test]
fn tui_lens_flare_source_keyframes_switch_edit_and_follow_undo_redo() {
    let (editor, node) = connected_editor(FilterOperation::LensFlare(complete_scene(false)));
    let mut app = App::new(editor, None, CanvasViewport::default());
    app.selected_node = Some(node.clone());

    app.reduce(KeyEvent::new(KeyCode::Char('k'), KeyModifiers::NONE));
    assert_eq!(app.keyframe_param_id, LENS_FLARE_SOURCE_X_PARAM_ID);
    app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
    assert_eq!(app.keyframe_param_id, LENS_FLARE_SOURCE_Y_PARAM_ID);
    app.commit_keyframe_entry("0frame=0.75:linear");

    let y_track = app
        .editor
        .animation_set()
        .track_for_target(node.as_str(), LENS_FLARE_SOURCE_Y_PARAM_ID)
        .expect("Y keyframe should be stored under the stable semantic parameter ID");
    assert_eq!(y_track.keys().len(), 1);
    assert_eq!(y_track.keys()[0].value, 0.75);
    assert!(
        app.editor
            .animation_set()
            .track_for_target(node.as_str(), LENS_FLARE_SOURCE_X_PARAM_ID)
            .is_none(),
        "editing Y must not create or replace the X track"
    );

    app.editor.undo();
    assert!(app.editor.animation_set().tracks().is_empty());
    app.editor.redo();
    assert_eq!(
        app.editor
            .animation_set()
            .track_for_target(node.as_str(), LENS_FLARE_SOURCE_Y_PARAM_ID)
            .unwrap()
            .keys()[0]
            .value,
        0.75
    );

    let directory = TestDirectory::new();
    let graph_path = directory.graph_path();
    app.graph_path = Some(graph_path.clone());
    app.saved_graph_path = Some(graph_path.clone());
    app.animation_path = Some(super::animation_path_for_graph(&graph_path));
    app.save();
    let saved_sidecar = fs::read_to_string(app.animation_path.as_ref().unwrap())
        .expect("TUI save should write Lens Flare animation sidecar");
    let saved_animation = crate::keyframes::AnimationSet::parse(Some(&saved_sidecar), &[])
        .expect("saved Lens Flare sidecar should parse");
    assert_eq!(
        saved_animation
            .track_for_target(node.as_str(), LENS_FLARE_SOURCE_Y_PARAM_ID)
            .unwrap()
            .keys()[0]
            .value,
        0.75,
        "sidecar must keep the stable node ID and semantic Y parameter"
    );
    let graph_source = fs::read_to_string(&graph_path).unwrap();
    let document = GraphDocument::from_mfg(&graph_source, &["base=source.png".into()], &[])
        .expect("saved graph should reopen");
    let mut reopened = EditorState::from_document(document);
    reopened
        .load_animation_set(saved_animation)
        .expect("Lens Flare tracks should bind to the reopened graph");
    assert_eq!(
        reopened
            .animation_set()
            .track_for_target(node.as_str(), LENS_FLARE_SOURCE_Y_PARAM_ID)
            .unwrap()
            .keys()[0]
            .value,
        0.75
    );
}

#[test]
fn uppercase_o_adds_lens_flare_to_existing_graph_while_lowercase_l_renames() {
    let mut app = app_with_scene(complete_scene(false));
    let original_id = app.editor.canvas_nodes()[0].id.clone();
    app.selected_node = Some(original_id.clone());

    app.reduce(KeyEvent::new(KeyCode::Char('O'), KeyModifiers::SHIFT));

    let nodes = app.editor.canvas_nodes();
    assert_eq!(nodes.len(), 2, "Shift+O should add to an existing graph");
    assert_eq!(
        nodes[0].id, original_id,
        "adding a node must retain stable IDs"
    );
    assert!(matches!(nodes[1].operation, FilterOperation::LensFlare(_)));

    app.selected_node = Some(original_id);
    app.reduce(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE));
    assert!(matches!(app.modal, super::Modal::RenameNode(_)));
}

#[test]
fn inspector_keeps_halo_radii_valid_for_small_positive_ranges() {
    let mut scene = complete_scene(false);
    scene.elements[0].element = FlareElement::Halo {
        inner_radius: 0.004,
        outer_radius: 0.005,
        intensity: 0.5,
        color: color(1.0, 0.8, 0.6),
    };
    let mut app = app_with_scene(scene);
    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));

    let edited = scene_from_app(&app);
    let FlareElement::Halo {
        inner_radius,
        outer_radius,
        ..
    } = edited.elements[0].element
    else {
        panic!("the selected Halo element must remain a Halo");
    };
    assert_ne!(inner_radius, 0.004, "the selected field should respond");
    assert!(inner_radius >= 0.0 && inner_radius < outer_radius);
}

#[test]
fn inspector_keeps_large_valid_halo_radii_editable() {
    let mut scene = complete_scene(false);
    scene.elements[0].element = FlareElement::Halo {
        inner_radius: 65.0,
        outer_radius: 70.0,
        intensity: 0.5,
        color: color(1.0, 0.8, 0.6),
    };
    let mut app = app_with_scene(scene);
    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Left, KeyModifiers::NONE));

    let edited = scene_from_app(&app);
    let FlareElement::Halo {
        inner_radius,
        outer_radius,
        ..
    } = edited.elements[0].element
    else {
        panic!("the selected Halo element must remain a Halo");
    };
    assert_ne!(outer_radius, 70.0, "the selected field should respond");
    assert!(inner_radius < outer_radius);
}

#[test]
fn inspector_navigates_sources_and_edits_a_field_for_every_element_kind() {
    let mut app = app_with_scene(complete_scene(false));
    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));

    let original_sources = scene_from_app(&app).sources.clone();
    for source_index in 0..original_sources.len() {
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        if source_index + 1 < original_sources.len() {
            app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
    }
    let edited_sources = scene_from_app(&app).sources;
    assert_eq!(
        edited_sources.len(),
        original_sources.len(),
        "field navigation must not add or remove source rows"
    );
    for (index, (edited, original)) in edited_sources.iter().zip(&original_sources).enumerate() {
        assert_ne!(
            edited, original,
            "Left/Right should edit x/y fields for source row {index}"
        );
    }

    app.reduce(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    let before_elements = scene_from_app(&app).elements.clone();
    for element_index in 0..before_elements.len() {
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Right, KeyModifiers::NONE));
        app.reduce(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));

        let current = scene_from_app(&app).elements[element_index].element;
        let previous = before_elements[element_index].element;
        assert_ne!(
            current, previous,
            "the selected {:?} element's first typed numeric field should be editable",
            previous
        );
        if element_index + 1 < before_elements.len() {
            app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));
        }
    }
}

#[test]
fn inspector_add_delete_and_last_item_guards_preserve_nonempty_scene_lists() {
    let mut scene = complete_scene(false);
    scene.sources.truncate(1);
    scene.elements.truncate(1);
    let mut app = app_with_scene(scene);
    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));

    for expected_count in 2..=8 {
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(
            scene_from_app(&app).sources.len(),
            expected_count,
            "adding a source should increase the list to {expected_count}"
        );
    }
    assert_eq!(scene_from_app(&app).sources.len(), 8);
    app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
    assert_eq!(
        scene_from_app(&app).sources.len(),
        8,
        "source list must enforce the eight-source GPU limit"
    );
    for expected_count in (1..8).rev() {
        app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert_eq!(
            scene_from_app(&app).sources.len(),
            expected_count,
            "deleting a source should decrease the list to {expected_count}"
        );
    }
    app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
    assert_eq!(
        scene_from_app(&app).sources.len(),
        1,
        "the inspector must reject deletion of the final source"
    );

    app.reduce(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    for expected_count in 2..=8 {
        app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        assert_eq!(
            scene_from_app(&app).elements.len(),
            expected_count,
            "adding an element should increase the list to {expected_count}"
        );
    }
    assert_eq!(scene_from_app(&app).elements.len(), 8);
    app.reduce(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
    assert_eq!(
        scene_from_app(&app).elements.len(),
        8,
        "element list must enforce the eight-element GPU limit"
    );
    app.reduce(KeyEvent::new(KeyCode::Char('t'), KeyModifiers::NONE));
    for expected_count in (1..8).rev() {
        app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
        assert_eq!(
            scene_from_app(&app).elements.len(),
            expected_count,
            "deleting an element should decrease the list to {expected_count}"
        );
    }
    app.reduce(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::NONE));
    assert_eq!(
        scene_from_app(&app).elements.len(),
        1,
        "the inspector must reject deletion of the final element"
    );
}

#[test]
fn inspector_shift_up_and_down_reorder_elements_without_changing_their_ids() {
    let mut app = app_with_scene(complete_scene(false));
    app.reduce(KeyEvent::new(KeyCode::Char('i'), KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
    app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE));

    app.reduce(KeyEvent::new(KeyCode::Up, KeyModifiers::SHIFT));
    let ids_after_up = scene_from_app(&app)
        .elements
        .iter()
        .map(|element| element.id.get())
        .collect::<Vec<_>>();
    assert_eq!(ids_after_up, [20, 10, 30, 40, 50, 60, 70]);

    app.reduce(KeyEvent::new(KeyCode::Down, KeyModifiers::SHIFT));
    let ids_after_down = scene_from_app(&app)
        .elements
        .iter()
        .map(|element| element.id.get())
        .collect::<Vec<_>>();
    assert_eq!(ids_after_down, [10, 20, 30, 40, 50, 60, 70]);
}
