use std::{
    sync::mpsc::{self, Receiver, Sender, TryRecvError},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use image::{DynamicImage, RgbaImage};
use ratatui::{
    Frame,
    layout::{Rect, Size},
    style::Color,
    widgets::Paragraph,
};
use ratatui_image::{Resize, ResizeEncodeRender, picker::Picker, protocol::StatefulProtocol};

/// Owns the committed terminal image and a single background resize worker.
pub(crate) struct PreviewRenderer {
    picker: Picker,
    requests: Option<Sender<ResizeJob>>,
    responses: Receiver<ResizeResult>,
    worker: Option<JoinHandle<()>>,
    committed: Option<TerminalImage>,
    committed_generation: Option<u64>,
    candidate: Option<TerminalImage>,
    candidate_generation: Option<u64>,
    next_generation: u64,
    busy: bool,
    status: RendererStatus,
    presented: bool,
}

struct TerminalImage {
    generation: u64,
    protocol: StatefulProtocol,
    resize_elapsed: Option<Duration>,
}

#[derive(Clone, Copy)]
enum ResizeTarget {
    Candidate,
    Committed,
}

struct ResizeJob {
    target: ResizeTarget,
    image: TerminalImage,
    size: Size,
}

struct ResizeResult {
    target: ResizeTarget,
    image: TerminalImage,
    error: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum RendererStatus {
    Empty,
    Resizing,
    Ready,
    Failed(String),
}

impl PreviewRenderer {
    /// Creates a renderer that uses the selected terminal protocol.
    pub(crate) fn new(picker: Picker) -> Self {
        let (request_tx, request_rx) = mpsc::channel();
        let (response_tx, response_rx) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("mforge-preview-image".into())
            .spawn(move || resize_worker(request_rx, response_tx));
        let status = match &worker {
            Ok(_) => RendererStatus::Empty,
            Err(error) => RendererStatus::Failed(format!("could not start image worker: {error}")),
        };
        Self {
            picker,
            requests: worker.as_ref().ok().map(|_| request_tx),
            responses: response_rx,
            worker: worker.ok(),
            committed: None,
            committed_generation: None,
            candidate: None,
            candidate_generation: None,
            next_generation: 0,
            busy: false,
            status,
            presented: false,
        }
    }

    /// Stages a packed RGBA8 replacement without discarding the committed image.
    pub(crate) fn set_image(
        &mut self,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<(), String> {
        let expected = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or_else(|| "preview image dimensions overflow host address space".to_owned())?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(format!(
                "preview image payload is invalid: {width}x{height} requires {expected} RGBA8 bytes, got {}",
                pixels.len()
            ));
        }
        if self.requests.is_none() {
            return Err("preview image worker is unavailable".into());
        }
        let image = RgbaImage::from_raw(width, height, pixels)
            .ok_or_else(|| "preview image payload could not be represented as RGBA8".to_owned())?;
        self.next_generation = self.next_generation.wrapping_add(1);
        self.candidate_generation = Some(self.next_generation);
        self.candidate = Some(TerminalImage {
            generation: self.next_generation,
            protocol: self
                .picker
                .new_resize_protocol(DynamicImage::ImageRgba8(image)),
            resize_elapsed: None,
        });
        self.status = RendererStatus::Resizing;
        Ok(())
    }

    /// Invalidates the pending candidate without clearing the committed image.
    pub(crate) fn cancel_pending_image(&mut self) {
        if self.candidate_generation.take().is_some() {
            self.candidate = None;
            self.status = if self.committed.is_some() {
                RendererStatus::Ready
            } else if self.committed_generation.is_some() {
                RendererStatus::Resizing
            } else {
                RendererStatus::Empty
            };
        }
    }

    /// Drops both the pending and committed images, ignoring outstanding resize replies.
    pub(crate) fn clear(&mut self) {
        self.cancel_pending_image();
        self.committed_generation = None;
        self.committed = None;
        self.presented = false;
        if self.requests.is_some() {
            self.status = RendererStatus::Empty;
        }
    }

    /// Applies native resize responses without blocking or reviving a canceled candidate.
    pub(crate) fn poll(&mut self) {
        match self.responses.try_recv() {
            Ok(result) => self.apply_resize_result(result),
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) if self.busy => {
                self.busy = false;
                self.status = RendererStatus::Failed("preview image worker stopped".into());
            }
            Err(TryRecvError::Disconnected) => {}
        }
    }

    fn apply_resize_result(&mut self, result: ResizeResult) {
        self.busy = false;
        match result.target {
            ResizeTarget::Candidate
                if self.candidate_generation == Some(result.image.generation) =>
            {
                if let Some(error) = result.error {
                    self.status = RendererStatus::Failed(error);
                } else {
                    self.candidate = Some(result.image);
                }
            }
            ResizeTarget::Committed
                if self.committed_generation == Some(result.image.generation) =>
            {
                if let Some(error) = result.error {
                    self.committed_generation = None;
                    if self.candidate_generation.is_none() {
                        self.status = RendererStatus::Failed(error);
                    }
                } else {
                    self.committed = Some(result.image);
                    if self.candidate_generation.is_none() {
                        self.status = RendererStatus::Ready;
                    }
                }
            }
            _ => {}
        }
    }

    /// Prepares the image for a draw and reports when a candidate is ready to become visible.
    pub(crate) fn prepare_for_draw(&mut self, area: Rect) -> bool {
        if area.width < 2 || area.height < 2 || self.has_failed() {
            return false;
        }
        let resize = Resize::Fit(None);
        if let Some(candidate) = &self.candidate {
            if let Some(size) = candidate.protocol.needs_resize(&resize, area.as_size()) {
                if !self.busy {
                    let image = self.candidate.take().expect("candidate resize is pending");
                    self.start_resize(ResizeTarget::Candidate, image, size);
                }
                return false;
            }
            self.committed_generation = self.candidate_generation.take();
            self.committed = self.candidate.take();
            self.presented = false;
            self.status = RendererStatus::Ready;
            return true;
        }
        if !self.busy
            && self.candidate_generation.is_none()
            && let Some(size) = self
                .committed
                .as_ref()
                .and_then(|image| image.protocol.needs_resize(&resize, area.as_size()))
        {
            let image = self.committed.take().expect("committed resize is pending");
            self.presented = false;
            self.start_resize(ResizeTarget::Committed, image, size);
        }
        false
    }

    fn start_resize(&mut self, target: ResizeTarget, image: TerminalImage, size: Size) {
        let sent = self.requests.as_ref().is_some_and(|requests| {
            requests
                .send(ResizeJob {
                    target,
                    image,
                    size,
                })
                .is_ok()
        });
        self.busy = sent;
        self.status = if sent {
            RendererStatus::Resizing
        } else {
            RendererStatus::Failed("preview image worker stopped".into())
        };
    }

    /// Returns worker CPU wall time spent preparing the committed image.
    pub(crate) fn resize_encode_elapsed(&self) -> Option<Duration> {
        self.committed.as_ref()?.resize_elapsed
    }

    /// Reports whether the requested image has been emitted to the terminal frame buffer.
    pub(crate) fn has_presented_image(&self) -> bool {
        self.presented && self.candidate_generation.is_none()
    }

    /// Reports a worker or terminal encoding error.
    pub(crate) fn has_failed(&self) -> bool {
        matches!(self.status, RendererStatus::Failed(_))
    }

    #[cfg(test)]
    pub(crate) fn draw(&mut self, frame: &mut Frame<'_>, area: Rect) {
        self.prepare_for_draw(area);
        self.draw_committed(frame, area);
    }

    /// Renders a fitted committed image without promoting a pending candidate.
    pub(crate) fn draw_committed(&mut self, frame: &mut Frame<'_>, area: Rect) {
        if area.width == 0 || area.height == 0 {
            return;
        }
        if area.width < 2 || area.height < 2 {
            frame.render_widget(
                Paragraph::new("Terminal area is too small")
                    .style(ratatui::style::Style::default().fg(Color::Yellow)),
                area,
            );
            return;
        }
        if let Some(image) = &mut self.committed
            && image
                .protocol
                .needs_resize(&Resize::Fit(None), area.as_size())
                .is_none()
        {
            image.protocol.render(area, frame.buffer_mut());
            self.presented = true;
            return;
        }
        let text = match &self.status {
            RendererStatus::Empty => "No preview image".to_owned(),
            RendererStatus::Resizing => "Preparing preview image…".to_owned(),
            RendererStatus::Ready => "Preview image unavailable".to_owned(),
            RendererStatus::Failed(error) => format!("Preview image unavailable: {error}"),
        };
        frame.render_widget(Paragraph::new(text), area);
    }
}

fn resize_worker(requests: Receiver<ResizeJob>, responses: Sender<ResizeResult>) {
    while let Ok(mut job) = requests.recv() {
        let started = Instant::now();
        job.image
            .protocol
            .resize_encode(&Resize::Fit(None), job.size);
        let error = job
            .image
            .protocol
            .last_encoding_result()
            .and_then(Result::err)
            .map(|error| error.to_string());
        job.image.resize_elapsed = Some(started.elapsed());
        if responses
            .send(ResizeResult {
                target: job.target,
                image: job.image,
                error,
            })
            .is_err()
        {
            break;
        }
    }
}

impl Drop for PreviewRenderer {
    fn drop(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{thread, time::Duration};

    use ratatui::{Terminal, backend::TestBackend, layout::Rect, style::Color};
    use ratatui_image::picker::Picker;

    use super::PreviewRenderer;

    #[test]
    fn preview_renderer_keeps_the_last_image_while_a_replacement_is_unpresented() {
        let mut renderer = PreviewRenderer::new(Picker::halfblocks());
        let mut terminal = Terminal::new(TestBackend::new(12, 8)).unwrap();
        let image_area = Rect::new(1, 1, 8, 5);
        let draw_image = |terminal: &mut Terminal<TestBackend>, renderer: &mut PreviewRenderer| {
            terminal
                .draw(|frame| renderer.draw(frame, image_area))
                .unwrap();
            let cell = terminal.backend().buffer().cell((1, 1)).unwrap();
            (cell.symbol().to_owned(), cell.fg, cell.bg)
        };

        renderer
            .set_image(10, 20, [255, 0, 0, 255].repeat(200))
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !renderer.has_presented_image() && std::time::Instant::now() < deadline {
            renderer.poll();
            draw_image(&mut terminal, &mut renderer);
            thread::sleep(Duration::from_millis(5));
        }
        assert!(
            renderer.has_presented_image(),
            "initial image must be emitted"
        );
        let red = draw_image(&mut terminal, &mut renderer);
        let red_color = Color::Rgb(255, 0, 0);
        assert_eq!(red, (" ".to_owned(), red_color, red_color));

        renderer
            .set_image(10, 20, [0, 255, 0, 255].repeat(200))
            .unwrap();
        // Do not poll the resize response. The candidate cannot be installed on
        // this draw, even if the native worker has already finished its resize.
        assert_eq!(
            draw_image(&mut terminal, &mut renderer),
            red,
            "staging must keep the last emitted image until replacement presentation"
        );
        assert!(!renderer.has_presented_image());

        renderer.cancel_pending_image();
        let result = renderer
            .responses
            .recv_timeout(Duration::from_secs(2))
            .expect("canceled resize must finish");
        assert!(result.error.is_none(), "native candidate encoding failed");
        renderer.apply_resize_result(result);
        assert_eq!(draw_image(&mut terminal, &mut renderer), red);
        assert!(renderer.has_presented_image());

        renderer
            .set_image(10, 20, [0, 255, 0, 255].repeat(200))
            .unwrap();
        assert_eq!(draw_image(&mut terminal, &mut renderer), red);
        renderer.cancel_pending_image();
        let mut result = renderer
            .responses
            .recv_timeout(Duration::from_secs(2))
            .expect("second canceled resize must finish");
        result.error = Some("injected stale terminal encoding error".into());
        renderer.apply_resize_result(result);
        assert!(!renderer.has_failed());
        assert_eq!(draw_image(&mut terminal, &mut renderer), red);
        assert!(renderer.has_presented_image());

        renderer
            .set_image(10, 20, [0, 255, 0, 255].repeat(200))
            .unwrap();
        assert_eq!(draw_image(&mut terminal, &mut renderer), red);
        let result = renderer
            .responses
            .recv_timeout(Duration::from_secs(2))
            .expect("eligible replacement must finish encoding");
        renderer.apply_resize_result(result);
        let green = Color::Rgb(0, 255, 0);
        assert_eq!(
            draw_image(&mut terminal, &mut renderer),
            (" ".to_owned(), green, green)
        );
        assert!(renderer.has_presented_image());
    }

    #[test]
    fn halfblock_picker_renders_upper_and_lower_image_pixels() {
        let mut renderer = PreviewRenderer::new(Picker::halfblocks());
        let pixels = (0..20)
            .flat_map(|y| {
                (0..10).flat_map(move |_| {
                    if y < 10 {
                        [255, 0, 0, 255]
                    } else {
                        [0, 0, 255, 255]
                    }
                })
            })
            .collect();
        renderer.set_image(10, 20, pixels).unwrap();
        let mut terminal = Terminal::new(TestBackend::new(12, 8)).unwrap();
        for _ in 0..20 {
            renderer.poll();
            terminal
                .draw(|frame| renderer.draw(frame, Rect::new(1, 1, 8, 5)))
                .unwrap();
            if renderer.status == super::RendererStatus::Ready {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(renderer.status, super::RendererStatus::Ready);
        assert!(renderer.has_presented_image());
        assert!(renderer.resize_encode_elapsed().is_some());
        let buffer = terminal.backend().buffer();
        let image_cell = buffer.cell((1, 1)).expect("image cell should exist");
        assert_eq!(image_cell.symbol(), "▀");
        let Color::Rgb(foreground_red, foreground_green, foreground_blue) = image_cell.fg else {
            panic!(
                "upper half should use truecolor foreground: {:?}",
                image_cell.fg
            );
        };
        let Color::Rgb(background_red, background_green, background_blue) = image_cell.bg else {
            panic!(
                "lower half should use truecolor background: {:?}",
                image_cell.bg
            );
        };
        assert!(
            foreground_red > foreground_blue,
            "upper half should remain red-dominant"
        );
        assert_eq!(foreground_green, 0);
        assert!(
            background_blue > background_red,
            "lower half should remain blue-dominant"
        );
        assert_eq!(background_green, 0);
    }

    #[test]
    fn aspect_fit_reports_a_bounded_size_for_wide_and_tall_images() {
        use ratatui::layout::Size;
        use ratatui_image::Resize;

        let mut renderer = PreviewRenderer::new(Picker::halfblocks());
        renderer.set_image(8, 2, vec![127; 8 * 2 * 4]).unwrap();
        let state = &renderer.candidate.as_ref().unwrap().protocol;
        let fitted = state.size_for(Resize::Fit(None), Size::new(10, 10));
        assert!(fitted.width <= 10 && fitted.height <= 10);
    }

    #[test]
    fn empty_and_tiny_areas_render_without_panicking() {
        let mut renderer = PreviewRenderer::new(Picker::halfblocks());
        let mut terminal = Terminal::new(TestBackend::new(3, 2)).unwrap();
        terminal
            .draw(|frame| renderer.draw(frame, Rect::new(0, 0, 1, 1)))
            .unwrap();
        assert_eq!(
            terminal.backend().buffer().cell((0, 0)).unwrap().symbol(),
            "T"
        );
        terminal
            .draw(|frame| renderer.draw(frame, Rect::new(0, 0, 0, 0)))
            .unwrap();
    }

    #[test]
    fn malformed_image_payload_is_rejected_without_installing_a_protocol() {
        let mut renderer = PreviewRenderer::new(Picker::halfblocks());
        let error = renderer.set_image(2, 2, vec![0; 15]).unwrap_err();
        assert!(error.contains("requires 16 RGBA8 bytes"));
        assert!(renderer.candidate.is_none());
        assert_eq!(renderer.status, super::RendererStatus::Empty);
    }
}
