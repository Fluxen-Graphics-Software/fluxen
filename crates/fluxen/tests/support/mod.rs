use fluxen::{
    graph::{GraphSession, ProcessingSessionError},
    wgpu::WgpuBackendError,
};

/// Skips only unavailable optional hardware and reports every other session failure.
#[track_caller]
pub fn session_or_skip(
    result: Result<GraphSession, ProcessingSessionError>,
) -> Option<GraphSession> {
    match result {
        Ok(session) => Some(session),
        Err(ProcessingSessionError::Backend(WgpuBackendError::Context(error)))
            if std::env::var("MOTIONFORGE_REQUIRE_GPU").as_deref() != Ok("1") =>
        {
            eprintln!(
                "SKIP {} without a GPU context ({error})",
                std::panic::Location::caller()
            );
            None
        }
        Err(error) => panic!("graph session setup failed ({error})"),
    }
}
