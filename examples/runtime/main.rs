//! Demonstrate Auto frame-rate resolution, progress reporting, and cooperative cancellation.

use std::{fs, path::PathBuf};

use motionforge::{
    CachePaths, CancellationToken, Error, FrameRate, FrameRateSpec, FrameSequence, FrameSink,
    FrameStream, FrameWriter, Input, Output, Progress, Result, SequenceFormat,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("blur/input/frame-%03d.png");
    let output = root.join("runtime/output/frame-%03d.png");
    let mut stream = FrameSequence::open_auto(
        Input::sequence(&input, FrameRateSpec::Auto, 1),
        Some(CachePaths::from_stem(root.join("runtime/output/cache"))),
    )?;
    let resolved_rate = stream.frame_rate().unwrap_or(FrameRate::new(1, 1)?);
    let token = CancellationToken::new();
    let mut reports = Vec::new();
    let mut writer = FrameWriter::open(Output::Sequence {
        pattern: output,
        format: SequenceFormat::Png,
        frame_rate: resolved_rate,
        start_number: 1,
    })?;
    let mut written = 0_u64;
    loop {
        let token_for_report = token.clone();
        let frame = match stream.next_envelope_controlled(&token, &mut |progress: Progress| {
            reports.push(progress.processed_frames);
            if progress.processed_frames >= 2 {
                token_for_report.cancel();
            }
        }) {
            Ok(frame) => frame,
            Err(Error::Cancelled) => break,
            Err(error) => return Err(error),
        };
        let Some(frame) = frame else { break };
        writer.write_envelope(&frame)?;
        written += 1;
    }
    writer.finish()?;
    fs::write(
        root.join("runtime/output/progress.txt"),
        format!(
            "resolved_rate={}/{} written={written} reports={reports:?}\n",
            resolved_rate.numerator(),
            resolved_rate.denominator()
        ),
    )?;
    println!(
        "Auto stream resolved to {}/{} fps and stopped after {written} frames",
        resolved_rate.numerator(),
        resolved_rate.denominator()
    );
    Ok(())
}
