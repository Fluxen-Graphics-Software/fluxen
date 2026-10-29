use std::path::PathBuf;

use clap::{Args, Parser, Subcommand};
use motionforge::algorithms::GaussianBlur;

fn parse_blur(value: &str) -> Result<GaussianBlur, String> {
    let (radius, sigma) = value
        .split_once(',')
        .ok_or_else(|| "blur must be RADIUS,SIGMA".to_owned())?;
    if sigma.contains(',') {
        return Err("blur must be RADIUS,SIGMA".into());
    }
    let radius = radius
        .parse()
        .map_err(|_| "blur radius must be a u32".to_owned())?;
    let sigma = sigma
        .parse()
        .map_err(|_| "blur sigma must be a number".to_owned())?;
    GaussianBlur::new(radius, sigma).map_err(|error| error.to_string())
}

/// Command-line interface definition for MotionForge.
#[derive(Debug, Parser)]
#[command(
    name = "motionforge",
    version,
    about = "GPU-accelerated temporal video processing"
)]
pub struct Cli {
    /// Selected input mode and its processing options.
    #[command(subcommand)]
    pub command: Command,
}

/// Supported media input modes.
#[derive(Debug, Subcommand)]
pub enum Command {
    /// Decode a video file and write a processed video.
    Video {
        /// Input video path.
        input: PathBuf,
        /// Raw-frame cache stem.
        cache_stem: PathBuf,
        /// Output video path.
        #[arg(short, long)]
        output: PathBuf,
        /// Effect options.
        #[command(flatten)]
        effects: EffectArgs,
    },
    /// Decode an image sequence and write a processed image sequence.
    Sequence {
        /// Input pattern, such as `frames/frame_%05d.png`.
        pattern: PathBuf,
        /// Input frame rate, such as `24/1`, or `auto` to use the demuxer default.
        fps: String,
        /// First input frame number.
        start_number: u32,
        /// Raw-frame cache stem.
        cache_stem: PathBuf,
        /// Output pattern, such as `out/frame_%05d.png`.
        #[arg(short, long)]
        output: PathBuf,
        /// Effect options.
        #[command(flatten)]
        effects: EffectArgs,
    },
    /// Read and write a flat EXR document while validating a selected GPU plane.
    Exr {
        /// Input EXR document.
        input: PathBuf,
        /// Layer to select for validation.
        #[arg(long)]
        layer: String,
        /// Comma-separated channels to select, for example `R,G,B`.
        #[arg(long)]
        channels: String,
        /// Output EXR document.
        #[arg(short, long)]
        output: PathBuf,
        /// Effect options. Only the float-capable blur path is supported for EXR.
        #[command(flatten)]
        effects: EffectArgs,
    },
}

/// Effects accepted by the first CLI vertical slice.
#[derive(Debug, Args)]
pub struct EffectArgs {
    /// Apply a Sobel gradient.
    #[arg(long)]
    pub sobel: bool,
    /// Apply Gaussian blur using `RADIUS,SIGMA`.
    #[arg(long, value_name = "RADIUS,SIGMA", value_parser = parse_blur)]
    pub blur: Option<GaussianBlur>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sequence_output_and_effects() {
        let cli = Cli::try_parse_from([
            "motionforge",
            "sequence",
            "before/%03d.png",
            "24/1",
            "1",
            "cache/stem",
            "--output",
            "after/%03d.png",
            "--sobel",
            "--blur",
            "2,1.2",
        ])
        .unwrap();

        let Command::Sequence {
            output, effects, ..
        } = cli.command
        else {
            panic!("expected sequence command");
        };
        assert_eq!(output, PathBuf::from("after/%03d.png"));
        assert!(effects.sobel);
        assert_eq!(
            effects.blur,
            Some(motionforge::algorithms::GaussianBlur::new(2, 1.2).unwrap())
        );
    }

    #[test]
    fn requires_an_output_path() {
        let result = Cli::try_parse_from(["motionforge", "video", "input.mkv", "cache/stem"]);
        assert!(result.is_err());
    }

    #[test]
    fn parses_exr_plane_selection() {
        let cli = Cli::try_parse_from([
            "motionforge",
            "exr",
            "input.exr",
            "--layer",
            "beauty",
            "--channels",
            "R,G,B",
            "--output",
            "output.exr",
            "--blur",
            "2,1.2",
        ])
        .unwrap();

        assert!(
            matches!(cli.command, Command::Exr { effects, .. } if effects.blur == Some(motionforge::algorithms::GaussianBlur::new(2, 1.2).unwrap()))
        );
    }

    #[test]
    fn rejects_invalid_blur_settings_during_argument_parsing() {
        let result = Cli::try_parse_from([
            "motionforge",
            "sequence",
            "before/%03d.png",
            "24/1",
            "1",
            "cache/stem",
            "--output",
            "after/%03d.png",
            "--blur",
            "2,0",
        ]);

        assert!(result.is_err());
    }
}
