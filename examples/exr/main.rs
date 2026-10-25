use std::path::PathBuf;

use motionforge::{
    DeepImageChannel, DeepImageLayer, Error, ExrBlock, ExrPartSpec, ExrSampleType, ImageChannel,
    ImageDocument, ImageLayer, ImagePart, MultipartImageDocument, Result,
};

fn main() -> Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let input = root.join("exr/input/hdr-rgba.exr");
    let output = root.join("exr/output/hdr-rgba-roundtrip.exr");
    let width = 64;
    let height = 32;
    let pixels = (width * height) as usize;
    let red = (0..pixels)
        .map(|index| {
            let x = index % width as usize;
            x as f32 / (width - 1) as f32 * 4.0
        })
        .collect();
    let green = (0..pixels)
        .map(|index| {
            let y = index / width as usize;
            y as f32 / (height - 1) as f32 * 2.0
        })
        .collect();
    let blue = (0..pixels)
        .map(|index| {
            let x = index % width as usize;
            let y = index / width as usize;
            ((x + y) % 16) as f32 / 15.0 * 3.0
        })
        .collect();
    let document = ImageDocument::new(
        width,
        height,
        vec![ImageLayer::new(
            "beauty",
            width,
            height,
            vec![
                ImageChannel::new("R", ExrSampleType::Float, red),
                ImageChannel::new("G", ExrSampleType::Float, green),
                ImageChannel::new("B", ExrSampleType::Float, blue),
                ImageChannel::new("A", ExrSampleType::Float, vec![1.0; pixels]),
            ],
        )],
    )?;
    document.write(&input)?;

    let decoded = ImageDocument::read(&input)?;
    if decoded != document {
        return Err(Error::InvalidArgument(
            "EXR example input did not round-trip before output processing".into(),
        ));
    }
    decoded.write(&output)?;

    let multipart_input = root.join("exr/input/multipart-deep.exr");
    let multipart_output = root.join("exr/output/multipart-deep-roundtrip.exr");
    let mut tiled_half = ImageLayer::new(
        "tiled-half",
        2,
        2,
        vec![ImageChannel::new(
            "Y",
            ExrSampleType::Half,
            vec![0.0, 1.5, 2.25, 65_504.0],
        )],
    );
    tiled_half.storage = ExrPartSpec {
        block: ExrBlock::Tiles {
            width: 1,
            height: 1,
        },
    };
    let multipart = MultipartImageDocument::new(vec![
        ImagePart::Flat(ImageLayer::new(
            "beauty",
            2,
            1,
            vec![ImageChannel::new(
                "R",
                ExrSampleType::Float,
                vec![0.25, 0.5],
            )],
        )),
        ImagePart::Flat(tiled_half),
        ImagePart::Deep(DeepImageLayer {
            name: "deep-scanline".into(),
            width: 2,
            height: 1,
            channels: vec![DeepImageChannel {
                name: "Z".into(),
                sample_type: ExrSampleType::Float,
                samples: vec![vec![0.5], vec![1.0, 2.0]],
            }],
            storage: ExrPartSpec::default(),
        }),
        ImagePart::Deep(DeepImageLayer {
            name: "deep-tiled".into(),
            width: 2,
            height: 1,
            channels: vec![DeepImageChannel {
                name: "Z".into(),
                sample_type: ExrSampleType::Half,
                samples: vec![vec![1.0, 2.0], vec![3.0]],
            }],
            storage: ExrPartSpec {
                block: ExrBlock::Tiles {
                    width: 1,
                    height: 1,
                },
            },
        }),
    ])?
    .with_metadata(motionforge::ImageMetadata {
        owner: Some("MotionForge".into()),
        comments: Some("complete supported EXR matrix".into()),
        pixel_aspect: 1.25,
    });
    multipart.write(&multipart_input)?;
    let decoded_multipart = MultipartImageDocument::read(&multipart_input)?;
    if decoded_multipart != multipart {
        return Err(Error::InvalidArgument(
            "multipart/deep EXR example did not round-trip".into(),
        ));
    }
    decoded_multipart.write(&multipart_output)?;
    println!("wrote EXR input and output fixtures");
    Ok(())
}
