//! Apply a portable WGSL optical flare/glow effect to an image sequence.

#[path = "../support.rs"]
mod support;

use motionforge::{
    FlareAnimation, FlareColor, FlareElement, FlareElementId, FlareElementSpec, FlareSource,
    FlareSourceSet, LensFlare, LensFlareEffect, Pipeline, Result,
};

fn main() -> Result<()> {
    let mut pipeline =
        Pipeline::wgpu().map_err(|error| motionforge::Error::InvalidArgument(error.to_string()))?;
    let flare = LensFlare::new_with_ids(
        FlareSource::new(0.72, 0.38).expect("example flare source is valid"),
        vec![
            FlareElementSpec {
                id: FlareElementId::new(1),
                element: FlareElement::Glow {
                    radius: 0.18,
                    intensity: 0.9,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(2),
                element: FlareElement::Halo {
                    inner_radius: 0.2,
                    outer_radius: 0.28,
                    intensity: 0.35,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(3),
                element: FlareElement::Ring {
                    radius: 0.34,
                    thickness: 0.025,
                    intensity: 0.3,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(4),
                element: FlareElement::Streak {
                    length: 0.42,
                    width: 0.018,
                    rotation: 0.0,
                    intensity: 0.25,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(5),
                element: FlareElement::Ghost {
                    offset: -0.75,
                    radius: 0.08,
                    intensity: 0.3,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(6),
                element: FlareElement::Iris {
                    radius: 0.12,
                    softness: 0.025,
                    blades: 6,
                    intensity: 0.2,
                    color: FlareColor::WARM_WHITE,
                },
            },
            FlareElementSpec {
                id: FlareElementId::new(7),
                element: FlareElement::Starburst {
                    radius: 0.3,
                    rays: 8,
                    rotation: 0.2,
                    intensity: 0.2,
                    color: FlareColor::WARM_WHITE,
                },
            },
        ],
    )
    .expect("example flare configuration is valid")
    .with_sources(
        FlareSourceSet::new(vec![
            FlareSource::new(0.72, 0.38).expect("primary flare source is valid"),
            FlareSource::new(0.28, 0.62).expect("secondary flare source is valid"),
        ])
        .expect("example multi-source configuration is valid"),
    );
    let animation = FlareAnimation::new(0x4D4F_5449_4F4E)
        .with_shimmer(0.08, 0.75)
        .expect("example animation is valid");
    pipeline.push(LensFlareEffect::new(flare).with_animation(animation));
    support::run_sequence("optical_flare", pipeline)
}
