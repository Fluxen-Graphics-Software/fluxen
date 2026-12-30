struct Polygon {
    count: u32,
    invert: u32,
    feather: f32,
    padding: u32,
    edges: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var result: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(2) var<uniform> polygon: Polygon;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(source);
    if any(id.xy >= size) {
        return;
    }
    let p = vec2<f32>(id.xy) + vec2<f32>(0.5);
    var inside = false;
    var nearest_squared = polygon.feather * polygon.feather;
    for (var i = 0u; i < polygon.count; i++) {
        let edge = polygon.edges[i];
        let a = edge.xy * vec2<f32>(size);
        let b = edge.zw * vec2<f32>(size);
        let segment = b - a;
        // The half-open crossing rule counts a shared vertex only once.
        if (a.y > p.y) != (b.y > p.y) {
            let crossing = a.x + (p.y - a.y) * segment.x / segment.y;
            if p.x < crossing {
                inside = !inside;
            }
        }
        if polygon.feather > 0.0 {
            let length_squared = dot(segment, segment);
            if length_squared > 0.0 {
                let t = clamp(dot(p - a, segment) / length_squared, 0.0, 1.0);
                let delta = p - (a + t * segment);
                nearest_squared = min(nearest_squared, dot(delta, delta));
            }
        }
    }
    var alpha = select(0.0, 1.0, inside);
    if polygon.feather > 0.0 {
        let signed_distance = select(-1.0, 1.0, inside) * sqrt(nearest_squared);
        alpha = clamp(0.5 + signed_distance / polygon.feather, 0.0, 1.0);
    }
    if polygon.invert != 0u {
        alpha = 1.0 - alpha;
    }
    textureStore(result, vec2<i32>(id.xy), vec4<f32>(alpha));
}
