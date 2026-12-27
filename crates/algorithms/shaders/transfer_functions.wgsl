fn decode_srgb(value: f32) -> f32 {
    if (value <= 0.04045) { return value / 12.92; }
    return pow((value + 0.055) / 1.055, 2.4);
}

fn encode_srgb(value: f32) -> f32 {
    if (value <= 0.0031308) { return value * 12.92; }
    return 1.055 * pow(value, 1.0 / 2.4) - 0.055;
}

fn decode_pq(value: f32) -> f32 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let powered = pow(max(value, 0.0), 1.0 / m2);
    return pow(max((powered - c1) / (c2 - c3 * powered), 0.0), 1.0 / m1);
}

fn encode_pq(value: f32) -> f32 {
    let m1 = 2610.0 / 16384.0;
    let m2 = 2523.0 / 32.0;
    let c1 = 3424.0 / 4096.0;
    let c2 = 2413.0 / 128.0;
    let c3 = 2392.0 / 128.0;
    let powered = pow(max(value, 0.0), m1);
    return pow((c1 + c2 * powered) / (1.0 + c3 * powered), m2);
}

fn decode_hlg(value: f32) -> f32 {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if (value <= 0.5) { return (value * value) / 3.0; }
    return (exp((value - c) / a) + b) / 12.0;
}

fn encode_hlg(value: f32) -> f32 {
    let a = 0.17883277;
    let b = 0.28466892;
    let c = 0.55991073;
    if (value <= 1.0 / 12.0) { return sqrt(3.0 * value); }
    return a * log(12.0 * value - b) + c;
}

fn decode_transfer(value: f32, mode: u32) -> f32 {
    if (mode == 1u) { return decode_srgb(value); }
    if (mode == 2u) { return decode_pq(value); }
    if (mode == 3u) { return decode_hlg(value); }
    return value;
}

fn encode_transfer(value: f32, mode: u32) -> f32 {
    if (mode == 1u) { return encode_srgb(value); }
    if (mode == 2u) { return encode_pq(value); }
    if (mode == 3u) { return encode_hlg(value); }
    return value;
}
