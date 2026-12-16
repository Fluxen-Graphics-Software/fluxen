#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

namespace multifocus {
using Affine = cv::Matx33d;
constexpr float minus_infinity = -std::numeric_limits<float>::infinity();
constexpr float pi_limit = 0.15f;
constexpr int round_limit = 200;

struct Candidate {
    float angle = 0, scale = 1, x = 0, y = 0;
};
struct RegistrationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct Registration {
    Affine map;
    float confidence, overlap, runner_score;
    int rounds;
};

inline cv::Matx23f warp(const Candidate& c, cv::Size s) {
    const float a = c.scale * std::cos(c.angle), b = c.scale * std::sin(c.angle);
    const float x = (s.width - 1) * 0.5f, y = (s.height - 1) * 0.5f;
    return {a, -b, x - a * x + b * y + c.x, b, a, y - b * x - a * y + c.y};
}

inline Affine matrix(const Candidate& c, cv::Size s) {
    const auto m = warp(c, s);
    return {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1), m(1, 2), 0, 0, 1};
}

inline double mapped_rms(const Affine& a, const Affine& b, cv::Size s) {
    const double w = s.width - 1, h = s.height - 1;
    double sum = 0;
    for (const auto& p : {cv::Vec3d(0, 0, 1), cv::Vec3d(w, 0, 1), cv::Vec3d(0, h, 1),
                          cv::Vec3d(w, h, 1), cv::Vec3d(w * .5, h * .5, 1)}) {
        const auto d = (a - b) * p;
        sum += d.dot(d);
    }
    return std::sqrt(sum / 5.0);
}

inline Affine lift(const Affine& m, cv::Size full, cv::Size proxy) {
    const double x = double(full.width) / proxy.width, y = double(full.height) / proxy.height;
    const Affine h(x, 0, (x - 1) * .5, 0, y, (y - 1) * .5, 0, 0, 1);
    return h * m * h.inv();
}

// Fixture control input uses the half-pixel centers of 8:1 opaque RGBA8 downsampling.
inline cv::Mat luma_proxy(const cv::Mat& source) {
    if (source.size() != cv::Size(1280, 960) || source.type() != CV_8UC4) {
        throw RegistrationError("expected native opaque 1280x960 RGBA8");
    }
    cv::Mat luma(120, 160, CV_32F);
    for (int y = 0; y < luma.rows; ++y) {
        const auto* top = source.ptr<cv::Vec4b>(8 * y + 3);
        const auto* bottom = source.ptr<cv::Vec4b>(8 * y + 4);
        auto* row = luma.ptr<float>(y);
        for (int x = 0; x < luma.cols; ++x) {
            const int from = x * 8 + 3;
            cv::Vec3f rgb;
            for (int channel = 0; channel < 3; ++channel) {
                const std::array<uint8_t, 4> values{top[from][channel], top[from + 1][channel],
                                                    bottom[from][channel],
                                                    bottom[from + 1][channel]};
                float sum = 0;
                for (const auto value : values) {
                    sum += value / 255.f * .25f;
                }
                rgb[channel] = std::round(std::clamp(sum, 0.f, 1.f) * 255.f);
            }
            row[x] = .299f * rgb[0] + .587f * rgb[1] + .114f * rgb[2];
        }
    }
    return luma;
}

inline float score(const cv::Mat& ref, const cv::Mat& move, Candidate c, int stride) {
    const auto m = warp(c, ref.size());
    double sum_u = 0, sum_v = 0, squares_u = 0, squares_v = 0, products = 0;
    int count = 0;
    for (int y = 0; y < ref.rows; y += stride) {
        const auto* row = ref.ptr<float>(y);
        for (int x = 0; x < ref.cols; x += stride) {
            const float sx = m(0, 0) * x + m(0, 1) * y + m(0, 2),
                        sy = m(1, 0) * x + m(1, 1) * y + m(1, 2);
            if (sx < 1 || sy < 1 || sx >= ref.cols - 2 || sy >= ref.rows - 2) {
                continue;
            }
            const int ix = static_cast<int>(sx), iy = static_cast<int>(sy);
            const float fx = sx - ix, fy = sy - iy;
            const auto* top = move.ptr<float>(iy) + ix;
            const auto* bottom = move.ptr<float>(iy + 1) + ix;
            const float a = top[0] * (1 - fx) + top[1] * fx,
                        b = bottom[0] * (1 - fx) + bottom[1] * fx;
            const double u = row[x], v = a * (1 - fy) + b * fy;
            ++count;
            sum_u += u;
            sum_v += v;
            squares_u += u * u;
            squares_v += v * v;
            products += u * v;
        }
    }
    if (count < 16) {
        return minus_infinity;
    }
    const double norm = std::sqrt(std::max(0., squares_u - sum_u * sum_u / count) *
                                  std::max(0., squares_v - sum_v * sum_v / count));
    return norm > std::numeric_limits<double>::epsilon()
               ? float((products - sum_u * sum_v / count) / norm)
               : minus_infinity;
}

inline float overlap(Candidate c, cv::Size s) {
    const auto m = warp(c, s);
    int count = 0;
    for (int y = 0; y < s.height; ++y) {
        for (int x = 0; x < s.width; ++x) {
            const auto p = m * cv::Vec3f(x, y, 1);
            count += p[0] >= 0 && p[0] < s.width - 1 && p[1] >= 0 && p[1] < s.height - 1;
        }
    }
    return float(count) / s.area();
}

inline Candidate bounded(Candidate c, float shift) {
    return {std::clamp(c.angle, -pi_limit, pi_limit), std::clamp(c.scale, .75f, 1.25f),
            std::clamp(c.x, -shift, shift), std::clamp(c.y, -shift, shift)};
}

struct Scored {
    Candidate transform;
    float value = minus_infinity;
};

inline Scored best_seed(const cv::Mat& r, const cv::Mat& m, float angle, float scale, int xmin,
                        int xmax, int ymin, int ymax, float limit) {
    Scored best{};
    for (int y = ymin; y <= ymax; ++y) {
        for (int x = xmin; x <= xmax; ++x) {
            const auto c = bounded({angle, scale, float(x), float(y)}, limit);
            const auto value = score(r, m, c, 4);
            if (value > best.value) {
                best = {c, value};
            }
        }
    }
    return best;
}

inline cv::Point3d phase_peak(const cv::Mat& r, const cv::Mat& m, int shift) {
    auto power_two = [](int extent) {
        int size = 1;
        while (size < extent) {
            size *= 2;
        }
        return size;
    };
    const cv::Size extent(power_two(r.cols + 2 * shift + 2), power_two(r.rows + 2 * shift + 2));
    auto spectrum = [&](const cv::Mat& source) {
        cv::Mat padded(extent, CV_32F, cv::Scalar(std::round(cv::mean(source)[0])));
        const cv::Rect region((extent.width - r.cols) / 2, (extent.height - r.rows) / 2, r.cols,
                              r.rows);
        auto center = padded(region);
        for (int y = 0; y < source.rows; ++y) {
            for (int x = 0; x < source.cols; ++x) {
                center.at<float>(y, x) = std::round(source.at<float>(y, x));
            }
        }
        cv::Mat result;
        cv::dft(padded, result, cv::DFT_COMPLEX_OUTPUT);
        return result;
    };
    cv::Mat cross;
    cv::mulSpectrums(spectrum(m), spectrum(r), cross, 0, true);
    for (int y = 0; y < cross.rows; ++y) {
        for (int x = 0; x < cross.cols; ++x) {
            auto& value = cross.at<cv::Vec2f>(y, x);
            const float length = std::sqrt(value.dot(value));
            value = length > std::numeric_limits<float>::epsilon() ? value / length : cv::Vec2f();
        }
    }
    cv::Mat surface;
    cv::idft(cross, surface, cv::DFT_REAL_OUTPUT | cv::DFT_SCALE);
    cv::Point at;
    double value;
    cv::minMaxLoc(surface, nullptr, &value, nullptr, &at);
    return {double(at.x <= extent.width / 2 ? at.x : at.x - extent.width),
            double(at.y <= extent.height / 2 ? at.y : at.y - extent.height), value};
}

inline Scored refine(const cv::Mat& r, const cv::Mat& m, Candidate c, bool proxy, int& rounds) {
    const std::array<int, 5> full_strides{8, 4, 2, 1, 1};
    const float max_shift = std::min(r.rows, r.cols) * .25f;
    float da = pi_limit / (proxy ? 8.f : 16.f), ds = .5f / (proxy ? 8.f : 16.f), dt = 1;
    Scored best{c, score(r, m, c, 1)};
    for (int level = 0; level < (proxy ? 6 : 5); ++level) {
        const int stride = proxy ? 1 : full_strides[level];
        for (int i = 0; i < 2 && rounds < round_limit; ++i) {
            const Candidate anchor = best.transform;
            best.value = minus_infinity;
            for (int a = -1; a <= 1; ++a) {
                for (int s = -1; s <= 1; ++s) {
                    for (int y = -1; y <= 1; ++y) {
                        for (int x = -1; x <= 1; ++x) {
                            const auto q = bounded({anchor.angle + a * da, anchor.scale + s * ds,
                                                    anchor.x + x * dt, anchor.y + y * dt},
                                                   max_shift);
                            const float value = score(r, m, q, stride);
                            if (value > best.value) {
                                best = {q, value};
                            }
                        }
                    }
                }
            }
            ++rounds;
        }
        da *= .25f;
        ds *= .25f;
        dt *= .25f;
    }
    return best;
}

inline Scored refine_multiscale(const cv::Mat& reference, const cv::Mat& moving,
                                const cv::Mat& coarse_reference, const cv::Mat& coarse_moving,
                                Candidate seed, int& rounds) {
    Candidate estimate = refine(coarse_reference, coarse_moving, seed, true, rounds).transform;
    estimate.x *= 2;
    estimate.y *= 2;
    return refine(reference, moving, estimate, false, rounds);
}

inline std::optional<Registration> seeded(const cv::Mat& ref, const cv::Mat& move, const cv::Mat& r,
                                          const cv::Mat& m, int shift) {
    const auto phase = phase_peak(r, m, shift);
    if (phase.z < .70 || std::abs(phase.x) > shift + 2 || std::abs(phase.y) > shift + 2) {
        return std::nullopt;
    }
    const auto translation = best_seed(r, m, 0, 1, -shift, shift, -shift, shift, shift);
    if (translation.value < .65f ||
        std::hypot(translation.transform.x - phase.x, translation.transform.y - phase.y) > 2) {
        return std::nullopt;
    }
    for (int y = -shift; y <= shift; ++y) {
        for (int x = -shift; x <= shift; ++x) {
            if (std::hypot(x - translation.transform.x, y - translation.transform.y) > 2 &&
                translation.value - score(r, m, {0, 1, float(x), float(y)}, 4) < .03f) {
                return std::nullopt;
            }
        }
    }
    std::vector<Scored> neighborhood;
    neighborhood.reserve(2025);
    for (int a = 0; a < 9; ++a) {
        for (int s = 0; s < 9; ++s) {
            for (int y = -2; y <= 2; ++y) {
                for (int x = -2; x <= 2; ++x) {
                    const auto c =
                        bounded({-pi_limit + 2 * pi_limit * a / 8, .75f + .5f * s / 8,
                                 translation.transform.x + x, translation.transform.y + y},
                                shift);
                    neighborhood.push_back({c, score(r, m, c, 4)});
                }
            }
        }
    }
    std::stable_sort(neighborhood.begin(), neighborhood.end(),
                     [](Scored a, Scored b) { return a.value > b.value; });
    const auto leader = neighborhood.front();
    if (leader.value < .65f) {
        return std::nullopt;
    }
    int rounds = 0;
    auto best = refine_multiscale(ref, move, r, m, leader.transform, rounds);
    float runner = minus_infinity;
    for (const auto& sample : neighborhood) {
        if (mapped_rms(matrix(leader.transform, r.size()), matrix(sample.transform, r.size()),
                       r.size()) <= 2) {
            continue;
        }
        if (leader.value - sample.value < .03f) {
            if (sample.value < .65f) {
                return std::nullopt;
            }
            const auto rival = refine_multiscale(ref, move, r, m, sample.transform, rounds);
            if (std::abs(best.value - rival.value) < .03f) {
                return std::nullopt;
            }
            runner = rival.value;
            if (rival.value > best.value) {
                runner = best.value;
                best = rival;
            }
        }
        break;
    }
    const float area = overlap(best.transform, ref.size());
    if (!std::isfinite(best.value) || best.value < .65f || area < .50f) {
        return std::nullopt;
    }
    return Registration{matrix(best.transform, ref.size()), (1 + best.value) * .5f, area, runner,
                        rounds};
}

inline bool local_peak(const cv::Mat& r, const cv::Mat& m, Scored c) {
    const auto a = c.transform;
    const float shift = std::min(r.rows, r.cols) * .25f;
    const std::array<Candidate, 8> offsets{{{-pi_limit / 4, 0, 0, 0},
                                            {pi_limit / 4, 0, 0, 0},
                                            {0, -.0625f, 0, 0},
                                            {0, .0625f, 0, 0},
                                            {0, 0, -1, 0},
                                            {0, 0, 1, 0},
                                            {0, 0, 0, -1},
                                            {0, 0, 0, 1}}};
    const auto order = [](Candidate p) { return std::tuple(p.angle, p.scale, p.y, p.x); };
    for (const auto& d : offsets) {
        const auto q = bounded({a.angle + d.angle, a.scale + d.scale, a.x + d.x, a.y + d.y}, shift);
        const float v = score(r, m, q, 4);
        if (v > c.value + 1e-6f || (std::abs(v - c.value) <= 1e-6f && order(q) < order(a))) {
            return false;
        }
    }
    return true;
}

// Estimate a bounded similarity mapping reference pixels to moving pixels.
inline Registration register_pair(const cv::Mat& ref, const cv::Mat& move) {
    if (ref.size() != move.size() || ref.type() != CV_32F || move.type() != CV_32F ||
        ref.cols < 16 || ref.rows < 16 || ref.cols % 2 || ref.rows % 2) {
        throw RegistrationError("expected matching even F32 luminance planes");
    }
    cv::Mat r, m;
    cv::resize(ref, r, {}, .5, .5, cv::INTER_AREA);
    cv::resize(move, m, {}, .5, .5, cv::INTER_AREA);
    for (const auto* image : {&r, &m}) {
        cv::Scalar mean, deviation;
        cv::meanStdDev(*image, mean, deviation);
        if (!std::isfinite(deviation[0]) || deviation[0] < 2) {
            throw RegistrationError("insufficient texture");
        }
    }
    const int shift = std::min(r.cols, r.rows) / 4;
    if (auto result = seeded(ref, move, r, m, shift)) {
        return *result;
    }
    std::vector<Scored> grid;
    grid.reserve(81 * (2 * shift + 1) * (2 * shift + 1));
    for (int a = 0; a < 9; ++a) {
        for (int s = 0; s < 9; ++s) {
            for (int y = -shift; y <= shift; ++y) {
                for (int x = -shift; x <= shift; ++x) {
                    const Candidate c{-pi_limit + 2 * pi_limit * a / 8, .75f + .5f * s / 8,
                                      float(x), float(y)};
                    grid.push_back({c, score(r, m, c, 4)});
                }
            }
        }
    }
    std::stable_sort(grid.begin(), grid.end(),
                     [](Scored a, Scored b) { return a.value > b.value; });
    int rounds = 0;
    const auto coarse_best = grid.front().transform;
    auto best = refine_multiscale(ref, move, r, m, coarse_best, rounds);
    float runner = minus_infinity;
    double basin = 0;
    int refined = 0;
    for (const auto& seed : grid) {
        const auto distance =
            mapped_rms(matrix(seed.transform, r.size()), matrix(coarse_best, r.size()), r.size());
        if (distance <= basin || !local_peak(r, m, seed)) {
            continue;
        }
        const auto rival = refine_multiscale(ref, move, r, m, seed.transform, rounds);
        const auto gap = mapped_rms(matrix(rival.transform, ref.size()),
                                    matrix(best.transform, ref.size()), ref.size()) /
                         2;
        if (gap <= 2) {
            basin = std::max(basin, gap);
            if (rival.value > best.value) {
                best = rival;
            }
        } else if (overlap(rival.transform, ref.size()) >= .50f) {
            runner = rival.value;
            break;
        }
        if (++refined == 16 || rounds >= round_limit) {
            break;
        }
    }
    const float area = overlap(best.transform, ref.size());
    if (!std::isfinite(best.value) || best.value <= .30f || area < .5f ||
        best.value - runner < .03f) {
        throw RegistrationError("insufficient confidence, overlap, or separated ZNCC peak margin");
    }
    return {matrix(best.transform, ref.size()), (1 + best.value) * .5f, area, runner, rounds};
}

inline std::vector<Registration> register_stack(const std::vector<cv::Mat>& images, int workers) {
    if (images.size() < 2 || workers < 1) {
        throw RegistrationError("expected two captures and at least one worker");
    }
    const auto count = images.size() - 1;
    std::vector<Registration> results(count);
    std::vector<std::exception_ptr> errors(count);
    std::atomic<std::size_t> next = 0;
    {
        std::vector<std::jthread> threads;
        for (std::size_t j = 0; j < std::min(count, static_cast<std::size_t>(workers)); ++j) {
            threads.emplace_back([&] {
                for (auto i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
                    try {
                        results[i] = register_pair(images[i], images[i + 1]);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                }
            });
        }
    }
    for (const auto& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    return results;
}

struct Crop {
    cv::Size extent;
    cv::Point2d origin;
};
// Find an inset rectangle valid in every source under the cumulative reference maps.
inline Crop crop(const std::vector<Affine>& maps, cv::Size s) {
    using Polygon = std::vector<cv::Point2d>;
    auto clip = [](const Polygon& poly, double a, double b, double limit) {
        Polygon out;
        if (poly.empty()) {
            return out;
        }
        auto previous = poly.back();
        double before = a * previous.x + b * previous.y - limit;
        for (const auto& p : poly) {
            const double after = a * p.x + b * p.y - limit;
            if ((before <= 0) != (after <= 0)) {
                out.push_back(previous + (p - previous) * (before / (before - after)));
            }
            if (after <= 0) {
                out.push_back(p);
            }
            previous = p;
            before = after;
        }
        return out;
    };
    const double w = s.width - 1, h = s.height - 1;
    double low = 0, high = 1;
    Polygon best;
    for (int step = 0; step < 28; ++step) {
        const double scale = (low + high) * .5;
        Polygon poly{{0, 0}, {w, 0}, {w, h}, {0, h}};
        for (const auto& t : maps) {
            for (int a = 0; a < 2; ++a) {
                const auto x = t(a, 0), y = t(a, 1), offset = t(a, 2);
                const double radius = (std::abs(x) * w + std::abs(y) * h) * scale * .5;
                poly = clip(poly, x, y, (a == 0 ? w : h) - 2 - radius - offset);
                poly = clip(poly, -x, -y, offset - radius - 1);
            }
        }
        if (poly.size() >= 3) {
            low = scale;
            best = std::move(poly);
        } else {
            high = scale;
        }
    }
    if (low < .05 || best.empty()) {
        throw RegistrationError("no common registration crop");
    }
    cv::Point2d center;
    for (const auto& p : best) {
        center += p;
    }
    center *= 1.0 / best.size();
    const cv::Size extent(int(std::floor(w * low * .97)) + 1, int(std::floor(h * low * .97)) + 1);
    return {extent, center - cv::Point2d((extent.width - 1) * .5, (extent.height - 1) * .5)};
}
}  // namespace multifocus
