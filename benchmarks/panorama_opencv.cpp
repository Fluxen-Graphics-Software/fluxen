// Standalone comparator for the unordered, coarse-registration Panorama workload.
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "opencv_png.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Byte = std::uint8_t;
constexpr int thumbnail_scale = 8;
constexpr int sample_side = 16;
constexpr float invalid_score = std::numeric_limits<float>::lowest();
constexpr std::uint64_t max_canvas_pixels = 128ULL * 1024 * 1024 / 16;

struct Source {
    cv::Mat bgra;
    cv::Mat thumbnail_luma;
    cv::Mat luma;
    cv::Mat high_pass;
};

struct SampleAxis {
    std::array<int, sample_side> first{};
    std::array<int, sample_side> second{};
    int overlap{};
};

class SampleAxes {
public:
    explicit SampleAxes(int extent) : extent_(extent), axes_(2 * extent - 1) {
        for (int shift = 1 - extent; shift < extent; ++shift) {
            SampleAxis& axis = axes_[shift + extent - 1];
            axis.overlap = extent - std::abs(shift);
            const int start = std::max(0, -shift);
            for (int index = 0; index < sample_side; ++index) {
                const int offset = (2 * index + 1) * axis.overlap / (2 * sample_side);
                axis.first[index] = start + offset;
                axis.second[index] = axis.first[index] + shift;
            }
        }
    }

    const SampleAxis& operator[](int shift) const {
        return axes_[shift + extent_ - 1];
    }

private:
    int extent_;
    std::vector<SampleAxis> axes_;
};

struct Moments {
    float left{};
    float right{};
    float left_squared{};
    float right_squared{};
    float product{};

    void add(float lhs, float rhs) {
        left += lhs;
        right += rhs;
        left_squared += lhs * lhs;
        right_squared += rhs * rhs;
        product += lhs * rhs;
    }

    float correlation() const {
        constexpr float count = sample_side * sample_side;
        const float left_variance = left_squared - left * left / count;
        const float right_variance = right_squared - right * right / count;
        const float covariance = product - left * right / count;
        const float denominator = std::sqrt(std::max(left_variance * right_variance, 0.0F));
        return denominator < 1e-6F ? -1.0F : covariance / denominator;
    }
};

enum class PairStatus { unavailable, ready, ambiguous, inconsistent, invalid };

struct Pair {
    cv::Point offset{};
    float quality{};
    PairStatus status{PairStatus::unavailable};
};

int positive_integer(const char* argument) {
    const std::string_view text(argument);
    int value{};
    const auto [end, error] = std::from_chars(text.begin(), text.end(), value);
    if (error != std::errc{} || end != text.end() || value <= 0) {
        throw std::runtime_error("width, height, feather and threads must be positive integers");
    }
    return value;
}

cv::Mat luminance(const cv::Mat& bgra) {
    cv::Mat floats;
    cv::Mat result;
    bgra.convertTo(floats, CV_32F, 1.0 / 255.0);
    cv::transform(floats, result, cv::Matx14f(0.0722F, 0.7152F, 0.2126F, 0.0F));
    return result;
}

void prepare(Source& source) {
    source.luma = luminance(source.bgra);
    const cv::Matx33f kernel(-0.125F, -0.125F, -0.125F,
                             -0.125F, 1.0F, -0.125F,
                             -0.125F, -0.125F, -0.125F);
    cv::filter2D(source.luma, source.high_pass, CV_32F, kernel, {-1, -1}, 0,
                 cv::BORDER_REPLICATE);
    cv::Mat thumbnail;
    cv::resize(source.bgra, thumbnail,
               {source.bgra.cols / thumbnail_scale, source.bgra.rows / thumbnail_scale},
               0.0, 0.0, cv::INTER_AREA);
    source.thumbnail_luma = luminance(thumbnail);
}

int signed_shift(int index, int extent) {
    return index <= extent / 2 ? index : index - extent;
}

int wrapped_distance(int a, int b, int extent) {
    const int distance = std::abs(a - b);
    return std::min(distance, extent - distance);
}

bool valid_overlap(const SampleAxis& x, const SampleAxis& y, int width, int height) {
    return 100LL * x.overlap * y.overlap >= 30LL * width * height;
}

float sample_correlation(const cv::Mat& first, const cv::Mat& second,
                         const SampleAxis& x, const SampleAxis& y) {
    Moments moments;
    for (int row = 0; row < sample_side; ++row) {
        const float* lhs = first.ptr<float>(y.first[row]);
        const float* rhs = second.ptr<float>(y.second[row]);
        for (int column = 0; column < sample_side; ++column) {
            moments.add(lhs[x.first[column]], rhs[x.second[column]]);
        }
    }
    return moments.correlation();
}

Pair register_pair(const Source& first, const Source& second,
                   const SampleAxes& coarse_x, const SampleAxes& coarse_y,
                   const SampleAxes& native_x, const SampleAxes& native_y) {
    const int width = first.thumbnail_luma.cols;
    const int height = first.thumbnail_luma.rows;
    const int score_width = 2 * width;
    const int score_height = 2 * height;
    std::vector<float> scores(score_width * score_height, invalid_score);
    for (int row = 0; row < score_height; ++row) {
        const int dy = signed_shift(row, score_height);
        if (std::abs(dy) >= height) {
            continue;
        }
        const SampleAxis& y = coarse_y[dy];
        for (int column = 0; column < score_width; ++column) {
            const int dx = signed_shift(column, score_width);
            if (std::abs(dx) >= width || !valid_overlap(coarse_x[dx], y, width, height)) {
                continue;
            }
            scores[row * score_width + column] = sample_correlation(
                first.thumbnail_luma, second.thumbnail_luma, coarse_x[dx], y);
        }
    }
    const auto peak_position = std::max_element(scores.begin(), scores.end());
    const float peak = *peak_position;
    const int peak_index = static_cast<int>(peak_position - scores.begin());
    const int peak_x = peak_index % score_width;
    const int peak_y = peak_index / score_width;
    float runner = invalid_score;
    for (int row = 0; row < score_height; ++row) {
        const bool distant_row = wrapped_distance(row, peak_y, score_height) > 2;
        for (int column = 0; column < score_width; ++column) {
            if (distant_row || wrapped_distance(column, peak_x, score_width) > 2) {
                runner = std::max(runner, scores[row * score_width + column]);
            }
        }
    }
    if (!std::isfinite(peak) || !std::isfinite(runner)) {
        return {{}, 0, PairStatus::invalid};
    }
    const float confidence = (peak - runner) / std::max(std::abs(peak), 1e-6F);
    if (peak <= 1e-4F || runner >= peak || confidence < 0.05F) {
        return {{}, 0, PairStatus::ambiguous};
    }

    const cv::Point center(signed_shift(peak_x, score_width) * thumbnail_scale,
                           signed_shift(peak_y, score_height) * thumbnail_scale);
    const int native_width = first.luma.cols;
    const int native_height = first.luma.rows;
    cv::Point best = center;
    float quality = -2.0F;
    for (int dy = center.y - thumbnail_scale; dy <= center.y + thumbnail_scale; ++dy) {
        if (std::abs(dy) >= native_height) {
            continue;
        }
        const SampleAxis& y = native_y[dy];
        for (int dx = center.x - thumbnail_scale; dx <= center.x + thumbnail_scale; ++dx) {
            if (std::abs(dx) >= native_width ||
                !valid_overlap(native_x[dx], y, native_width, native_height)) {
                continue;
            }
            const SampleAxis& x = native_x[dx];
            const float score = std::min(
                sample_correlation(first.luma, second.luma, x, y),
                sample_correlation(first.high_pass, second.high_pass, x, y));
            if (score > quality) {
                quality = score;
                best = {dx, dy};
            }
        }
    }
    // The sampled shift points from the reference pixel to its moving-image match.
    // The moving capture's canvas origin has the opposite displacement.
    if (quality < 0.70F) {
        return {-best, 0, PairStatus::inconsistent};
    }
    return {-best, std::clamp(quality, 0.0F, 1.0F), PairStatus::ready};
}

std::vector<Pair> build_pair_matrix(const std::vector<Source>& sources, int stripes) {
    const int count = static_cast<int>(sources.size());
    const SampleAxes coarse_x(sources[0].thumbnail_luma.cols);
    const SampleAxes coarse_y(sources[0].thumbnail_luma.rows);
    const SampleAxes native_x(sources[0].luma.cols);
    const SampleAxes native_y(sources[0].luma.rows);
    std::vector<std::pair<int, int>> pairs;
    for (int left = 0; left < count; ++left) {
        for (int right = left + 1; right < count; ++right) {
            pairs.emplace_back(left, right);
        }
    }
    std::vector<Pair> matrix(count * count);
    cv::parallel_for_(cv::Range(0, static_cast<int>(pairs.size())), [&](const cv::Range& range) {
        for (int index = range.start; index < range.end; ++index) {
            const auto [left, right] = pairs[index];
            Pair edge = register_pair(sources[left], sources[right],
                                      coarse_x, coarse_y, native_x, native_y);
            matrix[left * count + right] = edge;
            edge.offset = -edge.offset;
            matrix[right * count + left] = edge;
        }
    }, stripes);
    return matrix;
}

struct Pose {
    cv::Point position{};
    float bottleneck{};
    int hops{std::numeric_limits<int>::max()};
    bool visited{};
};

std::vector<Pose> solve_layout(const std::vector<Pair>& pairs, int count,
                               cv::Size source, cv::Size canvas) {
    std::vector<Pose> poses(count);
    poses[0] = {{0, 0}, 1.0F, 0, false};
    for (int step = 0; step < count; ++step) {
        int selected = -1;
        for (int index = 0; index < count; ++index) {
            const Pose& candidate = poses[index];
            if (!candidate.visited && candidate.bottleneck > 0.0F &&
                (selected == -1 ||
                 candidate.bottleneck > poses[selected].bottleneck ||
                 (candidate.bottleneck == poses[selected].bottleneck &&
                  candidate.hops < poses[selected].hops))) {
                selected = index;
            }
        }
        if (selected < 0) {
            break;
        }

        Pose& current = poses[selected];
        current.visited = true;
        for (int destination = 0; destination < count; ++destination) {
            const Pair& pair = pairs[selected * count + destination];
            Pose& next = poses[destination];
            if (next.visited || pair.status != PairStatus::ready) {
                continue;
            }
            const float score = std::min(current.bottleneck, pair.quality);
            const int hops = current.hops + 1;
            if (score > next.bottleneck || (score == next.bottleneck && hops < next.hops)) {
                next = {current.position + pair.offset, score, hops, false};
            }
        }
    }
    if (count == 2 && pairs[1].status == PairStatus::ambiguous) {
        throw std::runtime_error("ambiguous registration");
    }
    if (count == 2 && pairs[1].status == PairStatus::invalid) {
        throw std::runtime_error("invalid registration");
    }
    for (const Pose& pose : poses) {
        if (!pose.visited) {
            throw std::runtime_error("disconnected source in the panorama layout");
        }
        const auto [x, y] = pose.position;
        if (x < 0 || y < 0 || x > canvas.width - source.width || y > canvas.height - source.height) {
            throw std::runtime_error("source placement exceeds the fixed canvas");
        }
    }
    for (int left = 0; left < count; ++left) {
        for (int right = left + 1; right < count; ++right) {
            const Pair& pair = pairs[left * count + right];
            const auto residual = poses[right].position - poses[left].position - pair.offset;
            const float solved_quality = std::min(poses[left].bottleneck, poses[right].bottleneck);
            if (pair.status == PairStatus::ready && pair.quality + 1e-6F >= solved_quality &&
                (std::abs(residual.x) > 2 || std::abs(residual.y) > 2)) {
                throw std::runtime_error("inconsistent redundant panorama registration");
            }
        }
    }
    return poses;
}

std::vector<float> feather_axis(int size, int feather) {
    std::vector<float> weights(size);
    for (int index = 0; index < size; ++index) {
        weights[index] =
            static_cast<float>(std::min({index + 1, size - index, feather})) / feather;
    }
    return weights;
}

cv::Mat feather_sources(const std::vector<Source>& sources, const std::vector<Pose>& poses,
                        cv::Size canvas, int feather, int stripes) {
    const cv::Size source = sources[0].bgra.size();
    const auto horizontal = feather_axis(source.width, feather);
    const auto vertical = feather_axis(source.height, feather);
    cv::Mat result(canvas, CV_8UC4);
    cv::parallel_for_(cv::Range(0, canvas.height), [&](const cv::Range& rows) {
        std::vector<cv::Vec4f> sums(canvas.width);
        std::vector<float> weights(canvas.width);
        for (int row = rows.start; row < rows.end; ++row) {
            std::fill(sums.begin(), sums.end(), cv::Vec4f{});
            std::fill(weights.begin(), weights.end(), 0.0F);
            for (std::size_t index = 0; index < sources.size(); ++index) {
                const cv::Point location = poses[index].position;
                const int source_row = row - location.y;
                if (source_row < 0 || source_row >= source.height) {
                    continue;
                }
                const cv::Vec4b* pixels = sources[index].bgra.ptr<cv::Vec4b>(source_row);
                for (int x = 0; x < source.width; ++x) {
                    const int output_x = x + location.x;
                    const float weight = std::min(horizontal[x], vertical[source_row]);
                    for (int channel = 0; channel < 4; ++channel) {
                        sums[output_x][channel] += pixels[x][channel] * weight;
                    }
                    weights[output_x] += weight;
                }
            }
            cv::Vec4b* output = result.ptr<cv::Vec4b>(row);
            for (int x = 0; x < canvas.width; ++x) {
                output[x] = {};
                if (weights[x] > 0.0F) {
                    for (int channel = 0; channel < 4; ++channel) {
                        output[x][channel] = cv::saturate_cast<Byte>(sums[x][channel] / weights[x]);
                    }
                }
            }
        }
    }, stripes);
    return result;
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void run(int argc, char** argv) {
    const cv::Size canvas(positive_integer(argv[1]), positive_integer(argv[2]));
    const int feather = positive_integer(argv[3]);
    const int threads = positive_integer(argv[4]);
    const std::filesystem::path destination(argv[5]);
    const int source_count = argc - 6;
    if (source_count > 32 || static_cast<std::uint64_t>(canvas.width) * canvas.height >
                                 max_canvas_pixels ||
        destination.extension() != ".png") {
        throw std::runtime_error("comparator source count, canvas extent or PNG path is invalid");
    }
    opencv_png::check_destination(destination);
    cv::setUseOptimized(true);
    cv::setNumThreads(threads);
    std::vector<Source> sources(source_count);
    const auto start = Clock::now();
    cv::parallel_for_(cv::Range(0, source_count), [&](const cv::Range& range) {
        for (int index = range.start; index < range.end; ++index) {
            sources[index].bgra = cv::imread(argv[index + 6], cv::IMREAD_UNCHANGED);
        }
    }, threads);
    const auto decoded = Clock::now();
    const cv::Size extent = sources[0].bgra.size();
    const auto valid_axis = [](int size) {
        return size >= 256 && size <= 1024 && (size & (size - 1)) == 0;
    };
    if (!valid_axis(extent.width) || !valid_axis(extent.height)) {
        throw std::runtime_error("expected power-of-two source axes between 256 and 1024");
    }
    if (canvas.width < extent.width || canvas.height < extent.height) {
        throw std::runtime_error("source extent exceeds the fixed canvas");
    }
    for (const auto& source : sources) {
        if (source.bgra.type() != CV_8UC4 || source.bgra.size() != extent) {
            throw std::runtime_error("expected matching RGBA8 source PNGs");
        }
    }
    cv::parallel_for_(cv::Range(0, source_count), [&](const cv::Range& range) {
        for (int index = range.start; index < range.end; ++index) {
            prepare(sources[index]);
        }
    }, threads);
    const auto prepared = Clock::now();
    const auto layout = solve_layout(build_pair_matrix(sources, threads), source_count, extent, canvas);
    const auto registered = Clock::now();
    const cv::Mat image = feather_sources(sources, layout, canvas, feather, threads);
    const auto feathered = Clock::now();

    opencv_png::write_bgra(destination, image);
    const auto published = Clock::now();
    for (std::size_t index = 0; index < layout.size(); ++index) {
        std::cout << "position " << index << ' ' << layout[index].position.x
                  << ' ' << layout[index].position.y << '\n';
    }
    std::cerr << "decode_ms=" << elapsed_ms(start, decoded)
              << " prepare_ms=" << elapsed_ms(decoded, prepared)
              << " registration_ms=" << elapsed_ms(prepared, registered)
              << " feather_ms=" << elapsed_ms(registered, feathered)
              << " publish_ms=" << elapsed_ms(feathered, published) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
            const auto profile = opencv_png::benchmark_profile;
            std::cout << cv::getBuildInformation() << "\nzlib: " << zlibVersion()
                      << "\nPNG compression: " << profile.compression
                      << ", filter: " << profile.filter
                      << ", strategy: " << profile.strategy << '\n';
            return 0;
        }
        if (argc < 8) {
            throw std::runtime_error(
                "usage: panorama-opencv WIDTH HEIGHT FEATHER THREADS OUTPUT.png INPUT.png INPUT.png ...");
        }
        run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "panorama-opencv: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
