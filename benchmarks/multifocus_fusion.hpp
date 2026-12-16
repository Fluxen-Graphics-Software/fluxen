#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace multifocus {
namespace fusion_detail {

constexpr auto normalized_bytes = [] {
    std::array<float, 256> values{};
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(i) / 255.0F;
    }
    return values;
}();

inline cv::Mat normalized_rgb(const cv::Mat& source) {
    cv::Mat rgb(source.size(), CV_32FC3);
    cv::parallel_for_(cv::Range(0, source.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* input = source.ptr<cv::Vec4b>(y);
            auto* output = rgb.ptr<cv::Vec3f>(y);
            for (int x = 0; x < source.cols; ++x) {
                output[x] = {normalized_bytes[input[x][0]], normalized_bytes[input[x][1]],
                             normalized_bytes[input[x][2]]};
            }
        }
    });
    return rgb;
}

inline cv::Mat reduce(const cv::Mat& high, cv::Size low_size) {
    cv::Mat low(low_size, CV_32FC3);
    cv::parallel_for_(cv::Range(0, low.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* top = high.ptr<cv::Vec3f>(2 * y);
            const auto* bottom = high.ptr<cv::Vec3f>(std::min(2 * y + 1, high.rows - 1));
            auto* output = low.ptr<cv::Vec3f>(y);
            for (int x = 0; x < low.cols; ++x) {
                const int left = 2 * x;
                const int right = std::min(left + 1, high.cols - 1);
                output[x] = (top[left] + top[right] + bottom[left] + bottom[right]) * 0.25F;
            }
        }
    });
    return low;
}

class ExpandRow {
public:
    ExpandRow(const cv::Mat& low, int y)
        : top_(low.ptr<cv::Vec3f>(y / 2)),
          bottom_(low.ptr<cv::Vec3f>(std::min(y / 2 + 1, low.rows - 1))),
          width_(low.cols), between_rows_(y % 2 != 0) {}

    cv::Vec3f at(int x) const {
        const int left = x / 2;
        const int right = std::min(left + 1, width_ - 1);
        const bool between_columns = x % 2 != 0;
        const cv::Vec3f top = between_columns ? (top_[left] + top_[right]) * 0.5F : top_[left];
        if (!between_rows_) {
            return top;
        }
        const cv::Vec3f bottom =
            between_columns ? (bottom_[left] + bottom_[right]) * 0.5F : bottom_[left];
        return (top + bottom) * 0.5F;
    }

private:
    const cv::Vec3f* top_;
    const cv::Vec3f* bottom_;
    int width_;
    bool between_rows_;
};

struct Band {
    cv::Mat rgb;
    cv::Mat score;
};

inline Band measure_band(const cv::Mat& high, const cv::Mat& low) {
    Band band{cv::Mat(high.size(), CV_32FC3), cv::Mat()};
    cv::Mat luma(high.size(), CV_32FC1);
    cv::parallel_for_(cv::Range(0, high.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const ExpandRow upsampled(low, y);
            const auto* high_row = high.ptr<cv::Vec3f>(y);
            auto* rgb = band.rgb.ptr<cv::Vec3f>(y);
            auto* absolute_luma = luma.ptr<float>(y);
            for (int x = 0; x < high.cols; ++x) {
                const cv::Vec3f value = high_row[x] - upsampled.at(x);
                rgb[x] = value;
                absolute_luma[x] = std::abs(value[0] * 0.299F + value[1] * 0.587F + value[2] * 0.114F);
            }
        }
    });
    cv::boxFilter(luma, band.score, CV_32F, {3, 3}, {-1, -1}, false, cv::BORDER_REPLICATE);
    return band;
}

inline void merge_band(Band& fused, Band incoming) {
    if (fused.rgb.empty()) {
        fused = std::move(incoming);
        return;
    }
    cv::parallel_for_(cv::Range(0, fused.rgb.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* fused_rgb = fused.rgb.ptr<cv::Vec3f>(y);
            auto* fused_score = fused.score.ptr<float>(y);
            const auto* rgb = incoming.rgb.ptr<cv::Vec3f>(y);
            const auto* score = incoming.score.ptr<float>(y);
            for (int x = 0; x < fused.rgb.cols; ++x) {
                const float total = fused_score[x] + score[x];
                const float weight = total > 1e-8F ? score[x] / total : 0.5F;
                fused_rgb[x] = fused_rgb[x] * (1.0F - weight) + rgb[x] * weight;
                fused_score[x] = total;
            }
        }
    });
}

inline void merge_coarsest(cv::Mat& fused, cv::Mat current, size_t previous_count) {
    if (fused.empty()) {
        fused = std::move(current);
        return;
    }
    const float weight = 1.0F / static_cast<float>(previous_count + 1);
    cv::parallel_for_(cv::Range(0, fused.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* accumulator = fused.ptr<cv::Vec3f>(y);
            const auto* rgb = current.ptr<cv::Vec3f>(y);
            for (int x = 0; x < fused.cols; ++x) {
                accumulator[x] = accumulator[x] * (1.0F - weight) + rgb[x] * weight;
            }
        }
    });
}

inline cv::Mat reconstruct(std::vector<Band>& bands, cv::Mat low) {
    for (auto band = bands.rbegin(); band != bands.rend(); ++band) {
        cv::Mat& high = band->rgb;
        cv::parallel_for_(cv::Range(0, high.rows), [&](const cv::Range& rows) {
            for (int y = rows.start; y < rows.end; ++y) {
                const ExpandRow upsampled(low, y);
                auto* rgb = high.ptr<cv::Vec3f>(y);
                for (int x = 0; x < high.cols; ++x) {
                    rgb[x] += upsampled.at(x);
                }
            }
        });
        low = std::move(high);
    }
    return low;
}

inline cv::Mat quantize(const cv::Mat& rgb, const cv::Mat& first) {
    cv::Mat output(first.size(), CV_8UC4);
    cv::parallel_for_(cv::Range(0, first.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* values = rgb.ptr<cv::Vec3f>(y);
            const auto* reference = first.ptr<cv::Vec4b>(y);
            auto* rgba = output.ptr<cv::Vec4b>(y);
            for (int x = 0; x < first.cols; ++x) {
                rgba[x] = {cv::saturate_cast<unsigned char>(values[x][0] * 255.0F),
                           cv::saturate_cast<unsigned char>(values[x][1] * 255.0F),
                           cv::saturate_cast<unsigned char>(values[x][2] * 255.0F), reference[x][3]};
            }
        }
    });
    return output;
}

inline cv::Mat sharpen_quantized(const cv::Mat& source, float amount) {
    cv::Mat output(source.size(), CV_8UC4);
    cv::parallel_for_(cv::Range(0, source.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto* upper = source.ptr<cv::Vec4b>(std::max(y - 1, 0));
            const auto* center = source.ptr<cv::Vec4b>(y);
            const auto* lower = source.ptr<cv::Vec4b>(std::min(y + 1, source.rows - 1));
            auto* rgba = output.ptr<cv::Vec4b>(y);
            for (int x = 0; x < source.cols; ++x) {
                const int left = std::max(x - 1, 0);
                const int right = std::min(x + 1, source.cols - 1);
                for (int channel = 0; channel < 3; ++channel) {
                    const float value = center[x][channel];
                    const float neighbors = upper[left][channel] + upper[x][channel] + upper[right][channel]
                        + center[left][channel] + center[right][channel]
                        + lower[left][channel] + lower[x][channel] + lower[right][channel];
                    rgba[x][channel] = cv::saturate_cast<unsigned char>(
                        value + amount * (value - neighbors * 0.125F));
                }
                rgba[x][3] = center[x][3];
            }
        }
    });
    return output;
}

}  // namespace fusion_detail

/// Fuse two or more aligned RGBA8 images in capture order without modifying their pixels.
/// The level count includes the base and stops at 1x1. The first frame supplies output alpha.
inline cv::Mat fuse_aligned(const std::vector<cv::Mat>& aligned_rgba8, int levels, float sharpen) {
    if (aligned_rgba8.size() < 2 || levels < 1 || !std::isfinite(sharpen)
        || sharpen < 0.0F || sharpen > 4.0F) {
        throw std::invalid_argument("Multifocus needs at least two frames, positive levels, and sharpen in [0, 4]");
    }
    const auto& first = aligned_rgba8.front();
    for (const auto& source : aligned_rgba8) {
        if (source.empty() || source.dims != 2 || source.type() != CV_8UC4 || source.size() != first.size()) {
            throw std::invalid_argument("Multifocus aligned frames must be nonempty RGBA8 with a common size");
        }
    }

    std::vector<cv::Size> sizes{first.size()};
    while (sizes.size() < static_cast<size_t>(levels)) {
        const cv::Size high = sizes.back();
        if (high.width == 1 && high.height == 1) {
            break;
        }
        sizes.emplace_back(high.width / 2 + high.width % 2, high.height / 2 + high.height % 2);
    }

    std::vector<fusion_detail::Band> bands(sizes.size() - 1);
    cv::Mat coarsest;
    for (size_t i = 0; i < aligned_rgba8.size(); ++i) {
        cv::Mat current = fusion_detail::normalized_rgb(aligned_rgba8[i]);
        for (size_t level = 0; level < bands.size(); ++level) {
            cv::Mat lower = fusion_detail::reduce(current, sizes[level + 1]);
            fusion_detail::merge_band(bands[level], fusion_detail::measure_band(current, lower));
            current = std::move(lower);
        }
        fusion_detail::merge_coarsest(coarsest, std::move(current), i);
    }

    const cv::Mat rgb = fusion_detail::reconstruct(bands, std::move(coarsest));
    cv::Mat quantized = fusion_detail::quantize(rgb, first);
    return sharpen > 0.0F ? fusion_detail::sharpen_quantized(quantized, sharpen) : quantized;
}

}  // namespace multifocus
