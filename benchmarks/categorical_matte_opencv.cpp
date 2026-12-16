#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "opencv_png.hpp"

#include <charconv>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using Byte = std::uint8_t;

static std::uint32_t read_u32(const Byte* source) {
    return std::uint32_t(source[0]) | (std::uint32_t(source[1]) << 8) |
           (std::uint32_t(source[2]) << 16) | (std::uint32_t(source[3]) << 24);
}

template <typename T>
static T parse_integer(const char* value) {
    const std::string_view text(value);
    T result{};
    const auto [end, error] = std::from_chars(text.begin(), text.end(), result);
    if (error != std::errc{} || end != text.end()) {
        throw std::runtime_error("invalid integer argument");
    }
    return result;
}

static cv::Mat selected_class(const char* path, std::uint32_t selector) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto file_bytes = input.tellg();
    constexpr std::streamoff header_bytes = 24;
    if (file_bytes < header_bytes || file_bytes > header_bytes + 64 * 1024 * 1024) {
        throw std::runtime_error("invalid typed label size");
    }
    std::vector<Byte> bytes(static_cast<std::size_t>(file_bytes));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), bytes.size()) ||
        std::memcmp(bytes.data(), "MFLABEL\0", 8) != 0 ||
        read_u32(bytes.data() + 8) != 1 || read_u32(bytes.data() + 20) != 0) {
        throw std::runtime_error("invalid or failed version-1 typed label artifact");
    }
    const auto width = read_u32(bytes.data() + 12);
    const auto height = read_u32(bytes.data() + 16);
    if (width == 0 || height == 0 || width >= 32767 || height >= 32767 ||
        bytes.size() != header_bytes + std::size_t(width) * height * 4) {
        throw std::runtime_error("invalid label extent or payload length");
    }
    cv::Mat selected(height, width, CV_8UC1);
    cv::parallel_for_(cv::Range(0, selected.rows), [&](const cv::Range& rows) {
        for (int row = rows.start; row < rows.end; ++row) {
            const Byte* labels = bytes.data() + header_bytes + std::size_t(row) * width * 4;
            Byte* destination = selected.ptr<Byte>(row);
            for (std::uint32_t column = 0; column < width; ++column) {
                destination[column] = read_u32(labels + column * 4) == selector ? 255 : 0;
            }
        }
    });
    return selected;
}

static std::vector<short> contained_axis(int input, int output, int offset,
                                         std::int64_t numerator, std::int64_t denominator) {
    std::vector<short> indices(output);
    const auto divisor = 2 * numerator;
    for (int pixel = 0; pixel < output; ++pixel) {
        // Express the destination pixel center in source edge coordinates.
        const auto position = input * numerator +
            (2 * std::int64_t(pixel) + 1 - output - 2 * std::int64_t(offset)) * denominator;
        indices[pixel] = position < 0 || position >= input * divisor
            ? -1 : static_cast<short>(position / divisor);
    }
    return indices;
}

static cv::Mat contain_map(cv::Size destination, cv::Size source, int offset_x, int offset_y) {
    const bool width_limits = std::int64_t(destination.width) * source.height <=
                              std::int64_t(destination.height) * source.width;
    const auto numerator = width_limits ? destination.width : destination.height;
    const auto denominator = width_limits ? source.width : source.height;
    const auto x = contained_axis(source.width, destination.width, offset_x, numerator, denominator);
    const auto y = contained_axis(source.height, destination.height, offset_y, numerator, denominator);

    cv::Mat coordinates(destination, CV_16SC2);
    cv::parallel_for_(cv::Range(0, coordinates.rows), [&](const cv::Range& rows) {
        for (int row = rows.start; row < rows.end; ++row) {
            auto* pixels = coordinates.ptr<cv::Vec2s>(row);
            for (int column = 0; column < coordinates.cols; ++column) {
                pixels[column] = {x[column], y[row]};
            }
        }
    });
    return coordinates;
}

static void compare(const char* background_path, const char* foreground_path, const char* labels,
                    std::uint32_t selector, int offset_x, int offset_y, int threads,
                    const char* destination, opencv_png::FileSync sync) {
    if (threads < 1) {
        throw std::runtime_error("OpenCV thread count must be positive");
    }
    cv::setUseOptimized(true);
    cv::setNumThreads(threads);
    cv::Mat background = cv::imread(background_path, cv::IMREAD_UNCHANGED);
    const cv::Mat foreground = cv::imread(foreground_path, cv::IMREAD_UNCHANGED);
    if (background.empty() || background.type() != CV_8UC4 || foreground.type() != CV_8UC4 ||
        foreground.size() != background.size() || background.cols >= 32767 ||
        background.rows >= 32767) {
        throw std::runtime_error("comparator requires equal BGRA8 plates within OpenCV remap limits");
    }
    const cv::Mat classes = selected_class(labels, selector);
    const cv::Mat coordinates = contain_map(background.size(), classes.size(), offset_x, offset_y);
    cv::Mat coverage;
    cv::remap(classes, coverage, coordinates, cv::Mat(), cv::INTER_NEAREST, cv::BORDER_CONSTANT,
              cv::Scalar(0));
    // For opaque Normal source-over at opacity 1 with binary coverage, select one complete color.
    foreground.copyTo(background, coverage);
    if (destination) {
        opencv_png::write_bgra(destination, background, opencv_png::benchmark_profile, sync);
        return;
    }
    cv::Mat rgba;
    cv::cvtColor(background, rgba, cv::COLOR_BGRA2RGBA);
    std::cout.write(reinterpret_cast<const char*>(rgba.data), rgba.total() * rgba.elemSize());
    if (!std::cout) {
        throw std::runtime_error("failed to write RGBA output");
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
            std::cout << cv::getBuildInformation()
                      << "PNG encoding: " << opencv_png::benchmark_profile.compression
                      << "/UP/default strategy\n";
            return 0;
        }
        const bool durable = argc == 10 && std::string_view(argv[9]) == "--sync-file";
        if (argc != 8 && argc != 9 && !durable) {
            throw std::runtime_error(
                "usage: categorical-matte-opencv BACKGROUND.png FOREGROUND.png LABELS.mflabel CLASS X Y THREADS [OUTPUT.png [--sync-file]]");
        }
        compare(argv[1], argv[2], argv[3], parse_integer<std::uint32_t>(argv[4]),
                parse_integer<int>(argv[5]), parse_integer<int>(argv[6]), parse_integer<int>(argv[7]),
                argc >= 9 ? argv[8] : nullptr,
                durable ? opencv_png::FileSync::durable : opencv_png::FileSync::omit);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
