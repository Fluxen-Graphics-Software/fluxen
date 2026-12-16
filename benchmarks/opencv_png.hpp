#pragma once

#include <opencv2/imgcodecs.hpp>
#include <zlib.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fcntl.h>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace opencv_png {

// Compression settings change encoder work and file size while preserving decoded pixels.
struct EncodingProfile {
    int compression;
    int filter;
    int strategy;
};

enum class FileSync { omit, durable };

inline constexpr EncodingProfile benchmark_profile{
    1, cv::IMWRITE_PNG_FILTER_UP, cv::IMWRITE_PNG_STRATEGY_DEFAULT,
};

namespace detail {

using Byte = std::uint8_t;

inline void append_u32(std::vector<Byte>& bytes, std::uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8) {
        bytes.push_back(static_cast<Byte>(value >> shift));
    }
}

inline void append_chunk(std::vector<Byte>& bytes, std::string_view type,
                         std::initializer_list<Byte> data) {
    append_u32(bytes, static_cast<std::uint32_t>(data.size()));
    const std::size_t start = bytes.size();
    bytes.insert(bytes.end(), type.begin(), type.end());
    bytes.insert(bytes.end(), data.begin(), data.end());
    append_u32(bytes, static_cast<std::uint32_t>(
        crc32(0, bytes.data() + start, static_cast<uInt>(bytes.size() - start))));
}

inline std::vector<Byte> encode(const cv::Mat& image, EncodingProfile profile) {
    if (image.empty() || image.type() != CV_8UC4) {
        throw std::runtime_error("expected a nonempty BGRA8 PNG image");
    }
    std::vector<Byte> encoded;
    if (!cv::imencode(".png", image, encoded,
                      {cv::IMWRITE_PNG_COMPRESSION, profile.compression,
                       cv::IMWRITE_PNG_FILTER, profile.filter,
                       cv::IMWRITE_PNG_STRATEGY, profile.strategy})) {
        throw std::runtime_error("OpenCV failed to encode the PNG");
    }
    constexpr std::size_t after_header = 8 + 12 + 13;
    if (encoded.size() < after_header ||
        std::string_view(reinterpret_cast<const char*>(encoded.data() + 12), 4) != "IHDR") {
        throw std::runtime_error("OpenCV returned a PNG without an image header");
    }
    // Match the media runner's full-range BT.709 RGB PNG profile.
    std::vector<Byte> chunks;
    append_chunk(chunks, "pHYs", {0, 0, 0, 0, 0, 0, 0, 1, 0});
    append_chunk(chunks, "cICP", {1, 1, 0, 1});
    append_chunk(chunks, "cHRM", {
        0, 0, 0x7a, 0x26, 0, 0, 0x80, 0x84, 0, 0, 0xfa, 0, 0, 0, 0x80, 0xe8,
        0, 0, 0x75, 0x30, 0, 0, 0xea, 0x60, 0, 0, 0x3a, 0x98, 0, 0, 0x17, 0x70,
    });
    append_chunk(chunks, "gAMA", {0, 0, 0xb1, 0x8f});
    encoded.insert(encoded.begin() + after_header, chunks.begin(), chunks.end());
    return encoded;
}

[[noreturn]] inline void filesystem_error(const char* message) {
    throw std::system_error(errno, std::generic_category(), message);
}

class StagedPng {
public:
    explicit StagedPng(std::filesystem::path directory)
        : path_((std::move(directory) / ".opencv-png-XXXXXX").string()) {
        descriptor_ = ::mkstemp(path_.data());
        if (descriptor_ < 0) {
            filesystem_error("cannot stage PNG");
        }
    }

    StagedPng(const StagedPng&) = delete;
    StagedPng& operator=(const StagedPng&) = delete;

    ~StagedPng() {
        if (descriptor_ >= 0) {
            ::close(descriptor_);
        }
        ::unlink(path_.c_str());
    }

    void publish(const std::vector<Byte>& png, const std::filesystem::path& destination,
                 FileSync sync) {
        std::size_t offset = 0;
        while (offset < png.size()) {
            const auto written = ::write(descriptor_, png.data() + offset, png.size() - offset);
            if (written < 0 && errno == EINTR) {
                continue;
            }
            if (written == 0) {
                throw std::runtime_error("staged PNG write made no progress");
            }
            if (written < 0) {
                filesystem_error("cannot write staged PNG");
            }
            offset += static_cast<std::size_t>(written);
        }
        if (sync == FileSync::durable) {
            int result;
            do {
#if defined(__APPLE__)
                result = ::fcntl(descriptor_, F_FULLFSYNC);
#else
                result = ::fsync(descriptor_);
#endif
            } while (result < 0 && errno == EINTR);
            if (result < 0) {
                filesystem_error("cannot sync staged PNG");
            }
        }
        if (::close(std::exchange(descriptor_, -1)) < 0) {
            filesystem_error("cannot close staged PNG");
        }
        if (::link(path_.c_str(), destination.c_str()) < 0) {
            filesystem_error("cannot publish PNG");
        }
    }

private:
    std::string path_;
    int descriptor_;
};

}  // namespace detail

// Refuses any existing destination, including a dangling symlink.
inline void check_destination(const std::filesystem::path& path) {
    struct stat entry{};
    if (::lstat(path.c_str(), &entry) == 0) {
        throw std::runtime_error("PNG destination already exists");
    }
    if (errno != ENOENT) {
        detail::filesystem_error("cannot inspect PNG destination");
    }
}

// Publishes one straight-alpha BGRA8 image in the benchmark's BT.709 PNG profile.
inline void write_bgra(const std::filesystem::path& destination, const cv::Mat& image,
                       EncodingProfile profile = benchmark_profile, FileSync sync = FileSync::omit) {
    const auto png = detail::encode(image, profile);
    const auto parent = destination.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent);
    }
    detail::StagedPng(parent).publish(png, destination, sync);
}

}  // namespace opencv_png
