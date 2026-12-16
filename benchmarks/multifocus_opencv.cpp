#include "multifocus_fusion.hpp"
#include "multifocus_registration.hpp"
#include "opencv_png.hpp"

#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libswscale/swscale.h>
}

namespace {
using Clock = std::chrono::steady_clock;
using multifocus::Affine;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

cv::Mat read_jpeg(const std::filesystem::path& path) {
    AVFormatContext* opened = nullptr;
    require(avformat_open_input(&opened, path.c_str(), nullptr, nullptr) >= 0,
            "could not open " + path.string());
    const auto close_input = [](AVFormatContext* p) { avformat_close_input(&p); };
    std::unique_ptr<AVFormatContext, decltype(close_input)> input(opened, close_input);
    require(avformat_find_stream_info(input.get(), nullptr) >= 0, "could not read JPEG stream info");
    const AVCodec* codec = nullptr;
    const int stream = av_find_best_stream(input.get(), AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
    require(stream >= 0 && codec && codec->id == AV_CODEC_ID_MJPEG, "expected one JPEG stream");
    const auto free_context = [](AVCodecContext* p) { avcodec_free_context(&p); };
    std::unique_ptr<AVCodecContext, decltype(free_context)> context(
        avcodec_alloc_context3(codec), free_context);
    require(context && avcodec_parameters_to_context(context.get(),
                                                     input->streams[stream]->codecpar) >= 0,
            "could not allocate/configure JPEG decoder");
    require(avcodec_open2(context.get(), codec, nullptr) >= 0, "could not initialize JPEG decoder");

    const auto free_packet = [](AVPacket* p) { av_packet_free(&p); };
    const auto free_frame = [](AVFrame* p) { av_frame_free(&p); };
    std::unique_ptr<AVPacket, decltype(free_packet)> packet(av_packet_alloc(), free_packet);
    std::unique_ptr<AVFrame, decltype(free_frame)> frame(av_frame_alloc(), free_frame);
    require(packet && frame, "could not allocate JPEG packet/frame");
    bool received = false;
    while (av_read_frame(input.get(), packet.get()) >= 0) {
        if (packet->stream_index == stream) {
            require(avcodec_send_packet(context.get(), packet.get()) >= 0, "could not submit JPEG packet");
            const int status = avcodec_receive_frame(context.get(), frame.get());
            if (status == 0) {
                received = true;
                break;
            }
            require(status == AVERROR(EAGAIN), "could not decode JPEG frame");
        }
        av_packet_unref(packet.get());
    }
    require(received && frame->width > 0 && frame->height > 0, "JPEG stream produced no image");
    const int width = frame->width;
    const int height = frame->height;
    const auto free_scaler = [](SwsContext* p) {
#if LIBSWSCALE_VERSION_MAJOR >= 10
        sws_free_context(&p);
#else
        sws_freeContext(p);
#endif
    };
    std::unique_ptr<SwsContext, decltype(free_scaler)> scaler(
        sws_getContext(width, height, static_cast<AVPixelFormat>(frame->format), width, height,
                       AV_PIX_FMT_RGBA, SWS_BILINEAR, nullptr, nullptr, nullptr), free_scaler);
    require(bool(scaler), "could not initialize JPEG RGBA conversion");
    cv::Mat result(height, width, CV_8UC4);
    std::uint8_t* buffers[4] = {result.data};
    const int strides[4] = {static_cast<int>(result.step[0])};
    require(sws_scale(scaler.get(), frame->data, frame->linesize, 0, height, buffers, strides) == height,
            "JPEG RGBA conversion did not return all rows");
    return result;
}

cv::Vec4f rgba_at(const cv::Mat& source, int x, int y) {
    if (x < 0 || x >= source.cols || y < 0 || y >= source.rows) {
        return {};
    }
    return cv::Vec4f(source.at<cv::Vec4b>(y, x));
}

cv::Mat warp_rgba(const cv::Mat& source, cv::Size extent, const Affine& inverse_map) {
    const cv::Matx33f map(inverse_map);
    cv::Mat aligned(extent, CV_8UC4);
    cv::parallel_for_(cv::Range(0, aligned.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* output = aligned.ptr<cv::Vec4b>(y);
            const float row_x = map(0, 1) * float(y) + map(0, 2);
            const float row_y = map(1, 1) * float(y) + map(1, 2);
            for (int x = 0; x < aligned.cols; ++x) {
                const float source_x = map(0, 0) * float(x) + row_x;
                const float source_y = map(1, 0) * float(x) + row_y;
                const int left = static_cast<int>(std::floor(source_x));
                const int top = static_cast<int>(std::floor(source_y));
                const float fraction_x = source_x - float(left);
                const float fraction_y = source_y - float(top);
                const cv::Vec4f upper = rgba_at(source, left, top) * (1.0F - fraction_x) +
                                        rgba_at(source, left + 1, top) * fraction_x;
                const cv::Vec4f lower = rgba_at(source, left, top + 1) * (1.0F - fraction_x) +
                                        rgba_at(source, left + 1, top + 1) * fraction_x;
                output[x] = cv::Vec4b(upper * (1.0F - fraction_y) + lower * fraction_y);
            }
        }
    });
    return aligned;
}

int worker_count(std::string_view text) {
    int workers = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), workers);
    require(error == std::errc{} && end == text.data() + text.size() && workers > 0 && workers <= 32,
            "thread count must be in [1,32]");
    return workers;
}

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void render(const std::filesystem::path& output, std::span<char*> inputs, int workers) {
    cv::setNumThreads(workers);
    cv::setUseOptimized(true);
    av_log_set_level(AV_LOG_ERROR);
    opencv_png::check_destination(output);

    const auto started = Clock::now();
    std::vector<cv::Mat> captures;
    std::vector<cv::Mat> proxies;
    for (const auto* path : inputs) captures.push_back(read_jpeg(path));
    const cv::Size native_extent = captures.front().size();
    for (const auto& capture : captures) {
        require(capture.size() == native_extent, "all JPEG captures must have the same dimensions");
        proxies.push_back(multifocus::luma_proxy(capture));
    }
    const auto decoded = Clock::now();

    const auto registrations = multifocus::register_stack(proxies, workers);
    std::vector<Affine> maps{Affine::eye()};
    for (const auto& registration : registrations) {
        maps.push_back(multifocus::lift(registration.map, native_extent, proxies.front().size()) *
                       maps.back());
    }
    const auto crop = multifocus::crop(maps, native_extent);
    const Affine move_to_crop(1, 0, crop.origin.x, 0, 1, crop.origin.y, 0, 0, 1);
    const auto registered = Clock::now();

    std::vector<cv::Mat> aligned;
    for (std::size_t index = 0; index < captures.size(); ++index) {
        aligned.push_back(warp_rgba(captures[index], crop.extent, maps[index] * move_to_crop));
    }
    const auto warped = Clock::now();
    cv::Mat merged = multifocus::fuse_aligned(aligned, 6, 1.0F);
    const auto fused = Clock::now();
    cv::cvtColor(merged, merged, cv::COLOR_RGBA2BGRA);
    opencv_png::write_bgra(output, merged);
    const auto published = Clock::now();

    std::cout << std::setprecision(12)
              << "crop " << crop.extent.width << ' ' << crop.extent.height << ' ' << crop.origin.x
              << ' ' << crop.origin.y << '\n';
    for (std::size_t index = 0; index < maps.size(); ++index) {
        const Affine map = maps[index] * move_to_crop;
        const auto confidence = index == 0 ? 1.0F : registrations[index - 1].confidence;
        const auto overlap = index == 0 ? 1.0F : registrations[index - 1].overlap;
        std::cout << "map " << index + 1;
        for (int cell = 0; cell < 6; ++cell) std::cout << ' ' << map.val[cell];
        std::cout << ' ' << confidence << ' ' << overlap << '\n';
    }
    std::cerr << "decode_proxy_ms=" << elapsed_ms(started, decoded)
              << " registration_crop_ms=" << elapsed_ms(decoded, registered)
              << " warp_ms=" << elapsed_ms(registered, warped) << " fusion_ms=" << elapsed_ms(warped, fused)
              << " encode_publish_ms=" << elapsed_ms(fused, published) << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--build-info") {
            std::cout << cv::getBuildInformation()
                      << "PNG encoding: " << opencv_png::benchmark_profile.compression
                      << "/UP/default strategy\n"
                      << "JPEG transport: " << av_version_info() << '\n';
            return 0;
        }
        require(argc >= 5 && argc <= 35, "usage: multifocus-opencv THREADS OUTPUT.png INPUT.jpg INPUT.jpg ...");
        render(argv[2], std::span(argv + 3, static_cast<std::size_t>(argc - 3)), worker_count(argv[1]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
