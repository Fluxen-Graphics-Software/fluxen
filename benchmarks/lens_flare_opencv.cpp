#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "opencv_png.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>

struct GlowScene {
    float x;
    float y;
    float radius;
    float intensity;
    std::array<float, 3> rgb;
};

static GlowScene read_scene(const char* path) {
    const cv::FileStorage document(path, cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
    if (!document.isOpened() || static_cast<int>(document["schema_version"]) != 1) {
        throw std::runtime_error("expected a version 1 JSON flare scene");
    }
    const cv::FileNode sources = document["sources"];
    const cv::FileNode elements = document["elements"];
    if (!sources.isSeq() || sources.size() != 1 || !elements.isSeq() || elements.size() != 1 ||
        static_cast<std::string>(elements[0]["kind"]) != "glow") {
        throw std::runtime_error("benchmark requires one static source and one Glow element");
    }
    const cv::FileNode source = sources[0];
    const cv::FileNode glow = elements[0];
    const cv::FileNode color = glow["color"];
    const auto scalar = [](const cv::FileNode& node) {
        if ((!node.isReal() && !node.isInt()) || !std::isfinite(static_cast<float>(node))) {
            throw std::runtime_error("nonfinite or missing flare parameter");
        }
        return static_cast<float>(node);
    };
    const GlowScene scene{scalar(source["x"]), scalar(source["y"]), scalar(glow["radius"]),
                          scalar(glow["intensity"]), {scalar(color["r"]), scalar(color["g"]), scalar(color["b"])}};
    if (scene.x < 0 || scene.x > 1 || scene.y < 0 || scene.y > 1 || scene.radius <= 0 ||
        scene.intensity < 0 || std::ranges::any_of(scene.rgb, [](float channel) { return channel < 0; })) {
        throw std::runtime_error("flare parameters outside the benchmark domain");
    }
    return scene;
}

static cv::Mat gaussian_axis(int count, float center, float scale) {
    cv::Mat samples(1, count, CV_32F);
    auto* values = samples.ptr<float>();
    for (int i = 0; i < count; ++i) {
        const float coordinate = ((float(i) + 0.5F) / float(count) - center) * scale;
        values[i] = -(coordinate * coordinate);
    }
    cv::exp(samples, samples);
    return samples;
}

static void render(const char* input_path, const GlowScene& scene, int threads,
                   const char* destination, opencv_png::FileSync sync) {
    if (threads < 1) {
        throw std::runtime_error("OpenCV thread count must be positive");
    }
    cv::setUseOptimized(true);
    cv::setNumThreads(threads);
    cv::Mat image = cv::imread(input_path, cv::IMREAD_UNCHANGED);
    if (image.empty() || image.type() != CV_8UC4) {
        throw std::runtime_error("expected an RGBA8 PNG input");
    }
    const float aspect = float(image.cols) / float(image.rows);
    const float radius = std::max(scene.radius, 0.00001F);
    const cv::Mat horizontal = gaussian_axis(image.cols, scene.x, aspect / radius);
    const cv::Mat vertical = gaussian_axis(image.rows, scene.y, 1 / radius);
    const float* xs = horizontal.ptr<float>();
    const float* ys = vertical.ptr<float>();
    cv::parallel_for_(cv::Range(0, image.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto* pixels = image.ptr<cv::Vec4b>(y);
            const float row_emission = ys[y] * scene.intensity * 255.0F;
            for (int x = 0; x < image.cols; ++x) {
                const cv::Vec4b bgra = pixels[x];
                const float emission = row_emission * xs[x];
                pixels[x] = {cv::saturate_cast<unsigned char>(bgra[0] + emission * scene.rgb[2]),
                             cv::saturate_cast<unsigned char>(bgra[1] + emission * scene.rgb[1]),
                             cv::saturate_cast<unsigned char>(bgra[2] + emission * scene.rgb[0]),
                             bgra[3]};
            }
        }
    });
    if (destination) {
        opencv_png::write_bgra(destination, image, opencv_png::benchmark_profile, sync);
        return;
    }
    cv::cvtColor(image, image, cv::COLOR_BGRA2RGBA);
    for (int row = 0; row < image.rows; ++row) {
        std::cout.write(reinterpret_cast<const char*>(image.ptr(row)), image.cols * image.elemSize());
    }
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
        const bool durable = argc == 6 && std::string_view(argv[5]) == "--sync-file";
        if (argc != 4 && argc != 5 && !durable) {
            throw std::runtime_error("usage: lens-flare-opencv INPUT.png SCENE.json THREADS [OUTPUT.png [--sync-file]]");
        }
        render(argv[1], read_scene(argv[2]), std::stoi(argv[3]), argc >= 5 ? argv[4] : nullptr,
               durable ? opencv_png::FileSync::durable : opencv_png::FileSync::omit);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
