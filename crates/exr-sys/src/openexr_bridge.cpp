#include <OpenEXR/ImfDeepFrameBuffer.h>
#include <OpenEXR/ImfDeepScanLineInputPart.h>
#include <OpenEXR/ImfDeepScanLineOutputPart.h>
#include <OpenEXR/ImfDeepTiledInputPart.h>
#include <OpenEXR/ImfDeepTiledOutputPart.h>
#include <OpenEXR/ImfInputPart.h>
#include <OpenEXR/ImfMultiPartInputFile.h>
#include <OpenEXR/ImfMultiPartOutputFile.h>
#include <OpenEXR/ImfOutputPart.h>
#include <OpenEXR/ImfTiledInputPart.h>
#include <OpenEXR/ImfTiledOutputPart.h>
#include <OpenEXR/ImfTileDescription.h>
#include <OpenEXR/ImfPartType.h>
#include <OpenEXR/ImfStringAttribute.h>
#include <OpenEXR/ImfFrameBuffer.h>
#include <OpenEXR/ImfHeader.h>
#include <OpenEXR/ImfChannelList.h>
#include <Imath/half.h>
#include <OpenEXR/ImfCompression.h>

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

using namespace OPENEXR_IMF_NAMESPACE;

extern "C" {
struct ChannelInput {
    const char* name;
    uint32_t sample_type;
    const float* samples;
    size_t sample_count;
    const uint32_t* offsets;
    size_t offsets_count;
};
struct PartInput {
    const char* name;
    uint32_t width;
    uint32_t height;
    uint32_t deep;
    const ChannelInput* channels;
    size_t channel_count;
    uint32_t block_kind;
    uint32_t tile_width;
    uint32_t tile_height;
    const char* owner;
    const char* comments;
    float pixel_aspect;
};
}

static char* error_string(const std::exception& error) {
    const auto text = std::string(error.what());
    auto* result = static_cast<char*>(std::malloc(text.size() + 1));
    std::memcpy(result, text.c_str(), text.size() + 1);
    return result;
}

static void write_u32(std::vector<uint8_t>& out, uint32_t value) {
    for (unsigned shift = 0; shift != 32; shift += 8) out.push_back(static_cast<uint8_t>(value >> shift));
}
static void write_u64(std::vector<uint8_t>& out, uint64_t value) {
    for (unsigned shift = 0; shift != 64; shift += 8) out.push_back(static_cast<uint8_t>(value >> shift));
}
static void write_string(std::vector<uint8_t>& out, const char* value) {
    const auto length = static_cast<uint32_t>(std::strlen(value));
    write_u32(out, length);
    out.insert(out.end(), value, value + length);
}
static void write_string(std::vector<uint8_t>& out, const std::string& value) {
    write_u32(out, static_cast<uint32_t>(value.size()));
    out.insert(out.end(), value.begin(), value.end());
}
static void write_f32(std::vector<uint8_t>& out, float value) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(&value);
    out.insert(out.end(), bytes, bytes + sizeof(value));
}

static void add_channels(Header& header, const PartInput& part) {
    for (size_t index = 0; index != part.channel_count; ++index) {
        const auto& channel = part.channels[index];
        header.channels().insert(channel.name, Channel(channel.sample_type == 1 ? HALF : FLOAT));
    }
}

static void write_part(MultiPartOutputFile& file, int index, const PartInput& part) {
    const auto pixels = static_cast<size_t>(part.width) * part.height;
    if (part.deep != 0) {
        std::vector<uint32_t> counts(pixels);
        std::vector<std::vector<float>> float_values(part.channel_count);
        std::vector<std::vector<IMATH_NAMESPACE::half>> half_values(part.channel_count);
        std::vector<std::vector<char*>> pointers(part.channel_count, std::vector<char*>(pixels));
        for (size_t channel_index = 0; channel_index != part.channel_count; ++channel_index) {
            const auto& channel = part.channels[channel_index];
            if (channel.offsets_count != pixels + 1) throw std::runtime_error("deep offsets must contain one entry per pixel plus a sentinel");
            for (size_t pixel = 0; pixel != pixels; ++pixel) {
                if (channel.offsets[pixel + 1] < channel.offsets[pixel]) throw std::runtime_error("deep offsets must be monotonic");
                if (channel.offsets[pixel + 1] > channel.sample_count) throw std::runtime_error("deep offset exceeds sample count");
                counts[pixel] = channel.offsets[pixel + 1] - channel.offsets[pixel];
            }
            if (channel.sample_type == 1) {
                half_values[channel_index].reserve(channel.sample_count);
                for (size_t sample = 0; sample != channel.sample_count; ++sample) half_values[channel_index].emplace_back(channel.samples[sample]);
                for (size_t pixel = 0; pixel != pixels; ++pixel) pointers[channel_index][pixel] = reinterpret_cast<char*>(half_values[channel_index].data() + channel.offsets[pixel]);
            } else {
                float_values[channel_index].assign(channel.samples, channel.samples + channel.sample_count);
                for (size_t pixel = 0; pixel != pixels; ++pixel) pointers[channel_index][pixel] = reinterpret_cast<char*>(float_values[channel_index].data() + channel.offsets[pixel]);
            }
        }
        auto frame_buffer = [&]() {
            DeepFrameBuffer value;
            value.insertSampleCountSlice(Slice(UINT, reinterpret_cast<char*>(counts.data()), sizeof(uint32_t), part.width * sizeof(uint32_t)));
            for (size_t channel_index = 0; channel_index != part.channel_count; ++channel_index) {
                const auto type = part.channels[channel_index].sample_type == 1 ? HALF : FLOAT;
                const auto stride = part.channels[channel_index].sample_type == 1 ? sizeof(IMATH_NAMESPACE::half) : sizeof(float);
                value.insert(part.channels[channel_index].name, DeepSlice(type, reinterpret_cast<char*>(pointers[channel_index].data()), sizeof(char*), part.width * sizeof(char*), stride));
            }
            return value;
        };
        if (part.block_kind != 0) {
            DeepTiledOutputPart output(file, index);
            auto buffer = frame_buffer();
            output.setFrameBuffer(buffer);
            for (int y = 0; y < output.numYTiles(); ++y) for (int x = 0; x < output.numXTiles(); ++x) output.writeTile(x, y);
        } else {
            DeepScanLineOutputPart output(file, index);
            auto buffer = frame_buffer();
            output.setFrameBuffer(buffer);
            output.writePixels(static_cast<int>(part.height));
        }
    } else if (part.block_kind != 0) {
        std::vector<std::vector<IMATH_NAMESPACE::half>> half_values(part.channel_count);
        FrameBuffer frame_buffer;
        for (size_t channel_index = 0; channel_index != part.channel_count; ++channel_index) {
            const auto& channel = part.channels[channel_index];
            if (channel.sample_type == 1) {
                half_values[channel_index].reserve(channel.sample_count);
                for (size_t sample = 0; sample != channel.sample_count; ++sample) half_values[channel_index].emplace_back(channel.samples[sample]);
                frame_buffer.insert(channel.name, Slice(HALF, reinterpret_cast<char*>(half_values[channel_index].data()), sizeof(IMATH_NAMESPACE::half), part.width * sizeof(IMATH_NAMESPACE::half)));
            } else {
                frame_buffer.insert(channel.name, Slice(FLOAT, reinterpret_cast<char*>(const_cast<float*>(channel.samples)), sizeof(float), part.width * sizeof(float)));
            }
        }
        TiledOutputPart output(file, index);
        output.setFrameBuffer(frame_buffer);
        for (int y = 0; y < output.numYTiles(); ++y) for (int x = 0; x < output.numXTiles(); ++x) output.writeTile(x, y);
    } else {
        std::vector<std::vector<IMATH_NAMESPACE::half>> half_values(part.channel_count);
        OutputPart output(file, index);
        FrameBuffer frame_buffer;
        for (size_t channel_index = 0; channel_index != part.channel_count; ++channel_index) {
            const auto& channel = part.channels[channel_index];
            if (channel.sample_type == 1) {
                half_values[channel_index].reserve(channel.sample_count);
                for (size_t sample = 0; sample != channel.sample_count; ++sample) half_values[channel_index].emplace_back(channel.samples[sample]);
                frame_buffer.insert(channel.name, Slice(HALF, reinterpret_cast<char*>(half_values[channel_index].data()), sizeof(IMATH_NAMESPACE::half), part.width * sizeof(IMATH_NAMESPACE::half)));
            } else {
                frame_buffer.insert(channel.name, Slice(FLOAT, reinterpret_cast<char*>(const_cast<float*>(channel.samples)), sizeof(float), part.width * sizeof(float)));
            }
        }
        output.setFrameBuffer(frame_buffer);
        output.writePixels(static_cast<int>(part.height));
    }
}

extern "C" char* mf_exr_write(const char* path, const PartInput* parts, size_t part_count) {
    try {
        if (!path || !parts || part_count == 0) throw std::runtime_error("EXR write requires at least one part");
        std::vector<Header> headers;
        headers.reserve(part_count);
        for (size_t index = 0; index != part_count; ++index) {
            const auto& part = parts[index];
            if (!part.name || !part.channels || part.width == 0 || part.height == 0 || part.channel_count == 0) throw std::runtime_error("invalid EXR part");
            Header header(
                static_cast<int>(part.width), static_cast<int>(part.height), 1.0f,
                IMATH_NAMESPACE::V2f(0, 0), 1.0f, INCREASING_Y,
                part.deep != 0 ? ZIPS_COMPRESSION : ZIP_COMPRESSION);
            if (part.block_kind != 0) {
                if (part.tile_width == 0 || part.tile_height == 0) throw std::runtime_error("EXR tile dimensions must be non-zero");
                header.setTileDescription(TileDescription(part.tile_width, part.tile_height, ONE_LEVEL));
            }
            if (part.name[0] != '\0') header.setName(part.name);
            header.setType(part.deep != 0 ? DEEPSCANLINE : SCANLINEIMAGE);
            if (part.block_kind != 0) header.setType(part.deep != 0 ? DEEPTILE : TILEDIMAGE);
            if (part.owner) header.insert("owner", StringAttribute(part.owner));
            if (part.comments) header.insert("comments", StringAttribute(part.comments));
            header.pixelAspectRatio() = part.pixel_aspect;
            add_channels(header, part);
            headers.push_back(header);
        }
        MultiPartOutputFile file(path, headers.data(), static_cast<int>(headers.size()), true);
        for (size_t index = 0; index != part_count; ++index) write_part(file, static_cast<int>(index), parts[index]);
        return nullptr;
    } catch (const std::exception& error) {
        return error_string(error);
    }
}

static void append_channel(std::vector<uint8_t>& out, const char* name, const std::vector<float>& samples, const std::vector<uint32_t>* offsets, uint32_t sample_type) {
    write_string(out, name);
    write_u32(out, sample_type);
    if (offsets) {
        write_u64(out, offsets->size());
        for (auto value : *offsets) write_u32(out, value);
    }
    write_u64(out, samples.size());
    for (auto value : samples) write_f32(out, value);
}

static void read_part(std::vector<uint8_t>& out, MultiPartInputFile& file, int index) {
    const Header& header = file.header(index);
    const auto width = static_cast<uint32_t>(header.dataWindow().max.x - header.dataWindow().min.x + 1);
    const auto height = static_cast<uint32_t>(header.dataWindow().max.y - header.dataWindow().min.y + 1);
    write_u32(out, width); write_u32(out, height);
    write_string(out, header.hasName() ? header.name().c_str() : "");
    const bool deep = header.hasType() && (header.type() == DEEPSCANLINE || header.type() == DEEPTILE);
    const bool tiled = header.hasType() && (header.type() == TILEDIMAGE || header.type() == DEEPTILE);
    write_u32(out, deep ? 1 : 0);
    write_u32(out, tiled ? 1 : 0);
    if (tiled) {
        const auto& tiles = header.tileDescription();
        write_u32(out, tiles.xSize);
        write_u32(out, tiles.ySize);
    }
    const auto* owner = header.findTypedAttribute<StringAttribute>("owner");
    const auto* comments = header.findTypedAttribute<StringAttribute>("comments");
    write_string(out, owner ? owner->value() : "");
    write_string(out, comments ? comments->value() : "");
    write_f32(out, header.pixelAspectRatio());
    std::vector<std::string> names;
    for (auto it = header.channels().begin(); it != header.channels().end(); ++it) names.emplace_back(it.name());
    write_u32(out, static_cast<uint32_t>(names.size()));
    if (deep) {
        std::unique_ptr<DeepScanLineInputPart> scanline;
        std::unique_ptr<DeepTiledInputPart> tiled_input;
        if (tiled) tiled_input = std::make_unique<DeepTiledInputPart>(file, index);
        else scanline = std::make_unique<DeepScanLineInputPart>(file, index);
        std::vector<uint32_t> counts(static_cast<size_t>(width) * height);
        std::vector<std::vector<uint32_t>> offsets(names.size(), std::vector<uint32_t>(counts.size() + 1));
        std::vector<std::vector<float>> values(names.size());
        std::vector<std::vector<float*>> pointers(names.size(), std::vector<float*>(counts.size()));
        DeepFrameBuffer frame_buffer;
        frame_buffer.insertSampleCountSlice(Slice(UINT, reinterpret_cast<char*>(counts.data()), sizeof(uint32_t), width * sizeof(uint32_t)));
        for (size_t channel = 0; channel != names.size(); ++channel) frame_buffer.insert(names[channel], DeepSlice(FLOAT, reinterpret_cast<char*>(pointers[channel].data()), sizeof(float*), width * sizeof(float*), sizeof(float)));
        if (tiled) {
            tiled_input->setFrameBuffer(frame_buffer);
            tiled_input->readPixelSampleCounts(0, tiled_input->numXTiles() - 1, 0, tiled_input->numYTiles() - 1);
        } else {
            scanline->setFrameBuffer(frame_buffer);
            scanline->readPixelSampleCounts(0, static_cast<int>(height - 1));
        }
        for (size_t channel = 0; channel != names.size(); ++channel) {
            uint32_t total = 0;
            for (size_t pixel = 0; pixel != counts.size(); ++pixel) { offsets[channel][pixel] = total; total += counts[pixel]; }
            offsets[channel].back() = total;
            values[channel].resize(total);
            for (size_t pixel = 0; pixel != counts.size(); ++pixel) pointers[channel][pixel] = values[channel].data() + offsets[channel][pixel];
        }
        if (tiled) {
            tiled_input->setFrameBuffer(frame_buffer);
            tiled_input->readTiles(0, tiled_input->numXTiles() - 1, 0, tiled_input->numYTiles() - 1);
        } else {
            scanline->setFrameBuffer(frame_buffer);
            scanline->readPixels(0, static_cast<int>(height - 1));
        }
        for (size_t channel = 0; channel != names.size(); ++channel) {
            const auto* descriptor = header.channels().findChannel(names[channel].c_str());
            append_channel(out, names[channel].c_str(), values[channel], &offsets[channel], descriptor->type == HALF ? 1 : 2);
        }
    } else {
        std::unique_ptr<InputPart> scanline;
        std::unique_ptr<TiledInputPart> tiled_input;
        if (tiled) tiled_input = std::make_unique<TiledInputPart>(file, index);
        else scanline = std::make_unique<InputPart>(file, index);
        std::vector<std::vector<float>> values(names.size(), std::vector<float>(static_cast<size_t>(width) * height));
        FrameBuffer frame_buffer;
        for (size_t channel = 0; channel != names.size(); ++channel) frame_buffer.insert(names[channel], Slice(FLOAT, reinterpret_cast<char*>(values[channel].data()), sizeof(float), width * sizeof(float)));
        if (tiled) {
            tiled_input->setFrameBuffer(frame_buffer);
            tiled_input->readTiles(0, tiled_input->numXTiles() - 1, 0, tiled_input->numYTiles() - 1);
        } else {
            scanline->setFrameBuffer(frame_buffer);
            scanline->readPixels(0, static_cast<int>(height - 1));
        }
        for (size_t channel = 0; channel != names.size(); ++channel) {
            const auto* descriptor = header.channels().findChannel(names[channel].c_str());
            append_channel(out, names[channel].c_str(), values[channel], nullptr, descriptor->type == HALF ? 1 : 2);
        }
    }
}

extern "C" char* mf_exr_read(const char* path, uint8_t** data, size_t* length) {
    try {
        if (!path || !data || !length) throw std::runtime_error("invalid EXR read arguments");
        MultiPartInputFile file(path);
        std::vector<uint8_t> output;
        output.insert(output.end(), {'M','F','E','X','R',1});
        write_u32(output, static_cast<uint32_t>(file.parts()));
        for (int index = 0; index != file.parts(); ++index) read_part(output, file, index);
        auto* result = static_cast<uint8_t*>(std::malloc(output.size()));
        std::memcpy(result, output.data(), output.size());
        *data = result; *length = output.size();
        return nullptr;
    } catch (const std::exception& error) {
        return error_string(error);
    }
}

extern "C" void mf_exr_free(void* value) { std::free(value); }
