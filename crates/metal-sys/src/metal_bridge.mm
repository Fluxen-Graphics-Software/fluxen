#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_bridge.h"

static id<MTLDevice> device(mf_handle value) { return (__bridge id<MTLDevice>)value; }
static id<MTLCommandQueue> queue(mf_handle value) { return (__bridge id<MTLCommandQueue>)value; }
static id<MTLCommandBuffer> command_buffer(mf_handle value) { return (__bridge id<MTLCommandBuffer>)value; }
static id<MTLTexture> texture(mf_handle value) { return (__bridge id<MTLTexture>)value; }
static id<MTLBuffer> buffer(mf_handle value) { return (__bridge id<MTLBuffer>)value; }
static id<MTLComputePipelineState> pipeline(mf_handle value) { return (__bridge id<MTLComputePipelineState>)value; }
static id<MTLComputeCommandEncoder> compute_encoder(mf_handle value) { return (__bridge id<MTLComputeCommandEncoder>)value; }
static mf_handle retained(id value) { return (__bridge_retained mf_handle)value; }

static MTLPixelFormat pixel_format(uint32_t format) {
    switch (format) {
        case 1: return MTLPixelFormatRGBA8Unorm;
        case 2: return MTLPixelFormatRGBA16Unorm;
        case 3: return MTLPixelFormatRGBA16Float;
        case 4: return MTLPixelFormatRGBA32Float;
        case 5: return MTLPixelFormatR16Float;
        case 6: return MTLPixelFormatR32Float;
        default: return MTLPixelFormatInvalid;
    }
}

mf_handle mf_device_create(void) {
    return retained(MTLCreateSystemDefaultDevice());
}

void mf_handle_release(mf_handle handle) {
    if (handle) CFBridgingRelease(handle);
}

void mf_handle_retain(mf_handle handle) {
    if (handle) CFRetain(handle);
}

mf_handle mf_queue_create(mf_handle value) {
    return retained([device(value) newCommandQueue]);
}

mf_handle mf_command_buffer_create(mf_handle value) {
    return retained([queue(value) commandBuffer]);
}

void mf_command_buffer_commit(mf_handle value) { [command_buffer(value) commit]; }
void mf_command_buffer_wait(mf_handle value) { [command_buffer(value) waitUntilCompleted]; }
int32_t mf_command_buffer_status(mf_handle value) { return (int32_t)[command_buffer(value) status]; }

mf_handle mf_texture_create(mf_handle value, uint32_t width, uint32_t height, uint32_t depth,
                            uint32_t dimension, uint32_t format, uint32_t usage) {
    MTLPixelFormat pixel = pixel_format(format);
    if (pixel == MTLPixelFormatInvalid) return NULL;
    MTLTextureDescriptor* descriptor;
    if (dimension == 3) {
        descriptor = [[MTLTextureDescriptor alloc] init];
        descriptor.textureType = MTLTextureType3D;
        descriptor.pixelFormat = pixel;
        descriptor.width = width;
        descriptor.height = height;
        descriptor.depth = depth;
        descriptor.mipmapLevelCount = 1;
    } else {
        descriptor = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:pixel
                                                                          width:width
                                                                         height:height
                                                                      mipmapped:NO];
    }
    MTLTextureUsage texture_usage = MTLTextureUsageUnknown;
    if (usage & 1u) texture_usage |= MTLTextureUsageShaderRead;
    if (usage & 2u) texture_usage |= MTLTextureUsageShaderWrite;
    if (usage & 4u) texture_usage |= MTLTextureUsageRenderTarget;
    descriptor.usage = texture_usage;
    descriptor.storageMode = MTLStorageModePrivate;
    return retained([device(value) newTextureWithDescriptor:descriptor]);
}

mf_handle mf_buffer_create(mf_handle value, size_t size, const uint8_t* data) {
    id<MTLBuffer> result;
    if (data) {
        result = [device(value) newBufferWithBytes:data length:size options:MTLResourceStorageModeShared];
    } else {
        result = [device(value) newBufferWithLength:size options:MTLResourceStorageModeShared];
    }
    return retained(result);
}

const uint8_t* mf_buffer_contents(mf_handle value) {
    return (const uint8_t*)[buffer(value) contents];
}

mf_handle mf_pipeline_create(mf_handle value, const char* source, size_t source_length,
                             char* error, size_t error_length) {
    NSString* text = [[NSString alloc] initWithBytes:source length:source_length encoding:NSUTF8StringEncoding];
    NSError* compile_error = nil;
    id<MTLLibrary> library = [device(value) newLibraryWithSource:text options:nil error:&compile_error];
    if (!library) {
        NSString* description = compile_error.localizedDescription ?: @"unknown Metal library error";
        const char* bytes = description.UTF8String;
        if (error && error_length > 0) {
            snprintf(error, error_length, "%s", bytes);
        }
        return NULL;
    }
    id<MTLFunction> function = [library newFunctionWithName:@"motionforge_main"];
    if (!function) function = [library newFunctionWithName:@"main"];
    if (!function) function = [library newFunctionWithName:@"main0"];
    if (!function) function = [library newFunctionWithName:@"main_"];
    if (!function) {
        for (NSString* name in library.functionNames) {
            function = [library newFunctionWithName:name];
            if (function) break;
        }
    }
    if (!function) {
        if (error && error_length > 0) snprintf(error, error_length, "missing motionforge_main entry point");
        return NULL;
    }
    id<MTLComputePipelineState> result = [device(value) newComputePipelineStateWithFunction:function error:&compile_error];
    if (!result && error && error_length > 0) {
        snprintf(error, error_length, "%s", compile_error.localizedDescription.UTF8String);
    }
    return retained(result);
}

bool mf_blit_upload(mf_handle command, mf_handle source, mf_handle destination,
                    uint32_t width, uint32_t height, uint32_t depth, size_t bytes_per_pixel) {
    id<MTLBlitCommandEncoder> encoder = [command_buffer(command) blitCommandEncoder];
    [encoder copyFromBuffer:buffer(source) sourceOffset:0 sourceBytesPerRow:width * bytes_per_pixel
             sourceBytesPerImage:width * height * bytes_per_pixel sourceSize:MTLSizeMake(width, height, depth)
                    toTexture:texture(destination) destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
    [encoder endEncoding];
    return true;
}

bool mf_blit_readback(mf_handle command, mf_handle source, mf_handle destination,
                      uint32_t width, uint32_t height, uint32_t depth, size_t bytes_per_pixel) {
    id<MTLBlitCommandEncoder> encoder = [command_buffer(command) blitCommandEncoder];
    [encoder copyFromTexture:texture(source) sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(width, height, depth) toBuffer:buffer(destination) destinationOffset:0
       destinationBytesPerRow:width * bytes_per_pixel destinationBytesPerImage:width * height * bytes_per_pixel];
    [encoder endEncoding];
    return true;
}

bool mf_blit_copy(mf_handle command, mf_handle source, mf_handle destination,
                  uint32_t width, uint32_t height, uint32_t depth) {
    id<MTLBlitCommandEncoder> encoder = [command_buffer(command) blitCommandEncoder];
    [encoder copyFromTexture:texture(source) sourceSlice:0 sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                  sourceSize:MTLSizeMake(width, height, depth)
                    toTexture:texture(destination) destinationSlice:0 destinationLevel:0
           destinationOrigin:MTLOriginMake(0, 0, 0)];
    [encoder endEncoding];
    return true;
}

mf_handle mf_compute_create(mf_handle command, mf_handle value) {
    id<MTLComputeCommandEncoder> encoder =
        [command_buffer(command) computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder setComputePipelineState:pipeline(value)];
    return retained(encoder);
}

void mf_compute_set_texture(mf_handle value, size_t index, mf_handle resource) {
    [compute_encoder(value) setTexture:texture(resource) atIndex:index];
}

void mf_compute_set_bytes(mf_handle value, size_t index, const uint8_t* data, size_t size) {
    [compute_encoder(value) setBytes:data length:size atIndex:index];
}

void mf_compute_dispatch(mf_handle value, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                         uint32_t threads_x, uint32_t threads_y, uint32_t threads_z) {
    [compute_encoder(value) dispatchThreadgroups:MTLSizeMake(groups_x, groups_y, groups_z)
                            threadsPerThreadgroup:MTLSizeMake(threads_x, threads_y, threads_z)];
}

void mf_compute_end(mf_handle value) { [compute_encoder(value) endEncoding]; }
