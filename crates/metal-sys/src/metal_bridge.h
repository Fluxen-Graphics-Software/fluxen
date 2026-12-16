#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

typedef void* mf_handle;

#ifdef __cplusplus
extern "C" {
#endif

mf_handle mf_device_create(void);
void mf_handle_release(mf_handle handle);
void mf_handle_retain(mf_handle handle);
mf_handle mf_queue_create(mf_handle device);
mf_handle mf_command_buffer_create(mf_handle queue);
void mf_command_buffer_commit(mf_handle command_buffer);
void mf_command_buffer_wait(mf_handle command_buffer);
int32_t mf_command_buffer_status(mf_handle command_buffer);
mf_handle mf_texture_create(mf_handle device, uint32_t width, uint32_t height, uint32_t depth,
                            uint32_t dimension, uint32_t format, uint32_t usage);
mf_handle mf_buffer_create(mf_handle device, size_t size, const uint8_t* data);
const uint8_t* mf_buffer_contents(mf_handle buffer);
mf_handle mf_pipeline_create(mf_handle device, const char* source, size_t source_length,
                             char* error, size_t error_length);
bool mf_blit_upload(mf_handle command_buffer, mf_handle buffer, mf_handle texture,
                    uint32_t width, uint32_t height, uint32_t depth, size_t bytes_per_pixel);
bool mf_blit_readback(mf_handle command_buffer, mf_handle texture, mf_handle buffer,
                      uint32_t width, uint32_t height, uint32_t depth, size_t bytes_per_pixel);
bool mf_blit_copy(mf_handle command_buffer, mf_handle source, mf_handle destination,
                  uint32_t width, uint32_t height, uint32_t depth);
mf_handle mf_compute_create(mf_handle command_buffer, mf_handle pipeline);
void mf_compute_set_texture(mf_handle encoder, size_t index, mf_handle texture);
void mf_compute_set_bytes(mf_handle encoder, size_t index, const uint8_t* data, size_t size);
void mf_compute_dispatch(mf_handle encoder, uint32_t groups_x, uint32_t groups_y, uint32_t groups_z,
                         uint32_t threads_x, uint32_t threads_y, uint32_t threads_z);
void mf_compute_end(mf_handle encoder);

#ifdef __cplusplus
}
#endif
