/**
 * @file RayTracer.hpp
 * @brief CUDA path-tracing kernel launch interfaces and AOV buffer conversion utilities.
 */
#pragma once
#include "cuda/GpuTypes.hpp"
#include <cuda_runtime.h>

/**
 * @struct AovOutputs
 * @brief Pointers to mapped Vulkan-CUDA interop Arbitrary Output Variable (AOV) buffers.
 */
struct AovOutputs {
    uchar4* color;   ///< Linear-pitched RGBA8 buffer for final/tone-mapped color output.
    uchar4* normals; ///< Linear-pitched RGBA8 buffer for encoded world-space surface normals.
    uchar4* albedo;  ///< Linear-pitched RGBA8 buffer for first-hit surface albedo.
    float*  depth;   ///< Linear-pitched 32-bit float buffer for primary ray hit distance.
};

/**
 * @struct PathTracerState
 * @brief Progressive Monte Carlo accumulation buffer state and frame dimensions.
 */
struct PathTracerState {
    float4* accum;       ///< Device buffer accumulating linear HDR radiance across frames.
    int     sampleCount; ///< Number of samples per pixel accumulated so far.
    int     width;       ///< Render target width in pixels.
    int     height;      ///< Render target height in pixels.
};

/**
 * @brief Launches the main Monte Carlo path-tracing CUDA kernel for one sample per pixel.
 * @param out Destination AOV buffers mapped from Vulkan.
 * @param state Progressive accumulation buffer and resolution parameters.
 * @param colorPitch Row pitch in bytes for `out.color`.
 * @param normalsPitch Row pitch in bytes for `out.normals`.
 * @param albedoPitch Row pitch in bytes for `out.albedo`.
 * @param depthPitch Row pitch in bytes for `out.depth`.
 * @param camPos Camera origin in world space.
 * @param camForward Normalized camera forward direction.
 * @param camRight Normalized camera right direction.
 * @param camUp Normalized camera up direction.
 * @param tanHalfFov Tangent of half the vertical field of view.
 * @param aspect Viewport aspect ratio (`width / height`).
 * @param dPrimitives Device array of scene primitives.
 * @param dMaterials Device array of scene materials.
 * @param primitiveCount Number of primitives in `dPrimitives`.
 * @param materialCount Number of materials in `dMaterials`.
 * @param light Scene rectangular area light.
 * @param boundsMin Scene bounding box minimum corner.
 * @param boundsMax Scene bounding box maximum corner.
 * @param seed Per-frame RNG seed for Monte Carlo sampling.
 * @param stream CUDA stream on which to execute the kernel.
 */
void launchPathTrace(AovOutputs out, PathTracerState state,
                     int colorPitch, int normalsPitch, int albedoPitch, int depthPitch,
                     float3 camPos, float3 camForward, float3 camRight, float3 camUp,
                     float tanHalfFov, float aspect,
                     GpuPrimitive* dPrimitives, GpuMaterial* dMaterials,
                     int primitiveCount, int materialCount,
                     GpuAreaLight light,
                     float3 boundsMin, float3 boundsMax,
                     unsigned int seed,
                     cudaStream_t stream);

/**
 * @brief Clears the progressive radiance accumulation buffer to zero.
 * @param accum Device pointer to the `float4` accumulation buffer.
 * @param width Buffer width in pixels.
 * @param height Buffer height in pixels.
 * @param stream CUDA stream on which to execute the operation.
 */
void resetAccumulation(float4* accum, int width, int height, cudaStream_t stream);

/**
 * @brief Extracts normalized linear `float4` radiance values from the accumulation buffer.
 * @param accum Source accumulation buffer.
 * @param output Destination linear `float4` buffer (used as input for OptiX denoiser).
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param stream CUDA stream on which to execute the kernel.
 */
void launchExtractAccum(float4* accum, float4* output, int width, int height, cudaStream_t stream);

/**
 * @brief Converts a pitched `uchar4` buffer (e.g., albedo) into a contiguous `float4` buffer in `[0, 1]`.
 * @param input Source pitched `uchar4` buffer.
 * @param output Destination contiguous `float4` buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of `input` in bytes.
 * @param stream CUDA stream on which to execute the kernel.
 */
void launchConvertToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch, cudaStream_t stream);

/**
 * @brief Converts denoised linear `float4` output back to a pitched `uchar4` Vulkan interop image.
 * @param input Source contiguous `float4` buffer.
 * @param output Destination pitched `uchar4` buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of `output` in bytes.
 * @param stream CUDA stream on which to execute the kernel.
 */
void launchConvertToUchar4(float4* input, uchar4* output, int width, int height, int rowPitch, cudaStream_t stream);

/**
 * @brief Unpacks quantized `uchar4` normals from `[0, 255]` back into signed `[-1, 1]` `float4` vectors for OptiX.
 * @param input Source pitched `uchar4` normal buffer.
 * @param output Destination contiguous `float4` normal buffer.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of `input` in bytes.
 * @param stream CUDA stream on which to execute the kernel.
 */
void launchConvertNormalsToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch, cudaStream_t stream);

