/**
 * @file AovKernels.cu
 * @brief CUDA format-conversion kernels bridging Vulkan linear-pitched interop AOV buffers
 *        and contiguous float4 buffers expected by the NVIDIA OptiX AI Denoiser.
 * @details Because the OptiX SDK uses header-only stub dispatchers (optix_function_table_definition.h)
 *          that dynamically resolve symbols from the GPU driver's libnvoptix.so at runtime via optixInit(),
 *          the denoiser expects tightly-packed OPTIX_PIXEL_FORMAT_FLOAT4 device pointers in linear RGBA/XYZ space.
 *          Meanwhile, Vulkan external-memory images (VK_IMAGE_TILING_LINEAR, VK_FORMAT_B8G8R8A8_UNORM) require
 *          hardware-aligned rowPitch strides and BGRA sRGB byte ordering. These kernels perform zero-host-copy
 *          format and layout translation directly in VRAM.
 */
#include "cuda/RayTracer.hpp"
#include "CudaMath.cuh"

#include <cstdint>

/**
 * @brief Normalizes progressive HDR radiance sums (accum.rgb / accum.w) into a contiguous linear RGBA float4 buffer.
 * @details Feeds linear HDR beauty color directly into optixDenoiserInvoke without sRGB gamma compression or Reinhard clamping.
 * @param accum Source progressive accumulation buffer where .xyz holds summed radiance and .w holds sample count.
 * @param output Destination contiguous float4 buffer formatted as OPTIX_PIXEL_FORMAT_FLOAT4.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 */
__global__ void extractAccumKernel(float4* accum, float4* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float4 acc = accum[idx];
    float inv = (acc.w > 0.0F) ? (1.0F / acc.w) : 0.0F;
    output[idx] = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, 1.0F);
}

/**
 * @brief Launches extractAccumKernel on a 16x16 thread block grid.
 * @param accum Source accumulation buffer on device.
 * @param output Destination contiguous float4 buffer on device.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param stream CUDA stream for asynchronous execution.
 */
void launchExtractAccum(float4* accum, float4* output, int width, int height, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    extractAccumKernel<<<grid, block, 0, stream>>>(accum, output, width, height);
}

/**
 * @brief Unpacks a pitched Vulkan BGRA8 AOV image (e.g., primary albedo) into a contiguous normalized RGBA float4 buffer.
 * @details Swizzles channels from Vulkan's BGRA layout (c.z = R, c.y = G, c.x = B) into OptiX's RGBA float4 layout.
 * @param input Source pitched uchar4 buffer mapped from Vulkan external memory.
 * @param output Destination contiguous float4 buffer in [0.0F, 1.0F] for OptiX guide layers.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of input in bytes (queried via vkGetImageSubresourceLayout).
 */
__global__ void convertToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    uint8_t* base = reinterpret_cast<uint8_t*>(input);
    uchar4 c = *reinterpret_cast<uchar4*>(base + (size_t)y * rowPitch + (size_t)x * 4);

    float4 f;
    f.x = c.z / 255.0F;
    f.y = c.y / 255.0F;
    f.z = c.x / 255.0F;
    f.w = 1.0F;

    output[y * width + x] = f;
}

/**
 * @brief Converts denoised linear HDR float4 output from libnvoptix.so back into a pitched BGRA8 Vulkan interop image.
 * @details Applies Reinhard tone mapping and linear-to-sRGB gamma encoding via linearToBgra8() before writing to rowPitch-aligned VRAM.
 * @param input Source contiguous denoised float4 buffer produced by optixDenoiserInvoke.
 * @param output Destination pitched uchar4 buffer mapped from Vulkan colorAov_.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of output in bytes.
 */
__global__ void convertToUchar4(float4* input, uchar4* output, int width, int height, int rowPitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    float4 f = input[y * width + x];
    uchar4 c = linearToBgra8(make_float3(f.x, f.y, f.z));

    uint8_t* base = reinterpret_cast<uint8_t*>(output);
    *reinterpret_cast<uchar4*>(base + (size_t)y * rowPitch + (size_t)x * 4) = c;
}

/**
 * @brief Decodes quantized [0, 255] BGRA8 normal AOV pixels back into signed [-1.0F, 1.0F] world-space float4 vectors.
 * @details Reconstructs unit normal components required by OptiX guideNormal (x = R, y = G, z = B).
 * @param input Source pitched uchar4 normal buffer mapped from Vulkan normalsAov_.
 * @param output Destination contiguous float4 normal guide buffer for OptiX.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of input in bytes.
 */
__global__ void convertNormalsToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    uint8_t* base = reinterpret_cast<uint8_t*>(input);
    uchar4 c = *reinterpret_cast<uchar4*>(base + (size_t)y * rowPitch + (size_t)x * 4);

    float4 f;
    f.x = (c.z / 255.0F) * 2.0F - 1.0F;
    f.y = (c.y / 255.0F) * 2.0F - 1.0F;
    f.z = (c.x / 255.0F) * 2.0F - 1.0F;
    f.w = 1.0F;

    output[y * width + x] = f;
}

/**
 * @brief Launches convertToFloat4 on a 16x16 thread block grid.
 * @param input Source pitched uchar4 buffer on device.
 * @param output Destination contiguous float4 buffer on device.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of input in bytes.
 * @param stream CUDA stream for asynchronous execution.
 */
void launchConvertToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    convertToFloat4<<<grid, block, 0, stream>>>(input, output, width, height, rowPitch);
}

/**
 * @brief Launches convertToUchar4 on a 16x16 thread block grid.
 * @param input Source contiguous float4 buffer on device.
 * @param output Destination pitched uchar4 buffer on device.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of output in bytes.
 * @param stream CUDA stream for asynchronous execution.
 */
void launchConvertToUchar4(float4* input, uchar4* output, int width, int height, int rowPitch, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    convertToUchar4<<<grid, block, 0, stream>>>(input, output, width, height, rowPitch);
}

/**
 * @brief Launches convertNormalsToFloat4 on a 16x16 thread block grid.
 * @param input Source pitched uchar4 normal buffer on device.
 * @param output Destination contiguous float4 normal buffer on device.
 * @param width Image width in pixels.
 * @param height Image height in pixels.
 * @param rowPitch Row stride of input in bytes.
 * @param stream CUDA stream for asynchronous execution.
 */
void launchConvertNormalsToFloat4(uchar4* input, float4* output, int width, int height, int rowPitch, cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);
    convertNormalsToFloat4<<<grid, block, 0, stream>>>(input, output, width, height, rowPitch);
}
