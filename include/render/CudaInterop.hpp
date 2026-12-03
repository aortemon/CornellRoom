/**
 * @file CudaInterop.hpp
 * @brief Vulkan-CUDA external memory and semaphore interoperability wrapper.
 */
#pragma once
#include <vulkan/vulkan.h>
#include <cuda_runtime.h>
#include "cuda/RayTracer.hpp"

/**
 * @struct AovImage
 * @brief Encapsulates a Vulkan image, its backing device memory, descriptor handles, and mapped CUDA device pointers.
 */
struct AovImage {
    VkImage              image = VK_NULL_HANDLE;     ///< Vulkan linear-tiled image handle.
    VkDeviceMemory       memory = VK_NULL_HANDLE;    ///< Exportable Vulkan device memory allocation.
    VkImageView          view = VK_NULL_HANDLE;      ///< Image view bound to the fullscreen presentation shader.
    VkSampler            sampler = VK_NULL_HANDLE;   ///< Texture sampler used for sampling the AOV in Vulkan.
    cudaExternalMemory_t extMem = nullptr;           ///< Imported CUDA external memory handle.
    uchar4*              ptr = nullptr;              ///< Mapped CUDA device pointer for 8-bit RGBA AOVs.
    float*               depthPtr = nullptr;         ///< Mapped CUDA device pointer for 32-bit float depth AOV.
    uint32_t             rowPitch = 0;               ///< Subresource row pitch in bytes.
    uint64_t             allocSize = 0;              ///< Total allocated memory size in bytes.
};

/**
 * @class CudaInterop
 * @brief Imports Vulkan external memory and semaphores into CUDA for zero-copy rendering and synchronization.
 */
class CudaInterop {
public:
    /**
     * @brief Imports Vulkan AOV memory allocations and synchronization semaphore into CUDA.
     * @param device Logical Vulkan device.
     * @param physicalDevice Physical Vulkan device.
     * @param color Color AOV image descriptor.
     * @param normals Normals AOV image descriptor.
     * @param albedo Albedo AOV image descriptor.
     * @param depth Depth AOV image descriptor.
     * @param semaphore Vulkan binary/timeline semaphore shared with CUDA.
     * @param width Render target width in pixels.
     * @param height Render target height in pixels.
     */
    CudaInterop(VkDevice device, VkPhysicalDevice physicalDevice,
                AovImage color, AovImage normals, AovImage albedo, AovImage depth,
                VkSemaphore semaphore,
                uint32_t width, uint32_t height);

    /** @brief Destroys imported CUDA external memory and semaphore handles. */
    ~CudaInterop();

    CudaInterop(const CudaInterop&) = delete;
    CudaInterop& operator=(const CudaInterop&) = delete;

    /** @brief Returns the structure containing mapped CUDA device pointers for all AOVs. */
    AovOutputs outputs() const { return outputs_; }

    /**
     * @brief Enqueues a wait on the shared Vulkan semaphore in the specified CUDA stream.
     * @param stream CUDA stream that must wait before accessing shared AOV memory.
     */
    void waitForVulkan(cudaStream_t stream);

    /**
     * @brief Signals the shared Vulkan semaphore from the specified CUDA stream after kernel completion.
     * @param stream CUDA stream signaling that rendering/denoising has finished.
     */
    void signalVulkan(cudaStream_t stream);

private:
    cudaExternalSemaphore_t extSemaphore_ = nullptr; ///< CUDA handle imported from the Vulkan semaphore.
    AovOutputs outputs_{};                           ///< Mapped device pointers for color, normals, albedo, and depth.
};
