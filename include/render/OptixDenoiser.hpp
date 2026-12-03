/**
 * @file OptixDenoiser.hpp
 * @brief RAII wrapper around the NVIDIA OptiX AI Denoiser API.
 */
#pragma once

#include <cuda_runtime.h>
#include <cuda.h>
#include <optix.h>
#include <optix_stubs.h>

/**
 * @class OptixDenoiserWrapper
 * @brief Manages the OptiX device context, denoiser instance, scratch buffers, and execution.
 */
class OptixDenoiserWrapper {
public:
    /** @brief Constructs an uninitialized OptiX denoiser wrapper. */
    OptixDenoiserWrapper();

    /** @brief Destructor. Releases all OptiX contexts and CUDA device buffers. */
    ~OptixDenoiserWrapper();

    OptixDenoiserWrapper(const OptixDenoiserWrapper&) = delete;
    OptixDenoiserWrapper& operator=(const OptixDenoiserWrapper&) = delete;

    /**
     * @brief Initializes OptiX, creates the denoiser with albedo and normal guide layers, and allocates state/scratch memory.
     * @param cudaContext Primary CUDA context handle.
     * @param width Target image width in pixels.
     * @param height Target image height in pixels.
     * @param stream CUDA stream used during setup.
     * @return `true` if initialization succeeded, `false` otherwise.
     */
    bool initialize(CUcontext cudaContext, int width, int height, cudaStream_t stream = 0);

    /**
     * @brief Executes AI denoising on linear HDR color buffers guided by albedo and normal AOVs.
     * @param inputColor Device pointer to noisy linear `float4` color buffer.
     * @param inputAlbedo Device pointer to linear `float4` albedo guide buffer.
     * @param inputNormal Device pointer to world-space `float4` normal guide buffer.
     * @param inputDepth Device pointer to depth buffer (reserved/optional).
     * @param outputColor Device pointer to denoised linear `float4` output buffer.
     * @param width Image width in pixels.
     * @param height Image height in pixels.
     * @param stream CUDA stream on which to invoke the denoiser.
     */
    void denoise(float* inputColor, float* inputAlbedo, float* inputNormal,
                 float* inputDepth, float* outputColor, int width, int height, cudaStream_t stream = 0);

    /** @brief Returns `true` if the OptiX denoiser has been successfully initialized. */
    bool isInitialized() const { return m_initialized; }

private:
    /** @brief Frees OptiX denoiser/context objects and associated CUDA device allocations. */
    void cleanup();

    OptixDeviceContext m_context = nullptr;   ///< OptiX device context associated with the active CUDA context.
    OptixDenoiser m_denoiser = nullptr;       ///< OptiX denoiser handle configured for LDR/HDR with AOV guides.

    CUdeviceptr m_denoiserState = 0;          ///< Device pointer to internal OptiX denoiser state memory.
    size_t m_denoiserStateSize = 0;           ///< Size of `m_denoiserState` in bytes.
    CUdeviceptr m_scratch = 0;                ///< Device pointer to temporary scratch memory used during `optixDenoiserInvoke`.
    size_t m_scratchSize = 0;                 ///< Size of `m_scratch` in bytes.
    CUdeviceptr m_intensity = 0;              ///< Device pointer storing auto-computed average log intensity.

    bool m_initialized = false;               ///< Initialization status flag.
    int m_width = 0;                          ///< Configured image width in pixels.
    int m_height = 0;                         ///< Configured image height in pixels.
};
