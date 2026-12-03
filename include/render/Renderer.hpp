/**
 * @file Renderer.hpp
 * @brief High-level frame orchestrator connecting Vulkan presentation, CUDA path tracing, and OptiX denoising.
 */
#pragma once

#include <vulkan/vulkan.h>
#include <cuda_runtime.h>
#include <GLFW/glfw3.h>
#include <glm/glm.hpp>

#include "core/Scene.hpp"
#include "cuda/GpuTypes.hpp"
#include "render/OptixDenoiser.hpp"

class VulkanContext;
class CudaInterop;
class Camera;
class Input;

/**
 * @class Renderer
 * @brief Coordinates scene upload, progressive path tracing, optional OptiX denoising, and Vulkan swapchain rendering.
 */
class Renderer {
public:
    /**
     * @brief Constructs the renderer, loads the scene, allocates GPU buffers, and initializes CUDA/OptiX interop.
     * @param ctx Reference to the active VulkanContext.
     * @param window Pointer to the GLFW application window.
     */
    Renderer(VulkanContext& ctx, GLFWwindow* window);

    /** @brief Destructor. Synchronizes device queues and frees all owned GPU/CPU resources. */
    ~Renderer();

    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    /**
     * @brief Executes a single render-present iteration:
     * polls input, traces one path-tracing sample, runs OptiX denoiser if enabled, and presents via Vulkan.
     */
    void drawFrame();

    /** @brief Returns a pointer to the active scene Camera. */
    Camera* camera() { return camera_; }

    /** @brief Returns a pointer to the Input controller. */
    Input*  input()  { return input_; }

private:
    /** @brief Recreates CUDA interop mappings, accumulation buffers, and OptiX state after a window resize. */
    void onSwapchainRecreated();

    /** @brief Updates the GLFW window title with current FPS, sample count, display mode, and denoiser state. */
    void updateTitle();

    /** @brief Uploads host scene primitives and materials to CUDA device memory. */
    void uploadScene();

    /** @brief Handles hotkeys for switching AOV display modes (Color, Normals, Albedo, Depth) and toggling OptiX denoising. */
    void handleDisplayModeKeys();

    int displayMode_ = 0;        ///< Active AOV visualization mode index (0 = Color, 1 = Normals, 2 = Albedo, 3 = Depth).
    bool denoiseEnabled_ = false;///< Toggles real-time OptiX AI denoising on the color output.

    OptixDenoiserWrapper* denoiser_ = nullptr; ///< Wrapper managing the OptiX AI denoiser.
    float4* d_denoiseColor_ = nullptr;         ///< Linear `float4` color buffer passed as input to OptiX.
    float4* d_denoiseAlbedo_ = nullptr;        ///< Linear `float4` albedo guide buffer for OptiX.
    float4* d_denoiseNormal_ = nullptr;        ///< Linear `float4` normal guide buffer for OptiX.
    float4* d_denoiseOutput_ = nullptr;        ///< Linear `float4` denoised output buffer from OptiX.

    VulkanContext& ctx_;          ///< Reference to the Vulkan rendering context.
    GLFWwindow*    window_;       ///< Associated GLFW window handle.

    cudaStream_t   stream_     = nullptr; ///< Dedicated CUDA stream for asynchronous path tracing and denoising.
    CudaInterop*   interop_    = nullptr; ///< Vulkan-CUDA external memory and semaphore bridge.
    Camera*        camera_     = nullptr; ///< Interactive first-person camera.
    Input*         input_      = nullptr; ///< Keyboard and mouse input handler.
    bool           firstFrame_ = true;    ///< Indicates the first rendered frame (skips initial semaphore wait).

    Scene scene_;                         ///< Host-side parsed scene representation.
    GpuPrimitive* dPrimitives_ = nullptr; ///< Device array of scene primitives.
    GpuMaterial*  dMaterials_  = nullptr; ///< Device array of scene materials.
    int           dPrimitiveCount_ = 0;   ///< Number of primitives uploaded to `dPrimitives_`.
    int           dMaterialCount_  = 0;   ///< Number of materials uploaded to `dMaterials_`.

    double titleTimer_ = 0.0;    ///< Elapsed time accumulator for periodic window title FPS updates.
    int    titleFrames_ = 0;     ///< Frame counter since the last window title update.

    float4* accum_ = nullptr;    ///< Progressive linear HDR radiance accumulation buffer on device.
    int sampleCount_ = 0;        ///< Current progressive sample count per pixel.
};
