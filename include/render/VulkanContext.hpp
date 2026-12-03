
/**
 * @file VulkanContext.hpp
 * @brief Vulkan instance, device, swapchain, external-memory AOV images, and fullscreen presentation pipeline.
 */
#pragma once

#include <vulkan/vulkan.h>
#include <GLFW/glfw3.h>
#include <vector>
#include <cstdint>
#include "render/CudaInterop.hpp" 

/**
 * @enum DisplayMode
 * @brief Selects which Arbitrary Output Variable (AOV) buffer is sampled by the fullscreen presentation pass.
 */
enum class DisplayMode {
    /// Final path-traced (and optionally OptiX-denoised) RGBA color output.
    Color   = 0,
    /// World-space surface normals mapped to [0, 1] RGB.
    Normals = 1,
    /// Primary hit diffuse/specular surface albedo.
    Albedo  = 2,
    /// Primary ray hit distance (single-channel float texture).
    Depth   = 3
};

/**
 * @class VulkanContext
 * @brief Encapsulates Vulkan initialization, swapchain lifecycle, exportable AOV image allocation, and fullscreen quad rendering.
 */
class VulkanContext {
public:
    /**
     * @brief Initializes Vulkan instance, surface, physical/logical devices, swapchain, AOV images, and graphics pipeline.
     * @param window Pointer to the active GLFW window.
     */
    explicit VulkanContext(GLFWwindow* window);

    /** @brief Destructor. Waits for device idle and releases all Vulkan resources. */
    ~VulkanContext();

    VulkanContext(const VulkanContext&) = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    /**
     * @brief Acquires the next swapchain image, renders the active AOV fullscreen quad, and submits/presents the frame.
     * @details Synchronizes with CUDA via cudaSemaphore_ before sampling the AOV textures.
     */
    void drawFrame();

    /** @brief Blocks until all submitted GPU work on the logical device completes. */
    void waitIdle() const;

    /** @brief Returns the logical Vulkan device handle. */
    VkDevice         device()          const { return device_; }

    /** @brief Returns the selected physical GPU handle. */
    VkPhysicalDevice physicalDevice()  const { return physicalDevice_; }

    /** @brief Returns the active swapchain handle. */
    VkSwapchainKHR   swapchain()       const { return swapchain_; }

    /** @brief Returns the chosen swapchain surface pixel format. */
    VkFormat         swapchainFormat() const { return swapchainFormat_; }

    /** @brief Returns the current swapchain dimensions in pixels. */
    VkExtent2D       swapchainExtent() const { return swapchainExtent_; }

    /** @brief Returns the index of the graphics queue family. */
    uint32_t         graphicsQueueFamily() const { return graphicsQueueFamily_; }

    /** @brief Returns the exportable Vulkan semaphore used to synchronize execution with CUDA. */
    VkSemaphore cudaSemaphore() const { return cudaSemaphore_; }

    /** @brief Returns a reference to the Color AOV image descriptor. */
    AovImage& colorAov()   { return colorAov_; }

    /** @brief Returns a reference to the Normals AOV image descriptor. */
    AovImage& normalsAov() { return normalsAov_; }

    /** @brief Returns a reference to the Albedo AOV image descriptor. */
    AovImage& albedoAov()  { return albedoAov_; }

    /** @brief Returns a reference to the Depth AOV image descriptor. */
    AovImage& depthAov()   { return depthAov_; }

    /** @brief Returns the render extent used for CUDA kernels (matches swapchain extent). */
    VkExtent2D cudaExtent() const { return swapchainExtent_; }

    /**
     * @brief Returns and resets the flag indicating that the swapchain was recently recreated.
     * @return true if the swapchain was recreated since the last check; false otherwise.
     */
    bool consumeSwapchainRecreated() {
        bool v = swapchainRecreated_;
        swapchainRecreated_ = false;
        return v;
    }

    /** @brief Forces an immediate swapchain and AOV recreation (e.g., on framebuffer resize). */
    void forceSwapchainRecreate() { recreateSwapchain(); }

    /**
     * @brief Switches the AOV texture bound to the fullscreen presentation descriptor set.
     * @param mode Target AOV display mode.
     */
    void selectAov(DisplayMode mode);

private:
    /** @brief Creates the Vulkan instance with required GLFW and external memory/semaphore extensions. */
    void createInstance();

    /** @brief Creates the window presentation surface via GLFW. */
    void createSurface();

    /** @brief Selects a suitable discrete/CUDA-capable GPU supporting swapchain and required queue families. */
    void pickPhysicalDevice();

    /** @brief Creates the logical device with VK_KHR_external_memory_fd and VK_KHR_external_semaphore_fd extensions. */
    void createLogicalDevice();

    /** @brief Creates the swapchain and retrieves its images. */
    void createSwapchain();

    /** @brief Creates VkImageView handles for each swapchain image. */
    void createImageViews();

    /** @brief Creates the single-subpass render pass targeting the swapchain color attachment. */
    void createRenderPass();

    /** @brief Creates framebuffers wrapping each swapchain image view. */
    void createFramebuffers();

    /** @brief Creates the command pool for graphics command buffer allocation. */
    void createCommandPool();

    /** @brief Allocates primary command buffers for each frame in flight. */
    void createCommandBuffers();

    /** @brief Creates per-frame semaphores/fences and the exportable cudaSemaphore_ for Vulkan-CUDA sync. */
    void createSyncObjects();

    /**
     * @brief Allocates a linear-tiled Vulkan image backed by exportable external device memory for CUDA interop.
     * @param aov Output AovImage structure populated with image, memory, view, sampler, and pitch info.
     * @param format Vulkan image format (e.g., VK_FORMAT_R8G8B8A8_UNORM or VK_FORMAT_R32_SFLOAT).
     * @param bytes_per_pixel Size of a single pixel in bytes.
     */
    void createAovImage(AovImage& aov, VkFormat format, uint32_t bytes_per_pixel);

    /** @brief Allocates all four AOV images (Color, Normals, Albedo, Depth) matching the current swapchain extent. */
    void createAllAovs();

    /** @brief Creates descriptor set layouts, pipeline layout, descriptor pool, and graphics pipeline for fullscreen quad rendering. */
    void createQuadPipeline();

    /**
     * @brief Updates the fullscreen shader's combined image sampler descriptor to point to the given AOV.
     * @param view Image view of the selected AOV.
     * @param sampler Sampler of the selected AOV.
     */
    void updateQuadDescriptorSet(VkImageView view, VkSampler sampler);

    /** @brief Recreates the swapchain, framebuffers, and AOV images after a window resize or suboptimal present. */
    void recreateSwapchain();

    /** @brief Destroys swapchain-dependent resources (framebuffers, image views, swapchain, and AOV images). */
    void cleanupSwapchain();

    /** @brief Releases all remaining Vulkan objects during destruction. */
    void cleanup();

    /**
     * @brief Searches physical device queue families for one matching required capability flags and optional presentation support.
     * @param dev Physical device to query.
     * @param surf Presentation surface handle.
     * @param required Required queue capability bitmask.
     * @param need_present Whether the queue family must support presenting to surf.
     * @return Matching queue family index.
     */
    static uint32_t findQueueFamily(VkPhysicalDevice dev, VkSurfaceKHR surf, VkQueueFlags required, bool need_present);

    /**
     * @brief Selects the preferred surface format (preferring VK_FORMAT_B8G8R8A8_UNORM / SRGB_NONLINEAR).
     * @param formats List of supported surface formats.
     * @return Selected VkSurfaceFormatKHR.
     */
    static VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats);

    /**
     * @brief Selects the presentation mode (preferring Mailbox/Immediate for uncapped FPS, falling back to FIFO).
     * @param modes List of supported presentation modes.
     * @return Selected VkPresentModeKHR.
     */
    static VkPresentModeKHR   choosePresentMode(const std::vector<VkPresentModeKHR>& modes);

    /**
     * @brief Computes the swapchain extent clamped to surface capabilities and current GLFW framebuffer size.
     * @param caps Surface capabilities.
     * @param win GLFW window pointer.
     * @return Chosen VkExtent2D.
     */
    static VkExtent2D         chooseExtent(const VkSurfaceCapabilitiesKHR& caps, GLFWwindow* win);

    /// Associated GLFW window handle.
    GLFWwindow* window_ = nullptr;

    /// Vulkan instance handle.
    VkInstance       instance_       = VK_NULL_HANDLE;
    /// Window presentation surface.
    VkSurfaceKHR     surface_        = VK_NULL_HANDLE;
    /// Selected physical GPU.
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    /// Logical Vulkan device.
    VkDevice         device_         = VK_NULL_HANDLE;

    /// Queue family index supporting graphics commands.
    uint32_t graphicsQueueFamily_ = 0;
    /// Queue family index supporting swapchain presentation.
    uint32_t presentQueueFamily_  = 0;
    /// Queue used for graphics command submission.
    VkQueue  graphicsQueue_       = VK_NULL_HANDLE;
    /// Queue used for presenting rendered images.
    VkQueue  presentQueue_        = VK_NULL_HANDLE;

    /// Swapchain handle.
    VkSwapchainKHR           swapchain_       = VK_NULL_HANDLE;
    /// Images owned by the swapchain.
    std::vector<VkImage>     swapchainImages_;
    /// Views into swapchainImages_.
    std::vector<VkImageView> swapchainImageViews_;
    /// Pixel format of swapchain images.
    VkFormat                 swapchainFormat_ = VK_FORMAT_UNDEFINED;
    /// Resolution of swapchain images.
    VkExtent2D               swapchainExtent_{};

    /// Render pass for fullscreen quad presentation.
    VkRenderPass                 renderPass_ = VK_NULL_HANDLE;
    /// Framebuffers corresponding to swapchain image views.

    std::vector<VkFramebuffer>   framebuffers_;
    /// Pool from which command buffers are allocated.
    VkCommandPool                commandPool_ = VK_NULL_HANDLE;
    /// Per-frame primary command buffers.
    std::vector<VkCommandBuffer> commandBuffers_;
    /// Maximum number of frames processed concurrently on CPU/GPU.
    static constexpr uint32_t kMaxFramesInFlight = 2;
    /// Signals when a swapchain image is acquired and ready to render.
    std::vector<VkSemaphore> imageAvailableSemaphores_;
    /// Signals when rendering is finished and ready for presentation.
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    /// CPU-GPU fences preventing frame overlap beyond kMaxFramesInFlight.
    std::vector<VkFence>     inFlightFences_;
    /// Ring-buffer index of the current frame in flight.
    uint32_t currentFrame_ = 0;
    /// External-memory AOV image storing rendered/denoised color.
    AovImage colorAov_;
    /// External-memory AOV image storing world-space normals.
    AovImage normalsAov_;
    /// External-memory AOV image storing first-hit albedo.
    AovImage albedoAov_;
    /// External-memory AOV image storing primary hit depth.
    AovImage depthAov_;
    /// Exported semaphore synchronizing CUDA writes with Vulkan reads.
    VkSemaphore cudaSemaphore_ = VK_NULL_HANDLE;
    /// Descriptor set layout for the AOV sampler binding.
    VkDescriptorSetLayout quadDescLayout_     = VK_NULL_HANDLE;
    /// Pipeline layout for the fullscreen pass.
    VkPipelineLayout      quadPipelineLayout_ = VK_NULL_HANDLE;
    /// Graphics pipeline rendering the fullscreen triangle/quad.
    VkPipeline            quadPipeline_       = VK_NULL_HANDLE;
    /// Descriptor pool allocating quadDescSet_.
    VkDescriptorPool      quadDescPool_       = VK_NULL_HANDLE;
    /// Descriptor set binding the currently displayed AOV texture.
    VkDescriptorSet       quadDescSet_        = VK_NULL_HANDLE;
    /// Currently selected AOV visualization mode.
    DisplayMode currentDisplay_ = DisplayMode::Color;
    /// Flag set when swapchain and AOVs are recreated.
    bool swapchainRecreated_ = false;
};